"""Canari SKF detector: an online detector.

A switching Kalman filter (SKF) from the canari package, set up and tuned as in canari's
examples/anomaly_detection_tune.py.

The series carry no dates: a calendar starting on 2000-01-01 at data_sampling_freq gives the LSTM
its time covariate (e.g. week_of_year for weekly data), as hour_of_day in the canari example.

save(path) keeps the fitted SKF; load(path) restores it in a later run, in place of fit.

Usage:
    detector = CanariSKFDetector("weekly", threshold=0.5).fit(y[:train_len])
    detector.save("skf.pkl")  # later: CanariSKFDetector("weekly", threshold=0.5).load("skf.pkl")
    labels = detector.detect(y[train_len:], plot=True)
"""

import copy
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from canari import SKF, DataProcess, Model, Optimizer, plot_skf_states
from canari.component import LocalAcceleration, LocalTrend, LstmNetwork, WhiteNoise
from pytagi import Normalizer as normalizer
from pytagi import metric

from tsbenchmark.detector.base_detector import BaseDetector

# pandas frequency of the calendar and time covariate of the LSTM, per data_sampling_freq
CALENDAR = {
    "daily": ("D", "day_of_year"),
    "weekly": ("W", "week_of_year"),
    "monthly": ("MS", "month_of_year"),
    "quarterly": ("QS", "quarter_of_year"),
}
# search ranges of the tuned hyperparameters, from the canari example
PARAM_SPACE = {
    "look_back_len": [10, 24],
    "sigma_v": [1e-3, 2e-1],
    "std_transition_error": [1e-6, 1e-4],
    "norm_to_abnorm_prob": [1e-6, 1e-4],
}
NUM_EPOCH = 50  # maximum LSTM training epochs, with early stopping
VALIDATION_SPLIT = 0.2  # last part of the training part, used to early-stop the LSTM training


class CanariSKFDetector(BaseDetector):
    """Alarm when the SKF filter probability of the abnormal model exceeds `threshold`.

    Online: the score at t comes from the filter on the training part then y[:t + 1]. fit and
    load filter the training part once and keep the SKF's state at its end; score() carries the
    filter on from there over y, in one pass, instead of stepping through score_one/update as an
    OnlineDetector does.
    """

    name = "CanariSKF"
    mode = "online"
    learning = "semi-supervised"  # trained and tuned on the anomaly-free training part

    def __init__(
        self, data_sampling_freq, threshold=None, param_space=PARAM_SPACE, num_trial_optimization=50
    ):
        super().__init__(
            data_sampling_freq,
            threshold,
            param_space=param_space,
            num_trial_optimization=num_trial_optimization,
        )
        self.freq, self.time_covariate = CALENDAR[data_sampling_freq]
        self.param_space = param_space
        self.num_trial_optimization = num_trial_optimization
        self.skf = None  # best SKF of the tuning, at its initial states; set by fit
        self.data_processor = None  # standardization constants of the training part; set by fit
        self.end_of_training = None  # SKF state at the end of the training part; set by fit
        self.train_filter_results = None  # (states, Pr(abnormal)) over the training part
        self.filter_results = None  # (data_processor, states, Pr(abnormal)) of the last score

    def _data_processor(self, y, **kwargs):
        """canari DataProcess of y on the calendar, with the time covariate."""
        dates = pd.date_range("2000-01-01", periods=len(y), freq=self.freq)
        data = pd.DataFrame({"y": y}, index=dates)
        return DataProcess(data, time_covariates=[self.time_covariate], **kwargs)

    def _fit(self, y_train, labels_train=None):
        """Tune the hyperparameters with canari's Optimizer and keep the best SKF."""
        data_processor = self._data_processor(
            y_train, train_split=1 - VALIDATION_SPLIT, validation_split=VALIDATION_SPLIT
        )
        train_data, validation_data, _, all_data = data_processor.get_splits()
        validation_obs = data_processor.get_data("validation").flatten()
        scale_mean = data_processor.scale_const_mean[data_processor.output_col]
        scale_std = data_processor.scale_const_std[data_processor.output_col]
        num_points_per_year = self.num_points_per_year

        def model_with_parameters(param):
            """One trial: train the LSTM of the normal model, build the SKF, then filter the
            training part; metric_optim = minus its mean log-likelihood."""
            model = Model(
                LocalTrend(),
                LstmNetwork(
                    look_back_len=param["look_back_len"],
                    num_features=2,  # the time covariate + 1
                    num_layer=1,
                    infer_len=3 * num_points_per_year,  # 3 cycles, as 24 * 3 in the example
                    num_hidden_unit=50,
                    device="cpu",
                    manual_seed=1,
                    smoother=True,
                ),
                WhiteNoise(std_error=param["sigma_v"]),
            )
            model.auto_initialize_baseline_states(train_data["y"][0:num_points_per_year])
            for epoch in range(NUM_EPOCH):
                mu_validation_preds, std_validation_preds, _ = model.lstm_train(
                    train_data=train_data, validation_data=validation_data
                )
                mu_validation_preds = normalizer.unstandardize(
                    mu_validation_preds, scale_mean, scale_std
                )
                std_validation_preds = normalizer.unstandardize_std(std_validation_preds, scale_std)
                validation_log_lik = metric.log_likelihood(
                    prediction=mu_validation_preds,
                    observation=validation_obs,
                    std=std_validation_preds,
                )
                model.early_stopping(
                    evaluate_metric=-validation_log_lik, current_epoch=epoch, max_epoch=NUM_EPOCH
                )
                if model.stop_training:
                    break

            skf = SKF(
                norm_model=model,
                abnorm_model=Model(LocalAcceleration(), LstmNetwork(), WhiteNoise()),
                std_transition_error=param["std_transition_error"],
                norm_to_abnorm_prob=param["norm_to_abnorm_prob"],
            )
            skf.save_initial_states()
            skf.filter(data=all_data)
            skf.metric_optim = -np.nanmean(skf.ll_history)
            skf.load_initial_states()
            return skf

        optimizer = Optimizer(
            model=model_with_parameters,
            param=self.param_space,
            num_optimization_trial=self.num_trial_optimization,
            mode="min",
        )
        optimizer.optimize()
        self.skf = optimizer.get_best_model()
        self.data_processor = data_processor
        self._filter_training_part()

    def _filter_steps(self, data, start=0):
        """canari's SKF.filter loop over data from step `start`, carried on from the SKF's current
        state (SKF.filter restarts its abnormal models from the normal model's states, and resets
        them at the end): Pr(abnormal) at each step."""
        abnorm_prob = []
        for x, y in zip(data["x"][start:], data["y"][start:]):
            self.skf.forward(input_covariates=x, obs=y)
            mu_states, var_states = self.skf.backward(y)
            self.skf.model["norm_norm"].update_lstm_output_history(mu_states, var_states)
            self.skf._save_states_history()
            self.skf.set_states()
            abnorm_prob.append(self.skf.marginal_prob["abnorm"])
        return np.array(abnorm_prob)

    def _filter_training_part(self):
        """Filter the training part once from the initial states, as SKF.filter does, and keep the
        SKF's state at its end, from which score() filters every y. Then reset the SKF to its
        initial states, which save() exports."""
        _, _, _, all_data = self.data_processor.get_splits()
        self.skf._set_same_states_transition_models()  # the start of SKF.filter
        self.skf.initialize_states_history()
        self.skf.lstm_net.train()
        self.skf.lstm_net.num_samples = len(all_data["y"])  # smoothing LSTM
        abnorm_prob = self._filter_steps(all_data)
        self.end_of_training = (  # what the filter carries from one step to the next
            {k: (m.mu_states.copy(), m.var_states.copy()) for k, m in self.skf.model.items()},
            dict(self.skf.marginal_prob),
            self.skf.model["norm_norm"].get_memory(),  # LSTM states and look-back outputs
        )
        self.train_filter_results = (copy.copy(self.skf.states), abnorm_prob)
        self.skf.load_initial_states()

    def save(self, path):
        """Save the fitted detector to the pickle file path: the best SKF (canari's SKF.get_dict,
        at its initial states) and the training part, which fit and load filter before any y."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as file:
            pickle.dump({"skf": self.skf.get_dict(), "y_train": self.y_train}, file)
        print(f"Saved the SKF to {os.path.normpath(path)}")

    def load(self, path):
        """Load a detector saved by save(), in place of fit: no tuning, no LSTM training."""
        with open(path, "rb") as file:
            saved = pickle.load(file)
        self.y_train = saved["y_train"]
        self.data_processor = self._data_processor(
            self.y_train, train_split=1 - VALIDATION_SPLIT, validation_split=VALIDATION_SPLIT
        )  # same standardization constants as in fit
        self.skf = SKF.load_dict(saved["skf"])
        self.skf.save_initial_states()
        # A freshly built pytagi LSTM ignores the LSTM states set by load_dict until its first
        # forward pass: filter once then reset, as the tuning does before fit keeps the SKF.
        self.skf.filter(data=self.data_processor.get_splits()[3])
        self.skf.load_initial_states()
        self._filter_training_part()
        print(f"Loaded the SKF from {os.path.normpath(path)}")
        return self

    def score(self, y):
        """Pr(abnormal) at each step of y: the SKF filter carries on over y from the end of the
        training part, with y standardized with the constants of the training part. The SKF's
        initial states, which save() exports, are then restored."""
        data_processor = self._data_processor(  # the training part then y, on one calendar
            np.r_[self.y_train, np.asarray(y, dtype=float)],
            train_split=1.0,
            scale_const_mean=self.data_processor.scale_const_mean,
            scale_const_std=self.data_processor.scale_const_std,
        )
        _, _, _, all_data = data_processor.get_splits()
        model_states, marginal_prob, memory = self.end_of_training
        self.skf.model["norm_norm"].set_memory(memory=memory)
        for k, (mu_states, var_states) in model_states.items():
            self.skf.model[k].set_states(mu_states.copy(), var_states.copy())
        self.skf.marginal_prob = dict(marginal_prob)
        self.skf.initialize_states_history()
        abnorm_prob = self._filter_steps(all_data, start=len(self.y_train))
        # states and Pr(abnormal) over the training part then y, for the plot
        train_states, train_abnorm_prob = self.train_filter_results
        states = copy.copy(self.skf.states)
        for history in ["mu_prior", "var_prior", "mu_posterior", "var_posterior", "mu_smooth",
                        "var_smooth"]:
            setattr(states, history, getattr(train_states, history) + getattr(states, history))
        self.filter_results = (data_processor, states, np.r_[train_abnorm_prob, abnorm_prob])
        self.skf.load_initial_states()
        return abnorm_prob

    def detect(self, y, plot=False, anm_labels=None):
        """0/1 per step of y: Pr(abnormal) > threshold.

        plot: canari's SKF figure over the training part then y: the filtered hidden states
        (mean +- 1 std, y on the level), then Pr(abnormal) with the threshold. Vertical lines:
        end of training (black, dotted) and, if anm_labels (training part then y) holds an
        anomaly, its start (red, dashed).
        """
        alarm = super().detect(y)
        if plot:
            data_processor, states, abnorm_prob = self.filter_results
            fig, axes = plot_skf_states(
                data_processor=data_processor,
                states=states,
                states_type="posterior",
                model_prob=abnorm_prob,
            )
            time = data_processor.data.index
            axes[-1].axhline(self.threshold, color="0.2", linestyle="--", linewidth=1)
            for ax in axes:
                ax.axvline(x=time[len(self.y_train)], color="k", linestyle=":")
                if anm_labels is not None and np.any(anm_labels):
                    ax.axvline(x=time[np.argmax(anm_labels)], color="r", linestyle="--")
            fig.suptitle(f"SKF hidden states: {alarm.sum()} alarms", fontsize=10, y=1)
            plt.show()
        return alarm
