"""Canari SKF detector, tuned in two steps: an online detector.

A switching Kalman filter (SKF) from the canari package, set up and tuned as in canari's
examples/benchmark/BM_2step_optim.py, in two separate optimizations:
    1. the LSTM of the normal model (look_back_len, sigma_v): minimum early-stopping metric, the
       validation -log-likelihood
    2. the SKF with that LSTM (std_transition_error, norm_to_abnorm_prob and the slope of the
       synthetic anomalies): maximum skf.objective of the detection rate of synthetic anomalies
       and of the yearly false alarms on the clean data

The series carry no dates: a calendar starting on 2000-01-01 at data_sampling_freq gives the LSTM
its time covariate (e.g. week_of_year for weekly data).

save(path) keeps the fitted SKF and its tuned hyperparameters; load(path) restores them in a
later run, in place of fit.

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

from tsbenchmark.detector.base_detector import OnlineDetector

# pandas frequency of the calendar and time covariate of the LSTM, per data_sampling_freq
CALENDAR = {
    "daily": ("D", "day_of_year"),
    "weekly": ("W", "week_of_year"),
    "monthly": ("MS", "month_of_year"),
    "quarterly": ("QS", "quarter_of_year"),
}
# default search ranges of the tuned hyperparameters
PARAM_SPACE = {
    "look_back_len": [12, 53],
    "sigma_v": [1e-3, 5e-1],
    "std_transition_error": [1e-6, 1e-4],
    "norm_to_abnorm_prob": [1e-6, 1e-4],
    "slope": [0.1, 0.6],  # of the synthetic anomalies, per year
}
LSTM_PARAMS = ["look_back_len", "sigma_v"]  # tuned in step 1; the others in step 2
NUM_EPOCH = 50  # maximum LSTM training epochs, with early stopping
VALIDATION_SPLIT = 0.2  # last part of the training part, used to early-stop the LSTM training
NUM_ANOMALY = 50  # synthetic anomalies per slope sign, in each trial of step 2


class CanariSKFDetector(OnlineDetector):
    """Alarm when the SKF filter probability of the abnormal model exceeds `threshold`.

    Online: the score at t comes from the filter on the training part then y[:t + 1]. fit and
    load filter the training part once and keep the SKF's state at its end; score() carries the
    filter on from there over y.
    """

    name = "CanariSKF"

    def __init__(
        self,
        data_sampling_freq,
        threshold=None,
        param_space=PARAM_SPACE,
        num_trial_optimization_lstm=40,
        num_trial_optimization_skf=50,
    ):
        super().__init__(
            data_sampling_freq=data_sampling_freq,
            threshold=threshold,
            param_space=param_space,
            num_trial_optimization_lstm=num_trial_optimization_lstm,
            num_trial_optimization_skf=num_trial_optimization_skf,
        )
        self.freq, self.time_covariate = CALENDAR[data_sampling_freq]
        self.param_space = param_space
        self.num_trial_optimization_lstm = num_trial_optimization_lstm
        self.num_trial_optimization_skf = num_trial_optimization_skf
        self.model_param = None  # tuned hyperparameters of step 1 (LSTM)
        self.skf_param = None  # tuned hyperparameters of step 2 (SKF)
        self.skf = None  # best SKF of the tuning; save() exports it at its initial states (time 0)
        self.train_data_processor = None  # the training part and its standardization constants
        self.end_of_training = None  # SKF state at the end of the training part, where score starts
        self.train_filter_results = None  # (states, Pr(abnormal)) over the training part, for plots
        self.full_filter_results = None  # (data_processor, states, Pr(abnormal)): training part, y

    def _fit(self, y_train, labels_train=None):
        """Tune in two steps, the LSTM of the normal model then the SKF with it, keep the best
        SKF, then filter the training part with it."""
        train_data_processor = self._data_processor(
            y_train, train_split=1 - VALIDATION_SPLIT, validation_split=VALIDATION_SPLIT
        )
        train_data, validation_data, _, global_training_data = train_data_processor.get_splits()
        validation_obs = train_data_processor.get_data("validation").flatten()
        scale_mean = train_data_processor.scale_const_mean[train_data_processor.output_col]
        scale_std = train_data_processor.scale_const_std[train_data_processor.output_col]
        num_points_per_year = self.num_points_per_year
        index = train_data_processor.data.index
        train_len_year = (  # length of the train split in years, for the yearly false alarms
            index[train_data_processor.train_end] - index[train_data_processor.train_start]
        ).days / 365.25

        def model_with_parameters(param):
            """Step 1, one trial: train the LSTM of the normal model; metric_optim = its
            early-stopping metric."""
            model = Model(
                LocalTrend(),
                LstmNetwork(
                    look_back_len=param["look_back_len"],
                    num_features=2,
                    num_layer=1,
                    infer_len=3 * num_points_per_year,
                    num_hidden_unit=50,
                    device="cpu",
                    manual_seed=1,
                    smoother=True,
                ),
                WhiteNoise(std_error=param["sigma_v"]),
            )
            model.auto_initialize_baseline_states(
                global_training_data["y"][0 : 3 * num_points_per_year]
            )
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
                model.metric_optim = model.early_stop_metric
                if model.stop_training:
                    break
            return model

        def skf_with_parameters(param, skf_input):
            """Step 2, one trial: the SKF with the tuned LSTM of step 1; metric_optim =
            skf.objective of the detection rate and the yearly false alarms."""
            skf = SKF(
                norm_model=Model.load_dict(skf_input["model_optim_dict"]),
                abnorm_model=Model(LocalAcceleration(), LstmNetwork(), WhiteNoise()),
                std_transition_error=param["std_transition_error"],
                norm_to_abnorm_prob=param["norm_to_abnorm_prob"],
            )
            skf.save_initial_states()
            detection_rate, num_false_alarm = skf.detect_synthetic_anomaly(
                data=train_data,
                num_anomaly=NUM_ANOMALY,
                slope_anomaly=param["slope"] / num_points_per_year,
            )
            false_rate_yearly = num_false_alarm / train_len_year
            metric_optim = skf.objective(detection_rate, false_rate_yearly, param["slope"])
            skf.load_initial_states()
            skf.metric_optim = metric_optim.copy()
            skf.print_metric = {
                "detection_rate": detection_rate,
                "yearly_false_rate": false_rate_yearly,
            }
            return skf

        # step 1: tune the LSTM
        model_optimizer = Optimizer(
            model=model_with_parameters,
            param={k: v for k, v in self.param_space.items() if k in LSTM_PARAMS},
            num_optimization_trial=self.num_trial_optimization_lstm,
            mode="min",
        )
        model_optimizer.optimize()
        self.model_param = model_optimizer.get_best_param()
        model_optim_dict = model_optimizer.get_best_model().get_dict(time_step=0)

        # step 2: tune the SKF with that LSTM, on the other hyperparameters
        skf_optimizer = Optimizer(
            model=skf_with_parameters,
            param={k: v for k, v in self.param_space.items() if k not in LSTM_PARAMS},
            model_input={"model_optim_dict": model_optim_dict},
            num_optimization_trial=self.num_trial_optimization_skf,
            mode="max",
        )
        skf_optimizer.optimize()
        self.skf_param = skf_optimizer.get_best_param()
        self.skf = skf_optimizer.get_best_model()
        self.train_data_processor = train_data_processor
        self._filter_training_part()

    def score(self, y):
        """Pr(abnormal) at each step of y: the SKF filter carries on over y from its state at the
        end of the training part, with y standardized with the constants of the training part.
        Every call starts again from that state, so the fitted detector is left unchanged."""
        data_processor = self._data_processor(  # the training part then y, on one calendar
            np.r_[self.y_train, np.asarray(y, dtype=float)],
            train_split=1.0,
            scale_const_mean=self.train_data_processor.scale_const_mean,
            scale_const_std=self.train_data_processor.scale_const_std,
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
        self.full_filter_results = (data_processor, states, np.r_[train_abnorm_prob, abnorm_prob])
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
            data_processor, states, abnorm_prob = self.full_filter_results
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

    def save(self, path):
        """Save the fitted detector to the pickle file path: the best SKF (canari's SKF.get_dict,
        at its initial states), its tuned hyperparameters and the training part, which fit and
        load filter before any y."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.skf.load_initial_states()  # get_dict exports the current states: those at time 0
        saved = {
            "skf": self.skf.get_dict(),
            "y_train": self.y_train,
            "model_param": self.model_param,
            "skf_param": self.skf_param,
        }
        with open(path, "wb") as file:
            pickle.dump(saved, file)
        print(f"Saved the SKF to {os.path.normpath(path)}")

    def load(self, path):
        """Load a detector saved by save(), in place of fit: no tuning, no LSTM training."""
        with open(path, "rb") as file:
            saved = pickle.load(file)
        self.y_train = saved["y_train"]
        self.model_param, self.skf_param = saved["model_param"], saved["skf_param"]
        self.train_data_processor = self._data_processor(
            self.y_train, train_split=1 - VALIDATION_SPLIT, validation_split=VALIDATION_SPLIT
        )  # same standardization constants as in fit
        self.skf = SKF.load_dict(saved["skf"])
        self.skf.save_initial_states()
        # A freshly built pytagi LSTM ignores the LSTM states set by load_dict until its first
        # forward pass: filter once then reset, as the tuning does before fit keeps the SKF.
        self.skf.filter(data=self.train_data_processor.get_splits()[3])
        self.skf.load_initial_states()
        self._filter_training_part()
        print(f"Loaded the SKF from {os.path.normpath(path)}")
        return self

    def _data_processor(self, y, **kwargs):
        """canari DataProcess of y on the calendar, with the time covariate."""
        dates = pd.date_range("2000-01-01", periods=len(y), freq=self.freq)
        data = pd.DataFrame({"y": y}, index=dates)
        return DataProcess(data, time_covariates=[self.time_covariate], **kwargs)

    def _filter_training_part(self):
        """Filter the training part once from the initial states, as SKF.filter does, and keep the
        SKF's state at its end, from which score() filters every y."""
        _, _, _, train_part = self.train_data_processor.get_splits()
        # start as SKF.filter does: the prior model probabilities, every model at the initial states
        prior = self.skf.norm_model_prior_prob
        self.skf.marginal_prob = {"norm": prior, "abnorm": 1 - prior}
        self.skf._set_same_states_transition_models()
        self.skf.initialize_states_history()
        abnorm_prob = self._filter_steps(train_part)
        self.end_of_training = (  # what the filter carries from one step to the next
            {k: (m.mu_states.copy(), m.var_states.copy()) for k, m in self.skf.model.items()},
            dict(self.skf.marginal_prob),
            self.skf.model["norm_norm"].get_memory(),  # LSTM states and look-back outputs
        )
        self.train_filter_results = (copy.copy(self.skf.states), abnorm_prob)

    def _filter_steps(self, data, start=0):
        """The loop of canari's SKF.filter over data from step `start`, carried on from the SKF's
        current state (SKF.filter itself resets it at its start and end): Pr(abnormal) per step."""
        abnorm_prob = []
        for x, y in zip(data["x"][start:], data["y"][start:]):
            self.skf.forward(input_covariates=x, obs=y)
            mu_states, var_states = self.skf.backward(y)
            self.skf.model["norm_norm"].update_lstm_output_history(mu_states, var_states)
            self.skf._save_states_history()
            self.skf.set_states()
            abnorm_prob.append(self.skf.marginal_prob["abnorm"])
        return np.array(abnorm_prob)
