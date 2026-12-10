"""Prophet online detector: the Prophet offline detector run online.

Every refit_every steps of y, Prophet is refitted to the data seen so far, the training part then
y up to that step, as in ProphetOfflineDetector. The score at a refit step is the largest absolute
slope change [std/year] at the potential changepoints after the training part.

Usage:
    detector = ProphetOnlineDetector("weekly", threshold=0.1, refit_every=4).fit(y[:train_len])
    labels = detector.detect(y[train_len:], plot=True, anm_labels=anm_labels)  # plot each refit
"""

import matplotlib.pyplot as plt
import numpy as np

from tsbenchmark.detector.base_detector import OfflineToOnlineDetector
from tsbenchmark.detector.offline.prophet_offline_detector import ProphetOfflineDetector


class ProphetOnlineDetector(OfflineToOnlineDetector):
    """Detect regime anomalies by refitting the Prophet offline detector as the series grows. No
    training in fit, but only estimate the mean and std of the training part for standardization.

    The score at t is the largest absolute slope change after the training part.

    refit_every: steps of y between two refits, e.g. 4 = every 4 weeks for weekly data.
    prophet_params: passed to Prophet, e.g. n_changepoints, changepoint_range.
    """

    def __init__(self, data_sampling_freq, threshold=None, refit_every=4, **prophet_params):
        offline = ProphetOfflineDetector(data_sampling_freq, **prophet_params)
        super().__init__(offline, threshold=threshold, refit_every=refit_every)
        self.refit_every = refit_every
        self.refits = None  # output of each refit on the last y, set by score

    def score(self, y):
        analysis = self.analyze(y)
        self.refits = analysis["refits"]
        return analysis["scores"]

    def analyze(self, y):
        """Output: the scores, and the refits.
        Refits: stores what the offline detector returned at each refit, {"k": {"scores", "changepoints", "model"}}"""
        y = np.asarray(y, dtype=float)
        y_train = np.empty(0) if self.y_train is None else self.y_train
        y_all = np.r_[y_train, y]
        scores, refits = np.empty(len(y)), {}
        for k in range(0, len(y), self.refit_every):  # refit at step k of y, on the data up to k
            refits[k] = self.offline.analyze(y_all[: len(y_train) + k + 1])
            scores[k : k + self.refit_every] = refits[k]["scores"][len(y_train) :].max()
        return {"scores": scores, "refits": refits}

    def detect(self, y, plot=False, anm_labels=None):
        """As BaseDetector.detect, but plot draws Prophet at each refit (plot_refits)."""
        alarm = super().detect(y)
        if plot:
            self.plot_refits(y, alarm, anm_labels)
        return alarm

    def plot_refits(self, y, alarm, anm_labels=None):
        """ Plot Prophet at each refit of the last detect, one frame per refit.
        This function is only for debugging. Can be removed in the final clean version.
        Top: y standardized with Prophet's fit and trend. 
        Middle: the slope changes [std/year] at the potential changepoints. 
        Bottom: the score. anm_labels: true labels of the training part then y."""
        y_train = np.empty(0) if self.y_train is None else self.y_train
        train_len = len(y_train)
        z = (np.r_[y_train, y] - self.offline.mean) / self.offline.std  # as Prophet sees it
        steps = np.arange(len(z))
        scores = np.r_[np.full(train_len, np.nan), self.scores]
        alarms = np.r_[np.zeros(train_len, dtype=bool), np.asarray(alarm, dtype=bool)]
        refits = self.refits
        largest_change = max(  # of all refits: fixed limits, so the axes don't move
            np.abs(list(r["changepoints"].values())).max() for r in refits.values()
        )
        labels = np.zeros(len(z), dtype=int) if anm_labels is None else np.asarray(anm_labels)
        runs = np.flatnonzero(np.diff(np.r_[0, labels, 0])).reshape(-1, 2)  # [start, end) of 1s

        fig, axes = plt.subplots(
            3, 1, sharex=True, figsize=(12, 8), height_ratios=(2, 1, 1), layout="constrained"
        )
        ax_y, ax_c, ax_s = axes
        for ax in axes:
            names = ("true anomaly", "end of training") if ax is ax_y else (None, None)  # top only
            for start, end in runs:
                ax.axvspan(start - 0.5, end - 0.5, color="0.88", lw=0, label=names[0])
            ax.axvline(train_len - 0.5, ls=":", lw=1.2, color="0.2", label=names[1])
        ax_y.plot(steps, z, lw=0.6, color="0.8", label="y not seen yet")
        (y_line,) = ax_y.plot([], [], lw=0.8, color="0.2", label="y standardized")
        (fit_line,) = ax_y.plot([], [], lw=0.8, color="tab:orange", label="Prophet fit")
        (trend_line,) = ax_y.plot([], [], lw=1.5, color="tab:blue", label="Prophet trend")
        (trend_alarms,) = ax_y.plot(
            [], [], "o", ms=4, color="tab:red", label="changepoint above threshold"
        )
        stems = ax_c.vlines([], 0, [], lw=1.2, color="0.6")
        (unscored,) = ax_c.plot(
            [], [], "o", ms=3, color="0.6", label="slope change in the training part (not scored)"
        )
        (scored,) = ax_c.plot([], [], "o", ms=3, color="tab:blue", label="slope change, scored")
        (above,) = ax_c.plot([], [], "o", ms=4, color="tab:red", label="above threshold")
        for level, label in ((self.threshold, "± threshold"), (-self.threshold, None)):
            ax_c.axhline(level, ls="--", lw=1, color="0.2", label=label)
        (score_line,) = ax_s.plot([], [], lw=0.8, color="tab:blue", label="score")
        (score_alarms,) = ax_s.plot([], [], "o", ms=4, color="tab:red", label="alarm")
        ax_s.axhline(self.threshold, ls="--", lw=1, color="0.2", label="threshold")
        pad = 0.05 * np.ptp(z)
        ax_y.set(ylabel="y standardized", ylim=(z.min() - pad, z.max() + pad))
        limit = 1.1 * max(largest_change, self.threshold)
        ax_c.set(ylabel="slope change\n[std/year]", ylim=(-limit, limit))
        ax_s.set(ylabel="score [std/year]", ylim=(0, limit))
        ax_s.set(xlabel="time step t", xlim=(-0.5, len(z) - 0.5))
        for ax in axes:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=5, fontsize=8, frameon=False)

        for k, refit in refits.items():
            if not plt.fignum_exists(fig.number):
                return
            t = train_len + k  # last step Prophet has seen
            model = refit["model"]
            forecast = model.predict(model.history[["ds"]])
            seen, on = steps[: t + 1], alarms[: t + 1]
            positions = np.array(list(refit["changepoints"]), dtype=int)
            changes = np.array(list(refit["changepoints"].values()))
            in_y = positions >= train_len  # positions counted from the start of the training part
            alarmed = in_y & (np.abs(changes) > self.threshold)
            y_line.set_data(seen, z[: t + 1])
            fit_line.set_data(seen, forecast["yhat"])
            trend = forecast["trend"].to_numpy()
            trend_line.set_data(seen, trend)
            trend_alarms.set_data(positions[alarmed], trend[positions[alarmed]])
            stems.set_segments([[(p, 0), (p, c)] for p, c in zip(positions, changes)])
            unscored.set_data(positions[~in_y], changes[~in_y])
            scored.set_data(positions[in_y], changes[in_y])
            above.set_data(positions[alarmed], changes[alarmed])
            score_line.set_data(seen, scores[: t + 1])
            score_alarms.set_data(seen[on], scores[: t + 1][on])
            fig.suptitle(
                f"{self.name}  refit at t = {t}: score {scores[t]:.3f} std/year, "
                f"{on.sum()} alarms so far"
            )
            plt.pause(0.001)
        plt.show()
