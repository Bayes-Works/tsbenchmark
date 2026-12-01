"""Base classes of the anomaly detectors.

Every detector is used the same way: fit(y_train) on the anomaly-free start of a series, then
score(y) gives one anomaly score per time step, detect(y) the 0/1 labels and analyze(y)
everything the method estimates beyond the scores. Three kinds:
    - OfflineDetector: the score at t may use the whole series
    - OnlineDetector: the score at t uses y[0..t] only, one point at a time
    - OfflineToOnlineDetector: an OfflineDetector run again as the series grows, its successive
      results turned into the score at t
"""

from abc import ABC, abstractmethod

import numpy as np

from tsbenchmark.utils import get_num_points_per_year, plot_offline, plot_online


class BaseDetector(ABC):
    """Fit on the training part, then score and detect any series.

    Subclasses set the class attributes, implement score and, if the method learns, _fit.
    """

    name = None
    mode = None  # "online" or "offline"
    output = "score"  # "score" (continuous) or "alarm" (0/1, threshold built in)

    def __init__(self, data_sampling_freq=None, threshold=None, **params):
        self.params = params  # hyperparameters, logged with the results
        self.threshold = threshold  # alarm where score > threshold; None = tuned in fit
        self.num_points_per_year = (
            None if data_sampling_freq is None else get_num_points_per_year(data_sampling_freq)
        )
        self.y_train = None  # training part, kept by fit to be drawn in front of y in plots
        self.scores = None  # scores of the last y given to detect, kept for the metrics

    def fit(self, y_train, labels_train=None):
        """Learn from the training part, then tune the threshold if none was given."""
        y_train = np.asarray(y_train, dtype=float)
        self.y_train = y_train
        self._fit(y_train, labels_train)
        if self.output == "score" and self.threshold is None:
            self.threshold = self.tune_threshold(y_train)
        return self

    @abstractmethod
    def _fit(self, y_train, labels_train=None):
        """The method's own learning (labels_train for supervised detectors only); default: none."""

    def tune_threshold(self, y_train):
        """The method's own way to set the threshold from the training part, e.g.
        1.1 * np.nanmax(self.score(y_train)); each method that tunes its threshold overrides it."""
        raise ValueError(f"{self.name}: give a threshold or override tune_threshold")

    @abstractmethod
    def score(self, y):
        """One anomaly score per time step of y, higher = more anomalous, NaN allowed."""

    def analyze(self, y):
        """Everything the method estimates on y, the scores and more, e.g. {"scores": ...,
        "changepoints": {position: magnitude}, "forecast": ...}; default: the scores only."""
        return {"scores": self.score(y)}

    def detect(self, y, plot=False, anm_labels=None):
        """0/1 per time step: score > threshold, or the 0/1 scores of an "alarm" detector.
        NaN scores give 0.

        plot: also draw the training part from fit (unscored) then y, with the scores and the
        alarms, step by step for an online detector. anm_labels: true labels of the training part
        then y, drawn to compare with the alarms (only used in the plot).
        """
        if self.output == "score" and self.threshold is None:
            raise ValueError(f"{self.name} has no threshold: give one or call fit first")
        scores = np.asarray(self.score(y), dtype=float)
        self.scores = scores
        alarm = scores if self.output == "alarm" else scores > self.threshold
        alarm = np.nan_to_num(alarm).astype(int)
        if plot:
            plot_detection = plot_online if self.mode == "online" else plot_offline
            threshold = self.threshold if self.output == "score" else None
            plot_detection(
                y, scores, alarm, threshold, anm_labels, title=self.name, y_train=self.y_train
            )
        return alarm


class OfflineDetector(BaseDetector):
    """The score at t may use the whole series, including the points after t."""

    mode = "offline"


class OnlineDetector(BaseDetector):
    """The score at t uses y[0..t] only: each point is scored, then used to update the state.

    _fit must leave the detector ready to score a series from its first point.
    """

    mode = "online"


class OfflineToOnlineDetector(BaseDetector):
    """An OfflineDetector run online: the score at t comes from the offline detector's analyze()
    on the series up to t, e.g. an alarm when it finds a changepoint it did not find at t - 1.

    Each method defines score(y): how often the offline detector is run again, on which past
    points (the training part, then y up to t), and how its successive results become the score
    at t.
    """

    mode = "online"

    def __init__(self, offline, threshold=None, **params):
        super().__init__(threshold=threshold, **params)
        self.offline = offline  # the OfflineDetector run online
        self.name = f"{offline.name}-online"
        self.num_points_per_year = offline.num_points_per_year

    def _fit(self, y_train, labels_train=None):
        """Fit the offline detector on the training part (its own threshold isn't used)."""
        self.offline._fit(y_train, labels_train)
