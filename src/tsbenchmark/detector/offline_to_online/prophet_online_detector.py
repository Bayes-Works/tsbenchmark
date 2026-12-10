"""Prophet online detector: the Prophet offline detector run online.

Every refit_every steps of y, Prophet is refitted to the data seen so far, the training part then
y up to that step, as in ProphetOfflineDetector (standardized with the mean and std of the
training part). The score at a refit step is the largest absolute slope change [std/year] among
the potential changepoints after the training part: the largest score of the offline detector on
the data seen. The steps up to the next refit keep it, as what the detector knows at that step.
The threshold is on that slope change, in std/year.

Usage:
    detector = ProphetOnlineDetector("weekly", threshold=0.1, refit_every=4).fit(y[:train_len])
    labels = detector.detect(y[train_len:])
"""

import numpy as np

from tsbenchmark.detector.base_detector import OfflineToOnlineDetector
from tsbenchmark.detector.offline.prophet_offline_detector import ProphetOfflineDetector


class ProphetOnlineDetector(OfflineToOnlineDetector):
    """Alarm at t when Prophet, refitted to the data up to the last refit, has a changepoint after
    the training part whose absolute slope change [std/year] is above `threshold`.

    refit_every: steps of y between two refits, e.g. 4 = every 4 weeks for weekly data.
    prophet_params: passed to Prophet through ProphetOfflineDetector.
    """

    def __init__(self, data_sampling_freq, threshold=None, refit_every=4, **prophet_params):
        offline = ProphetOfflineDetector(data_sampling_freq, **prophet_params)
        super().__init__(offline, threshold=threshold, refit_every=refit_every)
        self.refit_every = refit_every

    def score(self, y):
        y = np.asarray(y, dtype=float)
        y_train = np.empty(0) if self.y_train is None else self.y_train
        y_all = np.r_[y_train, y]
        scores = np.empty(len(y))
        for k in range(0, len(y), self.refit_every):  # refit at step k of y, on the data up to k
            # the offline detector keeps no training part (only its _fit is called), so analyze
            # scores every step of the data seen; the training part's changepoints are dropped
            seen = self.offline.analyze(y_all[: len(y_train) + k + 1])["scores"]
            scores[k : k + self.refit_every] = seen[len(y_train) :].max()
        return scores
