"""Prophet detector: an offline detector of trend changepoints.

Prophet is fitted to the whole series standardized with the mean and std of the training part.
As in https://meta.github.io/prophet/docs/trend_changepoints.html, its trend may change rate at
potential changepoints placed uniformly in the first changepoint_range of the series. The score
of y_t is the absolute change of the trend slope at a potential  changepoint t, in std/year, 0
elsewhere. Prophet's rate change is in its scaled units we convert them to the same scale under
which all series can share one threshold, in std/year.

Usage:
    detector = ProphetOfflineDetector("weekly", threshold=0.1).fit(y[:train_len])
    labels = detector.detect(y[train_len:])
"""

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from tsbenchmark.detector.base_detector import OfflineDetector

# Silence the Prophet's backend INFO lines
logging.getLogger("cmdstanpy").disabled = True


class ProphetOfflineDetector(OfflineDetector):
    """Detect regime anomalies using the changepoints function of Prophet. No training in 
    fit, but only estimate the mean and std of the training part for standardization.

    The score at a potential changepoint is the absolute slope change [std/year].

    prophet_params: passed to Prophet, e.g. n_changepoints, changepoint_range.
    """

    name = "Prophet"

    def __init__(self, data_sampling_freq, threshold=None, changepoint_range=1.0, **prophet_params):
        super().__init__(
            data_sampling_freq, threshold, changepoint_range=changepoint_range, **prophet_params
        )
        self.mean, self.std = 0.0, 1.0  # of the training part, set by fit

    def _fit(self, y_train, labels_train=None):
        """Mean and std of the training part, for standardization. Prophet itself is fitted in
        analyze, on the training part and y: it only finds changepoints in the data it is fitted to."""
        self.mean = float(np.nanmean(y_train))
        self.std = float(np.nanstd(y_train, ddof=1))

    def score(self, y):
        return self.analyze(y)["scores"]

    def analyze(self, y):
        """Fit Prophet to the training part and y together.
        Output: the scores, the changepoints in y, and the fitted Prophet model."""
        y = np.asarray(y, dtype=float)
        y_train = np.empty(0) if self.y_train is None else self.y_train
        y_all = (np.r_[y_train, y] - self.mean) / self.std  # standardized
        ds = pd.Timestamp("2000-01-01") + pd.to_timedelta(  # dummy dates used in Prophet only, different from the real dates
            np.arange(len(y_all)) * 365.25 / self.num_points_per_year, unit="D"
        )
        model = Prophet(**self.params).fit(pd.DataFrame({"ds": ds, "y": y_all}))
        positions = ds.get_indexer(model.changepoints) - len(y_train)
        # Prophet's rate change in its scaled units: scaled_y / scaled_time -> y / max |y|, time / total duration in days
        rate_changes = np.nanmean(model.params["delta"], axis=0) 
        # Scale the slope changes to the unit that can be shared among different series, in np.std/year.
        slope_changes = rate_changes * model.y_scale / (model.t_scale / pd.Timedelta(days=365.25))
        in_y = positions >= 0
        scores = np.zeros(len(y))
        scores[positions[in_y]] = np.abs(slope_changes[in_y])
        changepoints = dict(zip(positions[in_y].tolist(), slope_changes[in_y].tolist()))
        return {"scores": scores, "changepoints": changepoints, "model": model}
