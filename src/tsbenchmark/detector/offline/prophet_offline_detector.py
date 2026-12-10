"""Prophet detector: an offline detector of trend changepoints.

Prophet is fitted to the whole series, the training part then y, standardized with the mean and
std of the training part. As in https://meta.github.io/prophet/docs/trend_changepoints.html, its
trend may change rate at potential changepoints placed uniformly in the first changepoint_range
of the series (1.0 here, so the whole series; 0.8 in Prophet), and a sparse prior keeps few rate
changes. The score of y_t is the absolute change of the trend slope at a potential changepoint t,
in std/year, 0 elsewhere. Prophet's rate change is in its scaled units (y / max |y|, time over
the whole series), so it is multiplied by max |y| / series length in years: the scores of
different series are then in the unit of the anomaly magnitudes and can share one threshold, in
std/year.

Usage:
    detector = ProphetOfflineDetector("weekly", threshold=0.1).fit(y[:train_len])
    labels = detector.detect(y[train_len:])
"""

import logging

import numpy as np
import pandas as pd
from prophet import Prophet

from tsbenchmark.detector.base_detector import OfflineDetector

# Silence the 2 INFO lines Prophet's backend (cmdstanpy) logs at each fit. Setting its level does
# not last: cmdstanpy sets it back to INFO at the first fit.
logging.getLogger("cmdstanpy").disabled = True


class ProphetOfflineDetector(OfflineDetector):
    """Alarm at the trend changepoints of Prophet, fitted to the training part then y, whose
    absolute slope change [std/year] is above `threshold`.

    The std is the sample std (divided by n - 1) of the training part, so at least 2 training
    points are needed.

    prophet_params: passed to Prophet, e.g. n_changepoints, changepoint_range,
    changepoint_prior_scale.
    """

    name = "Prophet"

    def __init__(self, data_sampling_freq, threshold=None, changepoint_range=1.0, **prophet_params):
        super().__init__(
            data_sampling_freq, threshold, changepoint_range=changepoint_range, **prophet_params
        )
        self.mean, self.std = 0.0, 1.0  # of the training part, set by fit

    def _fit(self, y_train, labels_train=None):
        """Mean and std of the training part, to standardize the series Prophet is fitted to."""
        self.mean = float(np.mean(y_train))
        self.std = float(np.std(y_train, ddof=1))  # sample std

    def score(self, y):
        return self.analyze(y)["scores"]

    def analyze(self, y):
        """The scores, the changepoints in y as {position in y: slope change [std/year]
        (signed)}, and the fitted Prophet model (e.g. for its trend: model.predict), in the
        standardized scale."""
        y = np.asarray(y, dtype=float)
        y_train = np.empty(0) if self.y_train is None else self.y_train
        y_all = (np.r_[y_train, y] - self.mean) / self.std  # standardized
        ds = pd.Timestamp("2000-01-01") + pd.to_timedelta(  # dates at the sampling frequency
            np.arange(len(y_all)) * 365.25 / self.num_points_per_year, unit="D"
        )
        model = Prophet(**self.params).fit(pd.DataFrame({"ds": ds, "y": y_all}))
        positions = ds.get_indexer(model.changepoints) - len(y_train)
        rate_changes = np.nanmean(model.params["delta"], axis=0)  # as in add_changepoints_to_plot
        years = model.t_scale / pd.Timedelta(days=365.25)  # length of the series Prophet fitted
        slope_changes = rate_changes * model.y_scale / years  # [std/year]
        in_y = positions >= 0
        scores = np.zeros(len(y))
        scores[positions[in_y]] = np.abs(slope_changes[in_y])
        changepoints = dict(zip(positions[in_y].tolist(), slope_changes[in_y].tolist()))
        return {"scores": scores, "changepoints": changepoints, "model": model}
