"""
WILL DELETE THIS FILE BEFORE MERGE.
Debug the Prophet offline detector: one figure per magnitude, with two series each. Top: y
standardized as Prophet sees it, the trend and the fit Prophet gets on the whole series, and the
alarms. Bottom: the slope changes it scores against the threshold, and the true slope change of
the anomaly, all in std of the training part per year.

Usage:
    python -m examples.temp_debug_prophet_offline
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from tsbenchmark.build_dataset import build_dataset
from tsbenchmark.detector.offline.prophet_offline_detector import ProphetOfflineDetector
from tsbenchmark.utils import get_num_points_per_year

# Inputs, as in config_regime_prophet_offline
ANM_TYPE = "trend"
ANM_MAG_LIST = [0.2, 0.4, 0.6, 0.8, 1.0]  # in std of each series
ANM_START_RANGE = (0.4, 0.6)
NUM_REP = 20
NUM_SERIES = 1  # the series are taken from the first one
SERIES_PER_MAG = [(1, 0), (-1, 1)]  # (sign, rep) plotted for each magnitude: rising, falling
THRESHOLD = 0.1  # [std/year], std of the training part
NUM_TRAIN_CYCLES = 3
DATA_SAMPLING_FREQ = "weekly"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TS_PATH = os.path.join(DATA_DIR, "synthetic", "syn_values.csv")
ANM_LOC_PATH = os.path.join(DATA_DIR, "anomaly_info", "anm_single_location.csv")

stationary_series, series_with_anomaly, anm_labels, _, _ = build_dataset(
    TS_PATH,
    ANM_LOC_PATH,
    anm_type=ANM_TYPE,
    anm_mag_list=ANM_MAG_LIST,
    anm_start_range=ANM_START_RANGE,
    num_rep=NUM_REP,
    data_sampling_freq=DATA_SAMPLING_FREQ,
    num_series=NUM_SERIES,
)
name = next(iter(series_with_anomaly))
num_points_per_year = get_num_points_per_year(DATA_SAMPLING_FREQ)
train_len = NUM_TRAIN_CYCLES * num_points_per_year
detector = ProphetOfflineDetector(DATA_SAMPLING_FREQ, threshold=THRESHOLD)

plt.rcParams["font.size"] = 8
print(
    f"{name}: std {stationary_series[name].std():.3f} (scales the magnitudes in build_dataset), "
    f"std of the training part {np.std(stationary_series[name][:train_len], ddof=1):.3f}, "
    f"threshold {THRESHOLD} std/year"
)
print("key           true slope (std/year)  alarms before start  first alarm after start (years)")
for mag in ANM_MAG_LIST:
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.5), sharex=True, height_ratios=(2, 1), layout="constrained"
    )
    for col, (sign, rep) in enumerate(SERIES_PER_MAG):
        key = (sign * mag, rep)
        y, labels = series_with_anomaly[name][key], anm_labels[name][key]
        detector.fit(y[:train_len])
        result = detector.analyze(y[train_len:])
        z = (y - detector.mean) / detector.std  # y standardized, as Prophet sees it
        true_slope = key[0] * stationary_series[name].std() / detector.std  # [std/year]
        forecast = result["model"].predict(result["model"].history[["ds"]])
        years = np.arange(len(y)) / num_points_per_year
        positions = train_len + np.array(list(result["changepoints"]), dtype=int)
        slope_changes = np.array(list(result["changepoints"].values()))
        alarm = np.abs(slope_changes) > THRESHOLD
        start = np.flatnonzero(labels)[0]

        ax_y, ax_s = axes[:, col]
        for ax in (ax_y, ax_s):
            ax.axvspan(0, years[train_len], color="0.95", lw=0, label="training part (not scored)")
            ax.axvspan(years[start], years[-1], color="0.85", lw=0, label="true anomaly")
            ax.grid(lw=0.5, color="0.9")
        ax_y.plot(years, z, lw=0.7, color="0.3", label="y standardized")
        ax_y.plot(years, forecast["yhat"], lw=0.8, color="tab:orange", label="Prophet fit")
        ax_y.plot(years, forecast["trend"], lw=1.5, color="tab:blue", label="Prophet trend")
        ax_y.plot(
            years[positions[alarm]], forecast["trend"].to_numpy()[positions[alarm]], "o",
            ms=4, color="tab:red", label=f"alarm (|slope change| > {THRESHOLD})",
        )
        ax_y.set(ylabel="y standardized", title=f"{name} {key}: {alarm.sum()} alarms")
        ax_s.vlines(years[positions], 0, slope_changes, color="tab:blue", lw=1.5)
        ax_s.plot(
            years[positions], slope_changes, "o", ms=3, color="tab:blue",
            label="slope change at a potential changepoint",
        )
        ax_s.plot(years[positions[alarm]], slope_changes[alarm], "o", ms=4, color="tab:red")
        for level in (THRESHOLD, -THRESHOLD):
            ax_s.axhline(level, ls="--", lw=0.8, color="0.3", label="± threshold" if level > 0 else None)
        ax_s.plot(
            years[start], true_slope, "*", ms=10, color="black",
            label=f"true slope change ({true_slope:+.2f})",
        )
        ax_s.set(xlabel="years", ylabel="slope change [std/year]")

        after = positions[alarm & (positions >= start)]
        print(
            f"{str(key):12s} {true_slope:+21.3f}  {np.sum(alarm & (positions < start)):19d}  "
            f"{(after[0] - start) / num_points_per_year if len(after) else None}"
        )
    fig.suptitle(
        f"Prophet offline: anomaly magnitude {mag} std of {name}, threshold {THRESHOLD} std/year"
    )
    handles = {}  # one legend for the figure, below the panels, so that it hides no data
    for ax in axes[:, 1]:
        handles.update(zip(*ax.get_legend_handles_labels()[::-1]))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=5, fontsize=7)
plt.show()
