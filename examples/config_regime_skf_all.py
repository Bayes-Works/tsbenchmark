"""Regime anomaly benchmark: inject ANM_TYPE anomalies into stationary series, run
a Canari SKF online detector per series (tuned and saved to SKF_PATH, or loaded
from it), save its outputs to OUTPUT_PATH, and report evaluation metrics.

Usage:
    python -m examples.config_regime_skf_all
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from tsbenchmark.build_dataset import build_dataset
from tsbenchmark.detector.online.canari_skf_detector import CanariSKFDetector
from tsbenchmark.evaluation_metrics.online.regime_online_metrics import (
    detection_probability, false_alarm_rate, repeated_alarm_rate, time_to_detection, vus_amoc
)
from tsbenchmark.utils import get_num_points_per_year, save_outputs

# Inputs
# Define anomalies and time series info
ANM_TYPE = "trend"
ANM_MAG_LIST = [0.2, 0.4, 0.6, 0.8, 1.0]  # absolute values, mirrored to both signs (not noise)
ANM_START_RANGE = (0.4, 0.6)  # allowed anm_start_ratio
NUM_REP = 2  # use the first NUM_REP anm_start_ratio values within ANM_START_RANGE
NUM_SERIES = None  # load the first NUM_SERIES columns of TS_PATH; None = all
SERIES_NAMES = None  # run the detector on these loaded series only; None = all
PLOT_DATASET = True
THRESHOLD = 0.5  # alarm when the SKF filter probability of the abnormal model exceeds it
NUM_TRIAL_OPTIMIZATION = 50  # trials of the SKF hyperparameter tuning
LOAD_SKF = True  # True: load the SKFs saved at SKF_PATH; False: tune them, then save them there
PLOT_DETECTION = True  # per series, one figure of all its versions; close it to go to the next
NUM_TRAIN_CYCLES = 3  # the first NUM_TRAIN_CYCLES yearly cycles train the detector
DATA_SAMPLING_FREQ = "weekly"  # "daily", "weekly", "monthly" or "quarterly"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TS_PATH = os.path.join(DATA_DIR, "synthetic", "syn_values_trend_stationary.csv")
# TS_PATH = os.path.join(DATA_DIR, "real100", "weekly_values.csv")
ANM_LOC_PATH = os.path.join(DATA_DIR, "anomaly_info", "anm_single_location.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "config_regime_skf_all_outputs.json")
MODEL_PARAMS_DIR = os.path.join(os.path.dirname(__file__), "..", "model_params")
SKF_PATH = os.path.join(MODEL_PARAMS_DIR, "config_regime_skf_model_{name}_v2.pkl")  # one per series


# Load time series and anomalies
stationary_series, series_with_anomaly, anm_labels, anm_start_ratio, anm_mags = build_dataset(
    TS_PATH,
    ANM_LOC_PATH,
    anm_type=ANM_TYPE,
    anm_mag_list=ANM_MAG_LIST,
    anm_start_range=ANM_START_RANGE,
    num_rep=NUM_REP,
    data_sampling_freq=DATA_SAMPLING_FREQ,
    num_series=NUM_SERIES,
    plot_dataset=PLOT_DATASET,
)
if SERIES_NAMES is not None:
    series_with_anomaly = {name: series_with_anomaly[name] for name in SERIES_NAMES}


# Detector
train_len = NUM_TRAIN_CYCLES * get_num_points_per_year(DATA_SAMPLING_FREQ)
# Per series: an SKF tuned and trained on the anomaly-free training part of the stationary series
# (or loaded from an earlier run), then run on every version (anomaly magnitude, repetition) of the
# series. The versions share that training part, which the detector filters only once.
anm_labels_pred, anm_labels_test, anm_scores_pred = {}, {}, {}
for i, name in enumerate(series_with_anomaly, start=1):
    detector = CanariSKFDetector(
        DATA_SAMPLING_FREQ, threshold=THRESHOLD, num_trial_optimization=NUM_TRIAL_OPTIMIZATION
    )
    if LOAD_SKF:
        detector.load(SKF_PATH.format(name=name))
    else:
        detector.fit(stationary_series[name][:train_len]).save(SKF_PATH.format(name=name))
    anm_labels_pred[name], anm_labels_test[name], anm_scores_pred[name] = {}, {}, {}
    versions = tqdm(  # progress over the versions, e.g. "ts3 (3/20): 90/200"
        series_with_anomaly[name].items(), desc=f"{name} ({i}/{len(series_with_anomaly)})"
    )
    for key, y in versions:
        anm_labels_pred[name][key] = detector.detect(y[train_len:], plot=True)
        anm_scores_pred[name][key] = detector.scores  # Pr(abnormal) kept by detect, for VUS-AMOC
        anm_labels_test[name][key] = anm_labels[name][key][train_len:]
    if PLOT_DETECTION:  # one subplot per version: a row per repetition and sign, |mag| across
        num_cols = len(ANM_MAG_LIST)
        num_rows = -(-len(series_with_anomaly[name]) // num_cols)
        fig, axes = plt.subplots(
            num_rows, num_cols, figsize=(3 * num_cols, 2 * num_rows), sharex=True, squeeze=False
        )
        for ax, ((mag, rep), y) in zip(axes.ravel(), series_with_anomaly[name].items()):
            ax.plot(y, color="0.5", lw=0.7)
            ax.axvline(train_len, color="k", ls=":", lw=1)  # end of training
            ax.axvline(np.argmax(anm_labels[name][(mag, rep)]), color="r", ls="--", lw=1)
            ax_prob = ax.twinx()
            ax_prob.plot(np.arange(train_len, len(y)), anm_scores_pred[name][(mag, rep)], lw=1)
            ax_prob.axhline(THRESHOLD, color="C0", ls="--", lw=0.7)
            ax_prob.set_ylim(-0.05, 1.05)
            ax.set_title(
                f"mag {mag:+.1f}, rep {rep}: {anm_labels_pred[name][(mag, rep)].sum()} alarms",
                fontsize=8,
            )
            ax.tick_params(labelsize=7)
            ax_prob.tick_params(labelsize=7, colors="C0")
        fig.suptitle(
            f"{name} ({i}/{len(series_with_anomaly)}): y (gray, left axis), Pr(abnormal) and "
            "threshold (blue, right axis), end of training (black), anomaly start (red)"
        )
        fig.tight_layout()
        plt.show()


# Save results for comparison between different configs
save_outputs(OUTPUT_PATH, anm_labels_pred, anm_scores_pred, anm_labels_test)


# Evaluation
# Regime online metrics over all series with anomaly
keys = [(name, key) for name in anm_labels_test for key in anm_labels_test[name]]
labels_test = [anm_labels_test[n][k] for n, k in keys]
labels_pred = [anm_labels_pred[n][k] for n, k in keys]
mags = [abs(k[0]) for _, k in keys]  # absolute magnitudes of ANM_MAG_LIST
print(f"Regime online metrics over {len(keys)} series:")
print(
    "false_alarm_rate (per 10 years)",
    false_alarm_rate(labels_test, labels_pred, DATA_SAMPLING_FREQ),
)
print(
    "repeated_alarm_rate (per 10 years)",
    repeated_alarm_rate(labels_test, labels_pred, DATA_SAMPLING_FREQ),
)
print(
    "time_to_detection (years) per magnitude",
    time_to_detection(labels_test, labels_pred, mags, DATA_SAMPLING_FREQ, plot=True),
)
print(
    "detection_probability per magnitude",
    detection_probability(labels_test, labels_pred, mags, DATA_SAMPLING_FREQ, plot=True),
)
# VUS-AMOC sweeps the threshold over the scores: THRESHOLD above does not change it
scores_pred = [anm_scores_pred[n][k] for n, k in keys]
print("vus_amoc", vus_amoc(labels_test, scores_pred, mags, DATA_SAMPLING_FREQ, plot=True))