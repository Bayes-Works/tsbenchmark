"""Regime anomaly benchmark: inject ANM_TYPE anomalies into stationary series, run
the Prophet online detector, save its outputs to OUTPUT_PATH, and report
evaluation metrics.

Usage:
    python -m examples.config_regime_prophet_online
"""

import os

from tqdm import tqdm

from tsbenchmark.build_dataset import build_dataset
from tsbenchmark.detector.offline_to_online.prophet_online_detector import ProphetOnlineDetector
from tsbenchmark.evaluation_metrics.online.regime_online_metrics import (
    detection_probability, false_alarm_rate, repeated_alarm_rate, time_to_detection, vus_amoc
)
from tsbenchmark.utils import get_num_points_per_year, save_outputs

# Inputs
# Define anomalies and time series info
ANM_TYPE = "trend"
ANM_MAG_LIST = [0.2, 0.4, 0.6, 0.8, 1.0]  # absolute values, mirrored to both signs (not noise)
ANM_START_RANGE = (0.4, 0.6)  # allowed anm_start_ratio
NUM_REP = 5  # use the first NUM_REP anm_start_ratio values within ANM_START_RANGE; 5 = first run (1000 series, ~35 min with REFIT_EVERY = 8), 20 = full benchmark
NUM_SERIES = None  # load the first NUM_SERIES columns of TS_PATH; None = all
PLOT_DATASET = True
THRESHOLD = 0.1  # alarm when the trend slope changes by more than 0.1 std/year (std of the training part) at a changepoint
REFIT_EVERY = 8  # steps between two refits of Prophet: every 8 weeks for weekly data
NUM_TRAIN_CYCLES = 3  # the first NUM_TRAIN_CYCLES yearly cycles train the detector
DATA_SAMPLING_FREQ = "weekly"  # "daily", "weekly", "monthly" or "quarterly"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TS_PATH = os.path.join(DATA_DIR, "synthetic", "syn_values.csv")
# TS_PATH = os.path.join(DATA_DIR, "real100", "weekly_values.csv")
ANM_LOC_PATH = os.path.join(DATA_DIR, "anomaly_info", "anm_single_location.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "config_regime_prophet_online_outputs.json")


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


# Detector
train_len = NUM_TRAIN_CYCLES * get_num_points_per_year(DATA_SAMPLING_FREQ)
detector = ProphetOnlineDetector(DATA_SAMPLING_FREQ, threshold=THRESHOLD, refit_every=REFIT_EVERY)
# Run on every series with anomaly.
anm_labels_pred, anm_labels_test, anm_scores_pred = {}, {}, {}
progress = tqdm(total=sum(map(len, series_with_anomaly.values())), desc="Prophet online")
for name in series_with_anomaly:
    progress.set_postfix(series=name)
    anm_labels_pred[name], anm_labels_test[name], anm_scores_pred[name] = {}, {}, {}
    for key, y in series_with_anomaly[name].items():
        detector.fit(y[:train_len])
        anm_labels_pred[name][key] = detector.detect(y[train_len:])
        anm_scores_pred[name][key] = detector.scores  # scores kept by detect, for VUS-AMOC
        anm_labels_test[name][key] = anm_labels[name][key][train_len:]
        progress.update()
progress.close()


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
# # VUS-AMOC sweeps the threshold over the scores: THRESHOLD above does not change it
# scores_pred = [anm_scores_pred[n][k] for n, k in keys]
# print("vus_amoc", vus_amoc(labels_test, scores_pred, mags, DATA_SAMPLING_FREQ, plot=True))
