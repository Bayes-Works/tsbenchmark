"""Regime anomaly benchmark: inject ANM_TYPE anomalies into stationary series, run
the Canari SKF online detector (tuned and saved to SKF_PATH, or loaded from it),
save its outputs to OUTPUT_PATH, and report evaluation metrics.

Usage:
    python -m examples.config_regime_skf
"""

import os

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
NUM_REP = 20  # use the first NUM_REP anm_start_ratio values within ANM_START_RANGE
NUM_SERIES = None  # load the first NUM_SERIES columns of TS_PATH; None = all
PLOT_DATASET = True
THRESHOLD = 0.5  # alarm when the SKF filter probability of the abnormal model exceeds it
NUM_TRIAL_OPTIMIZATION = 50  # trials of the SKF hyperparameter tuning
LOAD_SKF = True  # True: load the SKF saved at SKF_PATH; False: tune it, then save it there
PLOT_DETECTION = True  # plot the SKF hidden states and Pr(abnormal)
NUM_TRAIN_CYCLES = 3  # the first NUM_TRAIN_CYCLES yearly cycles train the detector
DATA_SAMPLING_FREQ = "weekly"  # "daily", "weekly", "monthly" or "quarterly"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
TS_PATH = os.path.join(DATA_DIR, "synthetic", "syn_values.csv")
# TS_PATH = os.path.join(DATA_DIR, "real100", "weekly_values.csv")
ANM_LOC_PATH = os.path.join(DATA_DIR, "anomaly_info", "anm_single_location.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
OUTPUT_PATH = os.path.join(RESULTS_DIR, "config_regime_skf_outputs.json")
MODEL_PARAMS_DIR = os.path.join(os.path.dirname(__file__), "..", "model_params")
SKF_PATH = os.path.join(MODEL_PARAMS_DIR, "config_regime_skf_model.pkl")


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
# Run only on the first series, to check the SKF: tuned and trained on the anomaly-free training
# part of its stationary series, or loaded from an earlier run.
name = next(iter(series_with_anomaly))
key, y = next(iter(series_with_anomaly[name].items()))
detector = CanariSKFDetector(
    DATA_SAMPLING_FREQ, threshold=THRESHOLD, num_trial_optimization=NUM_TRIAL_OPTIMIZATION
)
if LOAD_SKF:
    detector.load(SKF_PATH)
else:
    detector.fit(stationary_series[name][:train_len]).save(SKF_PATH)
anm_labels_pred = {
    name: {
        key: detector.detect(y[train_len:], plot=PLOT_DETECTION, anm_labels=anm_labels[name][key])
    }
}
anm_labels_test = {name: {key: anm_labels[name][key][train_len:]}}
anm_scores_pred = {name: {key: detector.scores}}  # Pr(abnormal) kept by detect, for VUS-AMOC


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
print("scaled vus_amoc", vus_amoc(labels_test, scores_pred, mags, DATA_SAMPLING_FREQ, plot=True))