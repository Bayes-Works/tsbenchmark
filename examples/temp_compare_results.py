"""
WILL DELETE THIS FILE BEFORE MERGE.
Compare detectors on the regime anomaly benchmark.

Required: put the below output files in the results/ folder
    results/config_regime_outputs.json
    results/config_regime_skf_all_outputs.json
All must be built on the same series (same data, magnitudes, repetitions, weekly sampling).

Usage:
    python -m examples.compare_results
"""

import ast
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from tsbenchmark.evaluation_metrics._utils import cdf_scales, plot_scales
from tsbenchmark.evaluation_metrics.online.regime_online_metrics import vus_amoc

# Inputs
DATA_SAMPLING_FREQ = "weekly"
MAX_TIME_TO_DETECTION = 5  # years: a miss counts as this
SCALES = cdf_scales(MAX_TIME_TO_DETECTION)  # CDF functions as used in Canari's anomaly detection tuning objective
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DETECTORS = {
    "Gaussian naive online": (os.path.join(RESULTS_DIR, "config_regime_outputs.json"), "tab:blue"),
    "Canari SKF": (os.path.join(RESULTS_DIR, "config_regime_skf_all_outputs.json"), "tab:red"),
    "Prophet offline": (os.path.join(RESULTS_DIR, "config_regime_prophet_offline_outputs.json"), "tab:orange"),
    "Prophet online": (os.path.join(RESULTS_DIR, "config_regime_prophet_online_outputs.json"), "tab:green"),
}
RANDOM_BASELINE = ("Random", "tab:gray")  # dummy detector, uniform scores in [0, 1]: (name, color)


# Outputs of each detector: name: (labels_test, scores_pred, mags, color)
results = {}
for detector, (path, color) in DETECTORS.items():
    with open(path) as file:
        outputs = json.load(file)  # {output: {series name: {"(anm_mag, rep)": list}}}
    labels = outputs["anm_labels_test"]
    keys = [(name, key) for name in labels for key in labels[name]]
    labels_test = [np.array(labels[n][k]) for n, k in keys]
    scores_pred = [np.array(outputs["anm_scores_pred"][n][k], dtype=float) for n, k in keys]
    mags = [abs(ast.literal_eval(k)[0]) for _, k in keys]  # absolute magnitudes of ANM_MAG_LIST
    results[detector] = (labels_test, scores_pred, mags, color)
# Random baseline: uniform scores in [0, 1] on the series
rng = np.random.default_rng(0)
random_scores = [rng.uniform(size=len(labels)) for labels in labels_test]
results[RANDOM_BASELINE[0]] = (labels_test, random_scores, mags, RANDOM_BASELINE[1])


# Figure: AMOC surfaces and scaled surfaces (3-D, top), CDF scales (bottom)
plt.rcParams["font.size"] = 8  # text in proportion to the figure size
fig = plt.figure(figsize=(12, 7.5))
grid = fig.add_gridspec(2, 6, height_ratios=[2.2, 1], hspace=0.25, wspace=0.6)
ax = fig.add_subplot(grid[0, :3], projection="3d")
scaled_ax = fig.add_subplot(grid[0, 3:], projection="3d")
scale_axes = [fig.add_subplot(grid[1, 2 * i:2 * i + 2]) for i in range(3)]
vus = {}
for detector, (labels_test, scores_pred, mags, color) in results.items():
    args = (labels_test, scores_pred, mags, DATA_SAMPLING_FREQ, MAX_TIME_TO_DETECTION, "coin-flip")
    vus_amoc(*args, plot=True, ax=ax, color=color)
    vus[detector] = vus_amoc(*args, scales=SCALES, plot=True, ax=scaled_ax, color=color)
    print(f"{detector}: scaled VUS-AMOC = {vus[detector]:.3f} over {len(labels_test)} series")

ax.set_title("AMOC surfaces")
ax.legend(handles=[
    Patch(color=color, alpha=0.2, label=detector) for detector, (*_, color) in results.items()
])
scaled_ax.set_title("Scaled VUS-AMOC, higher is better")
scaled_ax.legend(handles=[
    Patch(color=color, alpha=0.2, label=f"{detector}: scaled VUS-AMOC = {vus[detector]:.3f}")
    for detector, (*_, color) in results.items()
], loc="upper left")
plot_scales(SCALES, scale_axes)
plt.show()
