"""Debug VUS-AMOC with dummy detectors scored on the test series of the outputs a config saved:
their scaled VUS-AMOC, and their AMOC surfaces in one 3-D plot, next to their scaled ones, above
the CDF scales.

Usage:
    python -m examples.debug_vus_amoc
"""

import ast
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from tsbenchmark.evaluation_metrics._utils import amoc_figure, cdf_scales, plot_scales
from tsbenchmark.evaluation_metrics.online.regime_online_metrics import vus_amoc
from tsbenchmark.utils import get_num_points_per_year

# Inputs
DATA_SAMPLING_FREQ = "weekly"  # of the series in the outputs
MAX_TIME_TO_DETECTION = 5  # years: a miss counts as this
SCALES = cdf_scales(MAX_TIME_TO_DETECTION)  # of the scaled VUS-AMOC, plotted below the surfaces
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
OUTPUTS_PATH = os.path.join(RESULTS_DIR, "config_regime_outputs.json")  # its test series are used
LATE_YEARS = {1: "tab:green", 3: "tab:red"}  # clean but late dummy detectors, delay: color
# late dummy detectors with false alarms before the anomaly start:
# (years late, years before the start of the false alarm(s), their score): color
LATE_WITH_FALSE_ALARM = {
    (1, 1, 1.0): "tab:purple",
    # (3, 2, 1.0): "tab:brown",
    # (1, 1, 1.0): "tab:olive",
    # (3, 1, 0.5): "tab:pink",
    (1, (0.5, 1), 1.0): "tab:cyan",
}


# Test series of the outputs
with open(OUTPUTS_PATH) as file:
    labels = json.load(file)["anm_labels_test"]  # {series name: {"(anm_mag, rep)": list}}
keys = [(name, key) for name in labels for key in labels[name]]
labels_test = [np.array(labels[n][k]) for n, k in keys]
mags = [abs(ast.literal_eval(k)[0]) for _, k in keys]  # absolute magnitudes of ANM_MAG_LIST
# Only the series with room for every false alarm of LATE_WITH_FALSE_ALARM before the start
num_points_per_year = get_num_points_per_year(DATA_SAMPLING_FREQ)
room = max(np.max(before) for _, before, _ in LATE_WITH_FALSE_ALARM) * num_points_per_year
keep = [np.flatnonzero(labels)[0] >= room for labels in labels_test]
labels_test = [labels for labels, k in zip(labels_test, keep) if k]
mags = [mag for mag, k in zip(mags, keep) if k]
steps = [np.arange(len(labels)) for labels in labels_test]
starts = [np.flatnonzero(labels)[0] for labels in labels_test]  # anomaly start of each series

# Dummy detectors: name: (scores of every series, color of its surface)
rng = np.random.default_rng(0)
dummy_scores = {
    "Random": ([rng.uniform(size=len(t)) for t in steps], "tab:gray"),  # uniform in [0, 1]
}
# dummy_scores = {}
for years, color in LATE_YEARS.items():
    dummy_scores[f"Clean, {years} year{'s' * (years > 1)} late: 1 there, 0 elsewhere"] = (
        [
            (t == start + years * num_points_per_year).astype(float)
            for t, start in zip(steps, starts)
        ],
        color,
    )
for (years, before, score), color in LATE_WITH_FALSE_ALARM.items():
    dummy_scores[f"{years} yr late, false alarm scored {score:g} {before} yr before the start"] = (
        [
            (t == start + years * num_points_per_year)
            + score * np.isin(t, start - np.multiply(before, num_points_per_year))
            for t, start in zip(steps, starts)
        ],
        color,
    )

ax, scaled_ax, scale_axes = amoc_figure()
vus = {}
for name, (scores_pred, color) in dummy_scores.items():
    vus[name] = vus_amoc(
        labels_test,
        scores_pred,
        mags,
        DATA_SAMPLING_FREQ,
        max_time_to_detection=MAX_TIME_TO_DETECTION,
        scales=SCALES,
        plot=True,
        ax=ax,
        scaled_ax=scaled_ax,
        color=color,
        interpolation="coin-flip",
    )
    print(f"{name}: scaled VUS-AMOC = {vus[name]:.3f} over {len(labels_test)} series")
ax.set_title("AMOC surfaces")
ax.legend(handles=[
    Patch(color=color, alpha=0.2, label=name) for name, (_, color) in dummy_scores.items()
])
scaled_ax.set_title("Scaled VUS-AMOC, higher is better")
scaled_ax.legend(handles=[
    Patch(color=color, alpha=0.2, label=f"{name}: scaled VUS-AMOC = {vus[name]:.3f}")
    for name, (_, color) in dummy_scores.items()
], loc="upper left")
plot_scales(SCALES, scale_axes)
plt.show()
