"""Compare detectors on the regime anomaly benchmark: read the outputs their configs saved,
report their VUS-AMOC and plot their AMOC surfaces in one 3-D plot, one color per detector.

Usage:
    python -m examples.compare_results
"""

import ast
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from tsbenchmark.evaluation_metrics.online.regime_online_metrics import vus_amoc

# Inputs
DATA_SAMPLING_FREQ = "weekly"  # of the series in the outputs
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DETECTORS = {  # name: (outputs saved by its config, color of its surface)
    "Gaussian naive online": (os.path.join(RESULTS_DIR, "config_regime_outputs.json"), "tab:blue"),
    "Canari SKF": (os.path.join(RESULTS_DIR, "config_regime_skf_all_outputs.json"), "tab:red"),
}


fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")
vus = {}
for detector, (path, color) in DETECTORS.items():
    with open(path) as file:
        outputs = json.load(file)  # {output: {series name: {"(anm_mag, rep)": list}}}
    labels = outputs["anm_labels_test"]
    keys = [(name, key) for name in labels for key in labels[name]]
    labels_test = [np.array(labels[n][k]) for n, k in keys]
    # scores saved as null (NaN) become NaN again
    scores_pred = [np.array(outputs["anm_scores_pred"][n][k], dtype=float) for n, k in keys]
    mags = [abs(ast.literal_eval(k)[0]) for _, k in keys]  # absolute magnitudes of ANM_MAG_LIST
    vus[detector] = vus_amoc(
        labels_test, scores_pred, mags, DATA_SAMPLING_FREQ, plot=True, ax=ax, color=color
    )
    print(f"{detector}: VUS-AMOC = {vus[detector]:.3f} over {len(keys)} series")

ax.set_title("VUS-AMOC, lower is better")
ax.legend(handles=[
    Patch(color=color, alpha=0.2, label=f"{detector}: {vus[detector]:.3f}")
    for detector, (_, color) in DETECTORS.items()
])
plt.show()
