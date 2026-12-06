"""Compare detectors on the regime anomaly benchmark: read the outputs their configs saved,
report their VUS-AMOC and plot their AMOC surfaces in one 3-D plot, next to a random dummy
detector scored on the same series, as in debug_vus_amoc.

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
from tsbenchmark.evaluation_metrics.online.amend_vus_amoc import amend_vus_amoc

# Inputs
DATA_SAMPLING_FREQ = "weekly"  # of the series in the outputs
MAX_FALSE_ALARMS = 10  # VUS-AMOC-##: the volume up to ## false alarms per 10 years only
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DETECTORS = {  # name: (outputs saved by its config, color of its surface)
    "Gaussian naive online": (os.path.join(RESULTS_DIR, "config_regime_outputs.json"), "tab:blue"),
    # "Canari SKF": (os.path.join(RESULTS_DIR, "config_regime_skf_all_outputs_2step.json"), "tab:red"),
    "Canari SKF": (os.path.join(RESULTS_DIR, "config_regime_skf_all_outputs.json"), "tab:red"),
}
RANDOM_BASELINE = ("Random: uniform in [0, 1]", "tab:gray")  # dummy detector: (name, color)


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
# Random baseline, as in debug_vus_amoc: uniform scores in [0, 1] on the series of the last outputs
# read (every config builds the same series)
rng = np.random.default_rng(0)
random_scores = [rng.uniform(size=len(labels)) for labels in labels_test]
results[RANDOM_BASELINE[0]] = (labels_test, random_scores, mags, RANDOM_BASELINE[1])


fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")
vus = {}
for detector, (labels_test, scores_pred, mags, color) in results.items():
    vus[detector] = amend_vus_amoc(  # (VUS-AMOC, VUS-AMOC-MAX_FALSE_ALARMS)
        labels_test,
        scores_pred,
        mags,
        DATA_SAMPLING_FREQ,
        max_false_alarms=MAX_FALSE_ALARMS,
        plot=True,
        ax=ax,
        color=color,
    )
    print(
        f"{detector}: VUS-AMOC = {vus[detector][0]:.3f}, "
        f"VUS-AMOC-{MAX_FALSE_ALARMS} = {vus[detector][1]:.3f} over {len(labels_test)} series"
    )

ax.set_title(f"VUS-AMOC and VUS-AMOC-{MAX_FALSE_ALARMS}, lower is better")
ax.legend(handles=[
    *[
        Patch(
            color=color,
            alpha=0.2,
            label=f"{detector}: VUS-AMOC = {vus[detector][0]:.0f}, "
            f"VUS-AMOC-{MAX_FALSE_ALARMS} = {vus[detector][1]:.0f}",
        )
        for detector, (*_, color) in results.items()
    ],
    Patch(color="0.6", alpha=0.6, label=f"beyond {MAX_FALSE_ALARMS} false alarms per 10 years"),
])
plt.show()
