"""Debug VUS-AMOC with dummy scores: one series per anomaly magnitude, scored by three dummy
detectors, then their AMOC surfaces.

Usage:
    python -m examples.debug_vus_amoc
"""

import matplotlib.pyplot as plt
import numpy as np

from tsbenchmark.evaluation_metrics.online.regime_online_metrics import vus_amoc
from tsbenchmark.utils import get_num_points_per_year

# Inputs
ANM_MAG_LIST = [0.2, 0.4, 0.6, 0.8, 1.0]
DATA_SAMPLING_FREQ = "weekly"
TEST_LEN = 316  # test steps per series, as in config_regime_skf (472 steps - 3 years of training)
ANM_START = 50  # test step where the anomaly starts, in every series
LATE_YEARS = 3  # delay of the clean but late detector

# One series per magnitude: labels 0 before the anomaly start, 1 from it
labels = np.r_[np.zeros(ANM_START), np.ones(TEST_LEN - ANM_START)].astype(int)
labels_test = [labels] * len(ANM_MAG_LIST)
late_start = ANM_START + LATE_YEARS * get_num_points_per_year(DATA_SAMPLING_FREQ)
DUMMY_SCORES = {  # name: scores of every series
    "worst: 0 everywhere": np.zeros(TEST_LEN),
    "best: 0 before the start, 1 from it": labels.astype(float),
    "even worse: 1 before the start, 0 from it": 1 - labels.astype(float),
    "random: uniform in [0, 1]": np.random.default_rng(0).uniform(size=TEST_LEN),
    f"clean, {LATE_YEARS} years late: 1 from then, 0 before": (
        np.arange(TEST_LEN) >= late_start
    ).astype(float),
}

num_cols = 3
num_rows = -(-len(DUMMY_SCORES) // num_cols)
fig = plt.figure(figsize=(5 * num_cols, 5 * num_rows))
for i, (detector, scores) in enumerate(DUMMY_SCORES.items(), start=1):
    ax = fig.add_subplot(num_rows, num_cols, i, projection="3d")
    vus = vus_amoc(
        labels_test,
        [scores] * len(ANM_MAG_LIST),
        ANM_MAG_LIST,
        DATA_SAMPLING_FREQ,
        plot=True,
        ax=ax,
    )
    ax.set_title(f"{detector}\nVUS-AMOC = {vus:.1f}", fontsize=9)
    print(f"{detector}: VUS-AMOC = {vus:.3f}")
plt.show()
