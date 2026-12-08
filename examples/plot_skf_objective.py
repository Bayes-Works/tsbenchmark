"""Plot canari's SKF objective, the metric that the SKF parameters are optimized on:
    objective = j1 * j2 * j3, with
    j1 = norm.cdf(detection rate)                rewards a high detection rate,
    j2 = 1 - lognorm.cdf(false alarms per year)  penalizes false alarms,
    j3 = 1 - lognorm.cdf(anomaly magnitude)      rewards detecting small anomalies.

Top row: each factor alone. Bottom: the objective over the detection rate and the yearly false
alarms, at the anomaly magnitude ANM_MAGNITUDE.

Usage:
    python -m examples.plot_skf_objective
"""

import matplotlib.pyplot as plt
import numpy as np
from canari import SKF
from matplotlib.colors import LinearSegmentedColormap

# Inputs: the CDF parameters of skf.objective (canari's defaults)
CDF_PARAMS = dict(
    detection_rate_cdf_mean=0.5,
    detection_rate_cdf_std=0.2,
    false_rate_cdf_median=0.1,  # [false alarms/year]
    false_rate_cdf_shape=0.2,
    anm_mag_cdf_median=0.2,  # [unit/year]
    anm_mag_cdf_shape=0.6,
)
ANM_MAGNITUDE = 0.2  # [unit/year], anomaly magnitude of the bottom plot
MAX_FALSE_RATE = 0.25  # [false alarms/year], x range of the false-rate axes
MAX_ANM_MAGNITUDE = 1.0  # [unit/year], x range of the magnitude axis


def objective(detection_rate, false_rate, anm_magnitude):
    """canari's skf.objective; it does not use the SKF instance, so it is called without one."""
    return SKF.objective(None, detection_rate, false_rate, anm_magnitude, **CDF_PARAMS)


plt.rcParams.update({
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "axes.grid": True,
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#e7e7e7",
    "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
})
fig = plt.figure(figsize=(13, 8), layout="constrained")
grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.3])

# Top row: each factor alone. The other two factors are 1 at a detection rate of inf, no false
# alarm and a zero magnitude, so the objective there is the factor itself.
detection_rate = np.linspace(0, 1, 201)
false_rate = np.linspace(0, MAX_FALSE_RATE, 201)
anm_magnitude = np.linspace(0, MAX_ANM_MAGNITUDE, 201)
factors = [
    ("j1 = norm.cdf(detection rate)", "detection rate", detection_rate,
     objective(detection_rate, 0, 0), "mean", CDF_PARAMS["detection_rate_cdf_mean"]),
    ("j2 = 1 - lognorm.cdf(false rate)", "false alarms / year", false_rate,
     objective(np.inf, false_rate, 0), "median", CDF_PARAMS["false_rate_cdf_median"]),
    ("j3 = 1 - lognorm.cdf(anomaly magnitude)", "anomaly magnitude [unit/year]", anm_magnitude,
     objective(np.inf, 0, anm_magnitude), "median", CDF_PARAMS["anm_mag_cdf_median"]),
]
for column, (title, xlabel, x, factor, center_name, center) in enumerate(factors):
    ax = fig.add_subplot(grid[0, column])
    ax.plot(x, factor, color="#257de0", linewidth=2)
    ax.plot(center, 0.5, "o", color="#257de0", markersize=7, markeredgecolor="white")
    ax.annotate(f"0.5 at the {center_name} {center}", (center, 0.5), xytext=(8, 0),
                textcoords="offset points", va="center", color="#666666")
    ax.set(title=title, xlabel=xlabel, xlim=(x[0], x[-1]), ylim=(0, 1.02))

# Bottom: the objective over the detection rate and the yearly false alarms
j3 = objective(np.inf, 0, ANM_MAGNITUDE)
detection_grid, false_grid = np.meshgrid(detection_rate, false_rate)
ax = fig.add_subplot(grid[1, :])
blues = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
filled = ax.contourf(detection_grid, false_grid,
                     objective(detection_grid, false_grid, ANM_MAGNITUDE),
                     levels=np.linspace(0, j3, 11), cmap=blues)
ax.grid(False)
ax.set(title=f"objective = j1 · j2 · j3, at an anomaly magnitude of {ANM_MAGNITUDE} unit/year "
             f"(j3 = {j3:.2f})",
       xlabel="detection rate", ylabel="false alarms / year")
fig.colorbar(filled, ax=ax, label="objective")

plt.show()
