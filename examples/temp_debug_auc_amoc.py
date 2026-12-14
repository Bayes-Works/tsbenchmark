"""
WILL DELETE THIS FILE BEFORE MERGE.
Debug the AMOC curve and its area on one dummy series.

Usage:
    python -m examples.temp_debug_auc_amoc
"""

import ast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import TextBox

from tsbenchmark.evaluation_metrics._utils import (
    area_under_curve,
    cdf_scales,
    coin_flip_curve,
    scaled_curve,
)
from tsbenchmark.utils import get_num_points_per_year

# Inputs
DATA_SAMPLING_FREQ = "weekly"
SERIES_YEARS = 18  
START_YEARS = 10  # anomaly start: labels 0 before, 1 from then on
MAX_TIME_TO_DETECTION = 5  # years, as in vus_amoc: a miss counts as this
INTERPOLATION = "coin-flip"  # "line" or "coin-flip"
SCALES = cdf_scales(MAX_TIME_TO_DETECTION)  # CDF functions as used in Canari's anomaly detection tuning objective
INITIAL_ALARMS = "(0.5, 1), (0.8, 6.3)"  # (score, years before the start), ...

num_points_per_year = get_num_points_per_year(DATA_SAMPLING_FREQ)
length = SERIES_YEARS * num_points_per_year
start = START_YEARS * num_points_per_year
labels = (np.arange(length) >= start).astype(int)
time = np.arange(length) / num_points_per_year  # in years
false_alarm_scale, _, years_scale = SCALES  # one series, so one magnitude: its scale is unused


def scores_of(text):
    scores = np.zeros(length)
    for score, years_before in ast.literal_eval(f"[{text}]"):
        step = start - round(years_before * num_points_per_year)
        if not 0 <= step < length:
            raise ValueError(f"an alarm {years_before} years before the start is off the series")
        scores[step] = score
    return scores


def amoc_curve(scores, extra_grid=()):
    max_delay = int(MAX_TIME_TO_DETECTION * num_points_per_year)
    before_start = np.sort(scores[:start])
    window = scores[start:start + max_delay + 1]  # where a detection counts
    thresholds = np.unique(np.r_[-np.inf, before_start, window])[::-1]
    num_false_alarms = len(before_start) - np.searchsorted(before_start, thresholds, "right")
    false_alarms = num_false_alarms / len(before_start) * 10 * num_points_per_year
    delay = np.searchsorted(np.maximum.accumulate(window), thresholds, "right")
    years = np.where(delay < len(window), delay / num_points_per_year, MAX_TIME_TO_DETECTION)
    if INTERPOLATION == "line":
        return (false_alarms, years), (false_alarms, years)
    coin_flip = coin_flip_curve(
        [window],
        thresholds,
        false_alarms,
        years,
        num_points_per_year,
        MAX_TIME_TO_DETECTION,
        extra_grid=extra_grid,
    )
    return (false_alarms, years), coin_flip


fig = plt.figure(figsize=(11, 7.5))
ax_score = fig.add_axes([0.07, 0.64, 0.9, 0.28])
ax_amoc = fig.add_axes([0.07, 0.17, 0.4, 0.36])
ax_scaled = fig.add_axes([0.57, 0.17, 0.4, 0.36])
text_box = TextBox(
    fig.add_axes([0.42, 0.04, 0.55, 0.05]),
    "Alarms (score, years before start) ",
    initial=INITIAL_ALARMS,
)


def update(text):
    for ax in (ax_score, ax_amoc, ax_scaled):
        ax.clear()
    try:
        scores = scores_of(text)
    except (ValueError, SyntaxError, TypeError) as error:
        ax_score.set_title(f"Could not read the alarms: {error}", color="tab:red")
        fig.canvas.draw_idle()
        return

    alarm = np.flatnonzero(scores)
    window_end = START_YEARS + MAX_TIME_TO_DETECTION
    ax_score.axvspan(START_YEARS, window_end, color="0.92", label="where a detection counts")
    ax_score.step(time, labels, where="post", color="tab:red", label="true label")
    ax_score.vlines(time[alarm], 0, scores[alarm], color="tab:blue")
    ax_score.plot(
        time[alarm], scores[alarm], "o", color="tab:blue", label="anomaly score (0 elsewhere)"
    )
    ax_score.set(xlabel="years", ylabel="score, label", xlim=(0, SERIES_YEARS))
    ax_score.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, fontsize=8, frameon=False)

    # AMOC curve and AUC-AMOC, as in vus_amoc without scales
    (false_alarms, years), (x, z) = amoc_curve(scores)
    ax_amoc.plot(x, z, color="tab:blue", label=f"{INTERPOLATION} curve")
    ax_amoc.plot(false_alarms, years, "o", color="black", ms=4, label="points of the thresholds")
    ax_amoc.set_xscale("symlog", linthresh=1)
    ax_amoc.set(
        xlabel="false alarms per 10 years (symlog)",
        ylabel="years to detection",
        ylim=(-0.2, MAX_TIME_TO_DETECTION + 0.2),
    )
    ax_amoc.set_title(f"AMOC curve: AUC-AMOC = {area_under_curve(x, z):.2f}")
    ax_amoc.legend(loc="upper right", fontsize=8)

    # Scaled AMOC curve and scaled AUC-AMOC, as in vus_amoc with scales=SCALES: with coin-flip,
    # the curve is also evaluated where scaled_curve evaluates it
    _, curve = amoc_curve(scores, extra_grid=false_alarm_scale.isf(np.linspace(0, 1, 1001)))
    x_scaled, z_scaled = scaled_curve(*curve, false_alarm_scale, years_scale)
    ax_scaled.plot(x_scaled, z_scaled, color="tab:blue", label=f"{INTERPOLATION} curve, scaled")
    ax_scaled.fill_between(x_scaled, z_scaled, color="tab:blue", alpha=0.15, lw=0)
    ax_scaled.plot(
        false_alarm_scale.sf(false_alarms),
        years_scale.sf(years),
        "o",
        color="black",
        ms=4,
        label="points of the thresholds, scaled",
    )
    ax_scaled.set(
        xlabel="false alarms per 10 years, 1 - CDF",
        ylabel="years to detection, 1 - CDF",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    ax_scaled.set_title(
        f"Scaled AMOC curve: scaled AUC-AMOC = {area_under_curve(x_scaled, z_scaled):.3f}"
    )
    ax_scaled.legend(loc="upper right", fontsize=8)
    fig.canvas.draw_idle()


text_box.on_submit(update)
update(INITIAL_ALARMS)
plt.show()
