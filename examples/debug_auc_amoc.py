"""Debug AUC-AMOC on one dummy series: type the alarms of the anomaly score in the figure, then
see the score against the true labels and its AMOC curve with coin-flip interpolation.

The dummy series lasts SERIES_YEARS years; its labels are 0 before START_YEARS and 1 from then
on. Alarms are typed as (score, years before the anomaly start), e.g. (0.5, 1), (0.8, 6.3): a
score of 0.5 one year before the start and of 0.8 6.3 years before it. A negative number of
years puts the alarm after the start, e.g. (1, -3) is a detection 3 years late. Every other step
scores 0; an empty box means no alarm. Press Enter in the box to update the figure.

Usage:
    python -m examples.debug_auc_amoc
"""

import ast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import TextBox

from tsbenchmark.evaluation_metrics._utils import area_under_curve, coin_flip_curve
from tsbenchmark.utils import get_num_points_per_year

# Inputs
DATA_SAMPLING_FREQ = "weekly"
SERIES_YEARS = 18  # length of the dummy series
START_YEARS = 10  # anomaly start: labels 0 before, 1 from then on
MAX_TIME_TO_DETECTION = 5  # years, as in vus_amoc: a miss counts as this
INITIAL_ALARMS = "(0.5, 1), (0.8, 6.3)"  # (score, years before the start), ...

num_points_per_year = get_num_points_per_year(DATA_SAMPLING_FREQ)
length = SERIES_YEARS * num_points_per_year
start = START_YEARS * num_points_per_year
labels = (np.arange(length) >= start).astype(int)
time = np.arange(length) / num_points_per_year  # in years


def scores_of(text):
    """Anomaly score of the dummy series from the typed alarms: 0 except at each alarm."""
    scores = np.zeros(length)
    for score, years_before in ast.literal_eval(f"[{text}]"):
        step = start - round(years_before * num_points_per_year)
        if not 0 <= step < length:
            raise ValueError(f"an alarm {years_before} years before the start is off the series")
        scores[step] = score
    return scores


def amoc_curve(scores):
    """AMOC curve of the series, as in vus_amoc: the point of each threshold, then the
    coin-flip curve through them."""
    max_delay = int(MAX_TIME_TO_DETECTION * num_points_per_year)
    before_start = np.sort(scores[:start])
    window = scores[start:start + max_delay + 1]  # where a detection counts
    thresholds = np.unique(np.r_[-np.inf, before_start, window])[::-1]
    num_false_alarms = len(before_start) - np.searchsorted(before_start, thresholds, "right")
    false_alarms = num_false_alarms / len(before_start) * 10 * num_points_per_year
    delay = np.searchsorted(np.maximum.accumulate(window), thresholds, "right")
    years = np.where(delay < len(window), delay / num_points_per_year, MAX_TIME_TO_DETECTION)
    coin_flip = coin_flip_curve(
        [window], thresholds, false_alarms, years, num_points_per_year, MAX_TIME_TO_DETECTION
    )
    return (false_alarms, years), coin_flip


fig = plt.figure(figsize=(9, 7.5))
ax_score = fig.add_axes([0.09, 0.62, 0.86, 0.32])
ax_amoc = fig.add_axes([0.09, 0.17, 0.86, 0.34])
text_box = TextBox(
    fig.add_axes([0.42, 0.04, 0.53, 0.05]),
    "Alarms (score, years before start) ",
    initial=INITIAL_ALARMS,
)


def update(text):
    """Redraw the score and its AMOC curve for the typed alarms."""
    ax_score.clear()
    ax_amoc.clear()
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

    (false_alarms, years), (grid, coin_years) = amoc_curve(scores)
    ax_amoc.plot(grid, coin_years, color="tab:blue", label="coin-flip curve")
    ax_amoc.plot(false_alarms, years, "o", color="black", ms=4, label="points of the thresholds")
    ax_amoc.set_xscale("symlog", linthresh=1)
    ax_amoc.set(
        xlabel="false alarms per 10 years (symlog)",
        ylabel="years to detection",
        ylim=(-0.2, MAX_TIME_TO_DETECTION + 0.2),
    )
    ax_amoc.set_title(f"AMOC curve: AUC-AMOC = {area_under_curve(grid, coin_years):.2f}")
    ax_amoc.legend(loc="upper right", fontsize=8)
    fig.canvas.draw_idle()


text_box.on_submit(update)
update(INITIAL_ALARMS)
plt.show()
