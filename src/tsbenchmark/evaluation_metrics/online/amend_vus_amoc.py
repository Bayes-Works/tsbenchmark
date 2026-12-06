"""VUS-AMOC on AMOC curves amended by coin-flip interpolation (Davis & Goadrich, 2006)."""

import numpy as np

from tsbenchmark.evaluation_metrics._utils import area_under_curve, plot_surface
from tsbenchmark.utils import get_num_points_per_year


def amend_vus_amoc(
    anm_labels_test,
    anm_scores_pred,
    anm_mags,
    data_sampling_freq,
    max_time_to_detection=5,
    max_false_alarms=None,
    plot=False,
    ax=None,
    color=None,
):
    """VUS-AMOC as in vus_amoc, on AMOC curves read at every integer false-alarm rate b (per 10
    years, from 0 to alarms at every step) by coin flip between neighbouring thresholds.

    Coin flip: let A > B be the neighbouring thresholds whose false alarms per 10 years surround
    b, FA_A <= b < FA_B. The coin-flip detector alarms where the score exceeds A and, with
    probability w = (b - FA_A) / (FA_B - FA_A) at each step, where it equals A (the steps where B
    alarms and A does not). Its false alarms are b in expectation, and its mean years to
    detection is computed exactly: it is not linear in w, since only the first alarm in each
    window counts. At w = 0 it is A's point, so the reachable points on the grid are kept.

    Arguments and returned values as in vus_amoc.

    Limitations:
    - the scores must not depend on the threshold.
    - the coin-flip points are reached in expectation by a randomised detector, not by any
      single threshold.
    """
    num_points_per_year = get_num_points_per_year(data_sampling_freq)
    max_delay = int(max_time_to_detection * num_points_per_year)
    anm_mags = np.asarray(anm_mags)
    mags = np.unique(anm_mags)
    curves = []
    for mag in mags:
        # AMOC curve of the thresholds, as in vus_amoc (years: sum over the windows)
        before_start, windows = [], []
        for i in np.flatnonzero(anm_mags == mag):
            scores = np.where(np.isnan(anm_scores_pred[i]), -np.inf, anm_scores_pred[i])
            start = np.flatnonzero(anm_labels_test[i])[0]
            before_start.append(scores[:start])
            windows.append(scores[start:start + max_delay + 1])  # where a detection counts
        before_start = np.sort(np.concatenate(before_start))
        thresholds = np.unique(np.concatenate([[-np.inf], before_start, *windows]))[::-1]
        num_false_alarms = len(before_start) - np.searchsorted(before_start, thresholds, "right")
        false_alarms = num_false_alarms / len(before_start) * 10 * num_points_per_year
        years = np.zeros(len(thresholds))
        for window in windows:  # first step whose running max exceeds the threshold
            delay = np.searchsorted(np.maximum.accumulate(window), thresholds, "right")
            years += np.where(
                delay < len(window), delay / num_points_per_year, max_time_to_detection
            )

        # Steps that can change a window's delay under the coin flip between thresholds[j] = A
        # and the next one: the steps equal to A before A's first alarm, i.e. those equal to
        # their running max. The r-th of the m such steps is the first alarm w.p. w (1 - w)^r,
        # and A's first alarm counts w.p. (1 - w)^m.
        step_j, step_r, step_years, group_j, group_m, group_years = [], [], [], [], [], []
        for window in windows:
            run_max = np.maximum.accumulate(window)
            record = np.flatnonzero((window == run_max) & (window > -np.inf))
            values, first, counts = np.unique(
                window[record], return_index=True, return_counts=True
            )
            j = len(thresholds) - 1 - np.searchsorted(thresholds[::-1], values)  # A's index
            a_first = np.searchsorted(run_max, values, "right")  # A's first alarm
            step_j.append(np.repeat(j, counts))
            step_r.append(np.arange(len(record)) - np.repeat(first, counts))
            step_years.append(record / num_points_per_year)
            group_j.append(j)
            group_m.append(counts)
            group_years.append(
                np.where(
                    a_first < len(window), a_first / num_points_per_year, max_time_to_detection
                )
            )
        order = np.argsort(np.concatenate(step_j), kind="stable")
        step_j, step_r, step_years = (
            np.concatenate(v)[order] for v in (step_j, step_r, step_years)
        )
        order = np.argsort(np.concatenate(group_j), kind="stable")
        group_j, group_m, group_years = (
            np.concatenate(v)[order] for v in (group_j, group_m, group_years)
        )

        # Coin-flip curve at every integer false-alarm rate, and the maximum
        grid = np.union1d(np.arange(np.floor(false_alarms[-1]) + 1), false_alarms[-1])
        coin_years = np.empty(len(grid))
        for g, b in enumerate(grid):
            j = np.searchsorted(false_alarms, b, "right") - 1  # A: last threshold within b
            if j == len(thresholds) - 1:
                coin_years[g] = years[j]
                continue
            w = (b - false_alarms[j]) / (false_alarms[j + 1] - false_alarms[j])
            lo, hi = np.searchsorted(step_j, [j, j + 1])  # steps and groups of A
            glo, ghi = np.searchsorted(group_j, [j, j + 1])
            coin_years[g] = (
                years[j]
                + np.sum(w * (1 - w) ** step_r[lo:hi] * step_years[lo:hi])
                + np.sum(((1 - w) ** group_m[glo:ghi] - 1) * group_years[glo:ghi])
            )
        curves.append((grid, coin_years / len(windows)))

    vus = area_under_curve(mags, np.array([area_under_curve(x, z) for x, z in curves]))
    title = f"VUS-AMOC = {vus:.3f}"
    if max_false_alarms is not None:
        areas = [area_under_curve(x, z, x_max=max_false_alarms) for x, z in curves]
        vus_max = area_under_curve(mags, np.array(areas))
        title += f", VUS-AMOC-{max_false_alarms:g} = {vus_max:.3f}"
    if plot:
        plot_surface(
            curves,
            mags,
            "false alarms per 10 years",
            "anomaly magnitude",
            "years to detection",
            title,
            ax=ax,
            color=color,
            x_max=max_false_alarms,
        )
    return vus if max_false_alarms is None else (vus, vus_max)
