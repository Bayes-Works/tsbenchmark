"""Regime x Online metrics, over a set of test series: false_alarm_rate, repeated_alarm_rate, 
time_to_detection, detection_probability, vus_amoc."""

import matplotlib.pyplot as plt
import numpy as np

from tsbenchmark.evaluation_metrics._utils import (
    amoc_figure,
    anomaly_start_and_first_detection,
    area_under_curve,
    cdf_scales,
    coin_flip_curve,
    plot_scales,
    plot_surface,
    plot_vs_magnitude,
    scaled_curve,
)
from tsbenchmark.utils import get_num_points_per_year


def time_to_detection(
    anm_labels_test,
    anm_labels_pred,
    anm_mags,
    data_sampling_freq,
    max_time_to_detection=5,
    plot=False,
):
    """Years from the anomaly start to its detection."""
    num_points_per_year = get_num_points_per_year(data_sampling_freq)
    max_delay = max_time_to_detection * num_points_per_year
    anm_mags = np.asarray(anm_mags)
    years, years_std = {}, {}
    for mag in np.unique(anm_mags):
        delays = []
        for i in np.flatnonzero(anm_mags == mag):
            start, first_detection = anomaly_start_and_first_detection(
                anm_labels_test[i], anm_labels_pred[i], max_delay
            )
            if first_detection is not None:
                delays.append(first_detection - start)
        years[float(mag)] = float(np.mean(delays)) / num_points_per_year if delays else np.nan
        years_std[float(mag)] = float(np.std(delays)) / num_points_per_year if delays else np.nan
    if plot:
        plot_vs_magnitude(years, "time to detection (years)", ylim=(0, None), std=years_std)
    return years


def detection_probability(
    anm_labels_test,
    anm_labels_pred,
    anm_mags,
    data_sampling_freq,
    max_time_to_detection=5,
    plot=False,
):
    """Proportion of the series where the anomaly is detected."""
    max_delay = max_time_to_detection * get_num_points_per_year(data_sampling_freq)
    anm_mags = np.asarray(anm_mags)
    probabilities = {}
    for mag in np.unique(anm_mags):
        detected = []
        for i in np.flatnonzero(anm_mags == mag):
            start, first_detection = anomaly_start_and_first_detection(
                anm_labels_test[i], anm_labels_pred[i], max_delay
            )
            if start is not None:
                detected.append(first_detection is not None)
        probabilities[float(mag)] = float(np.mean(detected)) if detected else np.nan
    if plot:
        plot_vs_magnitude(probabilities, "detection probability", ylim=(0, 1.05))
    return probabilities


def false_alarm_rate(anm_labels_test, anm_labels_pred, data_sampling_freq):
    """False alarms per 10 years: alarms before the anomaly start / test time before it."""
    num_false_alarms, num_steps = 0, 0
    for labels, alarms in zip(anm_labels_test, anm_labels_pred):
        start, _ = anomaly_start_and_first_detection(labels, alarms)
        end = len(labels) if start is None else start
        num_false_alarms += np.sum(alarms[:end])
        num_steps += end
    if num_steps == 0:
        return np.nan
    return num_false_alarms / num_steps * 10 * get_num_points_per_year(data_sampling_freq)


def repeated_alarm_rate(
    anm_labels_test, anm_labels_pred, data_sampling_freq, max_time_to_detection=5
):
    """Repeated alarms per 10 years: alarms after the detection / time from the detection to the end."""
    num_points_per_year = get_num_points_per_year(data_sampling_freq)
    max_delay = max_time_to_detection * num_points_per_year
    num_repeated_alarms, num_steps = 0, 0
    for labels, alarms in zip(anm_labels_test, anm_labels_pred):
        _, first_detection = anomaly_start_and_first_detection(labels, alarms, max_delay)
        if first_detection is not None:
            num_repeated_alarms += np.sum(alarms[first_detection + 1:])
            num_steps += len(alarms) - 1 - first_detection
    if num_steps == 0:
        return np.nan
    return num_repeated_alarms / num_steps * 10 * num_points_per_year


def vus_amoc(
    anm_labels_test,
    anm_scores_pred,
    anm_mags,
    data_sampling_freq,
    max_time_to_detection=5,
    interpolation="line",
    scales=None,
    plot=False,
    ax=None,
    scaled_ax=None,
    color=None,
):
    """Scaled VUS-AMOC: volume under the AMOC surface, the mean years to detection over the false
    alarms per 10 years and the anomaly magnitude, in the space where each axis is scaled to
    [0, 1] by the survival function (1 - cdf) of its distribution in scales, as in scaled_curve;
    higher is better. A miss counts as max_time_to_detection (finite), so a detector that misses
    anomalies gets close to 0; the detection probability is not reported separately.

    anm_mags: the magnitude of each series, one AMOC curve per distinct value. Each curve sweeps
    the threshold over every distinct score from no alarm to an alarm at every scored step.

    scales: the scipy distributions (false alarms per 10 years, anomaly magnitude, years to
    detection); None = cdf_scales(max_time_to_detection), the CDFs of canari's SKF objective.

    plot: draw the AMOC surface, where the years to detection are read, and the scaled surface,
    in a new figure (amoc_figure, with the scales below them) or on the 3-D axes ax and scaled_ax
    (e.g. to compare detectors in one plot; scaled_ax None = no scaled surface), in one color or,
    if color is None, the viridis gradient.

    Returns the scaled VUS-AMOC.

    Limitations:
    - the scores must not depend on the threshold.
    - the score is conditional on the maximum detection time set by users
    - the score is conditional on the data sampling frequency
    - with "coin-flip", the points between thresholds are reached in expectation by a randomised
      detector, not by any single threshold.
    """
    num_points_per_year = get_num_points_per_year(data_sampling_freq)
    max_delay = int(max_time_to_detection * num_points_per_year)
    anm_mags = np.asarray(anm_mags)
    mags = np.unique(anm_mags)
    false_alarm_scale, mag_scale, years_scale = scales or cdf_scales(max_time_to_detection)
    curves = []
    for mag in mags:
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
        if interpolation == "line":
            curves.append((false_alarms, years / len(windows)))
        else:
            curves.append(
                coin_flip_curve(
                    windows,
                    thresholds,
                    false_alarms,
                    years,
                    num_points_per_year,
                    max_time_to_detection,
                    # also at the points where scaled_curve evaluates the curve
                    extra_grid=false_alarm_scale.isf(np.linspace(0, 1, 1001)),
                )
            )
    scaled_curves = [scaled_curve(x, z, false_alarm_scale, years_scale) for x, z in curves]
    scaled_areas = np.array([area_under_curve(x, z) for x, z in scaled_curves])
    scaled_vus = area_under_curve(*scaled_curve(mags, scaled_areas, mag_scale))
    if plot:
        show = ax is None
        if show:
            ax, scaled_ax, scale_axes = amoc_figure()
            plot_scales((false_alarm_scale, mag_scale, years_scale), scale_axes)
        plot_surface(
            curves,
            mags,
            "false alarms per 10 years",
            "anomaly magnitude",
            "years to detection",
            "AMOC surface",
            ax=ax,
            color=color,
        )
        if scaled_ax is not None:
            plot_surface(
                scaled_curves,
                mag_scale.sf(mags),
                "false alarms per 10 years, 1 - CDF",
                "anomaly magnitude, 1 - CDF",
                "years to detection, 1 - CDF",
                f"scaled VUS-AMOC = {scaled_vus:.3f}",
                ax=scaled_ax,
                color=color,
                log_x=False,
            )
        if show:
            plt.show()
    return scaled_vus
