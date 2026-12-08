import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import lognorm, truncnorm


def curve(point_fn, labels, scores, thresholds=None):
    """Points (x, y) of the one-threshold metric point_fn(labels, alarms) at every threshold, from
    the highest (no alarm) to the lowest (all alarm), with alarms = scores > threshold.

    thresholds: None = every distinct score, then -inf.
    """
    if thresholds is None:
        thresholds = np.r_[np.unique(scores), -np.inf]
    points = [point_fn(labels, (scores > t).astype(int)) for t in np.sort(thresholds)[::-1]]
    x, y = np.array(points, dtype=float).T
    return x, y


def area_under_curve(x, y):
    """Trapezoid area under the points (x, y), in the order given by curve."""
    return np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)


def scaled_curve(x, y, x_scale, y_scale=None, num=1001):
    """The curve through the points (x, y) in the space scaled by the survival functions
    (1 - cdf) of the scipy distributions x_scale and y_scale (None = y not scaled):
    x -> x_scale.sf(x), y -> y_scale.sf(y), smaller values getting higher scaled values.

    The curve is linear between its points in the original space, so it is evaluated at num
    points evenly spaced on the scaled x, in increasing order (x must be non-decreasing).
    """
    x_scaled = np.linspace(x_scale.sf(x[-1]), x_scale.sf(x[0]), num)
    y = np.interp(x_scale.isf(x_scaled), x, y)
    return x_scaled, (y if y_scale is None else y_scale.sf(y))


def cdf_scales(
    max_time_to_detection,
    time_cdf_std=0.2,  # [fraction of max_time_to_detection]
    false_rate_cdf_median=0.1,  # [false alarms/year]
    false_rate_cdf_shape=0.2,
    anm_mag_cdf_median=0.5,  # [unit/year]
    anm_mag_cdf_shape=0.6,
):
    """The CDFs of canari's SKF objective, as scipy distributions for scaled_curve:
    (false alarms per 10 years, anomaly magnitude, years to detection), with canari's defaults
    except the magnitude median: 0.5 unit/year (canari: 0.2).

    False alarms: lognorm with false_rate_cdf_median per year, i.e. 10 times it per 10 years.
    Years to detection: canari's normal CDF of the detection rate, on 1 - years /
    max_time_to_detection, truncated to [0, max_time_to_detection] so that its survival function
    is 1 at 0 years, 0.5 at max_time_to_detection / 2 and 0 at max_time_to_detection.
    """
    return (
        lognorm(false_rate_cdf_shape, scale=10 * false_rate_cdf_median),
        lognorm(anm_mag_cdf_shape, scale=anm_mag_cdf_median),
        truncnorm(
            -0.5 / time_cdf_std,
            0.5 / time_cdf_std,
            loc=max_time_to_detection / 2,
            scale=time_cdf_std * max_time_to_detection,
        ),
    )


def coin_flip_curve(
    windows,
    thresholds,
    false_alarms,
    years,
    num_points_per_year,
    max_time_to_detection,
    extra_grid=(),
):
    """This function interpret and output the amoc points at each false alarm integer,
    0, 1, 2, 3..., instead of the original real amoc points.

    extra_grid: false-alarm rates where the curve is also evaluated, e.g. a finer grid for
    scaled_curve.
    """
    step_j, step_r, step_years, group_j, group_m, group_years = [], [], [], [], [], []
    for window in windows:
        run_max = np.maximum.accumulate(window)
        record = np.flatnonzero((window == run_max) & (window > -np.inf))
        values, first, counts = np.unique(window[record], return_index=True, return_counts=True)
        j = len(thresholds) - 1 - np.searchsorted(thresholds[::-1], values)  # A's index
        a_first = np.searchsorted(run_max, values, "right")  # A's first alarm
        step_j.append(np.repeat(j, counts))
        step_r.append(np.arange(len(record)) - np.repeat(first, counts))
        step_years.append(record / num_points_per_year)
        group_j.append(j)
        group_m.append(counts)
        group_years.append(
            np.where(a_first < len(window), a_first / num_points_per_year, max_time_to_detection)
        )
    order = np.argsort(np.concatenate(step_j), kind="stable")
    step_j, step_r, step_years = (np.concatenate(v)[order] for v in (step_j, step_r, step_years))
    order = np.argsort(np.concatenate(group_j), kind="stable")
    group_j, group_m, group_years = (
        np.concatenate(v)[order] for v in (group_j, group_m, group_years)
    )

    # Coin-flip curve at every integer false-alarm rate, the extra grid, and the maximum
    extra_grid = np.asarray(extra_grid)
    grid = np.union1d(
        np.r_[np.arange(np.floor(false_alarms[-1]) + 1), false_alarms[-1]],
        extra_grid[(extra_grid >= 0) & (extra_grid < false_alarms[-1])],
    )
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
    return grid, coin_years / len(windows)


def anomaly_start_and_first_detection(labels, alarms, max_delay=np.inf):
    """Index of the anomaly start (first nonzero label) and of the first alarm at or after it, at
    most max_delay steps after it; None for what does not exist (no anomaly, or no such alarm)."""
    anomaly = np.flatnonzero(labels)
    if len(anomaly) == 0:
        return None, None
    start = anomaly[0]
    delays = np.flatnonzero(alarms[start:])
    return start, (start + delays[0] if len(delays) and delays[0] <= max_delay else None)


def events(labels):
    """Events [start, stop) of the runs of 1 in a 0/1 array, step i being the interval [i, i + 1):
    an array of shape (number of events, 2). Function intended for the F1 affiliation metric."""
    edges = np.diff(np.r_[0, np.asarray(labels) > 0, 0].astype(int))
    return np.c_[np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)]


def plot_vs_magnitude(values, ylabel, ylim=None, std=None):
    """The target values (+/- 1 std) against the magnitude."""
    mags, mean = np.array(list(values)), np.array(list(values.values()))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(mags, mean, "o-", color="tab:blue", label="mean" if std else None)
    if std:
        s = np.array([std[mag] for mag in values])
        ax.fill_between(
            mags, mean - s, mean + s, color="tab:blue", alpha=0.2, lw=0, label="± 1 std"
        )
    ax.set(xlabel="anomaly magnitude", ylabel=ylabel, ylim=ylim)
    ax.grid(lw=0.5, color="0.9")
    fig.tight_layout()
    plt.show()


def plot_surface(curves, y, xlabel, ylabel, zlabel, title, ax=None, color=None, log_x=True):
    """Surface through the curves [(x, z), ...], in a new figure that is shown, or on the 3-D
    axes ax. color: one color for the surface; None = the viridis gradient. log_x: x in log
    scale, log10(1 + x); False = linear."""
    to_x = (lambda x: np.log10(1 + x)) if log_x else np.asarray
    xs = [to_x(x) for x, _ in curves]
    grid = np.linspace(0, max(lx.max() for lx in xs), 100)  # more points: slower to rotate
    Z = []
    for lx, (_, z) in zip(xs, curves):
        lx_unique, last = np.unique(lx[::-1], return_index=True)
        Z.append(np.interp(grid, lx_unique, z[::-1][last]))
    X, Y = np.meshgrid(grid, y)
    show = ax is None
    if show:
        fig = plt.figure(figsize=(7, 5.5))
        ax = fig.add_subplot(projection="3d")
    style = {"cmap": "viridis"} if color is None else {"color": color, "alpha": 0.6}
    ax.plot_surface(X, Y, np.array(Z), rcount=len(y), ccount=len(grid), **style)
    if log_x:
        ticks = [t for t in (0, 1, 10, 100, 1000) if to_x(t) <= grid[-1]]
        ax.set_xticks(to_x(np.array(ticks)), ticks)
        xlabel = f"{xlabel} (log scale)"
    ax.set(xlabel=xlabel, ylabel=ylabel, zlabel=zlabel, title=title)
    if show:
        plt.show()


def amoc_figure():
    """Figure for vus_amoc: the axes of the AMOC surfaces and of the scaled surfaces (3-D, top),
    and the three axes of plot_scales (bottom). Returns (ax, scaled_ax, scale_axes)."""
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 6, height_ratios=[2.2, 1], hspace=0.25, wspace=0.6)
    ax = fig.add_subplot(grid[0, :3], projection="3d")
    scaled_ax = fig.add_subplot(grid[0, 3:], projection="3d")
    scale_axes = [fig.add_subplot(grid[1, 2 * i:2 * i + 2]) for i in range(3)]
    return ax, scaled_ax, scale_axes


def plot_scales(
    scales,
    axes,
    xlabels=("false alarms per 10 years", "anomaly magnitude", "years to detection"),
):
    """The survival function (1 - cdf) of each scipy distribution in scales, e.g. cdf_scales,
    on one of the axes, with its median."""
    for ax, scale, xlabel in zip(axes, scales, xlabels):
        x_max = scale.isf(0)  # upper bound of the support, else where 1 - cdf is 0.001
        x = np.linspace(0, x_max if np.isfinite(x_max) else scale.isf(1e-3), 200)
        ax.plot(x, scale.sf(x), color="k", lw=1.5)
        ax.plot(scale.median(), 0.5, "o", color="k")
        ax.annotate(f"median {scale.median():.3g}", (scale.median(), 0.5), xytext=(8, 0),
                    textcoords="offset points", va="center")
        ax.set(xlabel=xlabel, ylabel="1 - CDF", ylim=(0, 1.02))
        ax.grid(lw=0.5, color="0.9")


def plot_curve(x, y, xlabel, ylabel, title):
    """The curve through the points (x, y), with the area under it shaded."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(x, y, lw=1.5, color="tab:blue")
    ax.fill_between(x, y, lw=0, color="tab:blue", alpha=0.15)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.set_aspect("equal")
    ax.grid(lw=0.5, color="0.9")
    fig.tight_layout()
    plt.show()
