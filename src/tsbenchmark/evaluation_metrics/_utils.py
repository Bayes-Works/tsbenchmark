import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba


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


def area_under_curve(x, y, x_max=None):
    """Trapezoid area under the points (x, y), in the order given by curve.

    x_max: the area where x <= x_max only, the curve being cut at x_max by linear interpolation
    (x must be non-decreasing).
    """
    if x_max is not None and x_max < x[-1]:
        keep = x <= x_max
        x, y = np.r_[x[keep], x_max], np.r_[y[keep], np.interp(x_max, x, y)]
    return np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)


def coin_flip_curve(
    windows, thresholds, false_alarms, years, num_points_per_year, max_time_to_detection
):
    """AMOC curve read at every integer false-alarm rate b, and the maximum, by coin flip between
    the neighbouring thresholds A > B around b (FA_A <= b < FA_B): the coin-flip detector alarms
    where the score exceeds A and, w.p. w = (b - FA_A) / (FA_B - FA_A) at each step, where it
    equals A. Its false alarms are b in expectation; its mean years to detection is exact.

    windows: the scores of each window where a detection counts (NaN as -inf). thresholds: every
    distinct score then -inf, decreasing. false_alarms: their false alarms per 10 years. years:
    their years to detection summed over the windows, a miss counting max_time_to_detection.
    Returns (grid, mean years to detection of the coin-flip detector at each rate of grid).
    """
    # Steps that can change a window's delay under the coin flip between thresholds[j] = A
    # and the next one: the steps equal to A before A's first alarm, i.e. those equal to
    # their running max. The r-th of the m such steps is the first alarm w.p. w (1 - w)^r,
    # and A's first alarm counts w.p. (1 - w)^m.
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


def plot_surface(curves, y, xlabel, ylabel, zlabel, title, ax=None, color=None, x_max=None):
    """Surface through the curves [(x, z), ...], in a new figure that is shown, or on the 3-D
    axes ax. color: one color for the surface; None = the viridis gradient. x_max: the surface
    where x > x_max is drawn in gray."""
    log_x = [np.log10(1 + x) for x, _ in curves]
    grid = np.linspace(0, max(lx.max() for lx in log_x), 300)
    if x_max is not None and np.log10(1 + x_max) < grid[-1]:  # the gray part starts on the grid
        grid = np.unique(np.r_[grid, np.log10(1 + x_max)])
    Z = []
    for lx, (_, z) in zip(log_x, curves):
        lx_unique, last = np.unique(lx[::-1], return_index=True)
        Z.append(np.interp(grid, lx_unique, z[::-1][last]))
    X, Y = np.meshgrid(grid, y)
    show = ax is None
    if show:
        fig = plt.figure(figsize=(7, 5.5))
        ax = fig.add_subplot(projection="3d")
    Z = np.array(Z)
    if x_max is None:
        style = {"cmap": "viridis"} if color is None else {"color": color, "alpha": 0.6}
    else:  # one color per face, gray beyond x_max
        if color is None:
            colors = plt.cm.viridis(plt.Normalize()(Z))
        else:
            colors = np.tile(to_rgba(color, 0.6), Z.shape + (1,))
        colors[X >= np.log10(1 + x_max)] = to_rgba("0.6", 0.6)
        style = {"facecolors": colors, "linewidth": 0}  # no edges: they would darken the faces
    ax.plot_surface(X, Y, Z, rcount=len(y), ccount=len(grid), **style)
    ticks = [t for t in (0, 1, 10, 100, 1000) if np.log10(1 + t) <= grid[-1]]
    ax.set_xticks(np.log10(1 + np.array(ticks)), ticks)
    ax.set(xlabel=f"{xlabel} (log scale)", ylabel=ylabel, zlabel=zlabel, title=title)
    if show:
        plt.show()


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
