"""Causal GEIS processing, Gaussian kernel regression and online estimation."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist


def load_data(path: Path):
    """Read complete scans and reference times selected at 30 min intervals."""
    with np.load(path, allow_pickle=False) as a:
        frame = pd.DataFrame({
            "scan_id": a["scan_id"], "time_h": a["time_h"],
            "q": a["charge_mAh_cm2"], "dp": a["pore_reference_um"],
        })
        z = a["impedance"]
        spectral = np.c_[np.log1p(np.linalg.norm(z, axis=2)),
                          np.arctan2(z[:, :, 1], z[:, :, 0])]
        grid = pd.DataFrame({
            "scan_id": a["scan_id"][a["evaluation_index"]],
            "time_h": a["evaluation_time_h"],
            "q": a["evaluation_charge_mAh_cm2"],
            "dp": a["evaluation_reference_um"],
        })
    assert np.isfinite(spectral).all()
    assert (np.diff(frame.time_h) > 0).all()
    return frame, spectral, grid


def indices(frame, scan_ids):
    out = pd.Index(frame.scan_id).get_indexer(scan_ids)
    assert (out >= 0).all(), "Requested scan is absent."
    return out


def local_linear(x, time_min, window):
    """Fit a line to each trailing window and return its endpoint value."""
    x = np.ascontiguousarray(x)
    out = np.empty_like(x)
    starts = np.searchsorted(time_min, time_min - window, side="left")
    for i, start in enumerate(starts):
        u = time_min[start:i + 1] - time_min[i]
        if len(u) < 2:
            out[i] = x[i]
            continue
        centered = u - u.mean()
        weights = 1 / len(u) - u.mean() * centered / np.sum(centered ** 2)
        out[i] = np.einsum("n,nj->j", weights, x[start:i + 1], optimize=False)
    return out


def filtered_history(x, time_min, scale=5.):
    """Causal local-linear-trend Kalman filter, with a shared channel gain."""
    level, trend = np.empty_like(x), np.zeros_like(x)
    level[0] = x[0]
    p00, p01, p11 = 1., 0., scale ** -2
    process = scale ** -3
    for i in range(1, len(x)):
        dt = time_min[i] - time_min[i - 1]
        a = p00 + 2 * dt * p01 + dt * dt * p11 + process * dt ** 3 / 3
        b = p01 + dt * p11 + process * dt * dt / 2
        c = p11 + process * dt
        k0, k1 = a / (a + 1), b / (a + 1)
        predicted = level[i - 1] + dt * trend[i - 1]
        residual = x[i] - predicted
        level[i] = predicted + k0 * residual
        trend[i] = trend[i - 1] + k1 * residual
        p00, p01, p11 = a / (a + 1), b / (a + 1), c - b * b / (a + 1)
    return np.c_[level, trend]


def features(frame, spectral, anchor_scan, window=15.):
    time_min = frame.time_h.to_numpy() * 60
    history = np.c_[frame.q, np.log1p(frame.q)]
    anchor = indices(frame, [anchor_scan])[0]
    electrical = local_linear(spectral, time_min, window)
    electrical -= electrical[anchor].copy()
    filtered = filtered_history(history, time_min)
    filtered -= filtered[anchor].copy()
    # Feature order: filtered levels, trends, Q, log(1+Q).
    enriched = np.c_[filtered, history]
    return history, electrical, enriched


def rate_labels(frame):
    """Equivalent pore-thickness change per unit charge over the preceding two hours."""
    time, charge, physical = (frame[c].to_numpy() for c in ("time_h", "q", "dp"))
    previous = np.searchsorted(time, time - 2, side="right") - 1
    missing = np.r_[0, np.cumsum(~np.isfinite(physical))]
    end, rate = [], []
    for i, j in enumerate(previous):
        if j < 0 or time[i] - time[j] > 2 + 2 / 60:
            continue
        if missing[i + 1] != missing[j] or charge[i] - charge[j] <= 1e-12:
            continue
        end.append(i)
        rate.append((physical[i] - physical[j]) / (charge[i] - charge[j]))
    return np.asarray(end), np.asarray(rate)


class KernelRegressor:
    """Gaussian kernel ridge regression with one or two input groups."""

    def __init__(self, groups, rate):
        self.groups = []
        for x in groups:
            center, scale = x.mean(0), x.std(0)
            scale[scale <= 1e-12] = 1
            standardized = (x - center) / scale
            distances = pdist(standardized)
            width = float(np.median(distances[distances > 1e-12]))
            kernel = np.exp(-cdist(standardized, standardized, "sqeuclidean")
                            / (2 * width ** 2))
            self.groups.append((center, scale, standardized, width, kernel))
        self.rate_mean = rate.mean()
        self.centered_rate = rate - self.rate_mean

    def fit(self, alpha, weight=0.):
        self.weight = weight
        kernel = self.groups[0][-1]
        if len(self.groups) == 2:
            kernel = (kernel + weight * self.groups[1][-1]) / (1 + weight)
        kernel = np.array(kernel, order="F", copy=True)
        n = len(self.centered_rate)
        kernel.flat[::n + 1] += n * alpha
        self.coefficients = cho_solve(
            cho_factor(kernel, lower=True, overwrite_a=True), self.centered_rate)
        return self

    def predict(self, groups):
        prediction = np.empty(len(groups[0]))
        for start in range(0, len(prediction), 512):
            parts = []
            for x, (center, scale, source, width, _) in zip(groups, self.groups):
                z = (x[start:start + 512] - center) / scale
                parts.append(np.exp(-cdist(z, source, "sqeuclidean") / (2 * width ** 2)))
            kernel = parts[0] if len(parts) == 1 else (
                parts[0] + self.weight * parts[1]) / (1 + self.weight)
            prediction[start:start + 512] = self.rate_mean + np.einsum(
                "ij,j->i", kernel, self.coefficients, optimize=False)
        return prediction


def initial_rate(grid):
    early = grid[np.isfinite(grid.dp) & (grid.q <= .6)]
    return float(np.dot(early.q, early.dp) / np.dot(early.q, early.q))


def observation_schedule(grid, count, seed, uniform=False):
    """Include the initial reference and use the next valid time for each request."""
    time = grid.time_h.to_numpy()
    edges = np.linspace(time[0], np.ceil(time[-1] / .5) * .5, count + 1)
    fractions = (np.full(count, .5) if uniform else
                 np.random.default_rng(seed).uniform(.15, .75, count))
    requested = edges[:-1] + fractions * np.diff(edges)
    requested[0] = time[0]
    selected, j = [], 0
    valid = np.isfinite(grid.dp.to_numpy())
    for i in range(len(grid) - 1):
        if j < count and time[i] >= requested[j] and valid[i]:
            selected.append(i)
            j += 1
    assert len(selected) == count, "Insufficient valid reference times."
    return np.asarray(selected), requested


def estimate(frame, response, observations, starting_rate, gain=1.):
    """Accumulate thickness over charge; apply physical corrections after prediction."""
    q, physical = frame.q.to_numpy(), frame.dp.to_numpy()
    selected = set(observations)
    state, bias, last = starting_rate * q[0], 0., None
    prediction = np.empty(len(q))
    for i in range(len(q)):
        if i:
            rate = starting_rate + response[i] - response[0] + bias
            state += (q[i] - q[i - 1]) * rate
        prediction[i] = state
        if i in selected:
            assert np.isfinite(physical[i])
            if last is not None:
                bias += gain * (physical[i] - state) / (q[i] - q[last])
            state, last = physical[i], i
    return prediction


def extrapolate(frame, observations, starting_rate):
    q, physical = frame.q.to_numpy(), frame.dp.to_numpy()
    prior = starting_rate * q
    selected, revealed, prediction = set(observations), [], []
    for i in range(len(q)):
        if not revealed:
            value = prior[i]
        elif len(revealed) == 1:
            j = revealed[-1]
            value = physical[j] + prior[i] - prior[j]
        else:
            use = revealed[-2:]
            x = q[use] - q[use[-1]]
            slope = np.linalg.lstsq(np.c_[np.ones(len(x)), x], physical[use], rcond=None)[0][1]
            value = physical[use[-1]] + slope * (q[i] - q[use[-1]])
        prediction.append(value)
        if i in selected:
            revealed.append(i)
    return np.asarray(prediction)


def errors(reference, prediction):
    assert np.isfinite(prediction).all(), "Non-finite prediction."
    valid = np.isfinite(reference)
    error = prediction[valid] - np.asarray(reference)[valid]
    return {"n": int(valid.sum()), "mae_um": float(np.mean(abs(error))),
            "rmse_um": float(np.sqrt(np.mean(error ** 2)))}
