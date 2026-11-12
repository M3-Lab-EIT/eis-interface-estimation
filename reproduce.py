"""Train on Li200 and evaluate equivalent pore-thickness estimates on Li100."""

import sys

if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise SystemExit("Use a Python 3.11–3.13 interpreter and install requirements.txt.")

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import (KernelRegressor, errors, estimate, extrapolate, features,
                   indices, initial_rate, load_data, observation_schedule, rate_labels)

ROOT = Path(__file__).resolve().parent
HISTORY = "History-only regression"
EIS = "EIS-only regression"
LINEAR = "Linear extrapolation"
FUSION = "EIS-history fusion"
METHODS = (HISTORY, LINEAR, EIS, FUSION)
COUNTS = (2, 4, 6, 8, 12, 16, 24, 32)


def select_parameters(source, spectral, grid):
    """Forward validation on Li200; Li100 is loaded only after selection."""
    history, eis15, enriched = features(source, spectral, grid.scan_id.iloc[0], 15)
    designs = {
        (HISTORY, 0): [history],
        (EIS, 15): [eis15],
        (FUSION, 15): [enriched, eis15],
    }
    rows = []
    for fold, (cut, stop) in enumerate(((64, 117), (107, 160), (149, 214))):
        train_mask = (source.time_h <= grid.time_h.iloc[cut - 1] + 1e-9).to_numpy()
        val_mask = ((source.time_h >= grid.time_h.iloc[cut] - 1e-9) &
                    (source.time_h <= grid.time_h.iloc[stop - 1] + 1e-9)).to_numpy()
        train = source[train_mask].reset_index(drop=True)
        val = source[val_mask].reset_index(drop=True)
        reference = grid.iloc[cut:stop].reset_index(drop=True)
        score_at = indices(val, reference.scan_id)
        end, labels = rate_labels(train)
        starting_rate = initial_rate(grid.iloc[:cut])
        plans = []
        for count in (4, 8, 16):
            for uniform, seed in ((True, 0), (False, 17)):
                positions, _ = observation_schedule(reference, count, seed, uniform)
                plans.append(indices(val, reference.scan_id.iloc[positions]))
        for (name, window), groups in designs.items():
            regressor = KernelRegressor([x[train_mask][end] for x in groups], labels)
            weights = (0., .1, .3, 1.) if name == FUSION else (0.,)
            gains = (1.,) if name in (HISTORY, EIS) else (.25, 1.)
            for weight in weights:
                for alpha in (.001, .1):
                    regressor.fit(alpha, weight)
                    response = regressor.predict([x[val_mask] for x in groups])
                    for gain in gains:
                        for observations in plans:
                            p = estimate(val, response, observations, starting_rate, gain)
                            rows.append(dict(model=name, window_min=window, alpha=alpha,
                                             weight=weight, gain=gain, fold=fold,
                                             mae_um=errors(reference.dp, p[score_at])["mae_um"]))
            del regressor
            gc.collect()
        print(f"Completed Li200 validation fold {fold + 1}/3.", flush=True)
    columns = ["model", "window_min", "alpha", "weight", "gain"]
    ranking = pd.DataFrame(rows).groupby(columns, as_index=False).agg(
        validation_mae_um=("mae_um", "mean"))
    ranking = ranking.sort_values(["validation_mae_um", "window_min", "weight", "alpha", "gain"])
    choices = {name: ranking[ranking.model == name].iloc[0].to_dict()
               for name in (HISTORY, EIS, FUSION)}
    return choices


def check_causality(target, response, observations, starting_rate, gain):
    original = estimate(target, response, observations, starting_rate, gain)
    changed = target.copy()
    changed.loc[~np.isin(np.arange(len(changed)), observations), "dp"] = 12345.
    assert np.array_equal(original, estimate(changed, response, observations, starting_rate, gain))
    current = observations[3]
    changed = target.copy()
    changed.loc[current:, "dp"] += 123.
    assert np.array_equal(original[:current + 1],
                          estimate(changed, response, observations, starting_rate, gain)[:current + 1])


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    expected = json.loads((ROOT / "reference.json").read_text())
    assert set(expected["mean_mae_16_um"]) == set(METHODS)
    assert set(expected["mean_mae_by_count_um"]) == set(METHODS)
    for name, digest in expected["input_sha256"].items():
        actual = hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest()
        assert actual == digest, f"Input checksum differs: {name}"

    source, spectral, source_grid = load_data(ROOT / "data/li200.npz")
    choices = select_parameters(source, spectral, source_grid)
    # Check selected hyperparameters against the reference configuration.
    for name, choice in choices.items():
        assert choice["alpha"] == .001 and choice["gain"] == 1.
        if name != HISTORY:
            assert choice["window_min"] == 15
    assert choices[FUSION]["weight"] == .1
    print("Selected parameters on Li200. Training final regressions.", flush=True)

    target_full, target_spectral, grid = load_data(ROOT / "data/li100.npz")
    sh, se, sr = features(source, spectral, source_grid.scan_id.iloc[0])
    th, te, tr = features(target_full, target_spectral, grid.scan_id.iloc[0])
    mask = ((target_full.time_h >= grid.time_h.iloc[0] - 1e-9) &
            (target_full.time_h <= grid.time_h.iloc[-1] + 1e-9)).to_numpy()
    target = target_full[mask].reset_index(drop=True)
    score_at = indices(target, grid.scan_id)
    assert np.nanmax(abs(target.dp.iloc[score_at].to_numpy() - grid.dp.to_numpy())) < 1e-8
    end, labels = rate_labels(source)
    starting_rate = initial_rate(source_grid)
    assert len(end) == 5423 and len(target) == 13394 and np.isfinite(grid.dp).sum() == 499

    short = features(source.iloc[:500], spectral[:500], source_grid.scan_id.iloc[0])
    assert all(np.array_equal(full[:500], prefix) for full, prefix in zip((sh, se, sr), short))
    assert se.shape[1] == te.shape[1] == 36
    designs = {
        HISTORY: ([sh], [th[mask]]),
        EIS: ([se], [te[mask]]),
        FUSION: ([sr, se], [tr[mask], te[mask]]),
    }
    responses = {}
    for name, (train_groups, target_groups) in designs.items():
        c = choices[name]
        model = KernelRegressor([x[end] for x in train_groups], labels).fit(c["alpha"], c["weight"])
        responses[name] = model.predict(target_groups)
        del model
        gc.collect()
        print(f"Trained {name} on {len(end):,} Li200 rate labels.", flush=True)

    records, schedules = [], []
    for count in COUNTS:
        for seed in range(10):
            positions, requested = observation_schedule(grid, count, seed)
            observed = indices(target, grid.scan_id.iloc[positions])
            for number, (position, requested_time) in enumerate(zip(positions, requested), 1):
                schedules.append(dict(observation_count=count, schedule=seed, observation=number,
                                      scan_id=int(grid.scan_id.iloc[position]),
                                      requested_time_h=requested_time,
                                      actual_time_h=grid.time_h.iloc[position]))
            for name in METHODS:
                prediction = (extrapolate(target, observed, starting_rate) if name == LINEAR else
                              estimate(target, responses[name], observed, starting_rate, choices[name]["gain"]))
                records.append(dict(model=name, observation_count=count, schedule=seed,
                                    **errors(grid.dp, prediction[score_at])))
                if count == 16 and seed == 0:
                    if name != LINEAR:
                        check_causality(target, responses[name], observed, starting_rate, choices[name]["gain"])
                    if name == EIS:
                        pd.DataFrame(dict(scan_id=grid.scan_id, time_h=grid.time_h,
                                          charge_mAh_cm2=grid.q, reference_um=grid.dp,
                                          prediction_um=prediction[score_at])).to_csv(
                                              output / "trajectory.csv", index=False)
        print(f"Evaluated {count} physical observations across ten schedules.", flush=True)

    results = pd.DataFrame(records)
    assert len(results) == len(COUNTS) * 10 * len(METHODS)
    comparison = results[results.observation_count == 16]
    comparison.to_csv(output / "comparison.csv", index=False)
    results.to_csv(output / "observation_counts.csv", index=False)
    pd.DataFrame(schedules).to_csv(output / "observation_schedules.csv", index=False)
    means = comparison.groupby("model").mae_um.mean().to_dict()
    counts = results.groupby(
        ["model", "observation_count"], as_index=False).agg(
            mean_mae_um=("mae_um", "mean"), min_mae_um=("mae_um", "min"), max_mae_um=("mae_um", "max"))
    differences = [abs(means[name] - value) for name, value in expected["mean_mae_16_um"].items()]
    for name in METHODS:
        for _, row in counts[counts.model == name].iterrows():
            count = str(int(row.observation_count))
            differences.append(abs(row.mean_mae_um - expected["mean_mae_by_count_um"][name][count]))
    maximum_difference = float(max(differences))
    assert maximum_difference < 1e-8, f"Results differ by {maximum_difference:.3g} micrometres."

    paired = comparison.pivot(index="schedule", columns="model", values="mae_um")
    reductions = {name: 100 * (1 - means[EIS] / means[name]) for name in (HISTORY, LINEAR)}
    count_means = counts.pivot(index="observation_count", columns="model", values="mean_mae_um")
    summary = dict(
        mean_mae_16_um=means,
        eis_reduction_16_percent=reductions,
        eis_wins_16={name: int((paired[EIS] < paired[name]).sum()) for name in (HISTORY, LINEAR)},
        fusion_vs_eis_reduction_16_percent=100 * (1 - means[FUSION] / means[EIS]),
        two_observation_reductions_percent={
            "eis_vs_history": 100 * (1 - count_means.loc[2, EIS] / count_means.loc[2, HISTORY]),
            "fusion_vs_history": 100 * (1 - count_means.loc[2, FUSION] / count_means.loc[2, HISTORY]),
            "fusion_vs_eis": 100 * (1 - count_means.loc[2, FUSION] / count_means.loc[2, EIS])},
        observation_count_results=counts.to_dict("records"),
        verification={"status": "passed", "max_mae_difference_um": maximum_difference,
                      "pre_update_predictions": True, "causal_features": True})
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    parameters = dict(training_cell="Li200", evaluation_cell="Li100", training_pairs=len(end),
                      evaluation_scans=len(target), valid_scoring_points=499,
                      initial_rate_um_per_mAh_cm2=starting_rate,
                      selected_parameters=choices)
    (output / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
    print(comparison.groupby("model").mae_um.mean().reindex(METHODS).rename("MAE (um)").to_string(), flush=True)
    print(f"Verification passed. Results: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs", help="Directory for generated results.")
    args = parser.parse_args()
    if args.output.resolve() in (ROOT, ROOT / "data"):
        parser.error("Choose an output directory separate from the source files and data.")
    with threadpool_limits(limits=2):
        run(args.output)
