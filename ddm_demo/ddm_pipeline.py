#!/usr/bin/env python
"""Minimal HSSM demo: simulate a DDM, recover parameters, compare covariate models.

What it does
------------
1. Simulates one subject from a standard DDM with known parameters and fits the
   model back. This is the "parameter recovery" check.
2. Takes HSSM's built-in ``cavanagh_theta`` data (binary choice + RT + a
   trial-level covariate) and compares two DDM models:
       base:       v ~ 1
       covariate:  v ~ theta
   The covariate here is EEG theta power, not cardiac phase. It is only a
   ready-made example of how a trial-level covariate is added to drift rate.
   The demo is single-level for speed. For the actual study, add subject
   random intercepts, e.g. ``v ~ theta + (1 | participant_id)``, and use more
   chains/draws than in this quick demo.

Outputs go to ./results/ next to this file.

Run:
    pip install -r requirements.txt
    python ddm_pipeline.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import arviz as az
    import hssm
except ImportError as exc:  # pragma: no cover - user-facing message
    raise SystemExit(
        "Не установлены hssm и/или arviz. Создайте окружение и выполните: "
        "pip install -r requirements.txt"
    ) from exc


TRUE_PARAMS = {"v": 0.5, "a": 1.5, "z": 0.5, "t": 0.5}


def sample_model(model, args: argparse.Namespace, seed: int):
    """Sample a model with identical settings for all fits."""
    kwargs = dict(
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        cores=args.cores,
        random_seed=seed,
        progressbar=False,
        target_accept=0.9,
        idata_kwargs={"log_likelihood": True},
    )
    if args.sampler:
        kwargs["sampler"] = args.sampler
    return model.sample(**kwargs)


def posterior_summary(idata, name: str) -> dict:
    """Mean, SD and equal-tailed 95% interval for a scalar posterior variable."""
    values = np.asarray(idata.posterior[name].values).ravel()
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "q2.5": float(np.quantile(values, 0.025)),
        "q97.5": float(np.quantile(values, 0.975)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--tune", type=int, default=300)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--sim-trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--sampler",
        default=None,
        help="HSSM sampler name (optional; default is HSSM's own default)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(__file__).resolve().parent / "results"
    outdir.mkdir(parents=True, exist_ok=True)

    print("\n=== 1. Simulate and recover a standard DDM ===")
    sim_data = hssm.simulate_data(
        model="ddm",
        theta=list(TRUE_PARAMS.values()),
        size=args.sim_trials,
        random_state=args.seed,
    )
    print(f"Simulated trials: {len(sim_data)}")
    print(sim_data.head())

    sim_model = hssm.HSSM(data=sim_data, model="ddm")
    sim_idata = sample_model(sim_model, args, seed=args.seed + 1)

    sim_rows = []
    for name, truth in TRUE_PARAMS.items():
        row = posterior_summary(sim_idata, name)
        row.update({"parameter": name, "true_value": truth})
        sim_rows.append(row)
    sim_table = pd.DataFrame(sim_rows).set_index("parameter")
    sim_table = sim_table[["true_value", "mean", "sd", "q2.5", "q97.5"]]
    sim_table.to_csv(outdir / "simulation_recovery.csv")
    print("\nParameter recovery (posterior vs truth):")
    print(sim_table.round(3).to_string())

    print("\n=== 2. Compare base DDM and DDM with a trial-level covariate ===")
    cav_data = hssm.load_data("cavanagh_theta")
    print(f"cavanagh_theta rows: {len(cav_data)}")
    print(f"columns: {list(cav_data.columns)}")

    # Single-level models: simple and fast. For the real analysis use
    # "v ~ 1 + (1|participant_id)" and "v ~ theta + (1|participant_id)".
    base_model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        include=[{"name": "v", "formula": "v ~ 1"}],
    )
    cov_model = hssm.HSSM(
        data=cav_data,
        model="ddm",
        include=[{"name": "v", "formula": "v ~ theta"}],
    )

    base_idata = sample_model(base_model, args, seed=args.seed + 2)
    cov_idata = sample_model(cov_model, args, seed=args.seed + 3)

    comparison = az.compare(
        {"base": base_idata, "theta_on_v": cov_idata},
    )
    comparison.to_csv(outdir / "model_comparison.csv")
    print("\nModel comparison (LOO):")
    print(comparison.to_string())

    posterior_names = list(cov_idata.posterior.data_vars)
    theta_names = [name for name in posterior_names if "theta" in name.lower()]
    print(f"\nPosterior variables: {posterior_names}")
    print(f"Variables containing 'theta': {theta_names}")

    if theta_names:
        coeff_table = az.summary(
            cov_idata, var_names=theta_names, ci_prob=0.95
        )
        coeff_table.to_csv(outdir / "covariate_coefficients.csv")
        print("\nCovariate coefficient posterior:")
        print(coeff_table.to_string())

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "settings": vars(args),
        "simulation_recovery": sim_table.reset_index().to_dict(orient="records"),
        "model_comparison": comparison.reset_index()
        .rename(columns={"index": "model"})
        .to_dict(orient="records"),
        "covariate_posterior_variables": theta_names,
    }
    with (outdir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    print(f"\nResults written to: {outdir}")


if __name__ == "__main__":
    main()
