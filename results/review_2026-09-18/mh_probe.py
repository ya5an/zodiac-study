"""Independent review: compare claimed MH with MH point estimate and binomial offset fit.

Run with the locked project environment. Reads parquet in batches; does not load
the full analysis frame. Writes mh_probe.json next to this script.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from analysis_prep import control_sign_probs
from stats_lib import mh_or_expected, observed_vs_expected


def military_strata():
    tax = pd.read_csv(ROOT / "data/processed/occupation_taxonomy.csv")
    qids = set(tax.loc[tax.pantheon_occupation == "MILITARY PERSONNEL", "qid"])
    iso = (pd.read_parquet(ROOT / "data/raw/country_iso3.parquet")
           .drop_duplicates("country").set_index("country")["iso3"].to_dict())
    counts = defaultdict(lambda: [0, 0])
    columns = ["occupations", "born_jan1", "category_primary", "birth_country", "decade", "sign"]
    parquet = pq.ParquetFile(ROOT / "data/processed/dataset_categorized.parquet")
    for batch in parquet.iter_batches(batch_size=100000, columns=columns):
        for row in batch.to_pandas().itertuples(index=False):
            if row.born_jan1 or pd.isna(row.category_primary):
                continue
            if not qids.intersection((row.occupations or "").split("|")):
                continue
            key = (iso.get(row.birth_country), int(row.decade))
            counts[key][0] += 1
            counts[key][1] += row.sign == "Aries"
    strata = []
    for (country, decade), (n, obs) in counts.items():
        probs = control_sign_probs(country, decade)
        if probs is not None:
            strata.append({"n": n, "obs": obs, "p": float(probs["Aries"])})
    return strata


def main():
    strata = military_strata()
    n = np.array([s["n"] for s in strata])
    obs = np.array([s["obs"] for s in strata])
    p = np.array([s["p"] for s in strata])
    offset = logit(p)
    beta = brentq(lambda b: np.sum(obs - n * expit(offset + b)), -2, 2)
    fitted = expit(offset + beta)
    se = 1 / np.sqrt(np.sum(n * fitted * (1 - fitted)))
    # MH point estimate for [observed group; equally sized expected group].
    canonical_mh = np.sum(obs * (1 - p)) / np.sum((n - obs) * p)
    # Match the implementation's exclusion of strata with n < 2 exactly.
    keep = n >= 2
    n, p, offset = n[keep], p[keep], offset[keep]
    simulations = np.random.default_rng(7).binomial(n, p, size=(20000, len(n)))
    corrected = (simulations == 0) | (simulations == n)
    adj = simulations + 0.5 * corrected
    adj_n = n + corrected
    weights = n * p * (1 - p)
    log_effect = np.log(adj / (adj_n - adj)) - offset
    mean_log = (log_effect * weights).sum(axis=1) / weights.sum()
    simulated_se = 1 / np.sqrt(weights.sum())
    result = {
        "strata_total": len(strata),
        "claimed_mh": mh_or_expected(strata),
        "pooled": observed_vs_expected(strata),
        "canonical_mh_point": float(canonical_mh),
        "binomial_offset": {
            "odds_ratio": float(np.exp(beta)),
            "ci95": np.exp(beta + np.array([-1, 1]) * 1.96 * se).tolist(),
            "p_two_sided_wald": float(2 * norm.sf(abs(beta / se))),
        },
        "null_simulation": {
            "seed": 7, "iterations": 20000, "strata_retained": int(keep.sum()),
            "true_or": 1.0,
            "mean_claimed_mh": float(np.exp(mean_log).mean()),
            "ci95_coverage": float(np.mean(abs(mean_log) <= 1.96 * simulated_se)),
        },
    }
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
