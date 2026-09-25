"""Quantify the incomplete-year sensitivity without changing published inputs."""

import ast
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stats_lib import bh_fdr, expected_sign_probs


def main():
    fetch = importlib.import_module("02_fetch_controls")
    raw = fetch.fetch_owid()
    probs = []
    for source in (raw, raw.dropna(subset=fetch.MONTHS)):
        seasonal = fetch.build_seasonal(source)
        shares = seasonal[(seasonal.iso3 == "BEL") & (seasonal.decade == 1910)]
        probs.append(expected_sign_probs(shares.set_index("month").share_of_year,
                                         exclude_jan1=True))
    affected = json.loads((HERE / "seasonal_probe.json").read_text())[
        "affected_belgium_1910_1919"]
    groups = {"H2_Leo_actors": ("Leo", "h2_actor"),
              "H3_Aries_military": ("Aries", "h3_military"),
              "H3_Aries_athletes": ("Aries", "h3_sports"),
              "H4_Pisces_music_art": ("Pisces", "h4_music_art")}
    rows = []
    for line in (HERE / "05_analysis_primary.log").read_text().splitlines():
        if " {" not in line:
            continue
        name, value = line.split(" ", 1)
        if name not in groups:
            continue
        old = ast.literal_eval(value)
        sign, flag = groups[name]
        k = affected[flag]
        p0, p1 = probs[0][sign], probs[1][sign]
        n, obs, exp = old["n"], old["obs"], old["exp"]
        # Recover the original null variance from full-precision logged z/O/E.
        var = ((obs - exp) / old["z"]) ** 2
        new_exp = exp + k * (p1 - p0)
        new_var = var + k * (p1 * (1 - p1) - p0 * (1 - p0))
        z = (obs - new_exp) / np.sqrt(new_var)
        odds = (obs / (n - obs)) / (new_exp / (n - new_exp))
        se = np.sqrt(new_var) * n / (obs * (n - obs))
        rows.append({"hypothesis": name, "old_or": old["odds_ratio"],
                     "sensitivity_or": float(odds), "old_p": old["p"],
                     "sensitivity_p": float(2 * norm.sf(abs(z))),
                     "sensitivity_ci": np.exp(
                         np.log(odds) + np.array([-1, 1]) * 1.96 * se).tolist()})
    primary = pd.read_csv(ROOT / "results/tables/primary_results.csv")
    h1_p = float(primary.loc[primary.hypothesis == "H1_sign_x_category_CMH", "p"].iloc[0])
    adjusted = bh_fdr([h1_p] + [r["sensitivity_p"] for r in rows])[1:]
    for row, value in zip(rows, adjusted):
        row["sensitivity_p_fdr"] = value
    result = {"scenario": "Exclude incomplete country-year Belgium 1918; sensitivity, "
                           "not established corrected truth", "rows": rows}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
