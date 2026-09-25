"""Small, read-only audit probes; run with the project's installed dependencies.

Writes only its JSON result next to this file and a temporary mocked EP cache.
Does not modify the research pipeline or original data.
"""

import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import StratifiedTable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from stats_lib import mh_or_expected


def main():
    findings = {}
    strata = [{"n": 100, "obs": 10, "p": 0.1},
              {"n": 100, "obs": 50, "p": 0.1}]
    tables = np.array([
        [[s["obs"], s["n"] - s["obs"]],
         [s["n"] * s["p"], s["n"] * (1 - s["p"])]]
        for s in strata
    ]).transpose(1, 2, 0)
    findings["mh_estimator_counterexample"] = {
        "strata": strata,
        "project_or": mh_or_expected(strata)["or_mh"],
        "canonical_mh_on_declared_2x2_tables": float(
            StratifiedTable(tables).oddsratio_pooled),
        "note": "Comparison of point estimators, not a proposed control-sampling model.",
    }

    ep = importlib.import_module("09_triangulation")
    people = [
        {"id": "person-a", "name": "Person A", "birth_date": "1950-03-21"},
        {"id": "person-b", "name": "Person B", "birth_date": "1950-03-21"},
    ]

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"persons": people}

    with tempfile.TemporaryDirectory(prefix="zodiac-ep-probe-") as tmp:
        raw = Path(tmp)
        (raw / "everypolitician_countries.json").write_text(json.dumps([
            {"name": "France", "legislatures": [
                {"popolo_url": "https://example.invalid/mock", "slug": "mock"}]}]))
        with patch.object(ep, "RAW", raw), \
             patch.object(ep.requests, "get", return_value=Response()), \
             patch.object(ep.time, "sleep"):
            result = ep.fetch_everypolitician()
        findings["everypolitician_identity_loss"] = {
            "distinct_input_people": len(people),
            "output_rows": len(result),
            "output_columns": result.columns.tolist(),
        }

    tracked = set(subprocess.check_output(
        ["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    findings["auxiliary_files_not_versioned"] = {
        name: {"exists_locally": (ROOT / name).exists(), "tracked": name in tracked}
        for name in ["data/raw/country_iso3.parquet",
                     "data/raw/country_continent.parquet",
                     "data/raw/pantheon_person_2020.csv.bz2",
                     "data/raw/nobel_laureates.json",
                     "data/raw/transfermarkt_players.csv",
                     "data/raw/everypolitician_countries.json"]
    }

    sensitivity = pd.read_csv(ROOT / "results/tables/sensitivity.csv")
    base = sensitivity[sensitivity.scenario == "S0_baseline"].set_index("hypothesis")
    infl = sensitivity[sensitivity.scenario == "S5_control_var"].set_index("hypothesis")
    findings["s5_relative_ci_width_increase_percent"] = {}
    for name, row in infl.iterrows():
        old = base.loc[name]
        findings["s5_relative_ci_width_increase_percent"][name] = float(
            100 * ((row.ci_hi - row.ci_lo) / (old.ci_hi - old.ci_lo) - 1))

    battery = pd.read_csv(ROOT / "results/tables/exploratory_battery.csv")
    row = battery[battery.pair == "Capricorn_2"].iloc[0]
    findings["exploratory_effect_outside_sesoi_band"] = {
        "pair": row.pair, "or": float(row.odds_ratio),
        "ci": [float(row.or_ci_lo), float(row.or_ci_hi)],
        "sesoi_lower": 1 / 1.1, "p_fdr": float(row.p_fdr),
        "note": "Point estimate exceeds the two-sided threshold; CI crosses it.",
    }
    out = Path(__file__).with_name("finding_probes.json")
    out.write_text(json.dumps(findings, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(findings, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
