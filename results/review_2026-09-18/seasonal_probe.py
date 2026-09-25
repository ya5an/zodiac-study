"""Read-only seasonal-control audit; writes seasonal_probe.json beside this file.

Run with project dependencies. The real-data comparison changes the set of years;
it is a sensitivity check, not an estimate of bias caused only by the missing month.
"""

import importlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
controls = importlib.import_module("02_fetch_controls")


def main():
    raw = pd.read_csv(ROOT / "data/raw/owid_births_monthly.csv")
    counts = raw[controls.MONTHS].notna().sum(axis=1)
    partial = raw.loc[(counts > 0) & (counts < 12)]
    incomplete = [
        {"country": row.Entity, "year": int(row.Year),
         "missing_months": [m for m in controls.MONTHS if pd.isna(row[m])]}
        for _, row in partial.iterrows()
    ]

    # A known constant daily rate isolates the algorithm's handling of a missing
    # month: all remaining months become conditional on not being in January.
    toy = pd.DataFrame([{"Entity": "Toy", "Code": "TOY", "Year": 1918,
                         **{m: 1.0 for m in controls.MONTHS}}])
    full = controls.build_seasonal(toy).set_index("month")
    toy.loc[0, "January"] = float("nan")
    missing = controls.build_seasonal(toy).set_index("month")

    belgium = raw[(raw.Entity == "Belgium") & raw.Year.between(1910, 1919)]
    current = controls.build_seasonal(belgium).set_index("month")
    complete = controls.build_seasonal(
        belgium.dropna(subset=controls.MONTHS)).set_index("month")
    comparison = pd.DataFrame({
        "month": current.index,
        "current_share": current.share_of_year.to_numpy(),
        "complete_years_only_share": complete.share_of_year.to_numpy(),
        "current_n_years": current.n_years.to_numpy(),
        "complete_n_years": complete.n_years.to_numpy(),
    })

    iso = pd.read_parquet(ROOT / "data/raw/country_iso3.parquet")
    qids = iso.loc[iso.iso3 == "BEL", "country"].tolist()
    people = pd.read_parquet(
        ROOT / "data/processed/dataset_categorized.parquet",
        columns=["occupations", "born_jan1", "category_primary"],
        filters=[("birth_country", "in", qids), ("year", ">=", 1910),
                 ("year", "<=", 1919)])
    people = people[people.category_primary.notna() & ~people.born_jan1]
    tax = pd.read_csv(ROOT / "data/processed/occupation_taxonomy.csv").set_index("qid")
    occ, domain = tax.pantheon_occupation.to_dict(), tax.domain.to_dict()
    affected = {"analytical_rows": len(people)}
    for label, occupations in [
        ("h2_actor", {"ACTOR"}),
        ("h3_military", {"MILITARY PERSONNEL"}),
        ("h4_music_art", {"MUSICIAN", "SINGER", "COMPOSER", "CONDUCTOR",
                          "PAINTER", "SCULPTOR", "PHOTOGRAPHER"}),
    ]:
        affected[label] = int(people.occupations.map(
            lambda qs: bool({occ.get(q) for q in qs.split("|")} & occupations)).sum())
    affected["h3_sports"] = int(people.occupations.map(
        lambda qs: "SPORTS" in {domain.get(q) for q in qs.split("|")}).sum())

    result = {
        "partial_country_years": incomplete,
        "constant_daily_rate_counterexample": {
            "year": 1918,
            "february_full_year_share": float(full.loc[2, "share_of_year"]),
            "february_missing_january_share": float(missing.loc[2, "share_of_year"]),
            "expected_full_year_share": 28 / 365,
            "actual_partial_year_share": 28 / (365 - 31),
        },
        "belgium_1910_decade_sensitivity": comparison.to_dict(orient="records"),
        "sensitivity_caveat": (
            "Dropping 1918 changes the composition of years as well as removing "
            "the incomplete year. Differences are not attributable solely to "
            "the missing January; this is not a corrected ground-truth baseline."),
        "affected_belgium_1910_1919": affected,
        "code_locations": ["src/02_fetch_controls.py:52",
                           "src/02_fetch_controls.py:59",
                           "src/02_fetch_controls.py:60"],
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    Path(__file__).with_suffix(".json").write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
