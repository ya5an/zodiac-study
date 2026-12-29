"""Сборка отчёта из версионируемых данных, таблиц и шаблона v1.8."""

import argparse
import json
from pathlib import Path

import pandas as pd
from jinja2 import Environment, StrictUndefined
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
REPORT = ROOT / "results/REPORT.md"

NAMES = {
    "H1_sign_x_category_CMH": "H1",
    "H2_Leo_actors": "Лев — актёры",
    "H3_Aries_military": "Овен — военные",
    "H3_Aries_athletes": "Овен — спортсмены",
    "H4_Pisces_music_art": "Рыбы — музыка и искусство",
    "battery_Capricorn_2_engineers": "Козерог — инженеры",
}
SUBSETS = {
    "all": "Все", "gender_male": "Мужчины", "gender_female": "Женщины",
    "top10pct_sitelinks": "Верхний дециль по числу статей",
    "bottom90pct_sitelinks": "Остальные по числу статей",
    "continent_Africa": "Африка", "continent_Asia": "Азия", "continent_Europe": "Европа",
    "continent_North America": "Северная Америка", "continent_South America": "Южная Америка",
    "continent_Oceania": "Океания",
    **{f"era_{y}_{y+29}": f"{y}–{y+29}" for y in (1900, 1930, 1960)},
}


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def number(value):
    return f"{int(value):,}".replace(",", " ")


def fixed(value, places=3):
    return f"{value:.{places}f}"


def interval(lo, hi):
    return f"[{lo:.3f}, {hi:.3f}]" if pd.notna(lo) else "—"


def observed_expected(frame, months):
    subset = frame[frame.month.isin(months)]
    return subset.obs.sum() / subset.exp.sum()


def taxonomy_summary():
    rows = []
    for source, group in read("taxonomy_validation").groupby("review_source"):
        domain = group.domain_verdict.value_counts()
        occupation = group.occ_verdict
        rows.append(dict(
            source=source, total=len(group),
            domain=" / ".join(str(domain.get(k, 0)) for k in ("correct", "borderline", "error")),
            imprecise=occupation.eq("imprecise").sum(),
            assessed=occupation.isin(["correct", "imprecise"]).sum(),
            unmapped=occupation.eq("unmapped").sum(),
            missing=occupation.isin(["not_assessed", "unreviewed"]).sum(),
        ))
    return rows


def julian_summary():
    outcomes = read("julian_spotcheck").verdict.value_counts()
    errors = int(outcomes.get("mismatch", 0) + outcomes.get("julian_suspect", 0))
    resolved = int(outcomes.get("ok", 0)) + errors
    ci = binomtest(errors, resolved).proportion_ci()
    return dict(total=outcomes.sum(), resolved=resolved, errors=errors, rate=errors / resolved,
                lo=ci.low, hi=ci.high, unparsed=outcomes.get("unparsed", 0),
                no_article=outcomes.get("no_article", 0))


def render():
    data = pd.read_parquet(ROOT / "data/processed/dataset_categorized.parquet",
                           columns=["born_jan1", "category_primary", "gender", "country_source"])
    included = ~data.born_jan1 & data.category_primary.notna()
    taxonomy = pd.read_csv(ROOT / "data/processed/occupation_taxonomy.csv")
    primary = read("primary_results").set_index("hypothesis", drop=False)
    groups = primary.drop(index="H1_sign_x_category_CMH")
    robust = read("robustness")
    sensitivity = read("sensitivity")
    baseline = sensitivity[sensitivity.scenario.eq("S0_baseline")]
    strict = read("primary_julian_excluded")
    battery = read("exploratory_battery")
    tested = battery[battery.testable]
    significant = tested[tested.p_fdr.lt(.05)]
    selected = tested[tested.p_fdr.lt(.05) | tested.pair.isin(["Taurus_1", "Capricorn_3"])]
    internal = read("internal_baseline").set_index("test")
    cal = json.loads((TABLES / "calendar_diagnostics.json").read_text())
    extra = read("calendar_sensitivity").pivot(index="scenario", columns="hypothesis", values="effect")
    scenarios = sensitivity[~sensitivity.scenario.str.startswith("S6")].pivot(
        index="scenario", columns="hypothesis", values="effect")
    calendar_rows = [
        (label, [fixed(extra.loc[key, hypothesis], 4) for hypothesis in primary.index])
        for key, label in [("extended_calendar", "Расширенный календарный риск"),
                           ("exclude_days_1_15", "Без 1-х и 15-х чисел")]
    ]
    env = Environment(undefined=StrictUndefined, keep_trailing_newline=True, trim_blocks=True)
    template = env.from_string(Path(__file__).with_name("report.md.j2").read_text())
    return template.render(
        n=number, f=fixed, pct=lambda x, places=1: f"{100*x:.{places}f}%",
        prob=lambda p: f"{p:.3g}" if p > 0 else "< 1e−300", interval=interval,
        effect=lambda x: fixed(x, 4) if pd.notna(x) else "—", oe=observed_expected,
        analysis_n=included.sum(), clean_n=len(data), male_share=data.loc[included, "gender"].eq("male").mean(),
        place_share=data.country_source.eq("place_of_birth").mean(),
        proxy_share=data.country_source.eq("citizenship_proxy").mean(),
        mapped_occupations=taxonomy.loc[taxonomy.domain.notna(), "n_people"].sum() / taxonomy.n_people.sum(),
        nobel_dates=read("date_verification").set_index("source").loc["nobel_api"],
        jan1_ratio=read("data_quality").set_index("pattern").loc["jan_1", "excess_ratio"],
        julian=julian_summary(), taxonomy=taxonomy_summary(), h1=primary.loc["H1_sign_x_category_CMH"],
        groups=groups.itertuples(index=False), coverage=groups.n / (groups.n + groups.skipped_no_control),
        equivalent=dict(baseline=baseline.equivalence.eq("null_confirmed").sum(),
                        strict=strict.equivalence.eq("null_confirmed").sum()),
        strict=strict.itertuples(), names=NAMES, subset_names=SUBSETS, robustness=robust.itertuples(),
        africa=robust.set_index("subset").loc["continent_Africa"], scenarios=scenarios,
        contrasts=read("h1_multinomial"), shifts=cal["shifted_zodiacs_h1"], cal=cal, calendar_rows=calendar_rows,
        japan=read("rae_japan_periods").set_index(["group", "period"]).to_dict("index"),
        rae=read("h_rae").itertuples(), neg=read("negative_controls").set_index("control").to_dict("index"),
        tri=read("triangulation").set_index("test").to_dict("index"), battery=battery, tested=tested,
        significant=significant, selected=selected.itertuples(),
        internal={pair: internal.loc["battery_" + pair] for pair in selected.pair},
        matched=read("internal_vs_external_matched").pivot(index="test", columns="comparison", values="or"),
        monthly=read("wikidata_monthly_oe"), engineers=read("anomaly_engineers_monthly"),
        boundaries=read("boundary_discontinuity").itertuples(),
        boundary_names={"actors": "Актёры", "politicians": "Политики",
                        "athletes_jan1_countries": "Спортсмены январских стран"},
        verdicts={"spec_sensitive": "зависит от спецификации", "null_confirmed": "внутри зоны эквивалентности",
                  "effect": "эффект за пределами зоны", "underpowered": "недостаточно данных"},
        no_athletes=read("internal_baseline_no_athletes").itertuples(),
        pisces=read("internal_baseline_no_athletes").set_index("test").loc["H4_Pisces_music_art"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="проверить опубликованный Markdown")
    args = parser.parse_args()
    output = render()
    if args.check:
        if REPORT.read_text() != output:
            raise SystemExit("Отчёт устарел. Запустите src/20_report.py")
    else:
        REPORT.write_text(output)
