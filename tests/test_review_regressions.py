"""Regression checks for the November refresh and the six review findings."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
primary = importlib.import_module("05_analysis_primary")
robustness = importlib.import_module("06_analysis_robustness")
battery = importlib.import_module("10_exploratory_battery")
validation = importlib.import_module("16_taxonomy_validation")
from analysis_prep import julian_risk_mask


def test_historical_julian_risk_uses_birth_country():
    frame = pd.DataFrame({"iso3": [None, "SUN", "RUS", None, "GRC", "CAN"],
                          "birth_country": ["Q34266", "Q15180", "Q159", "Q34266", "Q41", "Q16"],
                          "year": [1917, 1900, 1918, 1918, 1922, 1900]})
    assert julian_risk_mask(frame).tolist() == [True, True, False, False, True, False]
    historic = pd.DataFrame({"iso3": [None]*4, "birth_country": ["Q241748", "Q241748", "Q2305208", "Q36704"],
                             "year": [1918, 1919, 1917, 1915]})
    assert julian_risk_mask(historic).tolist() == [True, False, True, False]


def test_finance_flags_use_labeled_finance_occupations():
    groups = {(sign, rank): qids for sign, rank, _, _, qids in battery.BATTERY}
    taxonomy = pd.read_csv(battery.ROOT / "data/processed/occupation_taxonomy.csv").set_index("qid")
    for key in [("Taurus", 1), ("Capricorn", 3)]:
        assert set(taxonomy.loc[list(groups[key]), "label"]) == {"banker", "financier"}


def test_primary_coverage_accounts_for_every_group_member(monkeypatch):
    frame = pd.DataFrame({"iso3": [None, "X", "X", "Y"], "decade": [1900]*4,
                          "sign": ["Leo"]*4})
    monkeypatch.setattr(primary, "control_sign_probs",
                        lambda country, decade: {"Leo": .1} if country == "X" else None)
    rows, skips = primary.strata_for_group(frame, frame.sign.eq("Leo"), "Leo")
    assert skips == {"skipped_missing_iso3": 1, "skipped_missing_seasonal": 1,
                     "skipped_no_control": 2}
    assert sum(r["n"] for r in rows) + skips["skipped_no_control"] == len(frame)


def test_taxonomy_review_is_tied_to_the_reviewed_mapping():
    sample = pd.DataFrame({"qid": ["a", "b", "c"], "label": ["a", "b", "c"],
                           "domain": ["X"]*3, "pantheon_occupation": ["old", "new", None]})
    reviewed = sample.iloc[:2].copy()
    reviewed["pantheon_occupation"] = "old"
    reviewed["domain_verdict"] = reviewed["occ_verdict"] = "correct"
    reviewed["note"] = ""
    reviewed["review_source"] = "fixture"
    result = validation.assess(sample, reviewed)
    assert result.occ_verdict.tolist() == ["correct", "unreviewed", "unmapped"]
    assert result.domain_verdict.tolist() == ["correct", "unreviewed", "unreviewed"]


def test_robustness_includes_eligible_regions_and_stops_at_1989(monkeypatch):
    n = 20000
    df = pd.DataFrame({"birth_country": np.repeat(["Q1", "Q2", "Q3"], n),
                       "country_source": "place_of_birth", "year": np.tile([1989, 1990], 3*n//2),
                       "sitelinks": 5, "gender": "male", "sign": "Leo", "category_primary": "X"})
    df["decade"] = df.year // 10 * 10
    monkeypatch.setattr(robustness, "country_continent_map",
                        lambda: pd.Series({"Q1": "Q15", "Q2": "Q18", "Q3": "Q55643"}))
    def summarize(group):
        return dict(stat=0, df=1, p=1, n=len(group), n_strata=1, cramers_v_pooled=0)
    monkeypatch.setattr(primary, "run_h1", summarize)
    size = robustness.run_robustness(df).set_index("subset").n
    assert size["era_1960_1989"] == 30000
    for region in ["Africa", "South America", "Oceania"]:
        assert size["continent_"+region] == n


def test_permutation_counts_preserve_strata_and_rng_order(monkeypatch):
    neg = importlib.import_module("07_negative_controls")
    from stats_lib import gcmh
    from utils import SIGNS

    monkeypatch.setattr(neg, "MIN_CATEGORY", 1)
    monkeypatch.setattr(neg, "MIN_STRATUM", 1)
    rng = np.random.default_rng(12)
    df = pd.DataFrame({"birth_country": np.tile(["C", "A", "B"], 60),
                       "decade": 1970, "sign": rng.choice(SIGNS, 180),
                       "category_primary": rng.choice(["X", "Y", "Z"], 180)})
    ordered = df.sort_values(["birth_country", "decade"], kind="stable").copy()
    cats = df.category_primary.value_counts().index
    rng = np.random.default_rng(20260711)
    pvals = []
    signs = ordered.sign.to_numpy().copy()
    for _ in range(3):
        for start in range(0, len(ordered), 60):
            rng.shuffle(signs[start:start+60])
        ordered["permuted"] = signs
        tables = [pd.crosstab(g.permuted, g.category_primary)
                  .reindex(index=SIGNS, columns=cats, fill_value=0).to_numpy()
                  for _, g in ordered.groupby("birth_country")]
        pvals.append(gcmh(tables)["p"])
    assert neg.permutation_control(df, 3)["min_p"] == pytest.approx(min(pvals))


def test_dual_calendar_date_in_parentheses():
    spot = importlib.import_module("15_julian_spotcheck")
    for date in ["4 (17) March 1910", "4 (17) марта 1910"]:
        found = spot.extract_dates("{{birth date|df=yes|1910|3|4}} " + date)
        assert spot.classify(1910, 3, 17, found) == "ok"


def test_h1_integer_counts_match_stratified_crosstabs(monkeypatch):
    from stats_lib import gcmh, cramers_v
    from utils import SIGNS

    monkeypatch.setattr(primary, "MIN_CATEGORY", 1)
    monkeypatch.setattr(primary, "MIN_STRATUM", 1)
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"sign": rng.choice(SIGNS, 320), "category_primary": rng.choice(list("ABC"), 320),
                       "birth_country": rng.choice(["country1", "country2"], 320),
                       "decade": rng.choice([1910, 1970], 320)})
    sub, cats = primary.h1_subset(df)
    tables = [pd.crosstab(g.sign, g.category_primary).reindex(index=SIGNS, columns=cats, fill_value=0).to_numpy()
              for _, g in sub.groupby(["birth_country", "decade"])]
    computed = primary.run_h1(df)
    assert computed["stat"] == pytest.approx(gcmh(tables)["stat"])
    assert computed["cramers_v_pooled"] == pytest.approx(cramers_v(np.sum(tables, axis=0)))


@pytest.mark.parametrize(("source", "expected"), [
    ("|дата рождения = 6.06.1903 (24.05)", {(1903, 6, 6)}),
    ("|birth_date = August 18, 1908", {(1908, 8, 18)}),
    ("'''Dmitri''' (January 3, 1901 – May 3, 1975)", {(1901, 1, 3)}),
    ("Родился [[2 августа]] [[1912 год]]а.", {(1912, 8, 2)}),
    ("|Дата рождения = 29.6.1907\nРодился {{СС|12|июля|1907|29|июня}}.", {(1907, 7, 12)}),
    ("Родился {{ЮГК|14 апреля 1905 года}} в Москве.", set()),
    ("|birth_date = {{birth date text|1906}}\n|death_date = August 18, 1908", set()),
])
def test_birth_dates_from_pinned_article_formats(source, expected):
    spot = importlib.import_module("15_julian_spotcheck")
    assert spot.extract_dates(source) == expected


def test_unknown_h1_keeps_missing_adjusted_p(monkeypatch):
    from stats_lib import bh_fdr

    monkeypatch.setattr(primary, "MIN_CATEGORY", 1)
    monkeypatch.setattr(primary, "MIN_STRATUM", 1)
    df = pd.DataFrame([{"sign": "Leo", "category_primary": "A", "birth_country": "X", "decade": 1910}])
    h1 = primary.run_h1(df)
    adjusted = bh_fdr([h1["p"], .02, .04])
    assert np.isnan(adjusted[0])
    assert adjusted[1:] == pytest.approx([.04, .04])
    assert np.isnan(bh_fdr([np.nan])[0])


def test_new_and_resumed_qlever_index(tmp_path, monkeypatch):
    from datetime import UTC, datetime
    import json
    from unittest.mock import Mock

    fetch = importlib.import_module("01_fetch_wikidata")
    monkeypatch.setattr(fetch, "RAW", tmp_path / "raw")
    fetch.RAW.mkdir()
    path = tmp_path / "qlever_index.json"
    path.write_text('{"name-index": "old", "collection_date_utc": "2000-01-01"}')
    request = Mock(return_value=Mock(**{"json.return_value": {"name-index": "new"}}))
    monkeypatch.setattr(fetch.requests, "get", request)
    fetch.record_index(tmp_path)
    recorded = path.read_bytes()
    assert json.loads(recorded) == {"name-index": "new", "collection_date_utc": datetime.now(UTC).date().isoformat()}
    (fetch.RAW / "qlever_people_1900.parquet").touch()
    fetch.record_index(tmp_path)
    assert path.read_bytes() == recorded
    request.assert_called_once()


def test_nobel_upper_bound_including_lower_tail():
    from scipy.stats import ncx2

    bound = importlib.import_module("09_triangulation").upper_cramers_v
    assert bound(38, 55, 975, 5) == 0
    v = bound(57.01, 55, 975, 5)
    assert ncx2.cdf(57.01, 55, 975 * 5 * v**2) == pytest.approx(.05)
    assert bound(1e4, 1, 2, 1) == 1


def test_excluded_days_condition_seasonal_control():
    from stats_lib import expected_sign_probs

    # Все рождения в январе. Без 1 и 15 января на Козерог приходятся 17 из 29 дней.
    shares = pd.Series(0., index=range(1, 13))
    shares[1] = 1.
    result = expected_sign_probs(shares, exclude_jan1=True, excluded_days=(1, 15))
    assert result["Capricorn"] == pytest.approx(17 / 29)
    assert result.sum() == pytest.approx(1.)


def test_day_probabilities_add_up_to_sign_probabilities():
    from analysis_prep import control_day_probs, control_sign_probs

    days = control_day_probs("JPN", 1960)
    assert days.sum() == pytest.approx(1.)
    assert days.loc[101] == 0
    assert days.loc[321:419].sum() == pytest.approx(control_sign_probs("JPN", 1960)["Aries"])


def test_japan_periods_match_published_aries_result():
    tables = Path(__file__).resolve().parents[1] / "results/tables"
    periods = pd.read_csv(tables / "rae_japan_periods.csv").set_index(["group", "period"])
    daily = pd.read_csv(tables / "rae_japan_daily.csv")
    published = pd.read_csv(tables / "rae_decomposition.csv").set_index("subset").loc["JPN_apr_cutoff"]
    total = periods.loc[("athletes", "aries_total")]
    assert (total["n"], total["obs"]) == (published["n"], published["obs"])
    assert total["or"] == pytest.approx(published["or_pooled"])
    for group in ("athletes", "others"):
        before, after, whole = (periods.loc[(group, f"aries_{k}"), "obs"]
                                for k in ("before_cutoff", "after_cutoff", "total"))
        assert before + after == whole
        md = daily["month"] * 100 + daily["day"]
        assert daily.loc[daily["group"].eq(group) & md.between(321, 419), "obs"].sum() == whole


def test_popular_claims_chart_covers_published_table():
    from figures import claim_status, percent

    tab = pd.read_csv(battery.ROOT / "results/tables/exploratory_battery.csv")
    tested = tab[tab["testable"].eq(True)]
    assert set(tested["pair"]) == set(battery.PLOT_LABELS)
    # Одна и та же группа людей должна называться на графике одинаково.
    names = {}
    for sign, rank, _, occs, qids in battery.BATTERY:
        if occs is not None:
            group = (frozenset(occs), frozenset(qids))
            names.setdefault(group, set()).add(battery.PLOT_LABELS[f"{sign}_{rank}"])
    assert all(len(labels) == 1 for labels in names.values())
    status = [claim_status(r.or_ci_lo, r.or_ci_hi, r.p_fdr) for r in tested.itertuples()]
    different = tested[[s == "different" for s in status]]
    # Легенда называет эту группу «реже ожидаемого, а не чаще».
    assert (different["odds_ratio"] < 1).all()
    assert [percent(v) for v in (1.0006, 0.9978, 1.045, 0.8936)] == ["0%", "0%", "+5%", "−11%"]


def test_v_calibration_uses_cross_product_odds_ratio(monkeypatch):
    diagnostic = importlib.import_module("19_calendar_diagnostics")
    monkeypatch.setattr(diagnostic, "MIN_CATEGORY", 1)
    frame = pd.DataFrame({"category_primary": ["A", "B"]})
    # Два разных собственных знака при равных долях категорий.
    w = np.sqrt(1.10)
    v = (w - 1) / np.sqrt((w + 11) * (w + 1))
    assert diagnostic.v_at_sesoi(frame)["v_at_or_1_10"] == round(v, 4)


def test_s6_published_verdict_matches_interval_and_family():
    from stats_lib import equivalence_verdict

    sensitivity = importlib.import_module("13_sensitivity")
    directory = sensitivity.ROOT / "results/tables"
    rows = pd.read_csv(directory / "sensitivity.csv").set_index("scenario")
    detail = pd.read_csv(directory / "h1_multinomial.csv")
    for suffix, field in [("", "equivalence"), ("_country_cluster", "equivalence_cluster")]:
        row = rows.loc["S6_h1_multinomial" + suffix]
        assert row.equivalence == equivalence_verdict(row.ci_lo, row.ci_hi)
        assert row.family_equivalence == sensitivity.summary_verdict(detail[field])


def test_report_matches_published_markdown():
    report = importlib.import_module("20_report")
    assert report.render() == report.REPORT.read_text()
