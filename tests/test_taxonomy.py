"""Тесты голосования таксономии профессий (04_occupation_taxonomy.py)."""

import importlib
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

tax_mod = importlib.import_module("04_occupation_taxonomy")


def test_occ_to_domain_covers_eight_domains():
    domains = set(tax_mod.OCC_TO_DOMAIN.values())
    assert domains == {"ARTS", "HUMANITIES", "INSTITUTIONS", "SCIENCE & TECHNOLOGY",
                       "BUSINESS & LAW", "EXPLORATION", "PUBLIC FIGURE", "SPORTS"}


def test_categorize_rarest_category_primary():
    dataset = pd.DataFrame({
        "person": ["Q1", "Q2", "Q3"],
        # Q1: два домена (ARTS частый, SPORTS редкий) -> primary=SPORTS
        "occupations": ["Qa|Qs", "Qa", "Qa"],
    })
    tax = pd.DataFrame({
        "qid": ["Qa", "Qs"],
        "pantheon_occupation": ["ACTOR", "SOCCER PLAYER"],
        "domain": ["ARTS", "SPORTS"],
    })
    out = tax_mod.categorize_persons(dataset, tax)
    assert out.loc[out["person"] == "Q1", "category_primary"].iloc[0] == "SPORTS"
    assert out.loc[out["person"] == "Q1", "n_categories"].iloc[0] == 2
    assert out.loc[out["person"] == "Q2", "category_primary"].iloc[0] == "ARTS"


def test_categorize_unmapped_is_none():
    dataset = pd.DataFrame({"person": ["Q1"], "occupations": ["Qunknown"]})
    tax = pd.DataFrame({"qid": ["Qa"], "pantheon_occupation": ["ACTOR"],
                        "domain": ["ARTS"]})
    out = tax_mod.categorize_persons(dataset, tax)
    assert out["category_primary"].isna().all()
