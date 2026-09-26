"""Post-hoc S6 model diagnostics, separate from preregistered inference.

Check homogeneous-association fit by parametric bootstrap and influence by
leaving out one country at a time. These diagnostics do not replace S6 CIs.
"""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from stats_lib import homogeneous_association, pairwise_log_or
from utils import SIGNS
primary = importlib.import_module('05_analysis_primary')

cache = OUT / 's6_counts.npz'
keys_file = OUT / 's6_strata.csv'
if not cache.exists():
    df = pd.read_parquet(ROOT / 'data/processed/dataset_categorized.parquet',
                         columns=['born_jan1', 'category_primary', 'birth_country', 'decade', 'sign'])
    df = df.loc[~df.born_jan1 & df.category_primary.notna()]
    sub, cats = primary.h1_subset(df)
    groups = sub.groupby(['birth_country', 'decade'])
    k = groups.ngroup().to_numpy()
    keys = groups.size().rename('n').reset_index()
    T = np.zeros((len(SIGNS), len(cats), k.max() + 1))
    np.add.at(T, (pd.Categorical(sub.sign, categories=SIGNS).codes,
                 pd.Categorical(sub.category_primary, categories=cats).codes, k), 1)
    np.savez_compressed(cache, T=T, cats=np.array(cats))
    keys.to_csv(keys_file, index=False)
    del df, sub, groups
else:
    saved = np.load(cache)
    T, cats = saved['T'], saved['cats'].tolist()
    keys = pd.read_csv(keys_file)


def two_effects(fit):
    s, t, c = SIGNS.index('Aquarius'), SIGNS.index('Gemini'), cats.index('SPORTS')
    # Sparse decade subsets need not have a stratum containing all 96 cells.
    # Each requested contrast only needs its four fitted cells to be positive.
    mu, out = fit['fitted'], {}
    for other in ('SCIENCE & TECHNOLOGY', 'ARTS'):
        d = cats.index(other)
        positive = (mu[s,c] > 0) & (mu[s,d] > 0) & (mu[t,c] > 0) & (mu[t,d] > 0)
        log_or = (np.log(mu[s,c,positive]) - np.log(mu[s,d,positive])
                  - np.log(mu[t,c,positive]) + np.log(mu[t,d,positive]))
        out[other] = float(np.exp(np.median(log_or))) if len(log_or) else None
    return out


def deviance(obs, fitted):
    positive = obs > 0
    return float(2 * (obs[positive] * np.log(obs[positive] / fitted[positive])).sum())


base = homogeneous_association(T)
observed_g2 = deviance(T, base['fitted'])
res = {'n': int(T.sum()), 'strata': T.shape[2], 'categories': cats,
       'base_effects': two_effects(base), 'gof_observed_deviance': observed_g2,
       'diagnostic_scope': 'Post-hoc model adequacy and country influence; no confirmatory inference.'}
print('Base:', res, flush=True)
n_ck = T.sum(0)
has = n_ck > 0
prob = np.moveaxis(base['fitted'], 0, -1)[has] / n_ck[has][:, None]
rng = np.random.default_rng(20260926)
g2 = []
for _ in range(200):
    Tb = np.zeros_like(T)
    np.moveaxis(Tb, 0, -1)[has] = rng.multinomial(n_ck[has].astype(np.int64), prob)
    rb = homogeneous_association(Tb)
    g2.append(deviance(Tb, rb['fitted']))
res['gof_bootstrap'] = {
    'repetitions': len(g2), 'mean_deviance': float(np.mean(g2)),
    'range': [float(min(g2)), float(max(g2))],
    'exceedances': int(np.sum(np.array(g2) >= observed_g2)),
    'monte_carlo_p_plus_one': float((1 + np.sum(np.array(g2) >= observed_g2)) / (1 + len(g2))),
}
pd.DataFrame({'deviance': g2}).to_csv(OUT / 's6_gof_bootstrap.csv', index=False)
print('Goodness of fit:', res['gof_bootstrap'], flush=True)

countries = keys.groupby('birth_country')['n'].sum().sort_values(ascending=False)
rows = []
for country, n in countries.items():
    fit = homogeneous_association(T[:, :, keys.birth_country.ne(country).to_numpy()])
    rows.append({'excluded_country': country, 'excluded_n': int(n), **two_effects(fit)})
leave = pd.DataFrame(rows)
leave.to_csv(OUT / 's6_leave_one_country_out.csv', index=False)
res['leave_country_out'] = {
    'countries': len(countries),
    'or_ranges': {c: [float(leave[c].min()), float(leave[c].max())]
                  for c in ('SCIENCE & TECHNOLOGY', 'ARTS')},
}
rows = []
for decade in sorted(keys.decade.unique()):
    take = keys.decade.eq(decade).to_numpy()
    fit = homogeneous_association(T[:, :, take])
    rows.append({'decade': int(decade), 'n': int(T[:, :, take].sum()), **two_effects(fit)})
pd.DataFrame(rows).to_csv(OUT / 's6_by_decade.csv', index=False)
(OUT / 's6_model_audit.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2), flush=True)
