"""Exploratory sensitivity: resample whole countries instead of the fitted model.

This treats observed countries as exchangeable clusters, changing the sampling
assumption. It is not a replacement for the prespecified conditional analysis.
"""
import json
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from stats_lib import homogeneous_association, pairwise_log_or, simultaneous_ci, equivalence_verdict
from utils import SIGNS

saved = np.load(OUT / 's6_counts.npz')
T, cats = saved['T'], saved['cats'].tolist()
keys = pd.read_csv(OUT / 's6_strata.csv')
ap = argparse.ArgumentParser()
ap.add_argument('--empirical', action='store_true', help='Resample signs at fixed category-stratum sizes using observed proportions.')
empirical = ap.parse_args().empirical
prefix = 's6_empirical_bootstrap' if empirical else 's6_country_bootstrap'
country_codes = pd.Categorical(keys.birth_country).codes
nc = int(country_codes.max() + 1)
est, pairs = pairwise_log_or(homogeneous_association(T)['beta'])
rng = np.random.default_rng(20260927)
n_ck = T.sum(0)
has = n_ck > 0
prob = np.moveaxis(T, 0, -1)[has] / n_ck[has][:,None]
boot = []
for i in range(1000):
    if empirical:
        Tb = np.zeros_like(T)
        np.moveaxis(Tb, 0, -1)[has] = rng.multinomial(n_ck[has].astype(np.int64), prob)
    else:
        weights = rng.multinomial(nc, np.full(nc, 1 / nc))
        Tb = T * weights[country_codes][None,None,:]
    fit = homogeneous_association(Tb)
    boot.append(pairwise_log_or(fit['beta'])[0])
    if (i + 1) % 200 == 0:
        print(f'{i + 1}/1000', flush=True)
boot = np.stack(boot)
assert np.isfinite(boot).all()
lo, hi, q = simultaneous_ci(est, boot)
rows = []
for j, (s,t,c,d) in enumerate(pairs):
    rows.append({'sign_a': SIGNS[s], 'sign_b': SIGNS[t],
                 'category_a': cats[c], 'category_b': cats[d],
                 'or': float(np.exp(est[j])), 'sim_ci_lo': float(np.exp(lo[j])),
                 'sim_ci_hi': float(np.exp(hi[j])),
                 'equivalence': equivalence_verdict(np.exp(lo[j]), np.exp(hi[j]))})
detail = pd.DataFrame(rows)
detail.to_csv(OUT / f'{prefix}.csv', index=False)
target = detail.loc[detail.sign_a.eq('Gemini') & detail.sign_b.eq('Aquarius')
                    & detail.category_a.eq('SPORTS')
                    & detail.category_b.isin(['SCIENCE & TECHNOLOGY', 'ARTS'])].copy()
if target.empty:
    target = detail.loc[detail.sign_a.eq('Aquarius') & detail.sign_b.eq('Gemini')
                        & detail.category_a.eq('SPORTS')
                        & detail.category_b.isin(['SCIENCE & TECHNOLOGY', 'ARTS'])].copy()
else:
    target[['sign_a', 'sign_b']] = target[['sign_b', 'sign_a']].to_numpy()
    target[['or', 'sim_ci_lo', 'sim_ci_hi']] = 1 / target[['or', 'sim_ci_hi', 'sim_ci_lo']].to_numpy()
res = {'repetitions': len(boot), 'countries': nc, 'critical_value': q,
       'sampling_assumption': ('Fixed category-stratum sizes; empirical sign probabilities; exploratory sensitivity only.'
                               if empirical else 'Exchangeable country clusters; exploratory sensitivity only.'),
       'verdict_counts': detail.equivalence.value_counts().to_dict(),
       'original_two_effects': target.to_dict('records')}
(OUT / f'{prefix}.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2), flush=True)
