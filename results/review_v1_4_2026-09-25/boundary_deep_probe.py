"""Independent lightweight reproduction and sensitivity of boundary GLMs.

Reads parquet in batches and only retains 365-day aggregate counts. Produces
/tmp/zodiac_boundary_deep_probe.json; never changes project source or results.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy.stats import t, f
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from stats_lib import equivalence_verdict


def aggregate():
    tax = pd.read_csv(ROOT / 'data/processed/occupation_taxonomy.csv')
    actor = set(tax.loc[tax.pantheon_occupation == 'ACTOR', 'qid'])
    politicians = set(tax.loc[tax.pantheon_occupation == 'POLITICIAN', 'qid'])
    athletes = set(tax.loc[tax.domain == 'SPORTS', 'qid'])
    iso = (pd.read_parquet(ROOT / 'data/reference/country_iso3.parquet')
           .drop_duplicates('country').set_index('country')['iso3'].to_dict())
    out = {key: np.zeros(365, dtype=np.int64) for key in
           ('total', 'actors', 'politicians', 'jan_countries_total', 'athletes_jan')}
    offset = np.r_[0, np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])]
    columns = ['born_jan1', 'category_primary', 'month', 'day', 'occupations', 'birth_country']
    for batch in pq.ParquetFile(ROOT / 'data/processed/dataset_categorized.parquet').iter_batches(
            batch_size=100000, columns=columns):
        for row in batch.to_pandas().itertuples(index=False):
            if row.born_jan1 or pd.isna(row.category_primary) or (row.month == 2 and row.day == 29):
                continue
            day = offset[row.month - 1] + row.day - 1
            qids = set((row.occupations or '').split('|'))
            out['total'][day] += 1
            out['actors'][day] += bool(qids & actor)
            out['politicians'][day] += bool(qids & politicians)
            country = iso.get(row.birth_country)
            if pd.notna(country) and country not in ('GBR', 'JPN'):
                out['jan_countries_total'][day] += 1
                out['athletes_jan'][day] += bool(qids & athletes)
    return out


def fit(group, total, day, bw=30, degree=1):
    x = np.arange(-bw, bw)
    days = (day - 1 + x) % 365
    after = (x >= 0).astype(float)
    columns = [np.ones_like(x), x, x * after, after]
    if degree == 2:
        columns.extend([x ** 2, x ** 2 * after])
    X = np.column_stack(columns)
    y = np.column_stack([group[days], total[days] - group[days]])
    keep = total[days] > 0
    model = sm.GLM(y[keep], X[keep], family=sm.families.Binomial()).fit()
    phi = max(1, model.pearson_chi2 / model.df_resid)
    delta = float(model.params[3])
    se = float(model.bse[3] * np.sqrt(phi))
    normal_ci = np.exp(delta + np.array([-1, 1]) * 1.96 * se)
    t_ci = np.exp(delta + np.array([-1, 1]) * t.ppf(.975, model.df_resid) * se)
    lb = acorr_ljungbox(model.resid_pearson, lags=[3], return_df=True)
    result = dict(bandwidth=bw, degree=degree, odds_ratio=float(np.exp(delta)),
                ci_normal=normal_ci.tolist(), ci_t=t_ci.tolist(),
                verdict_normal=equivalence_verdict(*normal_ci), verdict_t=equivalence_verdict(*t_ci),
                pearson_scale=float(phi), residual_df=int(model.df_resid),
                residual_ljung_box_lag3_p=float(lb.lb_pvalue.iloc[0]))
    if degree == 2:
        b = model.params[-2:]
        cov = model.cov_params()[-2:, -2:] * phi
        statistic = float(b @ np.linalg.solve(cov, b) / 2)
        result["quadratic_terms_F"] = statistic
        result["quadratic_terms_p"] = float(f.sf(statistic, 2, model.df_resid))
    return result


def main():
    if "--counts-cache" in sys.argv:
        counts = {k: np.array(v) for k, v in json.loads(Path("/tmp/zodiac_boundary_counts.json").read_text()).items()}
    else:
        counts = aggregate()
    targets = [('actors', 204), ('actors', 235), ('politicians', 204), ('politicians', 235),
               ('athletes_jan', 2), ('athletes_jan', 80), ('athletes_jan', 50)]
    result = {}
    for group, day in targets:
        total = counts['jan_countries_total' if group == 'athletes_jan' else 'total']
        variants = [fit(counts[group], total, day, bw) for bw in (15, 20, 25, 30)]
        variants.append(fit(counts[group], total, day, 30, degree=2))
        result[f'{group}_{day}'] = variants
    Path('/tmp/zodiac_boundary_counts.json').write_text(json.dumps({k: v.tolist() for k, v in counts.items()}))
    Path('/tmp/zodiac_boundary_deep_probe.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
