"""Check what the reported Nobel chi-square test can exclude (approximation)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
row = pd.read_csv(ROOT / 'results/tables/triangulation.csv').set_index('test').loc['Nobel_sign_x_category']
n, chi2, df = int(row['n']), float(row['chi2']), int(row['df'])
min_dimension = 5  # 12 signs x 6 prize categories
sesoi = 0.05
lambda_sesoi = n * min_dimension * sesoi**2
critical = stats.chi2.ppf(0.95, df)
upper_lambda = optimize.brentq(lambda lam: stats.ncx2.cdf(chi2, df, lam) - 0.05, 0, 1000)
res = {
    'n': n, 'chi2_rounded_as_published': chi2, 'df': df,
    'cramers_v_raw_sample': float(np.sqrt(chi2 / (n * min_dimension))),
    'sesoi_population_v': sesoi,
    'approx_power_at_sesoi_alpha_05': float(stats.ncx2.sf(critical, df, lambda_sesoi)),
    'approx_one_sided_95_upper_population_v': float(np.sqrt(upper_lambda / (n * min_dimension))),
    'practical_equivalence_established': bool(upper_lambda < lambda_sesoi),
    'method': 'Noncentral chi-square approximation; rounded published statistic; diagnostic, not an exact finite-sample bound.',
}
(OUT / 'nobel_equivalence_probe.json').write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
