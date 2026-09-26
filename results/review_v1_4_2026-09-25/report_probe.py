"""Audit the two new S6 prose claims against the published detail table."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / 'results/tables/h1_multinomial.csv')
sports = df.category_a.eq('SPORTS') | df.category_b.eq('SPORTS')
positive_other = df.loc[~sports & df.sim_ci_lo.gt(1)]
result = {
    'non_sports_positive_ci_count': len(positive_other),
    'non_sports_positive_ci_verdicts': positive_other.equivalence.value_counts().to_dict(),
    'non_sports_positive_ci_null_confirmed': positive_other.loc[
        positive_other.equivalence.eq('null_confirmed')
    ].to_dict('records'),
    'non_sports_point_estimate_above_1_10': int((~sports & df.cond_or.gt(1.1)).sum()),
    'non_sports_confirmed_effects': int((~sports & df.equivalence.eq('effect')).sum()),
}
(OUT / 'report_probe.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
