"""Compare isolated v1.4 reproduction with published results; verify no tracked edits."""
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
WORK = Path('/tmp/zodiac-v14-check-20260925')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


results = {}
(OUT / 'reproduced_tables').mkdir(exist_ok=True)
for name in ('sensitivity.csv', 'h1_multinomial.csv'):
    original = ROOT / 'results/tables' / name
    reproduced = WORK / 'results/tables' / name
    a, b = pd.read_csv(original), pd.read_csv(reproduced)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)
    results[name] = {
        'rows': len(b), 'numerical_match': True,
        'byte_match': original.read_bytes() == reproduced.read_bytes(),
        'published_sha256': sha(original), 'reproduced_sha256': sha(reproduced),
    }
    shutil.copy2(reproduced, OUT / 'reproduced_tables' / name)

detail = pd.read_csv(WORK / 'results/tables/h1_multinomial.csv')
results['s6_verdicts'] = detail.equivalence.value_counts().to_dict()
results['s6_effects'] = detail.loc[detail.equivalence == 'effect'].to_dict('records')
before = json.loads((OUT / 'tracked_before.json').read_text())
results['changed_tracked_files'] = [
    p for p, digest in before.items()
    if not (ROOT / p).is_file() or sha(ROOT / p) != digest
]
assert not results['changed_tracked_files'], results['changed_tracked_files']
(OUT / 'output_comparison.json').write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
