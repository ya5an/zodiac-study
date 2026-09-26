"""Compare regenerated tables/figures and detect changes to tracked files."""
import hashlib
import json
from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
WORK = Path('/tmp/zodiac-v16-check-20260926')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

result = {'tables': {}, 'figures': {}}
(OUT / 'reproduced_tables').mkdir(exist_ok=True)
for got in sorted((WORK / 'results/tables').glob('*.csv')):
    if got.name in ('negative_controls.csv', 'triangulation.csv'):
        continue  # unchanged tables copied only to execute notebook 02
    expected = ROOT / 'results/tables' / got.name
    a, b = pd.read_csv(expected), pd.read_csv(got)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)
    result['tables'][got.name] = {'rows': len(b), 'numerical_match': True,
        'byte_match': digest(got) == digest(expected), 'sha256': digest(got)}
    shutil.copy2(got, OUT / 'reproduced_tables' / got.name)
for got in sorted((WORK / 'results/figures').glob('*.png')):
    expected = ROOT / 'results/figures' / got.name
    result['figures'][got.name] = {'byte_match': digest(got) == digest(expected)}
before = json.loads((OUT / 'tracked_before.json').read_text())
result['changed_tracked_files'] = [p for p, sha in before.items()
    if not (ROOT / p).is_file() or digest(ROOT / p) != sha]
assert not result['changed_tracked_files']
(OUT / 'output_comparison.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
