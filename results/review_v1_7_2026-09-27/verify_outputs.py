"""Compare isolated v1.7 rerun with published outputs; never writes production files."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
WORK = (Path.home()/'.local/share/zodiac-study/review-work/v17-ad3bf11')
report = {}
for name in ('sensitivity.csv', 'h1_multinomial.csv', 'boundary_discontinuity.csv',
             'boundary_spec_grid.csv', 'internal_baseline_no_athletes.csv'):
    a = ROOT / 'results/tables' / name
    b = WORK / 'results/tables' / name
    x, y = pd.read_csv(a), pd.read_csv(b)
    pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-9, atol=1e-12)
    report[name] = {'rows': len(x), 'numerical_match': True,
                    'byte_match': a.read_bytes() == b.read_bytes()}
    (OUT / 'reproduced_tables').mkdir(exist_ok=True)
    shutil.copy2(b, OUT / 'reproduced_tables' / name)
for stem in ('02_primary_analysis', '03_report'):
    a = json.loads((ROOT / 'notebooks' / (stem + '.ipynb')).read_text())
    b = json.loads((OUT / (stem + '_verified.ipynb')).read_text())
    def images(nb):
        return [o['data']['image/png'] for c in nb['cells'] for o in c.get('outputs', [])
                if 'image/png' in o.get('data', {})]
    def normalize(imgs):
        return [''.join(x).strip() if isinstance(x, list) else x.strip() for x in imgs]
    errors = [o for c in b['cells'] for o in c.get('outputs', []) if o.get('output_type') == 'error']
    assert not errors
    assert normalize(images(a)) == normalize(images(b))
    report[stem] = {'execution_ok': True, 'png_byte_match': True, 'n_png': len(images(a))}
hashes = json.loads((OUT / 'original_hashes.json').read_text())
changed = [p for p, sha in hashes.items() if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != sha]
assert not changed, changed
report['tracked_files_unchanged'] = True
(OUT / 'verification.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
