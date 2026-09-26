"""Run changed analysis stages in an isolated copy prepared by the reviewer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
WORK = Path('/tmp/zodiac-v15-check-20260926')
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
jobs = [('tests', ['-m', 'pytest', '-q'], ROOT),
        ('manifest', ['src/17_data_manifest.py', '--check'], ROOT)]
for number in ('05', '06', '09', '10', '11', '12', '13', '14', '18'):
    script = next((WORK / 'src').glob(number + '_*.py'))
    jobs.append((script.stem, [str(script)], WORK))
status = {}
for name, args, cwd in jobs:
    start = time.monotonic()
    with (OUT / (name + '.log')).open('w') as log:
        proc = subprocess.run([sys.executable, *args], cwd=cwd, env=ENV,
                              stdout=log, stderr=subprocess.STDOUT)
    status[name] = {'returncode': proc.returncode, 'seconds': round(time.monotonic()-start, 2)}
    (OUT / 'run_status.json').write_text(json.dumps(status, indent=2))
    print(name, status[name], flush=True)
