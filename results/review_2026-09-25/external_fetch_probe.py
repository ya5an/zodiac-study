import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
m = importlib.import_module('00_fetch_external')
m.RAW = Path(__file__).parent / 'raw'
m.RAW.mkdir(exist_ok=True)
results = {}
for name, (url, expected) in m.PINNED.items():
    started = time.monotonic()
    try:
        m.fetch_pinned(name, url, expected, force=False)
        results[name] = {'ok': True, 'sha256': m.sha256(m.RAW / name)}
    except Exception as e:
        results[name] = {'ok': False, 'error': str(e)}
    results[name]['seconds'] = time.monotonic() - started
    print(name, results[name], flush=True)
for name, fn in [('nobel_laureates.json', m.fetch_nobel),
                 ('everypolitician_persons.parquet', m.fetch_everypolitician)]:
    started = time.monotonic()
    try:
        fn(force=False)
        results[name] = {'ok': True, 'sha256': m.sha256(m.RAW / name)}
    except Exception as e:
        results[name] = {'ok': False, 'error': str(e)}
    results[name]['seconds'] = time.monotonic() - started
    print(name, results[name], flush=True)
Path(__file__).with_suffix('.json').write_text(json.dumps(results, indent=2) + '\n')
