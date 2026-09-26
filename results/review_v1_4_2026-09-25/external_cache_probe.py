import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
m = importlib.import_module('00_fetch_external')
result = {}

class Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {'persons': [
            {'id': 'a', 'birth_date': '1950-07-23'},
            {'id': 'b', 'birth_date': '1950-07-23'},
            {'id': 'a', 'birth_date': '1950-07-23'}]}

with tempfile.TemporaryDirectory(prefix='zodiac-ep-e9f315c-') as tmp:
    root = Path(tmp)
    cache = root / 'everypolitician_persons.parquet'
    (root / 'everypolitician_countries.json').write_text(json.dumps([
        {'name': 'France', 'legislatures': [{'popolo_url': 'https://example.invalid/mock'}]}]))
    fixture = pd.DataFrame([
        {'country': 'France', 'person_id': 'a', 'birth_date': '1950-07-23'},
        {'country': 'France', 'person_id': 'b', 'birth_date': '1950-07-23'}])
    fixture_path = root / 'expected.parquet'
    fixture.to_parquet(fixture_path, index=False)
    fixture_sha = m.sha256(fixture_path)
    pd.DataFrame([{'country': 'France', 'birth_date': '1950-07-23'}]).to_parquet(cache, index=False)
    with patch.object(m, 'RAW', root), patch.object(m, 'EP_PERSONS_SHA256', fixture_sha), \
         patch.object(m.requests, 'get', return_value=Response()) as request, \
         patch.object(m.time, 'sleep'):
        m.fetch_everypolitician(False)
        result['old_cache_rebuilt'] = {
            'network_calls': request.call_count,
            'rows': pd.read_parquet(cache).to_dict('records'),
            'expected_hash_matches': m.sha256(cache) == fixture_sha}
        request.reset_mock()
        m.fetch_everypolitician(False)
        result['valid_cache_network_calls'] = request.call_count
    with patch.object(m, 'RAW', root), patch.object(m.requests, 'get', return_value=Response()), \
         patch.object(m.time, 'sleep'):
        try:
            m.fetch_everypolitician(True)
        except RuntimeError as e:
            result['unexpected_build_rejected'] = str(e)
    name = 'everypolitician_countries.json'
    url, expected = m.PINNED[name]
    with patch.object(m, 'RAW', root):
        m.fetch_pinned(name, url, expected, force=True)
    result['pinned_index'] = {'url': url, 'sha256': m.sha256(root / name),
                              'expected_matches': m.sha256(root / name) == expected}
    result['real_existing_persons_cache_hash_matches'] = (
        m.sha256(Path(__file__).resolve().parents[2] / 'data/raw/everypolitician_persons.parquet')
        == m.EP_PERSONS_SHA256)

out = Path(__file__).with_suffix('.json')
out.write_text(json.dumps(result, indent=2) + '\n')
print(out.read_text())
