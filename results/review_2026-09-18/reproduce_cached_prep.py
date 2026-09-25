"""Rebuild steps 01--04 from the local raw snapshot, in an isolated directory."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    required = [f"qlever_people_{year}.parquet" for year in range(1900, 1991)]
    required += ["place_country.parquet", "occupation_labels.parquet",
                 "owid_births_monthly.csv", "pantheon_person_2020.csv.bz2"]
    missing = [p for p in required if not (ROOT / "data/raw" / p).is_file()]
    if missing:
        raise SystemExit(f"Missing local snapshot files (no live fetch attempted): {missing}")
    work = Path(tempfile.mkdtemp(prefix="zodiac-preparation-"))
    shutil.copytree(ROOT / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "data/raw", work / "data/raw")
    shutil.copy2(ROOT / "data/manual_occupation_map.csv", work / "data/manual_occupation_map.csv")
    records = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    for name in ["01_fetch_wikidata", "02_fetch_controls", "03_clean_merge",
                 "04_occupation_taxonomy"]:
        start = time.monotonic()
        print("START", name, flush=True)
        with (HERE / (name + ".log")).open("w") as log:
            p = subprocess.run([sys.executable, "src/" + name + ".py"],
                               cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        records.append({"step": name, "exit_code": p.returncode,
                        "seconds": round(time.monotonic() - start, 2)})
        (HERE / "preparation_status.json").write_text(json.dumps(
            {"workdir": str(work), "steps": records}, indent=2))
        print(records[-1], flush=True)
        if p.returncode:
            return
    relative = ["data/interim/wikidata_all.parquet", "results/tables/data_quality.csv"]
    relative += [str(p.relative_to(ROOT)) for p in (ROOT / "data/processed").glob("*")
                 if p.is_file()]
    comparison = [{"file": rel, "sha256_original": sha(ROOT / rel),
                   "sha256_rebuilt": sha(work / rel),
                   "byte_equal": sha(ROOT / rel) == sha(work / rel)} for rel in relative]
    (HERE / "preparation_comparison.json").write_text(json.dumps(comparison, indent=2))
    (HERE / "reproduced_tables").mkdir(exist_ok=True)
    shutil.copy2(work / "results/tables/data_quality.csv",
                 HERE / "reproduced_tables/data_quality.csv")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
