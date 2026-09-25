"""Recheck v1.3 in an isolated tree. Does not alter project inputs or results."""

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


def main():
    work = Path(tempfile.mkdtemp(prefix="zodiac-v13-check-"))
    for name in ("src", "tests", "data/processed", "data/reference"):
        shutil.copytree(ROOT / name, work / name,
                        ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("requirements.txt", "DATA_MANIFEST.md", "PREREGISTRATION.md",
                 "data/manual_occupation_map.csv", "data/zodiac_profession_hypotheses.csv"):
        shutil.copy2(ROOT / name, work / name)
    (work / "results/tables").mkdir(parents=True)
    (work / "results/figures").mkdir()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    context = {"workdir": str(work), "python": sys.executable,
               "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                  text=True).strip(),
               "primary_without_raw": True}
    (HERE / "run_context.json").write_text(json.dumps(context, indent=2))
    protected = [p for folder in ("src", "tests", "data/processed", "data/reference",
                                  "results/tables", "notebooks")
                 for p in (ROOT / folder).rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts]
    protected += [ROOT / f for f in ("README.md", "DATA_MANIFEST.md", "PREREGISTRATION.md",
                                      "results/REPORT.md")]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in protected}
    (HERE / "input_sha256.json").write_text(json.dumps(hashes, indent=2))
    records = []

    def run(name, args):
        print("START", name, flush=True)
        start = time.monotonic()
        with (HERE / (name + ".log")).open("w") as out:
            process = subprocess.run([sys.executable, *args], cwd=work, env=env,
                                     stdout=out, stderr=subprocess.STDOUT)
        row = {"step": name, "exit_code": process.returncode,
               "seconds": round(time.monotonic() - start, 2)}
        records.append(row)
        (HERE / "run_status.json").write_text(json.dumps(records, indent=2))
        print(row, flush=True)

    run("tests", ["-m", "pytest", "tests/", "-q"])
    run("05_clean_tracked_primary", ["src/05_analysis_primary.py"])
    run("06_clean_tracked_robustness", ["src/06_analysis_robustness.py"])
    (work / "data/raw").mkdir()
    for name in ("pantheon_person_2020.csv.bz2", "transfermarkt_players.csv",
                 "nobel_laureates.json", "everypolitician_countries.json",
                 "everypolitician_persons.parquet"):
        if (ROOT / "data/raw" / name).exists():
            shutil.copy2(ROOT / "data/raw" / name, work / "data/raw" / name)
    run("17_manifest_check", ["src/17_data_manifest.py", "--check"])
    for name in ("02_fetch_controls", "08_verify_dates", "09_triangulation",
                 "10_exploratory_battery", "11_anomaly_investigation", "12_seasonality_shape",
                 "13_sensitivity", "14_internal_baseline", "18_boundary_discontinuity"):
        run(name, ["src/" + name + ".py"])


if __name__ == "__main__":
    main()
