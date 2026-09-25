"""Collect comparisons and evidence from the isolated v1.3 checks."""

import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    work = Path(json.loads((HERE / "run_context.json").read_text())["workdir"])
    rows = []
    for rerun in sorted((work / "results/tables").glob("*.csv")):
        original = ROOT / "results/tables" / rerun.name
        row = {"file": rerun.name, "byte_equal": sha(rerun) == sha(original)}
        try:
            pd.testing.assert_frame_equal(pd.read_csv(original), pd.read_csv(rerun),
                                          check_exact=False, rtol=1e-9, atol=1e-12)
            row["numeric_equal"] = True
        except AssertionError as error:
            row.update(numeric_equal=False, difference=str(error))
        rows.append(row)
        (HERE / "reproduced_tables").mkdir(exist_ok=True)
        shutil.copy2(rerun, HERE / "reproduced_tables" / rerun.name)
    seasonal = "data/processed/seasonal_births.parquet"
    original_hashes = json.loads((HERE / "input_sha256.json").read_text())
    changed = [name for name, digest in original_hashes.items() if sha(ROOT / name) != digest]
    comparison = {"tolerance": {"rtol": 1e-9, "atol": 1e-12}, "tables": rows,
                  "seasonal_byte_equal": sha(work / seasonal) == sha(ROOT / seasonal),
                  "changed_original_inputs": changed}
    (HERE / "output_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    external = Path("/tmp/zodiac-clean-external-20260925")
    for source, target in [("probe.py", "external_fetch_probe.py"),
                           ("probe.json", "external_fetch_probe.json"),
                           ("local_probe.py", "data_local_probe.py"),
                           ("local_probe.json", "data_local_probe.json")]:
        if (external / source).is_file():
            shutil.copy2(external / source, HERE / target)
    print((HERE / "run_status.json").read_text())
    print(json.dumps(comparison, indent=2))
    for name in ("tests.log", "17_manifest_check.log", "13_sensitivity.log"):
        if (HERE / name).exists():
            print(name, (HERE / name).read_text()[-2200:])


if __name__ == "__main__":
    main()
