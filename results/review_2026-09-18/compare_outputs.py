"""Compare isolated rerun outputs to the untouched published artifacts."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    context = json.loads((HERE / "run_context.json").read_text())
    work = Path(context["workdir"])
    records = []
    for original in sorted((ROOT / "results/tables").glob("*.csv")):
        rerun = work / "results/tables" / original.name
        if not rerun.exists() and (HERE / "preparation_status.json").exists():
            prep = json.loads((HERE / "preparation_status.json").read_text())
            rerun = Path(prep["workdir"]) / "results/tables" / original.name
        row = {"file": original.name, "reproduced": rerun.exists(),
               "mode": "live_network" if original.name == "julian_spotcheck.csv"
               else "local_snapshot"}
        if rerun.exists():
            a, b = pd.read_csv(original), pd.read_csv(rerun)
            row.update(rows=len(b), sha256_original=digest(original),
                       sha256_rerun=digest(rerun),
                       byte_equal=digest(original) == digest(rerun))
            try:
                pd.testing.assert_frame_equal(a, b, check_exact=False,
                                              rtol=1e-10, atol=1e-12)
                row["numeric_equal"] = True
            except AssertionError as error:
                row.update(numeric_equal=False, difference=str(error))
            dest = HERE / "reproduced_tables" / original.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copy2(rerun, dest)
        records.append(row)
    figures = []
    for original in sorted((ROOT / "results/figures").glob("*.png")):
        rerun = work / "results/figures" / original.name
        if not rerun.exists():
            continue
        figures.append({"file": original.name,
                        "byte_equal": digest(original) == digest(rerun),
                        "pixel_equal": bool(np.array_equal(
                            np.asarray(Image.open(original)),
                            np.asarray(Image.open(rerun))))})
    result = {"csv_tolerance": {"rtol": 1e-10, "atol": 1e-12},
              "tables": records, "figures": figures}
    (HERE / "output_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for row in records:
        print(row["file"], "MATCH" if row.get("numeric_equal") else
              "DIFF" if row["reproduced"] else "NOT RUN")
    print("figures", figures)


if __name__ == "__main__":
    main()
