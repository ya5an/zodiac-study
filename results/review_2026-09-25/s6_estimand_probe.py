"""Demonstrate that exp(centered interaction) is not an ordinary conditional OR.

No full analysis frame is loaded. Uses a deterministic 2x2 counterexample and
the published S6 coefficients. Writes s6_estimand_probe.json alongside itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from stats_lib import equivalence_verdict, homogeneous_association, offset_logit_or


def contrast(beta):
    return beta[0, 0] - beta[0, 1] - beta[1, 0] + beta[1, 1]


def main():
    table = np.array([[110000, 100000], [100000, 110000]], float)[:, :, None]
    fitted = homogeneous_association(table)
    rng = np.random.default_rng(20260925)
    boot = []
    for _ in range(200):
        replicate = np.empty_like(table)
        for category in range(2):
            counts = table[:, category, 0]
            replicate[:, category, 0] = rng.multinomial(int(counts.sum()), counts / counts.sum())
        boot.append(homogeneous_association(replicate)["beta"])
    boot = np.stack(boot)
    centered_ci = np.exp(np.percentile(boot[:, 0, 0], [2.5, 97.5]))
    ordinary_ci = np.exp(np.percentile(
        boot[:, 0, 0] - boot[:, 0, 1] - boot[:, 1, 0] + boot[:, 1, 1], [2.5, 97.5]))

    frame = pd.read_csv(ROOT / "results/tables/h1_multinomial.csv")
    coeff = frame.pivot(index="sign", columns="category", values="cond_or")
    # The common conditional 2x2 OR uses FOUR centered coefficients.
    actual = (coeff.loc["Aquarius", "SPORTS"] / coeff.loc["Aquarius", "PUBLIC FIGURE"] /
              (coeff.loc["Sagittarius", "SPORTS"] / coeff.loc["Sagittarius", "PUBLIC FIGURE"]))
    result = {
        "synthetic": {
            "table": table[:, :, 0].tolist(),
            "ordinary_conditional_or": float(np.exp(contrast(fitted["beta"]))),
            "ordinary_conditional_or_ci95": ordinary_ci.tolist(),
            "ordinary_equivalence_verdict": equivalence_verdict(*ordinary_ci),
            "s6_reported_cond_or": float(np.exp(fitted["beta"][0, 0])),
            "s6_reported_ci95": centered_ci.tolist(),
            "s6_reported_equivalence_verdict": equivalence_verdict(*centered_ci),
            "bootstrap_iterations": 200,
            "seed": 20260925,
        },
        "actual_published_s6": {
            "contrast": "Aquarius versus Sagittarius, SPORTS versus PUBLIC FIGURE, within stratum",
            "ordinary_conditional_or": float(actual),
            "max_published_exp_centered_beta": float(frame.cond_or.max()),
            "note": "Contrast is a demonstration of estimand mismatch, not an astrology finding. No contrast CI is inferred from marginal coefficient CIs.",
        },
        "offset_logit_regression_check": offset_logit_or([
            {"n": 100, "obs": 10, "p": 0.1},
            {"n": 100, "obs": 50, "p": 0.1},
        ]),
    }
    output = json.dumps(result, indent=2) + "\n"
    Path(__file__).with_suffix(".json").write_text(output)
    print(output)


if __name__ == "__main__":
    main()
