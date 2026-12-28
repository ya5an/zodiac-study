"""Общий график отношений шансов с 95%-ми ДИ для README (шаги 05 и 14)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SESOI = 1.10  # порог практической значимости OR, PREREGISTRATION §6
INK, MUTED, BAND, MARK = "#191919", "#666666", "#eeeeee", "#257de0"


def inside_zone(rows: list[dict]) -> bool:
    """Все интервалы целиком внутри зоны эквивалентности [1/SESOI, SESOI]."""
    return all(r["lo"] > 1 / SESOI and r["hi"] < SESOI for r in rows)


def plot_odds_ratios(rows: list[dict], title: str, path: Path) -> None:
    """Строки rows: label, note, or, lo, hi. Серым показана зона эквивалентности."""
    limit = max(1.16, *(1.02 * r["hi"] for r in rows), *(1.02 / r["lo"] for r in rows))
    bottom = len(rows) - 0.4
    axes_height, below, above = 0.555 * (bottom + 1), 0.629, 0.518  # дюймы
    height = axes_height + below + above

    fig, ax = plt.subplots(figsize=(9.6, height), facecolor="white")
    side = ax.get_yaxis_transform()  # x — доля ширины осей, y — номер строки
    ax.axvspan(1 / SESOI, SESOI, color=BAND, lw=0, zorder=0)
    ax.axvline(1, color=MUTED, lw=1, zorder=1)
    for y, r in enumerate(rows):
        ax.plot([r["lo"], r["hi"]], [y, y], color=MARK, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["or"], y, "o", ms=9, color=MARK, mec="white", mew=1.5, zorder=3)
        value = f"{r['or']:.3f} [{r['lo']:.3f}; {r['hi']:.3f}]".replace(".", ",")
        ax.text(1.02, y, value, transform=side, va="center", fontsize=10, color=INK)
        ax.text(-0.02, y - 0.13, r["label"], transform=side, va="center", ha="right",
                fontsize=11, color=INK)
        ax.text(-0.02, y + 0.2, r["note"], transform=side, va="center", ha="right",
                fontsize=9, color=MUTED)
    ax.text(1.02, -0.72, "Отношение шансов [95%-й ДИ]", transform=side, va="center",
            fontsize=9, color=MUTED)
    ax.text(1, -0.72, "зона практически незначимых различий", va="center", ha="center",
            fontsize=9, color=MUTED, bbox={"fc": BAND, "ec": "none", "pad": 2})
    ax.text(0.99, bottom + 0.75, "← знак реже ожидаемого", ha="right", fontsize=10, color=MUTED)
    ax.text(1.01, bottom + 0.75, "знак чаще ожидаемого →", ha="left", fontsize=10, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(1 / limit, limit)
    ax.set_ylim(bottom, -1)
    ax.set_xticks([1 / SESOI, 0.95, 1, 1.05, SESOI], ["1/1,10", "0,95", "1", "1,05", "1,10"])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.27, right=0.75, top=1 - above / height, bottom=below / height)
    fig.text(0.02, 1 - 0.259 / height, title, fontsize=13, fontweight="bold", color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def sample_note(n: float) -> str:
    return f"n = {int(n):,}".replace(",", " ")
