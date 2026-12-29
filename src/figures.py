"""Графики для README и отчёта (шаги 05 и 14)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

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


def plot_japan_daily(daily: pd.DataFrame, periods: pd.DataFrame, path: Path) -> None:
    """Япония, март–апрель: отношение наблюдаемого числа рождений к ожидаемому по дням."""
    def position(month, day):  # 1 марта = 0
        return (month - 3) * 31 + day - 1

    series = {g: d.assign(x=position(d["month"], d["day"])) for g, d in daily.groupby("group")}
    average = periods.set_index(["group", "period"])
    aries, cutoff, end = position(3, 21) - 0.5, position(4, 2) - 0.5, position(4, 19) + 0.5

    fig, ax = plt.subplots(figsize=(9.6, 4.6), facecolor="white")
    ax.axvspan(aries, end, color=BAND, lw=0, zorder=0)
    ax.axhline(1, color=MUTED, lw=1, zorder=1)
    ax.axvline(cutoff, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.plot(series["others"]["x"], series["others"]["obs_to_exp"], color="#a3a3a3", lw=1.5, zorder=2)
    ax.plot(series["athletes"]["x"], series["athletes"]["obs_to_exp"], "o", ms=7, color=MARK,
            mec="white", mew=1, zorder=4)
    for key, lo, hi in [("aries_before_cutoff", aries, cutoff), ("aries_after_cutoff", cutoff, end)]:
        value = average.at[("athletes", key), "obs_to_exp"]
        ax.plot([lo + 0.2, hi - 0.2], [value, value], color=MARK, lw=2.5, zorder=3)
        ax.text(lo + 0.5 if key == "aries_before_cutoff" else hi - 0.4, 0.44,
                f"в среднем {value:.2f}".replace(".", ","), fontsize=10, color=INK,
                ha="left" if key == "aries_before_cutoff" else "right")
    ax.text(aries + 0.5, 1.96, "Овен", va="center", fontsize=11, color=INK)
    ax.text(cutoff + 0.5, 1.96, "2 апреля: новая возрастная группа", va="center", fontsize=9, color=INK)
    ax.plot([], [], "o", ms=7, color=MARK, label="спортсмены")
    ax.plot([], [], color="#a3a3a3", lw=1.5, label="остальные люди из Wikidata")
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK, borderaxespad=0.2)
    ticks = [(3, 1), (3, 11), (3, 21), (4, 2), (4, 10), (4, 20), (4, 30)]
    ax.set_xticks([position(m, d) for m, d in ticks],
                  [f"{d} {'марта' if m == 3 else 'апреля'}" for m, d in ticks])
    ax.set_yticks([0.5, 0.75, 1, 1.25, 1.5, 1.75], ["0,5", "0,75", "1", "1,25", "1,5", "1,75"])
    ax.set_xlim(-0.8, position(4, 30) + 0.8)
    ax.set_ylim(0.38, 2.05)
    ax.set_ylabel("родилось / ожидалось", color=MUTED, fontsize=10)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.spines[:].set_visible(False)
    fig.subplots_adjust(left=0.085, right=0.95, top=0.88, bottom=0.09)
    fig.text(0.02, 0.935, "Япония: на дате отсечки число рождений спортсменов резко растёт",
             fontsize=13, fontweight="bold", color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def sample_note(n: float) -> str:
    return f"n = {int(n):,}".replace(",", " ")
