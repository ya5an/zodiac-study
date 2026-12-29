"""Графики для README и отчёта (шаги 05, 10 и 14)."""

import textwrap
from decimal import ROUND_HALF_UP, Decimal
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


def claim_status(lo: float, hi: float, p_fdr: float) -> str:
    """Группа утверждения на графике: small — весь интервал внутри зоны эквивалентности,
    different — выходит за неё и отличие от 1 значимо, unclear — данных мало."""
    if inside_zone([{"lo": lo, "hi": hi}]):
        return "small"
    return "different" if p_fdr < 0.05 else "unclear"


def percent(odds_ratio: float) -> str:
    """OR 1.05 → «+5%»: на сколько процентов шансы выше или ниже ожидаемых."""
    value = int(((Decimal(str(odds_ratio)) - 1) * 100).quantize(Decimal(1), ROUND_HALF_UP))
    return "0%" if value == 0 else f"{'+' if value > 0 else '−'}{abs(value)}%"


def plot_claims_by_sign(rows: list[dict], people: int, untested: int, path: Path) -> None:
    """Набор популярных утверждений; картинка понятна отдельно от README.

    Строки rows по порядку знаков: sign, label, or, lo, hi, status (claim_status).
    people — сколько разных людей вошло в расчёт, untested — сколько утверждений не проверено.
    """
    grey = "#8a8a8a"
    colors = {"small": MARK, "unclear": grey, "different": INK}
    width, height, above, below = 8.0, 10.75, 1.8, 1.72  # дюймы
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0.42, below / height, 0.48, 1 - (above + below) / height])
    side = ax.get_yaxis_transform()  # x — доля ширины осей, y — номер строки
    ax.axvspan(1 / SESOI, SESOI, color=BAND, lw=0, zorder=0)
    ax.axvline(1, color=MUTED, lw=1, zorder=1)
    for y, r in enumerate(rows):
        color, hollow = colors[r["status"]], r["status"] == "unclear"
        ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=1.2 if hollow else 1.8,
                solid_capstyle="round", zorder=2)
        ax.plot(r["or"], y, "o", ms=6, color="white" if hollow else color,
                mec=color if hollow else "white", mew=1.3 if hollow else 0.8, zorder=3)
        if y == 0 or r["sign"] != rows[y - 1]["sign"]:
            ax.text(-0.81, y, r["sign"], transform=side, va="center", fontsize=10.5,
                    fontweight="bold", color=INK)
            if y:
                ax.plot([-0.81, 1.155], [y - 0.5, y - 0.5], transform=side, color="#dddddd",
                        lw=0.7, clip_on=False, zorder=0)
        ax.text(-0.505, y, r["label"], transform=side, va="center", fontsize=10, color=INK)
        ax.text(1.15, y, percent(r["or"]), transform=side, va="center", ha="right",
                fontsize=10, color=INK)
    ax.text(0.99, -1.05, "← реже ожидаемого", ha="right", va="center", fontsize=9.5, color=MUTED)
    ax.text(1.01, -1.05, "чаще ожидаемого →", ha="left", va="center", fontsize=9.5, color=MUTED)
    limit = max(1.31, *(1.02 * r["hi"] for r in rows), *(1.02 / r["lo"] for r in rows))
    ax.set_xscale("log")
    ax.set_xlim(1 / limit, limit)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xticks([0.8, 1 / SESOI, 1, SESOI, 1.25], ["−20%", "−9%", "0", "+10%", "+25%"])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.spines[:].set_visible(False)

    def write(y, text, **style):  # y — дюймы от верхнего края
        fig.text(0.03, 1 - y / height, text, va="top", **style)

    write(0.2, f"Знаки зодиака и профессии: статистическая\nпроверка {len(rows)} популярного утверждения",
          fontsize=16, fontweight="bold", color=INK, linespacing=1.2)
    millions = f"{people / 1e6:.1f}".replace(".", ",")
    write(0.84, f"По биографиям {millions} млн известных людей", fontsize=10.5, color=MUTED)
    legend = fig.add_axes([0, 1 - 1.42 / height, 1, 0.25 / height])
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    legend.axis("off")
    for x, status, text in [(0.04, "small", "отличие небольшое или его нет"),
                            (0.365, "unclear", "мало данных, вывода нет"),
                            (0.635, "different", "реже ожидаемого, а не чаще")]:
        hollow = status == "unclear"
        legend.plot(x, 0.5, "o", ms=7, color="white" if hollow else colors[status],
                    mec=colors[status], mew=1.3)
        legend.text(x + 0.018, 0.5, text, va="center", fontsize=9.5, color=INK)
    notes = [
        "Точка — насколько шансы встретить знак среди людей профессии отличаются от ожидаемых, "
        "линия — погрешность (95%-й интервал). Ожидание учитывает, что в разные месяцы рождается "
        "разное число людей. Серая полоса — отличия примерно до 10%, которые заранее решили "
        "считать незначительными.",
        "Утверждения вида «Львы чаще становятся актёрами» собраны с популярных сайтов, по три "
        f"на знак. Ещё {untested} не проверяли: для них нет подходящей категории профессий. "
        "Выводы — только об известных людях из Wikidata."]
    write(height - below + 0.42, "\n".join(textwrap.fill(note, 104) for note in notes),
          fontsize=8.6, color=MUTED, linespacing=1.4)
    write(height - 0.28, "Данные: Wikidata, 29 ноября 2026 года, люди 1900–1990 годов рождения. "
          "Код: github.com/ya5an/zodiac-study", fontsize=8.6, color=INK)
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
