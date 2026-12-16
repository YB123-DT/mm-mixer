"""Render Figures 3 and 4 from the original CSVs in the MM-Mixer palette."""
import csv
from pathlib import Path
from statistics import mean
from subprocess import check_output

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
FONTS = [FontProperties(fname=check_output(
    ["kpsewhich", f"TeXGyreTermesX-{style}.otf"], text=True).strip())
    for style in ("Regular", "Bold")]
BLUE, LIGHT, GREEN, PEACH, LILAC = "#89b4e5", "#ddebf7", "#e9f3e3", "#fff1df", "#f1ebf8"


def records(path):
    with (ROOT / "results" / path).open() as source:
        return list(csv.DictReader(source))


def canvas(height=147):
    fig = plt.figure(figsize=(240/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 240), ylim=(height, 0))
    ax.axis("off")
    return ax


def text(ax, x, y, s, size=8.6, bold=False, align="center"):
    ax.text(x, y, s, fontproperties=FONTS[bold], fontsize=size, ha=align, va="center")


def panel(ax, x, y, w, h, color, r=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=color, ec="black", lw=.52))


def bar(ax, x, y, w, color, h=5):
    ax.add_patch(Rectangle((x, y-h/2), w, h, fc=color, ec="black", lw=.38))


def save(ax, name):
    ax.figure.savefig(ROOT / "paper" / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(ax.figure)


def agreement():
    data = [r for r in records("o2_kd_consensus/summary.csv")
            if r["dataset"] == "iemocap" and r["group"].startswith("label_")]
    assert len(data) == 6
    ax = canvas()
    panel(ax, 1, 1, 238, 145, LILAC, 8)
    panel(ax, 5, 20, 230, 122, "white")
    bar(ax, 11, 11, 11, BLUE)
    text(ax, 46, 11, "Same turn", 8.7, True)
    bar(ax, 84, 11, 11, LIGHT)
    text(ax, 123, 11, "Within class", 8.7, True)
    text(ax, 212, 11, "Gap (pp)", 8.7, True)
    ax.plot([190, 190], [20, 142], lw=.42, color="black")
    data.sort(key=lambda r: float(r["shuffled_pct"])-float(r["common_pct"]))
    for i, row in enumerate(data):
        y = 31 + i*20
        if i:
            ax.plot([6, 234], [y-10]*2, lw=.32, color="#b7bdc9")
        text(ax, 10, y, row["group"][6:].title(), align="left")
        a, b = float(row["common_pct"]), float(row["shuffled_pct"])
        assert 0 <= b <= a <= 100
        for dy, value, color in [(-3.9, a, BLUE), (3.9, b, LIGHT)]:
            bar(ax, 56, y+dy, value*1.06, color)
            text(ax, 59+value*1.06, y+dy, f"{value:.1f}%", 7.6, align="left")
        text(ax, 212, y, f"+{a-b:.1f}", 9.1, True)
    save(ax, "agreement")


def paired():
    data = {(r["dataset"], r["mode"], int(r["seed"])): float(r["wf1"])
            for r in records("o2_candidate/peaks.csv")}
    ax = canvas(133)
    for x, title in [(19, "Seed"), (54, "Random"), (105, "Strongest"), (186, "WF1 gain (points)")]:
        text(ax, x, 8, title, 8.6, True)
    for i, (dataset, color) in enumerate([("iemocap", GREEN), ("meld", PEACH)]):
        top = 14 + i*60
        panel(ax, 1, top, 238, 58, color, 7)
        panel(ax, 5, top+15, 230, 39, "white")
        text(ax, 10, top+8, dataset.upper(), 9.2, True, "left")
        gains = []
        for j, seed in enumerate([0, 1, 42]):
            a, b = data[dataset, "K5", seed], data[dataset, "K4", seed]
            assert 0 < b-a <= 3
            gains.append(b-a)
            y = top+22+j*12.5
            text(ax, 19, y, str(seed))
            text(ax, 54, y, f"{a:.2f}")
            ax.annotate("", xy=(87, y), xytext=(71, y),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=.55,
                                        shrinkA=0, shrinkB=0, mutation_scale=6))
            text(ax, 105, y, f"{b:.2f}", bold=True)
            bar(ax, 132, y, 23*(b-a), BLUE, 6)
            text(ax, 229, y, f"+{b-a:.2f}", 8.6, True, "right")
        text(ax, 229, top+8, f"Mean  +{mean(gains):.2f}", 9.2, True, "right")
    save(ax, "paired")


if __name__ == "__main__":
    agreement()
    paired()
