"""Charts from the CSV files in results/."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"smart": "#0E7C86", "fixed": "#7A4DD8", "hot": "#D9480F", "cold": "#3B5BDB"}


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def make_all(resdir: Path) -> list[Path]:
    resdir = Path(resdir)
    out = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. hit distribution against the exact curve
    hc = _read(resdir / "hit_counts.csv")
    strategies = [k[:-9] for k in hc[0] if k.endswith("_observed")]
    h = np.array([int(r["hits"]) for r in hc])
    exact = np.array([float(r["exact_expected"]) for r in hc])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    a1.bar(h, exact, color="#d0d5dd", label="exact (hypergeometric)")
    w = 0.8 / len(strategies)
    for i, s in enumerate(strategies):
        obs = np.array([int(r[f"{s}_observed"]) for r in hc])
        a1.plot(h + (i - (len(strategies) - 1) / 2) * w, obs, "o", ms=4, color=COLORS[s], label=s)
    a1.set_yscale("log")
    a1.set_xlabel("numbers hit on a 10-spot ticket")
    a1.set_ylabel("draws (log scale)")
    a1.set_title("Hit counts over 10 million draws")
    a1.legend(frameon=False, fontsize=8)
    for i, s in enumerate(strategies):
        obs = np.array([int(r[f"{s}_observed"]) for r in hc])
        mask = exact >= 5
        z = (obs - exact) / np.sqrt(exact)
        a2.plot(h[mask] + (i - 1.5) * 0.15, z[mask], "o", ms=4, color=COLORS[s], label=s)
    a2.axhline(0, color="#667085", lw=1)
    a2.axhspan(-2, 2, color="#98a2b3", alpha=0.2)
    a2.set_xlabel("numbers hit")
    a2.set_ylabel("(observed - exact) / sqrt(exact)")
    a2.set_title("Distance from exact, in standard errors")
    fig.tight_layout()
    p = resdir / "hit_distribution.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)

    # 2. convergence
    cv = _read(resdir / "convergence.csv")
    n = np.array([int(r["draws"]) for r in cv])
    band = np.array([float(r["band_3se"]) for r in cv])
    exact_mean = float(cv[0]["exact_mean"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(n, exact_mean - band, exact_mean + band, color="#98a2b3", alpha=0.3, label="exact mean ± 3 standard errors")
    ax.axhline(exact_mean, color="#667085", lw=1)
    for s in strategies:
        ax.plot(n, [float(r[f"{s}_mean_hits"]) for r in cv], color=COLORS[s], lw=1.4, label=s)
    ax.set_xscale("log")
    ax.set_xlabel("draws played")
    ax.set_ylabel("average hits per draw")
    ax.set_title("All four strategies settle on 2.5 hits")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    p = resdir / "convergence.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)

    # 3. how often each number was drawn and how often "hot" put it on the ticket
    nf = _read(resdir / "number_frequency.csv")
    num = np.array([int(r["number"]) for r in nf])
    drawn = np.array([int(r["drawn"]) for r in nf])
    hot = np.array([int(r["hot_on_ticket"]) for r in nf])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    a1.bar(num, drawn / drawn.mean(), color="#0E7C86")
    a1.axhline(1, color="#667085", lw=1)
    a1.set_ylim(0.99, 1.01)
    a1.set_title("Times each number was drawn (1.00 = average)")
    a1.set_xlabel("number")
    a2.bar(num, hot / hot.mean(), color="#D9480F")
    a2.axhline(1, color="#667085", lw=1)
    a2.set_title("Times each number was on the hot ticket (1.00 = average)")
    a2.set_xlabel("number")
    fig.tight_layout()
    p = resdir / "number_frequency.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)
    return out
