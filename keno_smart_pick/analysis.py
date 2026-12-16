"""Statistics for the simulated hit counts: chi-square tests against the exact distribution."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats

from .exact import expected_hits, hit_probabilities_float
from .simulate import STRATEGIES


def pooled_bins(probs: list[float], n: int, min_expected: float = 5.0) -> list[list[int]]:
    """Group hit counts (0..spots) so that every group expects at least `min_expected` draws.

    Rare tail counts (for example 10 hits out of 10) are merged into their neighbour,
    the usual rule of thumb for a chi-square goodness-of-fit test.
    """
    groups: list[list[int]] = [[h] for h in range(len(probs))]
    while len(groups) > 1 and min(n * sum(probs[h] for h in g) for g in groups) < min_expected:
        i = min(range(len(groups)), key=lambda k: sum(probs[h] for h in groups[k]))
        j = i - 1 if i > 0 else i + 1
        a, b = sorted((i, j))
        groups[a] = groups[a] + groups[b]
        del groups[b]
    return groups


def chi_square_gof(counts: np.ndarray, probs: list[float]) -> dict:
    """Chi-square goodness of fit of observed hit counts against the exact probabilities."""
    n = int(counts.sum())
    groups = pooled_bins(probs, n)
    obs = np.array([counts[g].sum() for g in groups], dtype=float)
    exp = np.array([n * sum(probs[h] for h in g) for g in groups])
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    df = len(groups) - 1
    return {"chi2": chi2, "df": df, "p_value": float(stats.chi2.sf(chi2, df)), "bins": len(groups)}


def summarise(result: dict) -> tuple[list[dict], dict]:
    """Per-strategy summary rows plus a few extra checks."""
    spots = result["spots"]
    n = result["n_draws"]
    probs = hit_probabilities_float(spots)
    mean_exact = float(expected_hits(spots))
    var_exact = sum(p * (h - mean_exact) ** 2 for h, p in enumerate(probs))
    sd = var_exact ** 0.5
    smart = result["hits"]["smart"].astype(np.int64)

    rows = []
    for name in STRATEGIES:
        hits = result["hits"][name]
        counts = np.bincount(hits, minlength=spots + 1)
        g = chi_square_gof(counts, probs)
        mean = float(hits.mean())
        se = sd / n ** 0.5
        diff = hits.astype(np.int64) - smart                   # same draws, so a paired difference
        diff_se = float(diff.std(ddof=1)) / n ** 0.5
        rows.append({
            "strategy": name,
            "draws": n,
            "mean_hits": round(mean, 5),
            "exact_mean_hits": mean_exact,
            "z_vs_exact": round((mean - mean_exact) / se, 3),
            "chi2": round(g["chi2"], 3),
            "df": g["df"],
            "p_value": round(g["p_value"], 4),
            "paired_diff_vs_smart": round(float(diff.mean()), 5) if name != "smart" else 0.0,
            "paired_diff_se": round(diff_se, 5) if name != "smart" else 0.0,
            "pay_3plus_rate": round(float((hits >= 3).mean()), 5),
        })
    exact_pay3 = float(sum(probs[3:]))
    drawn = result["drawn_freq"]
    exp_drawn = drawn.sum() / len(drawn)
    chi_numbers = float(((drawn - exp_drawn) ** 2 / exp_drawn).sum())
    extra = {
        "exact_pay_3plus_rate": exact_pay3,
        "exact_sd_hits": sd,
        "number_frequency_chi2": chi_numbers,
        "number_frequency_df": len(drawn) - 1,
        "number_frequency_p": float(stats.chi2.sf(chi_numbers, len(drawn) - 1)),
    }
    return rows, extra


def write_results(result: dict, outdir: Path) -> tuple[list[dict], dict]:
    outdir.mkdir(parents=True, exist_ok=True)
    spots, n = result["spots"], result["n_draws"]
    probs = hit_probabilities_float(spots)

    rows, extra = summarise(result)
    with open(outdir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    with open(outdir / "hit_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hits", "exact_probability", "exact_expected"] + [f"{s}_observed" for s in STRATEGIES])
        counts = {s: np.bincount(result["hits"][s], minlength=spots + 1) for s in STRATEGIES}
        for h in range(spots + 1):
            w.writerow([h, f"{probs[h]:.10e}", f"{n * probs[h]:.2f}"] + [int(counts[s][h]) for s in STRATEGIES])

    with open(outdir / "number_frequency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "drawn"] + [f"{s}_on_ticket" for s in STRATEGIES])
        for k in range(len(result["drawn_freq"])):
            w.writerow([k + 1, int(result["drawn_freq"][k])] + [int(result["picked_freq"][s][k]) for s in STRATEGIES])

    checkpoints = sorted({int(x) for x in np.geomspace(1000, n, 60)})
    with open(outdir / "convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["draws", "exact_mean", "band_3se"] + [f"{s}_mean_hits" for s in STRATEGIES])
        mean_exact = spots * 20 / 80
        sd = extra["exact_sd_hits"]
        cums = {s: np.cumsum(result["hits"][s], dtype=np.int64) for s in STRATEGIES}
        for c in checkpoints:
            w.writerow([c, mean_exact, f"{3 * sd / c ** 0.5:.6f}"] + [f"{cums[s][c - 1] / c:.6f}" for s in STRATEGIES])
    return rows, extra
