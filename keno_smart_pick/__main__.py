"""python -m keno_smart_pick [--draws N] [--spots S] [--window W] [--seed X] [--out DIR]"""

import argparse
import time
from pathlib import Path

from .analysis import write_results
from .plots import make_all
from .simulate import simulate


def main() -> None:
    ap = argparse.ArgumentParser(description="Keno smart pick vs fixed vs hot vs cold numbers")
    ap.add_argument("--draws", type=int, default=10_000_000)
    ap.add_argument("--spots", type=int, default=10)
    ap.add_argument("--window", type=int, default=50, help="draws used to decide which numbers are hot or cold")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    res = simulate(a.draws, a.spots, a.window, a.seed)
    rows, extra = write_results(res, a.out)
    if not a.no_plots and a.spots == 10:
        make_all(a.out)

    print(f"{a.draws:,} draws, {a.spots} spots, seed {a.seed}, {time.time() - t0:.0f} s")
    print(f"{'strategy':8} {'mean hits':>10} {'z':>7} {'chi2':>8} {'df':>3} {'p':>7} {'hits>=3':>9}")
    for r in rows:
        print(f"{r['strategy']:8} {r['mean_hits']:10.5f} {r['z_vs_exact']:7.2f} {r['chi2']:8.2f} {r['df']:3d} "
              f"{r['p_value']:7.4f} {r['pay_3plus_rate']:9.5f}")
    print(f"exact    {rows[0]['exact_mean_hits']:10.5f} {'':7} {'':8} {'':3} {'':7} {extra['exact_pay_3plus_rate']:9.5f}")
    print(f"drawn-number frequency: chi2 {extra['number_frequency_chi2']:.1f} on {extra['number_frequency_df']} df, "
          f"p {extra['number_frequency_p']:.4f}")


if __name__ == "__main__":
    main()
