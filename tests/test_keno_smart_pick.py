import csv
import itertools
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from scipy import stats

from keno_smart_pick import hit_probabilities, simulate
from keno_smart_pick.analysis import chi_square_gof, pooled_bins
from keno_smart_pick.simulate import _extreme_ticket, _random_subsets

RESULTS = Path(__file__).resolve().parent.parent / "results"


def test_probabilities_sum_to_one_and_mean():
    for spots in (1, 4, 10):
        p = hit_probabilities(spots)
        assert sum(p) == 1
        assert sum(h * q for h, q in enumerate(p)) == Fraction(spots * 20, 80)


def test_known_values_ten_spots():
    p = hit_probabilities(10)
    assert p[10] == Fraction(comb(20, 10), comb(80, 10))        # all ten spots drawn
    assert abs(float(p[10]) - 1.1221189513e-7) < 1e-16
    assert abs(float(p[0]) - 0.045790700789) < 1e-12


def test_formula_matches_brute_force_on_small_board():
    board, drawn, spots = 9, 4, 3
    ticket = {0, 1, 2}
    tally = [0] * (spots + 1)
    for draw in itertools.combinations(range(board), drawn):
        tally[len(ticket & set(draw))] += 1
    total = comb(board, drawn)
    assert [Fraction(t, total) for t in tally] == hit_probabilities(spots, board, drawn)


def test_random_subsets_have_exact_size():
    rng = np.random.default_rng(1)
    m = _random_subsets(rng, 500, 20)
    assert (m.sum(axis=1) == 20).all()


def test_extreme_ticket_picks_top_and_bottom_counts():
    rng = np.random.default_rng(1)
    counts = np.arange(80)[None, :].repeat(3, axis=0)            # number k+1 has count k
    hot = _extreme_ticket(counts, rng, 10, hottest=True)
    cold = _extreme_ticket(counts, rng, 10, hottest=False)
    assert set(np.flatnonzero(hot[0])) == set(range(70, 80))
    assert set(np.flatnonzero(cold[0])) == set(range(10))


def test_pooled_bins_have_enough_expected_draws():
    probs = [float(x) for x in hit_probabilities(10)]
    groups = pooled_bins(probs, 10_000_000)
    assert sorted(h for g in groups for h in g) == list(range(11))
    assert all(10_000_000 * sum(probs[h] for h in g) >= 5 for g in groups)


def test_chi_square_matches_scipy():
    probs = [float(x) for x in hit_probabilities(10)]
    counts = np.round(np.array(probs) * 1_000_000).astype(int)
    counts[3] += 400
    counts[4] -= 400
    g = chi_square_gof(counts, probs)
    groups = pooled_bins(probs, int(counts.sum()))
    obs = [counts[x].sum() for x in groups]
    exp = [counts.sum() * sum(probs[h] for h in x) for x in groups]
    ref = stats.chisquare(obs, exp)
    assert abs(g["chi2"] - ref.statistic) < 1e-6
    assert abs(g["p_value"] - ref.pvalue) < 1e-9


def test_simulation_matches_exact_distribution():
    n = 400_000
    res = simulate(n_draws=n, spots=10, seed=7, chunk=50_000)
    probs = [float(x) for x in hit_probabilities(10)]
    for name, hits in res["hits"].items():
        counts = np.bincount(hits, minlength=11)
        assert abs(hits.mean() - 2.5) < 5 * (1.2890 / n ** 0.5)       # five standard errors
        assert chi_square_gof(counts, probs)["p_value"] > 1e-4, name
    assert res["drawn_freq"].sum() == n * 20


def test_fixed_strategy_never_changes_ticket():
    res = simulate(n_draws=20_000, spots=10, seed=3, chunk=5_000)
    assert (res["picked_freq"]["fixed"] > 0).sum() == 10
    assert set(res["picked_freq"]["fixed"][res["picked_freq"]["fixed"] > 0]) == {20_000}


def test_committed_results_agree_with_exact_probabilities():
    with open(RESULTS / "hit_counts.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    probs = hit_probabilities(10)
    for strat in ("smart", "fixed", "hot", "cold"):
        counts = np.array([int(r[f"{strat}_observed"]) for r in rows])
        assert counts.sum() == 10_000_000
        assert chi_square_gof(counts, [float(x) for x in probs])["p_value"] > 0.01
    for r, p in zip(rows, probs):
        assert abs(float(r["exact_probability"]) - float(p)) <= 1e-10 * float(p)
