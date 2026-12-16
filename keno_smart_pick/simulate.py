"""Monte Carlo simulation of keno tickets built by four strategies.

Every strategy plays the same sequence of draws, so the strategies can be compared
draw by draw. A draw is 20 distinct numbers out of 80. A ticket has `spots` numbers.

smart  - a fresh uniformly random ticket for every draw (what a smart pick button does)
fixed  - one ticket chosen before the first draw and never changed
hot    - before every draw, the `spots` numbers drawn most often in the last `window` draws
cold   - before every draw, the `spots` numbers drawn least often in the last `window` draws
"""

from __future__ import annotations

import numpy as np

BOARD = 80
DRAWN = 20
STRATEGIES = ("smart", "fixed", "hot", "cold")
# A deliberately "lucky" fixed ticket: birthdays and favourites, as a human would pick.
DEFAULT_FIXED = (3, 7, 9, 11, 17, 21, 23, 29, 31, 42)


def _random_subsets(rng: np.random.Generator, rows: int, k: int, board: int = BOARD) -> np.ndarray:
    """rows x board boolean matrix, each row has exactly k True cells chosen uniformly."""
    keys = rng.random((rows, board))
    idx = np.argpartition(keys, k - 1, axis=1)[:, :k]
    out = np.zeros((rows, board), dtype=bool)
    np.put_along_axis(out, idx, True, axis=1)
    return out


def _extreme_ticket(counts: np.ndarray, rng: np.random.Generator, spots: int, hottest: bool) -> np.ndarray:
    """Pick the `spots` highest (or lowest) counts per row; ties are broken at random."""
    noise = rng.random(counts.shape) * 0.5          # < 1, so it only reorders equal counts
    score = counts + noise if hottest else -(counts + noise)
    idx = np.argpartition(-score, spots - 1, axis=1)[:, :spots]
    out = np.zeros(counts.shape, dtype=bool)
    np.put_along_axis(out, idx, True, axis=1)
    return out


def simulate(
    n_draws: int = 10_000_000,
    spots: int = 10,
    window: int = 50,
    seed: int = 2026,
    fixed: tuple[int, ...] = DEFAULT_FIXED,
    chunk: int = 100_000,
    board: int = BOARD,
    drawn: int = DRAWN,
) -> dict:
    """Run the simulation and return hit counts and bookkeeping.

    Returns a dict with
      hits[name]        uint8 array, hits per draw for each strategy
      drawn_freq        how often each number was drawn (length board)
      picked_freq[name] how often each number was on the strategy's ticket
    """
    if len(fixed) != spots or len(set(fixed)) != spots or not all(1 <= x <= board for x in fixed):
        fixed = tuple(range(1, spots + 1)) if spots > len(DEFAULT_FIXED) else DEFAULT_FIXED[:spots]
    fixed_mask = np.zeros(board, dtype=bool)
    fixed_mask[[x - 1 for x in fixed]] = True

    rng = np.random.default_rng(seed)
    hits = {name: np.empty(n_draws, dtype=np.uint8) for name in STRATEGIES}
    drawn_freq = np.zeros(board, dtype=np.int64)
    picked = {name: np.zeros(board, dtype=np.int64) for name in STRATEGIES}

    history = _random_subsets(rng, window, drawn, board).astype(np.int16)   # warm-up draws
    done = 0
    while done < n_draws:
        c = min(chunk, n_draws - done)
        today = _random_subsets(rng, c, drawn, board)
        x = np.vstack([history, today.astype(np.int16)])
        cs = np.vstack([np.zeros((1, board), dtype=np.int32), np.cumsum(x, axis=0, dtype=np.int32)])
        # window of draw i (row window+i of x) = rows i .. i+window-1
        counts = cs[window:window + c] - cs[:c]

        tickets = {
            "smart": _random_subsets(rng, c, spots, board),
            "fixed": np.broadcast_to(fixed_mask, (c, board)),
            "hot": _extreme_ticket(counts, rng, spots, hottest=True),
            "cold": _extreme_ticket(counts, rng, spots, hottest=False),
        }
        for name, t in tickets.items():
            hits[name][done:done + c] = (t & today).sum(axis=1)
            picked[name] += t.sum(axis=0)
        drawn_freq += today.sum(axis=0)
        history = x[-window:]
        done += c

    return {
        "n_draws": n_draws,
        "spots": spots,
        "window": window,
        "seed": seed,
        "fixed": tuple(fixed),
        "hits": hits,
        "drawn_freq": drawn_freq,
        "picked_freq": picked,
    }
