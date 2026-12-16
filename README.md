# Keno Smart Pick vs Chosen Numbers

A keno smart pick has exactly the same odds as numbers you choose yourself, and so do "hot" numbers picked from recent draws. A simulation of 10 million draws (20 numbers out of 80) confirms it: random tickets, one fixed ticket, hot numbers and cold numbers all averaged 2.50 hits on a 10-spot ticket, within sampling error.

![Keno smart pick vs chosen numbers: four lines wandering and converging on the same average over a faint 80-number board](assets/banner.webp)

<sub>18+. Keno has a house edge whichever numbers you pick, and no picking method changes it. Play only with money you can afford to lose.</sub>

Updated 17 December 2026.

## The claim tested

Keno players often argue about two things. One camp says the smart pick button (the game fills your ticket with random numbers) is just as good as numbers you chose. The other says numbers that have come up a lot lately are "hot" and worth backing, or that cold numbers are "due".

If either camp were right, one strategy would catch more of the drawn numbers than the others over a long run. The simulation checks that directly. The exact odds for any ticket size come from the hypergeometric formula, and the [keno odds page](https://labelgeneraltypify.github.io/provably-fair-guide/keno-odds/?utm_source=github&utm_medium=readme&utm_campaign=LabelGeneralTypify) works through them with paytables. To compute them for your own paytable, use [keno-odds-calculator](https://github.com/LabelGeneralTypify/keno-odds-calculator). Here the odds are used only as the yardstick the simulated results must match.

## Simulation design

Each draw takes 20 distinct numbers from 1 to 80, uniformly at random. Four tickets of 10 spots play every draw, so the comparison is draw for draw.

| Strategy | How the ticket is built |
|---|---|
| smart | A new uniformly random ticket before every draw |
| fixed | One ticket chosen once (3, 7, 9, 11, 17, 21, 23, 29, 31, 42) and never changed |
| hot | The 10 numbers drawn most often in the last 50 draws, re-picked before every draw |
| cold | The 10 numbers drawn least often in the last 50 draws, re-picked before every draw |

Ties in the hot and cold counts are broken at random. The hot and cold tickets see only draws that have already happened. The run uses seed 2026 and takes about 50 seconds with NumPy.

For a 10-spot ticket the exact chance of catching `h` numbers is

```
P(h) = C(10, h) x C(70, 20 - h) / C(80, 20)
```

which gives a mean of 10 x 20 / 80 = 2.5 hits and a standard deviation of 1.289. Every strategy is compared with this distribution using a chi-square goodness-of-fit test ([NIST/SEMATECH e-Handbook](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35f.htm)). Hit counts 9 and 10 are merged because a 10-hit result is expected only about once in 10 million draws, and the test needs at least 5 expected draws per group. That leaves 10 groups and 9 degrees of freedom.

## Results

| Strategy | Mean hits | z vs exact 2.5 | Chi-square (9 df) | p-value | Draws with 3+ hits |
|---|---|---|---|---|---|
| smart | 2.50010 | 0.25 | 7.24 | 0.61 | 47.954% |
| fixed | 2.49976 | -0.59 | 10.42 | 0.32 | 47.950% |
| hot | 2.50006 | 0.15 | 7.50 | 0.59 | 47.944% |
| cold | 2.50040 | 0.99 | 13.12 | 0.16 | 47.958% |
| exact | 2.50000 | | | | 47.938% |

Nothing separates the four. Every z-score sits inside plus or minus 1, no p-value comes near 0.05, and the share of draws with 3 or more hits differs by at most 0.02 percentage points, about one standard error. Paired differences against the smart pick (same draws, so the draw luck cancels) are -0.00034 for fixed, -0.00004 for hot and +0.00030 for cold, each with a standard error of 0.00058.

| Hits | Exact probability | Exact expected draws | smart | fixed | hot | cold |
|---|---|---|---|---|---|---|
| 0 | 4.5791% | 457,907 | 458,045 | 459,121 | 457,681 | 459,143 |
| 1 | 17.9571% | 1,795,714 | 1,795,284 | 1,794,416 | 1,796,969 | 1,793,749 |
| 2 | 29.5257% | 2,952,568 | 2,951,308 | 2,951,510 | 2,950,972 | 2,951,287 |
| 3 | 26.7402% | 2,674,024 | 2,675,832 | 2,676,794 | 2,674,321 | 2,675,379 |
| 4 | 14.7319% | 1,473,189 | 1,472,744 | 1,472,262 | 1,473,045 | 1,472,145 |
| 5 | 5.1428% | 514,277 | 514,882 | 513,539 | 514,397 | 515,839 |
| 6 | 1.1479% | 114,794 | 114,551 | 114,944 | 115,178 | 114,896 |
| 7 | 0.1611% | 16,111 | 15,955 | 16,019 | 16,057 | 16,139 |
| 8 | 0.0135% | 1,354 | 1,349 | 1,338 | 1,333 | 1,367 |
| 9 | 0.00061% | 61 | 50 | 57 | 45 | 56 |
| 10 | 0.0000112% | 1.1 | 0 | 0 | 2 | 0 |

Charts: [hit counts against the exact curve](results/hit_distribution.png), [average hits as draws accumulate](results/convergence.png) and [how often each number was drawn](results/number_frequency.png). The raw tables are in `results/` as CSV.

![Average hits per draw for the four strategies converging on 2.5](results/convergence.png)

## Hot and cold numbers

A number that was drawn often in the last 50 draws is no more likely to be drawn next. The draw has no memory, so the chance that any given number appears is 20/80 = 25% every time. The hot ticket's hit rate per spot came out at 25.001%, the cold ticket's at 25.004%, and the smart pick's at 25.001%.

Over the full run, each of the 80 numbers was drawn between 2,497,436 and 2,503,457 times against an average of 2,500,000, and the frequencies pass a uniformity test (chi-square 49.9 on 79 df, p = 0.996). Streaks and gaps in the short run are what a fair draw looks like. Reading them as a pattern is the gambler's fallacy.

The window length does not rescue the idea. Repeating the experiment with windows of 5, 20, 50, 200 and 1,000 draws (2 million draws each) gave hot-number averages between 2.4992 and 2.5005 hits and cold-number averages between 2.4994 and 2.5001, all within one standard error of 2.5.

What does not change is the payoff. A paytable pays by the number of hits, so equal hit distributions mean equal expected return for all four tickets. Picking method can change how a ticket feels, not what it returns. This holds for games with a fixed paytable and a properly random draw.

## Run it yourself

```bash
pip install -r requirements.txt
python -m keno_smart_pick                      # 10 million draws, rewrites results/
python -m keno_smart_pick --draws 1000000 --spots 5 --window 20 --seed 7 --out results-try
python -m pytest -q                            # 10 tests
```

The command prints one line per strategy:

```
strategy  mean hits       z     chi2  df       p   hits>=3
smart       2.50010    0.25     7.24   9  0.6119   0.47954
fixed       2.49976   -0.59    10.42   9  0.3173   0.47950
hot         2.50006    0.15     7.50   9  0.5855   0.47944
cold        2.50040    0.99    13.12   9  0.1575   0.47958
exact       2.50000                                0.47938
drawn-number frequency: chi2 49.9 on 79 df, p 0.9958
```

`notebook/keno_smart_pick.ipynb` runs the same experiment step by step with charts and the window-length check (`pip install -r requirements-notebook.txt` first). The tests compare the simulation with the exact fractions from `keno_smart_pick/exact.py`, check the formula against brute-force enumeration on a small board, and confirm that the committed CSV files match the exact distribution.

A different seed gives different counts. About 1 in 20 of such runs will show a p-value below 0.05 for a strategy that is perfectly fair, so a single low p-value on its own proves nothing.

## FAQ

### Is keno smart pick better than choosing my own numbers?

No. Both give the same distribution of hits. A smart pick ticket and a ticket of birthdays averaged the same 2.50 hits per draw in 10 million draws, and the differences fell inside sampling error.

### Do hot numbers come up more often in keno?

Not beyond chance. Numbers drawn often in the last 50 draws were drawn at the same rate afterwards as every other number, 25% per draw.

### Are cold numbers due?

No. Past draws do not change the next one, so a number that has been missing for a while has the same 25% chance as any other. Cold tickets averaged 2.5004 hits, which is 2.5 within sampling error.

### Does the number of spots change any of this?

The exact odds and the average hits change with the spot count (the average is spots x 20 / 80), but equality between strategies holds for every ticket size. Run `--spots 5` or any value from 1 to 20 to see it.

### Can any strategy beat keno?

No strategy changes the house edge in a game with a fixed paytable and a random draw. Responsible play means setting a budget before you start and stopping when it is gone. Help with problem gambling is available from national helplines.

For a plain-language guide to the game, see the [keno smart pick guide](https://labelgeneraltypify.github.io/provably-fair-guide/keno-smart-pick/?utm_source=github&utm_medium=readme&utm_campaign=LabelGeneralTypify).

## License

Code: MIT, see [LICENSE](LICENSE). The CSV files and charts in `results/` are generated by the code and are released under the same license.
