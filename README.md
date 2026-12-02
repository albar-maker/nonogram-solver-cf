[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/albar-maker/nonogram-solver-cf/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/albar-maker/nonogram-solver-cf/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver — min-conflicts hybrid

Entry for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150).

A single `main.ts` (Node 22, builtins only) answers all 10 instances in one
run. Approach, written from scratch:

1. **Line propagation** — exact forward/backward DP line solving to a fixed
   point, settling every forced cell.
2. **Probing** — every unknown cell tried both ways with propagation; a
   value that contradicts is ruled out, cells both trials agree on are
   settled.
3. **Min-conflicts local search, row placements** — every row always holds
   a valid placement of its row clue; the total column violation
   (run-length distance to the column clues) is repaired one row at a time
   by sampling placements that flip a cell in a violated column and by
   single-block shifts, with sideways moves, a small random walk, and
   basin-hopping restarts.
4. **Min-conflicts local search, cell flips** — total cost is the sum over
   every row and column of its min-flips distance to its clue (verified
   against brute force); moves are guided by each violated line's nearest
   valid placement, accepted under simulated annealing, with restarts that
   perturb the best grid seen.
5. **Row-by-row construction** (large puzzles) — a column automaton tracks
   which states stay completable; each row's placement is chosen by a
   max-profit DP to fit what the columns want, with backtracking.
6. **DFS fallback** — placement-branching depth-first search with
   propagation at every node, work-bounded, placements ordered by how well
   they serve the crossing lines.

Fully deterministic: a fixed-seed PRNG (mulberry32) is the only source of
variation — no clock reads, no unseeded randomness, no environment tuning —
and every budget is counted in work, so two runs write byte-identical
outputs.
