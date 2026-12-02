# Nonogram Solver

[![Competition](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/armin-arlert-win/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/armin-arlert-win/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver for the make.fun bounty
**"Build the best nonogram solver"** (`nonogram-solver-01-run-20261202`).
It solves 10 puzzles (up to 70×70) inside the 60-second wall budget,
using only deterministic work counters — no wall clock, no randomness.

## How it works

1. **Exact line solver** — forward/backward DP enumerates every block
   placement consistent with the known cells and fixes the cells all
   placements agree on. A counting DP variant also yields per-cell
   marginals and placement counts.
2. **Propagation to a fixed point** — a dirty queue re-solves only the
   lines that changed.
3. **Probing** — at the root, single cells on the most-constrained line
   are tried both ways; a contradiction proves the opposite value.
4. **Cavity-corrected loopy belief propagation** — row/column messages
   are factor→cell messages with the cavity (own prior) divided out,
   damped at 0.5. Two runs (24 and 10 iterations) must agree before a
   cell is decimated, so decimation is safe (0 wrong cells measured on
   12 large generated puzzles).
5. **Consensus decimation** — cells both BP runs call near-certain
   (p > 0.99 or p < 0.01) are fixed in batches, with propagation after
   each batch.
6. **DFS** — line-branching on the line with the fewest consistent
   placements (BP-ordered), falling back to BP-ordered cell branching;
   every node also batch-commits near-certain cells (backtrackable).
   Two attempts with different BP orderings (24 / 12 iterations) act as
   Luby-style restarts on the same decimated grid.
7. **Fallback** — every instance always gets a validly formatted answer
   file, even if the search budget runs out.

## Running

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) for `i001`–`i010`.
Plain JavaScript in a `.ts` file; runs under Node 22's type stripping.

## Results (local, Node 24)

- Practice set: **10/10 — 1,000,000** in ~4 s.
- 10 freshly generated sets (kit generator, new seeds): **mean 9,000,
  worst 8,000, best 10,000**; mean wall ~9 s, max ~15 s.
- Two runs on the same set are byte-identical (deterministic).

## License

MIT — see [LICENSE](LICENSE).

<sub>Entered on [make.fun](https://make.fun/?ref=r8j1sy7t&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
