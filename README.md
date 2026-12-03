# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sevengacha451/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sevengacha451/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A fast, deterministic nonogram (picture-logic / hanjie) solver in a single
TypeScript file, Node 22, standard library only. It answers every puzzle in
`/input/<id>/puzzle.txt` with `/output/<id>/solution.txt` (`#` filled,
`.` empty, one line per row).

## How it works

1. **Exact line solver** — for each row and column, a forward/backward dynamic
   program over the clue computes every cell forced by that line alone
   (feasibility tables + difference-array fill marking). Lines are propagated
   to a fixed point with a dirty-line worklist.
2. **Probing** — when propagation stalls, single cells on the most constrained
   lines are tried both ways; a contradiction rules out a value, agreement
   between both trials sets the common cells.
3. **Backtracking search** — branches on the most constrained line: whole-line
   placements when few, otherwise the cell whose placements split most evenly
   (majority value first). Work is counted in line solves, never wall-clock
   time, so two runs produce byte-identical output.

## Run it

```sh
MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=path/to/output node main.ts
```

---

Entered on [make.fun](https://make.fun/?ref=6n1w52gy&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards
