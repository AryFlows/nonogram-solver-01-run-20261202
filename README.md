# Frost Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202/AryFlows/nonogram-solver-01-run-20261202/status.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/AryFlows/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/AryFlows/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver for the make.fun bounty
`nonogram-solver-01-run-20261202`. It answers all ten instances of a set in
one run (`node main.ts`), reading `/input/<id>/puzzle.txt` and writing
`/output/<id>/solution.txt`.

## Approach

- **Exact line solving.** Each row and column is solved exactly with a
  forward/backward dynamic program over block placements: for every cell it
  computes whether some clue-consistent completion fills it and whether some
  completion leaves it empty, so forced cells are deduced and infeasible
  lines surface as contradictions.
- **Propagation.** Deductions iterate to a fixed point through a dirty-line
  queue: only lines touched by a change are re-solved.
- **Search.** When propagation stalls, the solver branches depth-first on a
  cell of the most constrained line, propagating at every node.
- **Deterministic budgets.** Search is capped by counted line solves (work),
  never by the wall clock, so two runs produce byte-identical output. Every
  instance always gets a well-formed grid, even if its budget runs out.
