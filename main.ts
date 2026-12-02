// Frost Nonogram Solver — make.fun nonogram-solver-01-run-20261202
// Exact line-consistency propagation (forward/backward block-placement DP)
// plus depth-first search. Deterministic: search is budgeted by counted
// line solves, never by the clock.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Cell states.
const UNK = 0;
const FILL = 1;
const VOID = 2;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (s) => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

class NonogramSolver {
  constructor(puzzle) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.rowClues = puzzle.rows;
    this.colClues = puzzle.cols;
    this.work = 0; // counted line solves (the deterministic budget unit)
    this.budget = Infinity;
    const N = Math.max(this.W, this.H);
    let K = 0;
    for (const c of this.rowClues) K = Math.max(K, c.length);
    for (const c of this.colClues) K = Math.max(K, c.length);
    this.N = N;
    this.K = K;
    this.stride = N + 1;
    this.prefF = new Int16Array(N + 1);
    this.prefE = new Int16Array(N + 1);
    this.fwd = new Uint8Array((K + 1) * (N + 1));
    this.bwd = new Uint8Array((K + 1) * (N + 1));
    this.canF = new Uint8Array(N);
    this.canE = new Uint8Array(N);
    this.diff = new Int16Array(N + 1);
    this.line = new Int8Array(N);
    this.forced = new Int8Array(N);
    this.startsMin = new Int16Array(K);
    this.startsMax = new Int16Array(K);
    this.startsCnt = new Int16Array(K);
    this.rowInQ = new Uint8Array(this.H);
    this.colInQ = new Uint8Array(this.W);
    this.changed = [];
    this.mark = new Int32Array(this.W * this.H);
    this.markVal = new Int8Array(this.W * this.H);
    this.stamp = 0;
    this.gainF = new Int32Array(this.W * this.H);
    this.gainV = new Int32Array(this.W * this.H);
    this.probeLimit = 600;
    this.lineCache = [];
    for (let i = 0; i < this.W + this.H; i++) this.lineCache.push(new Map());
    this.endAt = new Uint8Array((K + 1) * (N + 1));
    this.fCount = new Float64Array((K + 1) * (N + 1));
    this.bCount = new Float64Array((K + 1) * (N + 1));
    this.rowP = new Float64Array(this.W * this.H);
    this.colP = new Float64Array(this.W * this.H);
  }

  // Forward/backward DP tables for one line (fills prefF/prefE/fwd/
  // bwd/endAt). Returns feasibility.
  computeTables(blocks, vals, n) {
    const k = blocks.length;
    const S = this.stride;
    const prefF = this.prefF;
    const prefE = this.prefE;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      prefF[i + 1] = prefF[i] + (v === FILL ? 1 : 0);
      prefE[i + 1] = prefE[i] + (v === VOID ? 1 : 0);
    }
    const A = this.fwd;
    const B = this.bwd;
    const E = this.endAt;
    for (let i = 0; i <= n; i++) A[i] = prefF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = blocks[j - 1];
      const aRow = j * S;
      const pRow = (j - 1) * S;
      A[aRow] = 0;
      E[aRow] = 0;
      for (let i = 1; i <= n; i++) {
        const e = i >= b && A[pRow + i - b] && prefE[i] - prefE[i - b] === 0 ? 1 : 0;
        E[aRow + i] = e;
        A[aRow + i] = vals[i - 1] !== FILL && (A[aRow + i - 1] || (i - 1 >= b && A[pRow + i - 1 - b] && prefE[i - 1] - prefE[i - 1 - b] === 0)) ? 1 : 0;
      }
    }
    const feasible = k === 0 ? prefF[n] === 0 : (A[k * S + n] || E[k * S + n]);
    if (!feasible) return false;
    const totF = prefF[n];
    const kRow = k * S;
    B[kRow + n] = 1;
    for (let i = n - 1; i >= 0; i--) B[kRow + i] = totF - prefF[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = blocks[j];
      const bRow = j * S;
      const nRow = (j + 1) * S;
      B[bRow + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (vals[i] !== FILL && B[bRow + i + 1]) ok = 1;
        else if (i + b <= n && prefE[i + b] - prefE[i] === 0) {
          if (i + b === n) ok = B[nRow + n];
          else if (vals[i + b] !== FILL && B[nRow + i + b + 1]) ok = 1;
        }
        B[bRow + i] = ok;
      }
    }
    return true;
  }

  // Minimal reason extraction from DP tables: explain why A[j][i]=0,
  // E[j][i]=0, or B[j][i]=0, as a set of line positions whose known
  // values block every completion. Memoized per call via `memo`.
  explainA(blocks, vals, n, j, i, memo, out) {
    const key = 'A' + j + ',' + i;
    if (memo.has(key)) { for (const c of memo.get(key)) out.add(c); return; }
    const local = new Set();
    const S = this.stride;
    const A = this.fwd;
    const prefF = this.prefF;
    const prefE = this.prefE;
    if (j === 0) {
      for (let x = 0; x < i; x++) if (vals[x] === FILL) { local.add(x); break; }
    } else if (i > 0) {
      if (vals[i - 1] === FILL) {
        local.add(i - 1);
      } else {
        this.explainA(blocks, vals, n, j, i - 1, memo, local);
        const b = blocks[j - 1];
        const e = i - 1;
        if (e >= b) {
          if (prefE[e] - prefE[e - b] !== 0) {
            for (let x = e - b; x < e; x++) if (vals[x] === VOID) { local.add(x); break; }
          } else {
            this.explainA(blocks, vals, n, j - 1, e - b, memo, local);
          }
        }
      }
    }
    memo.set(key, [...local]);
    for (const c of local) out.add(c);
  }

  explainE(blocks, vals, n, j, i, memo, out) {
    const b = blocks[j - 1];
    if (i < b) return;
    const prefE = this.prefE;
    if (prefE[i] - prefE[i - b] !== 0) {
      for (let x = i - b; x < i; x++) if (vals[x] === VOID) { out.add(x); break; }
    } else {
      this.explainA(blocks, vals, n, j - 1, i - b, memo, out);
    }
  }

  explainB(blocks, vals, n, j, i, memo, out) {
    const key = 'B' + j + ',' + i;
    if (memo.has(key)) { for (const c of memo.get(key)) out.add(c); return; }
    const local = new Set();
    const k = blocks.length;
    const prefE = this.prefE;
    if (j === k) {
      for (let x = i; x < n; x++) if (vals[x] === FILL) { local.add(x); break; }
    } else if (i < n) {
      if (vals[i] === FILL) local.add(i);
      else this.explainB(blocks, vals, n, j, i + 1, memo, local);
      const b = blocks[j];
      if (i + b <= n) {
        if (prefE[i + b] - prefE[i] !== 0) {
          for (let x = i; x < i + b; x++) if (vals[x] === VOID) { local.add(x); break; }
        } else if (i + b < n) {
          if (vals[i + b] === FILL) local.add(i + b);
          else this.explainB(blocks, vals, n, j + 1, i + b + 1, memo, local);
        }
      }
    }
    memo.set(key, [...local]);
    for (const c of local) out.add(c);
  }

  // Positions whose known values force cell x to `value` in this line
  // (tables must be computed on vals). Returns a Set of positions.
  explainForced(blocks, vals, n, x, value) {
    const k = blocks.length;
    const S = this.stride;
    const A = this.fwd;
    const B = this.bwd;
    const E = this.endAt;
    const prefE = this.prefE;
    const memo = new Map();
    const out = new Set();
    if (value === FILL) {
      // x cannot be empty: every split j is blocked on the left or right.
      for (let j = 0; j <= k; j++) {
        const left = A[j * S + x] || (j > 0 && E[j * S + x]);
        if (!left) {
          this.explainA(blocks, vals, n, j, x, memo, out);
          if (j > 0) this.explainE(blocks, vals, n, j, x, memo, out);
        } else {
          this.explainB(blocks, vals, n, j, x + 1, memo, out);
        }
      }
    } else {
      // x cannot be filled: every placement covering x is blocked.
      for (let j = 0; j < k; j++) {
        const b = blocks[j];
        for (let s = Math.max(0, x - b + 1); s <= x && s + b <= n; s++) {
          const e = s + b;
          if (prefE[e] - prefE[s] !== 0) {
            for (let t = s; t < e; t++) if (vals[t] === VOID) { out.add(t); break; }
          } else if (!A[j * S + s]) {
            this.explainA(blocks, vals, n, j, s, memo, out);
          } else if (e < n) {
            if (vals[e] === FILL) out.add(e);
            else this.explainB(blocks, vals, n, j + 1, e + 1, memo, out);
          }
        }
      }
    }
    return out;
  }

  // Positions whose known values make this line infeasible.
  explainInfeasible(blocks, vals, n) {
    const k = blocks.length;
    const memo = new Map();
    const out = new Set();
    if (k === 0) {
      for (let x = 0; x < n; x++) if (vals[x] === FILL) { out.add(x); break; }
      return out;
    }
    this.explainA(blocks, vals, n, k, n, memo, out);
    this.explainE(blocks, vals, n, k, n, memo, out);
    return out;
  }

  // Exact line solve. `vals` holds n cell states, `blocks` the clue.
  // Fills this.forced[x] with a deduced state (FILL/VOID) or UNK.
  // Returns false when no completion fits the known cells.
  // Results are memoized per line id (deterministic; a hit costs no
  // work budget).
  solveLine(blocks, vals, n, lineId = -1) {
    let cacheMap = null;
    let hash = 0;
    if (lineId >= 0) {
      hash = 2166136261;
      for (let i = 0; i < n; i++) {
        hash ^= vals[i] + 1;
        hash = Math.imul(hash, 16777619);
      }
      hash = (hash >>> 0) * 128 + n;
      cacheMap = this.lineCache[lineId];
      const hit = cacheMap.get(hash);
      if (hit) {
        const buf = hit.buf;
        let same = true;
        for (let i = 0; i < n; i++) if (buf[i] !== vals[i]) { same = false; break; }
        if (same) {
          this.forced.set(buf.subarray(n, 2 * n));
          this.startsMin.set(hit.sbuf.subarray(0, this.K));
          this.startsMax.set(hit.sbuf.subarray(this.K, 2 * this.K));
          this.startsCnt.set(hit.sbuf.subarray(2 * this.K, 3 * this.K));
          return hit.feasible;
        }
      }
    }
    this.work++;
    const k = blocks.length;
    const forced = this.forced;
    const finish = (feasible) => {
      if (cacheMap) {
        if (cacheMap.size > 4096) cacheMap.clear();
        const buf = new Int8Array(2 * n);
        buf.set(vals.subarray(0, n), 0);
        buf.set(forced.subarray(0, n), n);
        const sbuf = new Int16Array(3 * this.K);
        sbuf.set(this.startsMin, 0);
        sbuf.set(this.startsMax, this.K);
        sbuf.set(this.startsCnt, 2 * this.K);
        cacheMap.set(hash, { buf, sbuf, feasible });
      }
      return feasible;
    };
    if (k === 0) {
      for (let x = 0; x < n; x++) {
        if (vals[x] === FILL) return finish(false);
        forced[x] = vals[x] === UNK ? VOID : UNK;
      }
      return finish(true);
    }
    if (!this.computeTables(blocks, vals, n)) return finish(false);
    const S = this.stride;
    const prefE = this.prefE;
    const A = this.fwd;
    const B = this.bwd;
    const E = this.endAt;
    // Cells that can be empty: split j with A[j][x] or E[j][x], x
    // empty, and B[j][x+1].
    const canE = this.canE;
    const canF = this.canF;
    canE.fill(0, 0, n);
    for (let j = 0; j <= k; j++) {
      const aRow = j * S;
      for (let x = 0; x < n; x++) {
        if (!canE[x] && vals[x] !== FILL && B[aRow + x + 1] && (A[aRow + x] || (j > 0 && E[aRow + x]))) {
          canE[x] = 1;
        }
      }
    }
    // Cells that can be filled: covered by some feasible placement.
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = blocks[j];
      const aRow = j * S;
      const bRow = (j + 1) * S;
      let mn = -1;
      let mx = -1;
      let cnt = 0;
      for (let s = 0; s + b <= n; s++) {
        if (!A[aRow + s] || prefE[s + b] - prefE[s] !== 0) continue;
        const e = s + b;
        const right = e === n
          ? B[bRow + n]
          : (vals[e] !== FILL && B[bRow + e + 1] ? 1 : 0);
        if (right) {
          diff[s]++; diff[e]--;
          if (mn < 0) mn = s;
          mx = s;
          cnt++;
        }
      }
      this.startsMin[j] = mn;
      this.startsMax[j] = mx;
      this.startsCnt[j] = cnt;
    }
    let cover = 0;
    for (let x = 0; x < n; x++) {
      cover += diff[x];
      canF[x] = cover > 0 ? 1 : 0;
    }
    for (let x = 0; x < n; x++) {
      if (vals[x] !== UNK) { forced[x] = UNK; continue; }
      if (!canF[x] && !canE[x]) return finish(false);
      forced[x] = !canF[x] ? VOID : (!canE[x] ? FILL : UNK);
    }
    return finish(true);
  }

  // Per-cell fill probability for one line from completion counts
  // (forward/backward counting DP, counts capped). Writes into out[0..n).
  lineMarginals(blocks, vals, n, out) {
    const k = blocks.length;
    const S = this.stride;
    const prefF = this.prefF;
    const prefE = this.prefE;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      prefF[i + 1] = prefF[i] + (v === FILL ? 1 : 0);
      prefE[i + 1] = prefE[i] + (v === VOID ? 1 : 0);
    }
    const CAP = 1e15;
    const FC = this.fCount;
    const BC = this.bCount;
    for (let j = 0; j <= k; j++) FC[j * S] = j === 0 ? 1 : 0;
    for (let i = 1; i <= n; i++) {
      FC[i] = prefF[i] === 0 ? 1 : 0;
      const voidPrev = vals[i - 1] !== FILL;
      for (let j = 1; j <= k; j++) {
        const b = blocks[j - 1];
        let c = 0;
        if (voidPrev) {
          c = FC[j * S + i - 1];
          if (i - 1 >= b && prefE[i - 1] - prefE[i - 1 - b] === 0) {
            c += FC[(j - 1) * S + i - 1 - b];
          }
        }
        FC[j * S + i] = c > CAP ? CAP : c;
      }
    }
    for (let j = 0; j <= k; j++) BC[j * S + n] = j === k ? 1 : 0;
    const totF = prefF[n];
    for (let i = n - 1; i >= 0; i--) {
      BC[k * S + i] = totF - prefF[i] === 0 ? 1 : 0;
      const voidHere = vals[i] !== FILL;
      for (let j = k - 1; j >= 0; j--) {
        const b = blocks[j];
        let c = 0;
        if (voidHere) c += BC[j * S + i + 1];
        if (i + b <= n && prefE[i + b] - prefE[i] === 0) {
          if (i + b === n) c += BC[(j + 1) * S + n];
          else if (vals[i + b] !== FILL) c += BC[(j + 1) * S + i + b + 1];
        }
        BC[j * S + i] = c > CAP ? CAP : c;
      }
    }
    const cntF = new Float64Array(n);
    const cntE = new Float64Array(n);
    for (let x = 0; x < n; x++) {
      if (vals[x] === FILL) { out[x] = 1; continue; }
      if (vals[x] === VOID) { out[x] = 0; continue; }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        let left = FC[j * S + x];
        if (j > 0) {
          const b = blocks[j - 1];
          if (x >= b && prefE[x] - prefE[x - b] === 0) left += FC[(j - 1) * S + x - b];
        }
        e += left * BC[j * S + x + 1];
      }
      cntE[x] = e;
    }
    for (let j = 0; j < k; j++) {
      const b = blocks[j];
      for (let s = 0; s + b <= n; s++) {
        const left = FC[j * S + s];
        if (left === 0 || prefE[s + b] - prefE[s] !== 0) continue;
        const e = s + b;
        const right = e === n
          ? BC[(j + 1) * S + n]
          : (vals[e] !== FILL ? BC[(j + 1) * S + e + 1] : 0);
        const ways = left * right;
        if (ways === 0) continue;
        for (let x = s; x < e; x++) cntF[x] += ways;
      }
    }
    for (let x = 0; x < n; x++) {
      if (vals[x] !== UNK) continue;
      const tot = cntF[x] + cntE[x];
      out[x] = tot > 0 ? cntF[x] / tot : 0.5;
    }
    return BC[0];
  }

  // Branch cell choice from line marginals: combined row/column fill
  // probability per cell (odds product); fail-first on the most
  // confident unknown cell. Returns {cell, p}.
  marginalBranch(grid) {
    const { W, H } = this;
    const line = this.line;
    const tmp = new Float64Array(this.N);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      this.lineMarginals(this.rowClues[y], line, W, tmp);
      for (let x = 0; x < W; x++) this.rowP[y * W + x] = tmp[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      this.lineMarginals(this.colClues[x], line, H, tmp);
      for (let y = 0; y < H; y++) this.colP[y * W + x] = tmp[y];
    }
    let bestCell = -1;
    let bestScore = -1;
    let bestP = 0.5;
    for (let c = 0; c < grid.length; c++) {
      if (grid[c] !== UNK) continue;
      const rp = Math.min(1 - 1e-6, Math.max(1e-6, this.rowP[c]));
      const cp = Math.min(1 - 1e-6, Math.max(1e-6, this.colP[c]));
      const odds = (rp / (1 - rp)) * (cp / (1 - cp));
      const p = odds / (1 + odds);
      const score = Math.max(p, 1 - p) * 1e9 + this.gainF[c] * this.gainV[c];
      if (score > bestScore) {
        bestScore = score;
        bestCell = c;
        bestP = p;
      }
    }
    return { cell: bestCell, p: bestP };
  }

  // Verify a fully known line against its clue by run lengths.
  verifyLine(blocks, vals, n) {
    let j = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (vals[i] === FILL) run++;
      else if (run > 0) {
        if (j >= blocks.length || blocks[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= blocks.length || blocks[j] !== run) return false;
      j++;
    }
    return j === blocks.length;
  }

  // Propagate line deductions to a fixed point on `grid` (mutated).
  // seedCells lists cells changed since the last fixed point (only
  // their rows and columns start dirty); null starts every line dirty.
  // Cells set during propagation are recorded in this.changed.
  // Returns 1 solved, 0 stuck with unknowns left, -1 contradiction,
  // -2 work budget exhausted.
  propagate(grid, seedCells = null, workLimit = Infinity, unkBefore = -1) {
    const { W, H } = this;
    const rowInQ = this.rowInQ;
    const colInQ = this.colInQ;
    rowInQ.fill(0);
    colInQ.fill(0);
    this.changed.length = 0;
    const stack = [];
    if (seedCells === null) {
      rowInQ.fill(1);
      colInQ.fill(1);
      for (let y = H - 1; y >= 0; y--) stack.push(y);
      for (let x = W - 1; x >= 0; x--) stack.push(H + x);
    } else {
      for (const c of seedCells) {
        const y = (c / W) | 0;
        const x = c - y * W;
        if (!rowInQ[y]) { rowInQ[y] = 1; stack.push(y); }
        if (!colInQ[x]) { colInQ[x] = 1; stack.push(H + x); }
      }
    }
    const line = this.line;
    while (stack.length > 0) {
      const id = stack.pop();
      if (id < H) {
        rowInQ[id] = 0;
        const base = id * W;
        let hasUnk = false;
        for (let x = 0; x < W; x++) {
          line[x] = grid[base + x];
          if (line[x] === UNK) hasUnk = true;
        }
        if (!hasUnk) {
          if (!this.verifyLine(this.rowClues[id], line, W)) return -1;
          continue;
        }
        if (!this.solveLine(this.rowClues[id], line, W, id)) return -1;
        for (let x = 0; x < W; x++) {
          const f = this.forced[x];
          if (f !== UNK && grid[base + x] === UNK) {
            grid[base + x] = f;
            this.changed.push(base + x);
            if (!colInQ[x]) { colInQ[x] = 1; stack.push(H + x); }
          }
        }
      } else {
        const x = id - H;
        colInQ[x] = 0;
        let hasUnk = false;
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x];
          if (line[y] === UNK) hasUnk = true;
        }
        if (!hasUnk) {
          if (!this.verifyLine(this.colClues[x], line, H)) return -1;
          continue;
        }
        if (!this.solveLine(this.colClues[x], line, H, H + x)) return -1;
        for (let y = 0; y < H; y++) {
          const f = this.forced[y];
          if (f !== UNK && grid[y * W + x] === UNK) {
            grid[y * W + x] = f;
            this.changed.push(y * W + x);
            if (!rowInQ[y]) { rowInQ[y] = 1; stack.push(y); }
          }
        }
      }
      if (this.work > this.budget) return -2;
      if (this.work > workLimit) return -3;
    }
    let unk = unkBefore;
    if (unk < 0) {
      unk = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) unk++;
      this.unkAfter = unk;
    } else {
      this.unkAfter = unk - this.changed.length;
    }
    return this.unkAfter === 0 ? 1 : 0;
  }

  countKnown(grid) {
    let c = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] !== UNK) c++;
    return c;
  }

  // Unknown cells ordered for probing: cells in the most constrained
  // lines first (fewest unknowns in their row or column), then by index.
  probeOrder(grid) {
    const { W, H } = this;
    const rowUnk = new Int16Array(H);
    const colUnk = new Int16Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNK) { rowUnk[y]++; colUnk[x]++; }
      }
    }
    const cells = [];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNK) {
          cells.push({ c: y * W + x, p: Math.min(rowUnk[y], colUnk[x]) });
        }
      }
    }
    cells.sort((a, b) => (a.p - b.p) || (a.c - b.c));
    return cells.map((o) => o.c);
  }

  // One probing pass over the unknown cells, most constrained first.
  // Each cell is tried with both values (probe propagation is capped;
  // partial deductions stay sound): a contradicting value proves the
  // other branch wholesale, and deductions both branches agree on are
  // forced too. Proven cells are applied to `grid` at once and probing
  // continues on the refined grid. Returns one of:
  //   {type:'solved', grid} {type:'dead'} {type:'abort'}
  //   {type:'applied'}  grid refined, already at a fixed point
  //   {type:'none', bestCell, bestOrder}
  // Cells to probe: all unknowns when seedCells is null, else only
  // unknowns in lines touched by seedCells (incremental probing;
  // skipping probes only loses deductions, never soundness).
  probeCells(grid, seedCells) {
    if (seedCells === null) return this.probeOrder(grid);
    const { W, H } = this;
    const rowHit = new Uint8Array(H);
    const colHit = new Uint8Array(W);
    for (const c of seedCells) {
      const y = (c / W) | 0;
      rowHit[y] = 1;
      colHit[c - y * W] = 1;
    }
    const rowUnk = new Int16Array(H);
    const colUnk = new Int16Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNK) { rowUnk[y]++; colUnk[x]++; }
      }
    }
    const cells = [];
    for (let y = 0; y < H; y++) {
      if (!rowHit[y]) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNK) cells.push({ c: y * W + x, p: Math.min(rowUnk[y], colUnk[x]) });
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colHit[x]) continue;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNK && !rowHit[y]) cells.push({ c: y * W + x, p: Math.min(rowUnk[y], colUnk[x]) });
      }
    }
    cells.sort((a, b) => (a.p - b.p) || (a.c - b.c));
    return cells.map((o) => o.c);
  }

  probePass(grid, seedCells = null, unk = -1) {
    const order = this.probeCells(grid, seedCells);
    let bestCell = -1;
    let bestScore = -1;
    let bestOrder = [FILL, VOID];
    let applied = false;
    let lastChanged = [];
    for (const cell of order) {
      if (grid[cell] !== UNK) continue;
      const probes = [null, null];
      const changedLists = [null, null];
      const gains = [0, 0];
      const contra = [false, false];
      for (let vi = 0; vi < 2; vi++) {
        const probe = grid.slice();
        probe[cell] = vi === 0 ? FILL : VOID;
        const st = this.propagate(probe, [cell], this.work + this.probeLimit, unk - 1);
        if (st === 1) return { type: 'solved', grid: probe };
        if (st === -2) return { type: 'abort' };
        if (st === -1) contra[vi] = true;
        else {
          probes[vi] = probe;
          changedLists[vi] = this.changed.slice();
          gains[vi] = this.changed.length + 1;
        }
      }
      this.gainF[cell] = gains[0];
      this.gainV[cell] = gains[1];
      if (contra[0] && contra[1]) return { type: 'dead' };
      if (contra[0] || contra[1]) {
        grid.set(probes[contra[0] ? 1 : 0]);
        const st = this.propagate(grid, [cell], Infinity, unk - 1 - changedLists[contra[0] ? 1 : 0].length);
        if (st === 1) return { type: 'solved', grid };
        if (st < 0) return st === -2 ? { type: 'abort' } : { type: 'dead' };
        unk = this.unkAfter;
        applied = true;
        lastChanged = [cell, ...this.changed];
        continue;
      }
      // Intersection: cells both probes deduced to the same value.
      this.stamp++;
      const stamp = this.stamp;
      for (const c of changedLists[0]) {
        this.mark[c] = stamp;
        this.markVal[c] = probes[0][c];
      }
      const forcedCells = [];
      for (const c of changedLists[1]) {
        if (this.mark[c] === stamp && this.markVal[c] === probes[1][c]) {
          forcedCells.push(c);
        }
      }
      if (forcedCells.length > 0) {
        for (const c of forcedCells) grid[c] = probes[1][c];
        const st = this.propagate(grid, forcedCells, Infinity, unk - forcedCells.length);
        if (st === 1) return { type: 'solved', grid };
        if (st < 0) return st === -2 ? { type: 'abort' } : { type: 'dead' };
        unk = this.unkAfter;
        applied = true;
        lastChanged = [...forcedCells, ...this.changed];
        continue;
      }
      const score = gains[0] * gains[1] * 8192 + gains[0] + gains[1];
      if (score > bestScore) {
        bestScore = score;
        bestCell = cell;
        bestOrder = gains[0] >= gains[1] ? [FILL, VOID] : [VOID, FILL];
      }
      if (this.work > this.budget) return { type: 'abort' };
    }
    if (applied) return { type: 'applied', changedCells: lastChanged, unk };
    return { type: 'none', bestCell, bestOrder, unk };
  }

  // Placement probing: for the tightest blocks, probe "starts at its
  // earliest feasible start" against "starts later". A contradicting
  // side proves the other; agreed deductions are forced. Applies
  // deductions online like probePass.
  placementProbePass(grid, unk = -1) {
    const { W, H } = this;
    const line = this.line;
    const cands = [];
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      if (!this.solveLine(this.rowClues[y], line, W, y)) return { type: 'dead' };
      for (let j = 0; j < this.rowClues[y].length; j++) {
        if (this.startsCnt[j] >= 2) {
          cands.push({ isRow: true, lineIdx: y, blockIdx: j, cnt: this.startsCnt[j], spread: this.startsMax[j] - this.startsMin[j] });
        }
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      if (!this.solveLine(this.colClues[x], line, H, H + x)) return { type: 'dead' };
      for (let j = 0; j < this.colClues[x].length; j++) {
        if (this.startsCnt[j] >= 2) {
          cands.push({ isRow: false, lineIdx: x, blockIdx: j, cnt: this.startsCnt[j], spread: this.startsMax[j] - this.startsMin[j] });
        }
      }
    }
    cands.sort((a, b) => (a.cnt - b.cnt) || (a.spread - b.spread));
    let applied = false;
    let lastChanged = [];
    const limit = Math.min(cands.length, 24);
    for (let ci = 0; ci < limit; ci++) {
      const cand = cands[ci];
      const n = cand.isRow ? W : H;
      const clue = cand.isRow ? this.rowClues[cand.lineIdx] : this.colClues[cand.lineIdx];
      const idx = (t) => (cand.isRow ? cand.lineIdx * W + t : t * W + cand.lineIdx);
      for (let t = 0; t < n; t++) line[t] = grid[idx(t)];
      if (!this.solveLine(clue, line, n, cand.isRow ? cand.lineIdx : H + cand.lineIdx)) return { type: 'dead' };
      if (this.startsCnt[cand.blockIdx] < 2) continue;
      const smin = this.startsMin[cand.blockIdx];
      const b = clue[cand.blockIdx];
      const startCell = idx(smin);
      if (grid[startCell] !== UNK) continue;
      const probes = [null, null];
      const changedLists = [null, null];
      const contra = [false, false];
      // Side 0: block starts at smin. Side 1: start cell empty.
      for (let vi = 0; vi < 2; vi++) {
        const probe = grid.slice();
        const seeds = [];
        const setCell = (t, v) => {
          const c = idx(t);
          if (probe[c] === UNK) { probe[c] = v; seeds.push(c); }
        };
        if (vi === 0) {
          for (let t = smin; t < smin + b; t++) setCell(t, FILL);
          if (smin > 0) setCell(smin - 1, VOID);
          if (smin + b < n) setCell(smin + b, VOID);
        } else {
          setCell(smin, VOID);
        }
        const st = this.propagate(probe, seeds, this.work + this.probeLimit * 2, unk - seeds.length);
        if (st === 1) return { type: 'solved', grid: probe };
        if (st === -2) return { type: 'abort' };
        if (st === -1) contra[vi] = true;
        else {
          probes[vi] = probe;
          changedLists[vi] = [...seeds, ...this.changed];
        }
      }
      if (contra[0] && contra[1]) return { type: 'dead' };
      if (contra[0] || contra[1]) {
        grid.set(probes[contra[0] ? 1 : 0]);
        const st = this.propagate(grid, [startCell], Infinity, unk - changedLists[contra[0] ? 1 : 0].length);
        if (st === 1) return { type: 'solved', grid };
        if (st < 0) return st === -2 ? { type: 'abort' } : { type: 'dead' };
        unk = this.unkAfter;
        applied = true;
        lastChanged = [startCell, ...this.changed];
        continue;
      }
      this.stamp++;
      const stamp = this.stamp;
      for (const c of changedLists[0]) {
        this.mark[c] = stamp;
        this.markVal[c] = probes[0][c];
      }
      const forcedCells = [];
      for (const c of changedLists[1]) {
        if (this.mark[c] === stamp && this.markVal[c] === probes[1][c] && grid[c] === UNK) {
          forcedCells.push(c);
        }
      }
      if (forcedCells.length > 0) {
        for (const c of forcedCells) grid[c] = probes[1][c];
        const st = this.propagate(grid, forcedCells, Infinity, unk - forcedCells.length);
        if (st === 1) return { type: 'solved', grid };
        if (st < 0) return st === -2 ? { type: 'abort' } : { type: 'dead' };
        unk = this.unkAfter;
        applied = true;
        lastChanged = [...forcedCells, ...this.changed];
      }
      if (this.work > this.budget) return { type: 'abort' };
    }
    if (applied) return { type: 'applied', changedCells: lastChanged, unk };
    return { type: 'none', unk };
  }

  // Choose a block-placement branch: the block with the fewest feasible
  // starts (>= 2) over all lines. Branch A fixes it at its earliest
  // start; branch B forbids that start (the start cell is empty).
  choosePlacement(grid) {
    const { W, H } = this;
    const line = this.line;
    let best = null;
    let bestCnt = Infinity;
    let bestSpread = Infinity;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      if (!this.solveLine(this.rowClues[y], line, W, y)) return { dead: true };
      const k = this.rowClues[y].length;
      for (let j = 0; j < k; j++) {
        const cnt = this.startsCnt[j];
        if (cnt < 2) continue;
        const spread = this.startsMax[j] - this.startsMin[j];
        if (cnt < bestCnt || (cnt === bestCnt && spread < bestSpread)) {
          bestCnt = cnt;
          bestSpread = spread;
          best = { isRow: true, lineIdx: y, smin: this.startsMin[j], b: this.rowClues[y][j] };
        }
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      if (!this.solveLine(this.colClues[x], line, H, H + x)) return { dead: true };
      const k = this.colClues[x].length;
      for (let j = 0; j < k; j++) {
        const cnt = this.startsCnt[j];
        if (cnt < 2) continue;
        const spread = this.startsMax[j] - this.startsMin[j];
        if (cnt < bestCnt || (cnt === bestCnt && spread < bestSpread)) {
          bestCnt = cnt;
          bestSpread = spread;
          best = { isRow: false, lineIdx: x, smin: this.startsMin[j], b: this.colClues[x][j] };
        }
      }
    }
    return best;
  }

  // Depth-first search: propagate, probe to a fixed point, then branch
  // on a block placement (or the best probed cell as a fallback).
  search(grid, seedCells, depth = 0, unkBefore = -1) {
    const { W, H } = this;
    let state = this.propagate(grid, seedCells, Infinity, unkBefore);
    let unk = this.unkAfter;
    let probeSeed = seedCells === null ? null : [...seedCells, ...this.changed];
    // Full probing is costly; deep nodes probe incrementally, with a
    // full pass only near the root or every twelfth level.
    let didFullProbe = probeSeed === null || !(depth <= 1 || depth % 12 === 0);
    for (;;) {
      if (state === 1) return grid;
      if (state < 0) return null;
      const known = W * H - unk;
      if (known > this.bestKnown) {
        this.bestKnown = known;
        this.best = grid.slice();
      }
      if (unk === 0) return grid;
      const pr = this.probePass(grid, probeSeed, unk);
      unk = pr.unk;
      if (pr.type === 'solved') return pr.grid;
      if (pr.type === 'dead' || pr.type === 'abort') return null;
      if (pr.type === 'applied') {
        state = 0; // probePass leaves the grid at a fixed point
        probeSeed = pr.changedCells;
        continue;
      }
      if (!didFullProbe) {
        didFullProbe = true;
        probeSeed = null;
        continue;
      }
      const pp = this.placementProbePass(grid, unk);
      unk = pp.unk;
      if (pp.type === 'solved') return pp.grid;
      if (pp.type === 'dead' || pp.type === 'abort') return null;
      if (pp.type === 'applied') {
        state = 0;
        probeSeed = pp.changedCells;
        didFullProbe = true;
        continue;
      }
      // Branch on the most uncertain cell by line marginals.
      const mb = this.marginalBranch(grid);
      if (mb.cell >= 0) {
        const order = mb.p >= 0.5 ? [FILL, VOID] : [VOID, FILL];
        for (const v of order) {
          const next = grid.slice();
          next[mb.cell] = v;
          const found = this.search(next, [mb.cell], depth + 1, unk - 1);
          if (found) return found;
          if (this.work > this.budget) return null;
        }
        return null;
      }
      const pl = this.choosePlacement(grid);
      if (pl && pl.dead) return null;
      if (this.work > this.budget) return null;
      if (pl) {
        const n = pl.isRow ? W : H;
        const idx = (t) => (pl.isRow ? pl.lineIdx * W + t : t * W + pl.lineIdx);
        const startCell = idx(pl.smin);
        // Try first the side whose probe of the start cell deduced more:
        // FILL there means the block starts at smin (branch A).
        const aFirst = this.gainF[startCell] >= this.gainV[startCell];
        const branchA = () => {
          const next = grid.slice();
          const changed = [];
          const setCell = (t, v) => {
            const c = idx(t);
            if (next[c] === UNK) { next[c] = v; changed.push(c); }
          };
          for (let t = pl.smin; t < pl.smin + pl.b; t++) setCell(t, FILL);
          if (pl.smin > 0) setCell(pl.smin - 1, VOID);
          if (pl.smin + pl.b < n) setCell(pl.smin + pl.b, VOID);
          return this.search(next, changed, depth + 1, unk - changed.length);
        };
        const branchB = () => {
          const next = grid.slice();
          next[startCell] = VOID;
          return this.search(next, [startCell], depth + 1, unk - 1);
        };
        let found = aFirst ? branchA() : branchB();
        if (found) return found;
        if (this.work > this.budget) return null;
        found = aFirst ? branchB() : branchA();
        if (found) return found;
        return null;
      }
      if (pr.bestCell < 0) return null;
      for (const v of pr.bestOrder) {
        const next = grid.slice();
        next[pr.bestCell] = v;
        const found = this.search(next, [pr.bestCell], depth + 1, unk - 1);
        if (found) return found;
        if (this.work > this.budget) return null;
      }
      return null;
    }
  }

  // ---- CDCL search: trail propagation with reasons, 1UIP nogood
  // learning, backjumping, activity branching, Luby restarts. ----

  cdclAssign(cell, value, reasonLine, reasonNogood) {
    const { W, H } = this;
    this.cGrid[cell] = value;
    this.cLevel[cell] = this.curLevel;
    this.cOrder[cell] = this.trail.length;
    this.cReasonLine[cell] = reasonLine;
    this.cReasonNogood[cell] = reasonNogood;
    this.phase[cell] = value;
    this.trail.push(cell);
    const y = (cell / W) | 0;
    const x = cell - y * W;
    if (!this.rowInQ[y]) { this.rowInQ[y] = 1; this.lineStack.push(y); }
    if (!this.colInQ[x]) { this.colInQ[x] = 1; this.lineStack.push(H + x); }
    const watchers = this.watchers[cell];
    for (let i = 0; i < watchers.length; i++) this.ngQueue.push(watchers[i]);
  }

  // Propagate lines and nogoods to a fixed point. Returns a conflict
  // {line} or {nogood}, or null. Sets this.cConflictLineCells on line
  // conflicts.
  cdclPropagate(workCap = Infinity) {
    const { W, H } = this;
    const grid = this.cGrid;
    const line = this.line;
    while (this.lineStack.length > 0 || this.ngQueue.length > 0) {
      while (this.lineStack.length > 0) {
        const id = this.lineStack.pop();
        if (id < H) {
          this.rowInQ[id] = 0;
          const base = id * W;
          let hasUnk = false;
          for (let x = 0; x < W; x++) {
            line[x] = grid[base + x];
            if (line[x] === UNK) hasUnk = true;
          }
          if (!hasUnk) {
            if (!this.verifyLine(this.rowClues[id], line, W)) return { line: id };
            continue;
          }
          if (!this.solveLine(this.rowClues[id], line, W, id)) return { line: id };
          for (let x = 0; x < W; x++) {
            const f = this.forced[x];
            if (f !== UNK && grid[base + x] === UNK) this.cdclAssign(base + x, f, id, -1);
          }
        } else {
          const x = id - H;
          this.colInQ[x] = 0;
          let hasUnk = false;
          for (let y = 0; y < H; y++) {
            line[y] = grid[y * W + x];
            if (line[y] === UNK) hasUnk = true;
          }
          if (!hasUnk) {
            if (!this.verifyLine(this.colClues[x], line, H)) return { line: id };
            continue;
          }
          if (!this.solveLine(this.colClues[x], line, H, id)) return { line: id };
          for (let y = 0; y < H; y++) {
            const f = this.forced[y];
            if (f !== UNK && grid[y * W + x] === UNK) this.cdclAssign(y * W + x, f, id, -1);
          }
        }
        if (this.work > this.budget) return { abort: true };
        if (this.work > workCap) return { partial: true };
      }
      while (this.ngQueue.length > 0) {
        const ngIdx = this.ngQueue.pop();
        const ng = this.nogoods[ngIdx];
        if (!ng || ng.deleted) continue;
        let unassigned = -1;
        let unassignedCount = 0;
        let allTrue = true;
        for (let i = 0; i < ng.cells.length; i++) {
          const c = ng.cells[i];
          const v = grid[c];
          if (v === UNK) { unassigned = i; unassignedCount++; }
          else if (v !== ng.vals[i]) { allTrue = false; break; }
        }
        if (!allTrue) continue;
        if (unassignedCount === 0) return { nogood: ngIdx };
        if (unassignedCount === 1) {
          const c = ng.cells[unassigned];
          this.cdclAssign(c, ng.vals[unassigned] === FILL ? VOID : FILL, -2, ngIdx);
        }
      }
    }
    return null;
  }

  // Antecedent cells of a deduced cell: the minimal reason set from
  // its reason line's DP (cells whose values force this cell), or the
  // other cells of its reason nogood.
  cdclAntecedents(cell, out) {
    const { W, H } = this;
    const grid = this.cGrid;
    const rl = this.cReasonLine[cell];
    if (rl >= 0) {
      const ord = this.cOrder[cell];
      const isRow = rl < H;
      const lineIdx = isRow ? rl : rl - H;
      const n = isRow ? W : H;
      const clue = isRow ? this.rowClues[lineIdx] : this.colClues[lineIdx];
      const pos = isRow ? cell - lineIdx * W : ((cell / W) | 0);
      const key = rl + ':' + ord + ':' + pos;
      let reasonCells = this.reasonCache.get(key);
      if (!reasonCells) {
        const vals = new Int8Array(n);
        for (let t = 0; t < n; t++) {
          const c = isRow ? lineIdx * W + t : t * W + lineIdx;
          vals[t] = this.cOrder[c] < ord && grid[c] !== UNK ? grid[c] : UNK;
        }
        this.computeTables(clue, vals, n);
        const positions = this.explainForced(clue, vals, n, pos, grid[cell]);
        reasonCells = [];
        for (const p of positions) {
          reasonCells.push(isRow ? lineIdx * W + p : p * W + lineIdx);
        }
        this.reasonCache.set(key, reasonCells);
      }
      for (const c of reasonCells) out.push(c);
    } else if (rl === -2) {
      const ng = this.nogoods[this.cReasonNogood[cell]];
      for (let i = 0; i < ng.cells.length; i++) {
        if (ng.cells[i] !== cell) out.push(ng.cells[i]);
      }
    }
  }

  // 1UIP conflict analysis. Returns {cells, vals, backjumpLevel}.
  cdclAnalyze(conflict) {
    this.reasonCache = new Map();
    const { W, H } = this;
    const grid = this.cGrid;
    const curLevel = this.curLevel;
    const seen = this.cSeen;
    this.cStamp++;
    const stamp = this.cStamp;
    const litCells = [];
    const stack = [];
    let curCount = 0;
    const addCell = (c) => {
      if (this.cLevel[c] === 0 || seen[c] === stamp) return;
      seen[c] = stamp;
      this.activity[c] += this.bumpInc;
      if (this.cLevel[c] === curLevel) { curCount++; stack.push(c); }
      else litCells.push(c);
    };
    if (conflict.line !== undefined) {
      const id = conflict.line;
      const isRow = id < H;
      const lineIdx = isRow ? id : id - H;
      const n = isRow ? W : H;
      const clue = isRow ? this.rowClues[lineIdx] : this.colClues[lineIdx];
      const vals = new Int8Array(n);
      for (let t = 0; t < n; t++) vals[t] = grid[isRow ? lineIdx * W + t : t * W + lineIdx];
      this.computeTables(clue, vals, n);
      const positions = this.explainInfeasible(clue, vals, n);
      for (const p of positions) addCell(isRow ? lineIdx * W + p : p * W + lineIdx);
    } else {
      const ng = this.nogoods[conflict.nogood];
      for (let i = 0; i < ng.cells.length; i++) addCell(ng.cells[i]);
    }
    const antecedents = [];
    while (curCount > 0) {
      // pop the latest-assigned current-level cell
      let bestI = 0;
      for (let i = 1; i < stack.length; i++) {
        if (this.cOrder[stack[i]] > this.cOrder[stack[bestI]]) bestI = i;
      }
      const c = stack[bestI];
      stack[bestI] = stack[stack.length - 1];
      stack.pop();
      curCount--;
      if (curCount === 0) {
        litCells.push(c); // UIP
        break;
      }
      antecedents.length = 0;
      this.cdclAntecedents(c, antecedents);
      for (const a of antecedents) addCell(a);
    }
    // Nogood minimization: a non-UIP literal whose cell is deduced
    // entirely from conflict-graph cells (or level-0 cells) is
    // redundant and can be dropped.
    const uip = litCells[litCells.length - 1];
    const antecedents2 = [];
    let minimized = true;
    while (minimized) {
      minimized = false;
      for (let i = litCells.length - 2; i >= 0; i--) {
        const c = litCells[i];
        if (this.cReasonLine[c] === -1) continue;
        antecedents2.length = 0;
        this.cdclAntecedents(c, antecedents2);
        let removable = antecedents2.length > 0;
        for (const a of antecedents2) {
          if (this.cLevel[a] !== 0 && seen[a] !== stamp) { removable = false; break; }
        }
        if (removable) {
          litCells.splice(i, 1);
          minimized = true;
        }
      }
    }
    const cells = new Int32Array(litCells.length);
    const vals = new Int8Array(litCells.length);
    let backjump = 0;
    for (let i = 0; i < litCells.length; i++) {
      const c = litCells[i];
      cells[i] = c;
      vals[i] = grid[c];
      if (c !== uip && this.cLevel[c] > backjump) backjump = this.cLevel[c];
    }
    return { cells, vals, backjump };
  }

  // trailLim[L] is the trail index where level L's assignments begin.
  // Undoing to level L removes assignments of levels above L.
  cdclUndoToLevel(level) {
    const target = this.trailLim[level + 1];
    while (this.trail.length > target) {
      const c = this.trail.pop();
      this.cGrid[c] = UNK;
      this.heapPush(c);
    }
    this.curLevel = level;
    this.lineStack.length = 0;
    this.ngQueue.length = 0;
    this.rowInQ.fill(0);
    this.colInQ.fill(0);
  }

  heapPush(cell) {
    const hc = this.heapCell;
    const ha = this.heapAct;
    let i = hc.length;
    hc.push(cell);
    ha.push(this.activity[cell]);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (ha[parent] > ha[i] || (ha[parent] === ha[i] && hc[parent] < hc[i])) break;
      const tc = hc[parent]; hc[parent] = hc[i]; hc[i] = tc;
      const ta = ha[parent]; ha[parent] = ha[i]; ha[i] = ta;
      i = parent;
    }
  }

  heapPop() {
    const hc = this.heapCell;
    const ha = this.heapAct;
    const topCell = hc[0];
    const topAct = ha[0];
    const lastCell = hc.pop();
    const lastAct = ha.pop();
    if (hc.length > 0) {
      hc[0] = lastCell;
      ha[0] = lastAct;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let best = i;
        if (l < hc.length && (ha[l] > ha[best] || (ha[l] === ha[best] && hc[l] < hc[best]))) best = l;
        if (r < hc.length && (ha[r] > ha[best] || (ha[r] === ha[best] && hc[r] < hc[best]))) best = r;
        if (best === i) break;
        const tc = hc[best]; hc[best] = hc[i]; hc[i] = tc;
        const ta = ha[best]; ha[best] = ha[i]; ha[i] = ta;
        i = best;
      }
    }
    return { cell: topCell, act: topAct };
  }

  // Highest-activity unknown cell, or -1.
  cdclPickBranch() {
    while (this.heapCell.length > 0) {
      const { cell, act } = this.heapPop();
      if (this.cGrid[cell] !== UNK) continue;
      if (act !== this.activity[cell]) {
        this.heapPush(cell);
        continue;
      }
      return cell;
    }
    return -1;
  }

  // Decision literals responsible for a cell's current assignment:
  // expand antecedents until only decision cells remain.
  cdclDecisionLits(cell) {
    const lits = new Map();
    const seen = new Set();
    const stack = [cell];
    const antecedents = [];
    while (stack.length > 0) {
      const c = stack.pop();
      if (seen.has(c) || this.cLevel[c] === 0) continue;
      seen.add(c);
      if (this.cReasonLine[c] === -1) {
        lits.set(c, this.cGrid[c]);
      } else {
        antecedents.length = 0;
        this.cdclAntecedents(c, antecedents);
        for (const a of antecedents) stack.push(a);
      }
    }
    return lits;
  }

  cdclLearnNogood(cells, vals) {
    const ngIdx = this.nogoods.length;
    this.nogoods.push({ cells, vals, deleted: false });
    for (let i = 0; i < cells.length; i++) this.watchers[cells[i]].push(ngIdx);
    if (this.nogoods.length > 24000) {
      const order = this.nogoods.map((ng, i) => [ng.deleted ? -1 : ng.cells.length, i]);
      order.sort((a, b) => b[0] - a[0]);
      for (let i = 0; i < order.length / 2; i++) this.nogoods[order[i][1]].deleted = true;
    }
    return ngIdx;
  }

  // Probing with learning. Probes candidate cells on the trail: a
  // conflicting side yields a learnt nogood via conflict analysis;
  // deductions both sides agree on yield intersection nogoods that
  // force those cells. Returns a conflict for the main loop to
  // handle, or null (grid left at a propagation fixed point).
  cdclProbe(maxRounds, candCount) {
    const { W, H } = this;
    const area = W * H;
    for (let round = 0; round < maxRounds; round++) {
      // Candidates: highest-activity unknown cells.
      const candidates = [];
      const popped = [];
      while (candidates.length < candCount) {
        const c = this.cdclPickBranch();
        if (c < 0) break;
        candidates.push(c);
        popped.push(c);
      }
      for (const c of popped) this.heapPush(c);
      if (candidates.length === 0) return null;
      let appliedAny = false;
      for (const cell of candidates) {
        if (this.cGrid[cell] !== UNK) continue;
        this.reasonCache = new Map();
        const branchLits = [null, null];
        const branchDeduced = [null, null];
        let conflictResult = null;
        for (let vi = 0; vi < 2; vi++) {
          const value = vi === 0 ? FILL : VOID;
          this.curLevel++;
          this.trailLim[this.curLevel] = this.trail.length;
          this.cdclAssign(cell, value, -1, -1);
          const conf = this.cdclPropagate(this.work + 350);
          if (conf && !conf.partial) {
            if (conf.abort) return conf;
            const learnt = this.cdclAnalyze(conf);
            this.cdclUndoToLevel(learnt.backjump);
            const ngIdx = this.cdclLearnNogood(learnt.cells, learnt.vals);
            this.ngQueue.push(ngIdx);
            conflictResult = this.cdclPropagate();
            appliedAny = true;
            break;
          }
          // Record deductions and their decision-literal reasons.
          const deduced = new Map();
          const litsMap = new Map();
          for (let ti = this.trailLim[this.curLevel]; ti < this.trail.length; ti++) {
            const c = this.trail[ti];
            if (c === cell) continue;
            deduced.set(c, this.cGrid[c]);
            litsMap.set(c, this.cdclDecisionLits(c));
          }
          branchDeduced[vi] = deduced;
          branchLits[vi] = litsMap;
          this.cdclUndoToLevel(this.curLevel - 1);
        }
        if (conflictResult) return conflictResult;
        if (branchDeduced[0] && branchDeduced[1]) {
          // Intersection learning.
          let learnedAny = false;
          for (const [c, v] of branchDeduced[0]) {
            if (branchDeduced[1].get(c) !== v) continue;
            if (this.cGrid[c] !== UNK) continue;
            const union = new Map();
            for (const [lc, lv] of branchLits[0].get(c)) if (lc !== cell) union.set(lc, lv);
            for (const [lc, lv] of branchLits[1].get(c)) if (lc !== cell) union.set(lc, lv);
            if (union.size + 1 > 40) continue;
            const cells = new Int32Array(union.size + 1);
            const vals = new Int8Array(union.size + 1);
            let i = 0;
            for (const [lc, lv] of union) { cells[i] = lc; vals[i] = lv; i++; }
            cells[i] = c;
            vals[i] = v === FILL ? VOID : FILL;
            const ngIdx = this.cdclLearnNogood(cells, vals);
            this.ngQueue.push(ngIdx);
            learnedAny = true;
          }
          if (learnedAny) {
            const conf = this.cdclPropagate();
            if (conf) return conf;
            appliedAny = true;
          }
        }
        if (this.work > this.budget) return { abort: true };
      }
      if (!appliedAny) return null;
      if (this.trail.length === area) return null;
    }
    return null;
  }

  searchCDCL(conflictBudget = 3000) {
    const { W, H } = this;
    const area = W * H;
    this.cGrid = new Int8Array(area);
    this.cLevel = new Int32Array(area);
    this.cOrder = new Int32Array(area);
    this.cReasonLine = new Int32Array(area);
    this.cReasonNogood = new Int32Array(area);
    this.cSeen = new Int32Array(area);
    this.cStamp = 0;
    this.phase = new Int8Array(area);
    this.activity = new Float64Array(area);
    this.trail = [];
    this.trailLim = [0];
    this.curLevel = 0;
    this.lineStack = [];
    this.ngQueue = [];
    this.nogoods = [];
    this.watchers = Array.from({ length: area }, () => []);
    this.bumpInc = 1;
    // Seed phase/activity from one-shot marginals on the empty grid.
    {
      const empty = new Int8Array(area);
      const line = this.line;
      const tmp = new Float64Array(this.N);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) line[x] = empty[y * W + x];
        this.lineMarginals(this.rowClues[y], line, W, tmp);
        for (let x = 0; x < W; x++) this.rowP[y * W + x] = tmp[x];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) line[y] = empty[y * W + x];
        this.lineMarginals(this.colClues[x], line, H, tmp);
        for (let y = 0; y < H; y++) this.colP[y * W + x] = tmp[y];
      }
      for (let c = 0; c < area; c++) {
        const rp = Math.min(1 - 1e-6, Math.max(1e-6, this.rowP[c]));
        const cp = Math.min(1 - 1e-6, Math.max(1e-6, this.colP[c]));
        const odds = (rp / (1 - rp)) * (cp / (1 - cp));
        const p = odds / (1 + odds);
        this.phase[c] = p >= 0.5 ? FILL : VOID;
        this.activity[c] = Math.max(p, 1 - p);
      }
    }
    // Level 0: propagate all lines.
    this.rowInQ.fill(1);
    this.colInQ.fill(1);
    for (let y = H - 1; y >= 0; y--) this.lineStack.push(y);
    for (let x = W - 1; x >= 0; x--) this.lineStack.push(H + x);
    let conflict = this.cdclPropagate();
    if (conflict) return null; // cannot happen for generated puzzles
    this.trailLim[1] = this.trail.length;
    this.heapCell = [];
    this.heapAct = [];
    for (let c = 0; c < area; c++) if (this.cGrid[c] === UNK) this.heapPush(c);
    const luby = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];
    let restartIdx = 0;
    let conflictsSinceRestart = 0;
    let restartLimit = luby[0] * 100;
    this.totalConflicts = 0;
    for (;;) {
      const known = this.trail.length;
      if (known > this.bestKnown) {
        this.bestKnown = known;
        this.best = this.cGrid.slice();
      }
      if (known === area) return this.cGrid.slice();
      if (this.work > this.budget || this.totalConflicts > conflictBudget) return null;
      if (conflictsSinceRestart >= restartLimit) {
        this.cdclUndoToLevel(0);
        for (let i = 0; i < this.nogoods.length; i++) {
          if (!this.nogoods[i].deleted) this.ngQueue.push(i);
        }
        conflict = this.cdclPropagate();
        if (conflict) return null;
        this.trailLim[1] = this.trail.length;
        // Refresh phases from current marginals.
        {
          const line = this.line;
          const tmp = new Float64Array(this.N);
          for (let y = 0; y < H; y++) {
            for (let x = 0; x < W; x++) line[x] = this.cGrid[y * W + x];
            this.lineMarginals(this.rowClues[y], line, W, tmp);
            for (let x = 0; x < W; x++) this.rowP[y * W + x] = tmp[x];
          }
          for (let x = 0; x < W; x++) {
            for (let y = 0; y < H; y++) line[y] = this.cGrid[y * W + x];
            this.lineMarginals(this.colClues[x], line, H, tmp);
            for (let y = 0; y < H; y++) this.colP[y * W + x] = tmp[y];
          }
          for (let c = 0; c < area; c++) {
            if (this.cGrid[c] !== UNK) continue;
            const rp = Math.min(1 - 1e-6, Math.max(1e-6, this.rowP[c]));
            const cp = Math.min(1 - 1e-6, Math.max(1e-6, this.colP[c]));
            const odds = (rp / (1 - rp)) * (cp / (1 - cp));
            this.phase[c] = odds >= 1 ? FILL : VOID;
          }
        }
        conflictsSinceRestart = 0;
        restartIdx++;
        restartLimit = luby[restartIdx % luby.length] * 100;
        continue;
      }
      this.decisionCount = (this.decisionCount || 0) + 1;
      const doProbe = this.curLevel === 0;
      const probeConf = doProbe ? this.cdclProbe(2, 10) : null;
      if (probeConf) {
        conflict = probeConf;
      } else {
        if (this.trail.length === area) return this.cGrid.slice();
        const branchCell = this.cdclPickBranch();
        if (branchCell < 0) return this.cGrid.slice();
        this.curLevel++;
        this.trailLim[this.curLevel] = this.trail.length;
        this.cdclAssign(branchCell, this.phase[branchCell], -1, -1);
        conflict = this.cdclPropagate();
      }
      while (conflict) {
        if (conflict.abort) return null;
        this.totalConflicts++;
        conflictsSinceRestart++;
        this.bumpInc *= 1.05;
        if (this.bumpInc > 1e90) {
          for (let c = 0; c < area; c++) this.activity[c] *= 1e-90;
          this.bumpInc *= 1e-90;
          this.heapCell.length = 0;
          this.heapAct.length = 0;
          for (let c = 0; c < area; c++) if (this.cGrid[c] === UNK) this.heapPush(c);
        }
        if (this.curLevel === 0) return null;
        const learnt = this.cdclAnalyze(conflict);
        const ngIdx = this.cdclLearnNogood(learnt.cells, learnt.vals);
        this.cdclUndoToLevel(learnt.backjump);
        // The learnt nogood is unit now; enqueue it for propagation.
        this.ngQueue.push(ngIdx);
        conflict = this.cdclPropagate();
      }
    }
  }

  // Pass 1: probing DFS. Returns a solution grid or null.
  solvePass1(workBudget) {
    const area = this.W * this.H;
    this.best = new Int8Array(area);
    this.bestKnown = -1;
    this.budget = this.work + workBudget;
    return this.search(new Int8Array(area), null, 0, area);
  }

  // Pass 2: CDCL with nogood learning. Returns a solution or null.
  solvePass2(workBudget, conflictBudget) {
    this.budget = this.work + workBudget;
    return this.searchCDCL(conflictBudget);
  }
}

function gridToText(grid, W, H) {
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILL ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main() {
  const puzzles = [];
  for (let i = 1; i <= 10; i++) {
    const id = 'i' + String(i).padStart(3, '0');
    let puzzle = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch {
      puzzle = null;
    }
    puzzles.push(puzzle);
  }
  const solvers = puzzles.map((p) => (p ? new NonogramSolver(p) : null));
  const answers = new Array(10).fill(null);
  // Phase A: probing DFS on every instance (secures small/mid tiers).
  let phaseAWork = 220000;
  for (let i = 0; i < 10; i++) {
    const puzzle = puzzles[i];
    if (!puzzle) continue;
    const area = puzzle.width * puzzle.height;
    const budget = Math.min(area < 2500 ? area * 40 : area * 10, phaseAWork);
    try {
      const found = solvers[i].solvePass1(Math.max(budget, 5000));
      if (found) answers[i] = found;
      phaseAWork = Math.max(0, phaseAWork - solvers[i].work);
    } catch {
      answers[i] = null;
    }
  }
  // Phase B: CDCL on whatever phase A left unsolved.
  let unsolvedArea = 0;
  for (let i = 0; i < 10; i++) {
    if (puzzles[i] && !answers[i]) unsolvedArea += puzzles[i].width * puzzles[i].height;
  }
  let phaseBWork = 60000;
  let phaseBConflicts = 1200;
  for (let i = 0; i < 10; i++) {
    const puzzle = puzzles[i];
    if (!puzzle || answers[i]) continue;
    const area = puzzle.width * puzzle.height;
    const workShare = unsolvedArea > 0 ? Math.floor((phaseBWork * area) / unsolvedArea) : 0;
    const conflictShare = unsolvedArea > 0 ? Math.floor((phaseBConflicts * area) / unsolvedArea) : 0;
    try {
      const before = solvers[i].work;
      const found = solvers[i].solvePass2(Math.max(workShare, 5000), Math.max(conflictShare, 100));
      if (found) answers[i] = found;
      phaseBWork = Math.max(0, phaseBWork - (solvers[i].work - before));
      phaseBConflicts = Math.max(0, phaseBConflicts - (solvers[i].totalConflicts || 0));
    } catch {
      // keep best partial
    }
    unsolvedArea -= area;
  }
  for (let i = 0; i < 10; i++) {
    const puzzle = puzzles[i];
    if (!puzzle) continue;
    const id = 'i' + String(i + 1).padStart(3, '0');
    const grid = answers[i] || solvers[i].best || new Int8Array(puzzle.width * puzzle.height);
    const dir = join(OUT_DIR, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), gridToText(grid, puzzle.width, puzzle.height));
  }
}

main();
