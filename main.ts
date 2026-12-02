// Nonogram solver — hybrid: line propagation + probing + min-conflicts
// local search (row placements, then cell flips with a min-flips cost and
// simulated annealing) + row-by-row construction with a column automaton
// + DFS fallback with placement branching.
//
// Written from scratch for the make.fun nonogram-solver-01-run-20261202
// competition. Deterministic: a fixed-seed PRNG (mulberry32) is the only
// source of variation; the wall clock is never read and all budgets are
// counted in work (steps / nodes / line solves), so two runs write
// identical bytes.
//
// Usage: node main.ts — reads $MAKEFUN_INPUT_DIR (default /input),
// writes $MAKEFUN_OUTPUT_DIR (default /output), one solution.txt per
// instance i001..i010.
import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------- PRNG
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- types
// A cell: 0 = unknown, 1 = filled, 2 = empty (partial grids).
// A finished grid in the min-conflicts phase uses 0 = empty, 1 = filled.
interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split("\n");
  const [w, h] = lines[0].split(" ").map(Number);
  const clue = (l: string): number[] =>
    l.trim() === "0" ? [] : l.trim().split(/\s+/).map(Number);
  return {
    w,
    h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// ------------------------------------------------------- exact line solve
// solveLine: every placement of `clue` on `line` (0 unknown, 1 filled,
// 2 empty) is weighed; `out` receives the cells every placement agrees on
// (0 where they disagree). Returns false when no placement fits.
// Forward/backward dynamic programming over block positions.
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const preF = new Int32Array(L + 1);
  const preE = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === 1 ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === 2 ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;

  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== 1) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== 1 && fwd[prev + s - 1] === 1) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== 1 && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== 1 && bwd[next + e + 1] === 1) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }

  // Cells that may stay empty in some placement.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cells covered by a block in some placement (difference array).
  const cover = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== 1 && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== 1 && bwd[next + e + 1] === 1;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const canFill = run > 0;
    const canEmp = canEmpty[c] === 1;
    if (!canFill && !canEmp) return false;
    out[c] = canFill && canEmp ? 0 : canFill ? 1 : 2;
  }
  return true;
}

// Propagate line solving to a fixed point. Returns "solved" | "stuck" |
// "contradiction". `work` counts line solves (a deterministic budget).
// With `seed`, only the seed's row and column start dirty: used for
// trials on a grid that is already at a fixed point.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  seed?: { row: number; col: number },
): { status: string; work: number } {
  const { w: W, h: H } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seed) {
    rowDirty[seed.row] = 1;
    colDirty[seed.col] = 1;
  } else {
    rowDirty.fill(1);
    colDirty.fill(1);
  }
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === 0) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: "stuck", work };
      if (!solveLine(rowBuf, p.rows[y], rowOut))
        return { status: "contradiction", work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === 0) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: "stuck", work };
      if (!solveLine(colBuf, p.cols[x], colOut))
        return { status: "contradiction", work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++)
    if (grid[i] === 0) return { status: "stuck", work };
  return { status: verify(p, grid) ? "solved" : "contradiction", work };
}

// Probing: for each unknown cell, try it filled and empty (each trial is
// a seeded propagation on a copy). A value that contradicts is ruled out;
// cells both trials agree on are settled. Repeats until a full pass
// moves nothing. Work-bounded (line solves counted, deterministic).
function probe(
  p: Puzzle,
  grid: Int8Array,
  workBudget: number,
): { status: string; work: number } {
  const { w: W } = p;
  let work = 0;
  const trial = (
    cell: number,
    value: number,
  ): { grid: Int8Array; status: string; work: number } => {
    const g = grid.slice();
    g[cell] = value;
    const r = propagate(p, g, workBudget - work, {
      row: (cell / W) | 0,
      col: cell % W,
    });
    return { grid: g, status: r.status, work: r.work };
  };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (work > workBudget) return { status: "stuck", work };
      if (grid[cell] !== 0) continue;
      const a = trial(cell, 1);
      work += a.work;
      if (a.status === "solved") {
        grid.set(a.grid);
        return { status: "solved", work };
      }
      const b = trial(cell, 2);
      work += b.work;
      if (work > workBudget) return { status: "stuck", work };
      if (b.status === "solved") {
        grid.set(b.grid);
        return { status: "solved", work };
      }
      if (a.status === "contradiction" && b.status === "contradiction")
        return { status: "contradiction", work };
      if (a.status === "contradiction") {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === "contradiction") {
        grid.set(a.grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === 0 && a.grid[i] !== 0 && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const r = propagate(p, grid, workBudget - work);
          work += r.work;
          if (work > workBudget) return { status: "stuck", work };
          if (r.status !== "stuck") return { status: r.status, work };
          moved = true;
        }
      }
    }
  }
  return { status: "stuck", work };
}

// Whether a complete grid (0/1) satisfies every clue.
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { w: W, h: H } = p;
  for (let y = 0; y < H; y++) {
    if (!lineMatches(grid, y * W, 1, W, p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!lineMatches(grid, x, W, H, p.cols[x])) return false;
  }
  return true;
}

// Check one line of `grid` (start offset, stride, length) against a clue.
function lineMatches(
  grid: Int8Array,
  start: number,
  stride: number,
  len: number,
  clue: number[],
): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * stride] === 1) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ------------------------------------------- placement tables (per line)
// A table answers, for a line with fixed cells (0 free, 1 must fill,
// 2 must stay empty) and a clue, whether blocks j..k-1 can still be placed
// inside cells [i, L) covering every must-fill cell. Sampling a random
// valid placement walks the table, choosing at each cell between leaving
// it empty and starting the next block.
interface Table {
  feas: Uint8Array;
  k: number;
  L: number;
  stride: number; // L + 1
}

function buildTable(fixed: Int8Array, clue: number[]): Table {
  const L = fixed.length;
  const k = clue.length;
  const stride = L + 1;
  const feas = new Uint8Array((k + 1) * stride);
  // reqSuffix[i]: must-fill cells in [i, L).
  const reqSuffix = new Int32Array(L + 1);
  for (let i = L - 1; i >= 0; i--)
    reqSuffix[i] = reqSuffix[i + 1] + (fixed[i] === 1 ? 1 : 0);
  for (let i = 0; i <= L; i++)
    feas[k * stride + i] = reqSuffix[i] === 0 ? 1 : 0;
  const noBan = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (fixed[i] === 2) return false;
    return true;
  };
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      // Leave cell i empty.
      if (fixed[i] !== 1 && feas[base + i + 1] === 1) ok = 1;
      // Start block j at i.
      if (!ok) {
        const e = i + len;
        if (e <= L && noBan(i, e)) {
          if (j === k - 1) {
            if (reqSuffix[e] === 0) ok = 1;
          } else if (e < L && fixed[e] !== 1 && feas[next + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      feas[base + i] = ok;
    }
  }
  return { feas, k, L, stride };
}

// Sample one valid placement (block starts) from a table, or null.
function samplePlacement(
  t: Table,
  fixed: Int8Array,
  clue: number[],
  rnd: () => number,
): Int32Array | null {
  const { feas, k, L, stride } = t;
  if (feas[0] !== 1) return null;
  const starts = new Int32Array(k);
  let j = 0;
  let i = 0;
  while (j < k) {
    const len = clue[j];
    const canSkip = fixed[i] !== 1 && feas[j * stride + i + 1] === 1;
    let canPlace = 0;
    const e = i + len;
    if (e <= L) {
      let ban = false;
      for (let c = i; c < e; c++)
        if (fixed[c] === 2) {
          ban = true;
          break;
        }
      if (!ban) {
        if (j === k - 1) {
          let req = false;
          for (let c = e; c < L; c++)
            if (fixed[c] === 1) {
              req = true;
              break;
            }
          if (!req) canPlace = 1;
        } else if (e < L && fixed[e] !== 1 && feas[(j + 1) * stride + e + 1] === 1) {
          canPlace = 1;
        }
      }
    }
    if (canSkip && canPlace) {
      if (rnd() < 0.5) {
        i++;
        continue;
      }
      starts[j] = i;
      j++;
      i = e + 1;
    } else if (canPlace) {
      starts[j] = i;
      j++;
      i = e + 1;
    } else if (canSkip) {
      i++;
    } else {
      return null;
    }
  }
  return starts;
}

// Count placements of a line (capped at cap+1) via the feasibility DP.
function countPlacements(fixed: Int8Array, clue: number[], cap: number): number {
  const L = fixed.length;
  const k = clue.length;
  const stride = L + 1;
  const reqSuffix = new Int32Array(L + 1);
  for (let i = L - 1; i >= 0; i--)
    reqSuffix[i] = reqSuffix[i + 1] + (fixed[i] === 1 ? 1 : 0);
  const cnt = new Int32Array((k + 1) * stride);
  for (let i = 0; i <= L; i++) cnt[k * stride + i] = reqSuffix[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    for (let i = L - 1; i >= 0; i--) {
      let c = 0;
      if (fixed[i] !== 1) c += cnt[base + i + 1];
      const e = i + len;
      if (e <= L) {
        let ban = false;
        for (let q = i; q < e; q++)
          if (fixed[q] === 2) {
            ban = true;
            break;
          }
        if (!ban) {
          if (j === k - 1) {
            if (reqSuffix[e] === 0) c += 1;
          } else if (e < L && fixed[e] !== 1) {
            c += cnt[next + e + 1];
          }
        }
      }
      cnt[base + i] = c > cap ? cap + 1 : c;
    }
  }
  return cnt[0];
}

// Enumerate placements of a line (at most cap), as arrays of block starts.
function enumPlacements(
  fixed: Int8Array,
  clue: number[],
  cap: number,
): Int32Array[] {
  const out: Int32Array[] = [];
  const L = fixed.length;
  const k = clue.length;
  const cur = new Int32Array(k);
  const rec = (j: number, i: number): void => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let c = i; c < L; c++) if (fixed[c] === 1) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = i; s + len <= L; s++) {
      if (fixed[s - 1] === 1 && s > i) {
        // A must-fill cell before s was skipped over: stop scanning.
        if (s > i) {
          let missed = false;
          for (let c = i; c < s; c++)
            if (fixed[c] === 1) {
              missed = true;
              break;
            }
          if (missed) break;
        }
      }
      let bad = false;
      for (let c = s; c < s + len; c++)
        if (fixed[c] === 2) {
          bad = true;
          break;
        }
      if (bad) continue;
      if (s + len < L && fixed[s + len] === 1) continue;
      let missed = false;
      for (let c = i; c < s; c++)
        if (fixed[c] === 1) {
          missed = true;
          break;
        }
      if (missed) break;
      cur[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ------------------------------------------------------- min-conflicts
// Column cost: how far a column's run lengths are from its clue.
// 0 exactly when the column satisfies its clue.
function columnRunsCost(
  grid: Uint8Array,
  W: number,
  H: number,
  x: number,
  clue: number[],
  flipY: number,
  flipVal: number,
): number {
  const runs: number[] = [];
  let run = 0;
  for (let y = 0; y < H; y++) {
    const v = y === flipY ? flipVal : grid[y * W + x];
    if (v === 1) run++;
    else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  let cost = 0;
  const m = Math.min(runs.length, clue.length);
  for (let i = 0; i < m; i++) cost += Math.abs(runs[i] - clue[i]);
  for (let i = m; i < runs.length; i++) cost += runs[i] + 2;
  for (let i = m; i < clue.length; i++) cost += clue[i] + 2;
  return cost;
}

interface MCResult {
  solved: boolean;
  grid: Uint8Array; // 0/1 finished grid, best found
  cost: number;
  steps: number;
}

// Min-conflicts: every row always holds a valid placement of its clue;
// the total column cost is repaired one row at a time. A step picks a
// violated column, then a row, and tries placements of that row that flip
// the cell in the violated column plus single-block shifts, keeping the
// move that most reduces the total column cost (sideways moves and a
// small random walk escape plateaus; restarts reseed the assignment).
function minConflicts(
  p: Puzzle,
  fixed: Int8Array,
  tables: Table[],
  rowFixed: Int8Array[],
  startGrid: Uint8Array | null,
  stepBudget: number,
  stuckLimit: number,
  seed: number,
): MCResult {
  const { w: W, h: H } = p;
  const rnd = mulberry32(seed);
  const grid = new Uint8Array(W * H);
  const starts: Int32Array[] = new Array(H);
  const colCost = new Int32Array(W);
  let total = 0;

  const placeRow = (y: number, st: Int32Array): void => {
    const row = y * W;
    for (let x = 0; x < W; x++) grid[row + x] = 0;
    for (let j = 0; j < st.length; j++)
      for (let x = st[j]; x < st[j] + p.rows[y][j]; x++) grid[row + x] = 1;
    starts[y] = st;
  };

  const fullCost = (): number => {
    let t = 0;
    for (let x = 0; x < W; x++) {
      colCost[x] = columnRunsCost(grid, W, H, x, p.cols[x], -1, 0);
      t += colCost[x];
    }
    return t;
  };

  const randomAssignment = (): boolean => {
    for (let y = 0; y < H; y++) {
      let st: Int32Array | null = null;
      for (let t = 0; t < 12 && !st; t++)
        st = samplePlacement(tables[y], rowFixed[y], p.rows[y], rnd);
      if (!st) return false;
      placeRow(y, st);
    }
    total = fullCost();
    return true;
  };

  if (startGrid) {
    grid.set(startGrid);
    // Recover block starts from the grid (rows are valid placements).
    for (let y = 0; y < H; y++) {
      const st: number[] = [];
      let x = 0;
      while (x < W) {
        if (grid[y * W + x] === 1) {
          st.push(x);
          while (x < W && grid[y * W + x] === 1) x++;
        } else x++;
      }
      starts[y] = Int32Array.from(st);
    }
    total = fullCost();
  } else if (!randomAssignment()) {
    return { solved: false, grid, cost: Infinity, steps: 0 };
  }

  const best = new Uint8Array(W * H);
  best.set(grid);
  let bestCost = total;
  let steps = 0;
  let sinceImprove = 0;

  while (steps < stepBudget) {
    if (total === 0) return { solved: true, grid, cost: 0, steps };
    steps++;
    // Pick a violated column, weighted by its cost.
    let pick = Math.floor(rnd() * total);
    let x = 0;
    for (; x < W; x++) {
      pick -= colCost[x];
      if (pick < 0) break;
    }
    if (x >= W) x = W - 1;
    const y = Math.floor(rnd() * H);
    const cur = grid[y * W + x];
    const want = 1 - cur;

    // Candidate row placements for row y, with cell x flipped.
    type Cand = { starts: Int32Array; delta: number };
    const cands: Cand[] = [];
    const seen = new Set<string>();
    const consider = (st: Int32Array | null): void => {
      if (!st) return;
      if (st.length !== starts[y].length) return;
      const key = st.join(",");
      if (seen.has(key)) return;
      seen.add(key);
      // Changed cells of this row.
      const row = y * W;
      const next = new Uint8Array(W);
      for (let j = 0; j < st.length; j++)
        for (let c = st[j]; c < st[j] + p.rows[y][j]; c++) next[c] = 1;
      let delta = 0;
      for (let c = 0; c < W; c++) {
        if (next[c] !== grid[row + c])
          delta += columnRunsCost(grid, W, H, c, p.cols[c], y, next[c]) - colCost[c];
      }
      cands.push({ starts: st, delta });
    };

    // (a) Sampled placements that flip cell (y, x).
    for (let t = 0; t < 10; t++) {
      const st = samplePlacement(tables[y], rowFixed[y], p.rows[y], rnd);
      if (st) {
        const row = y * W;
        let filled = 0;
        for (let j = 0; j < st.length; j++)
          if (x >= st[j] && x < st[j] + p.rows[y][j]) {
            filled = 1;
            break;
          }
        if (filled === want) consider(st);
      }
    }
    // (b) Single-block shifts of the current placement.
    const cur_starts = starts[y];
    for (let j = 0; j < cur_starts.length; j++) {
      for (const dir of [-1, 1]) {
        const ns = cur_starts[j] + dir;
        const len = p.rows[y][j];
        const prevEnd = j === 0 ? -1 : cur_starts[j - 1] + p.rows[y][j - 1];
        const nextStart =
          j + 1 === cur_starts.length ? W + 1 : cur_starts[j + 1];
        if (ns <= prevEnd) continue;
        if (ns + len >= nextStart) continue;
        if (ns < 0 || ns + len > W) continue;
        // Vacated cell must not be must-fill; new cell must not be must-empty.
        if (dir === 1) {
          if (rowFixed[y][cur_starts[j]] === 1) continue;
          if (rowFixed[y][ns + len - 1] === 2) continue;
        } else {
          if (rowFixed[y][cur_starts[j] + len - 1] === 1) continue;
          if (rowFixed[y][ns] === 2) continue;
        }
        const st = cur_starts.slice();
        st[j] = ns;
        consider(st);
      }
    }

    if (cands.length === 0) {
      sinceImprove++;
    } else {
      cands.sort((a, b) => a.delta - b.delta);
      const bestCand = cands[0];
      let take = false;
      if (bestCand.delta < 0) take = true;
      else if (bestCand.delta === 0) take = rnd() < 0.6;
      else take = rnd() < 0.05; // random walk
      if (take) {
        const row = y * W;
        const old = starts[y];
        const oldRow = new Uint8Array(W);
        for (let j = 0; j < old.length; j++)
          for (let c = old[j]; c < old[j] + p.rows[y][j]; c++) oldRow[c] = 1;
        placeRow(y, bestCand.starts);
        // Refresh column costs for changed columns (one evaluation each).
        for (let c = 0; c < W; c++) {
          if (grid[row + c] !== oldRow[c]) {
            const nc = columnRunsCost(grid, W, H, c, p.cols[c], -1, 0);
            total += nc - colCost[c];
            colCost[c] = nc;
          }
        }
        if (total < bestCost) {
          bestCost = total;
          best.set(grid);
          sinceImprove = 0;
        } else {
          sinceImprove++;
        }
      } else {
        sinceImprove++;
      }
    }

    if (sinceImprove >= stuckLimit) {
      // Restart: half the time basin-hop from the best grid seen (perturb
      // a few random rows), otherwise a fresh random assignment. The
      // seeded stream keeps the whole run deterministic.
      if (bestCost < Infinity && rnd() < 0.5) {
        grid.set(best);
        for (let y = 0; y < H; y++) {
          const st: number[] = [];
          let x = 0;
          while (x < W) {
            if (grid[y * W + x] === 1) {
              st.push(x);
              while (x < W && grid[y * W + x] === 1) x++;
            } else x++;
          }
          starts[y] = Int32Array.from(st);
        }
        total = fullCost();
        const nPerturb = Math.max(2, Math.floor(H / 8));
        for (let q = 0; q < nPerturb; q++) {
          const y = Math.floor(rnd() * H);
          const st = samplePlacement(tables[y], rowFixed[y], p.rows[y], rnd);
          if (st) placeRow(y, st);
        }
        total = fullCost();
      } else if (!randomAssignment()) {
        break;
      }
      if (total < bestCost) {
        bestCost = total;
        best.set(grid);
      }
      sinceImprove = 0;
    }
  }
  if (total === 0) return { solved: true, grid, cost: 0, steps };
  // Return the best assignment seen.
  if (bestCost < total) {
    grid.set(best);
    return { solved: false, grid, cost: bestCost, steps };
  }
  return { solved: false, grid, cost: total, steps };
}

// ------------------------------------------- cell-flip min-conflicts
// Minimum flips to turn a 0/1 line into a placement of its clue.
// DP over block positions, writing into caller-owned scratch arrays
// (pref, g) so no allocation happens per call. The answer is the Hamming
// distance to the nearest valid placement, so a line's cost is 0 exactly
// when it matches. State g[j][i]: cheapest cost of placing the first j
// blocks inside the first i cells with cell i-1 left empty (the separator
// after block j-1).
function lineFlipsScratch(
  buf: Uint8Array,
  L: number,
  clue: number[],
  pref: Int32Array,
  g: Int32Array,
): number {
  const k = clue.length;
  const INF = 1e9;
  pref[0] = 0;
  for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + buf[i];
  const stride = L + 1;
  for (let j = 1; j <= k; j++) g[j * stride] = INF;
  for (let i = 0; i <= L; i++) g[i] = pref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      let best = g[base + i - 1] + buf[i - 1]; // cell i-1 left empty
      const s = i - 1 - len;
      if (s >= 0 && g[prev + s] < INF) {
        // Block j-1 occupies [s, s+len); cell i-1 is its empty separator.
        const fill = len - (pref[s + len] - pref[s]) + g[prev + s] + buf[i - 1];
        if (fill < best) best = fill;
      }
      g[base + i] = best;
    }
  }
  if (k === 0) return pref[L];
  // The last block may end exactly at L (no trailing separator).
  const len = clue[k - 1];
  if (L - len < 0) return g[k * stride + L];
  const endAtL =
    g[(k - 1) * stride + (L - len)] < INF
      ? g[(k - 1) * stride + (L - len)] + (len - (pref[L] - pref[L - len]))
      : INF;
  const ans = g[k * stride + L] < endAtL ? g[k * stride + L] : endAtL;
  return ans;
}

// One nearest valid placement of a line (backtracking the DP above),
// written into `out` (0/1, length L). Returns false when no placement
// fits (impossible for clues drawn from a real grid).
function optimalPlacementScratch(
  buf: Uint8Array,
  L: number,
  clue: number[],
  pref: Int32Array,
  g: Int32Array,
  out: Uint8Array,
): boolean {
  const k = clue.length;
  const ans = lineFlipsScratch(buf, L, clue, pref, g);
  if (ans >= 1e9) return false;
  const stride = L + 1;
  out.fill(0, 0, L);
  if (k === 0) return true;
  const lenLast = clue[k - 1];
  const endAtL =
    L - lenLast >= 0 && g[(k - 1) * stride + (L - lenLast)] < 1e9
      ? g[(k - 1) * stride + (L - lenLast)] +
        (lenLast - (pref[L] - pref[L - lenLast]))
      : 1e9;
  let j: number;
  let i: number;
  if (endAtL <= g[k * stride + L]) {
    for (let c = L - lenLast; c < L; c++) out[c] = 1;
    j = k - 1;
    i = L - lenLast;
  } else {
    j = k;
    i = L;
  }
  while (j > 0) {
    if (i <= 0) return false;
    const len = clue[j - 1];
    const base = j * stride;
    if (g[base + i] === g[base + i - 1] + buf[i - 1]) {
      i--; // cell i-1 left empty
      continue;
    }
    const s = i - 1 - len;
    if (s < 0) return false;
    const fill =
      len - (pref[s + len] - pref[s]) + g[(j - 1) * stride + s] + buf[i - 1];
    if (g[base + i] !== fill) return false;
    for (let c = s; c < s + len; c++) out[c] = 1;
    j--;
    i = s;
  }
  return true;
}

interface CellMCResult {
  solved: boolean;
  grid: Uint8Array;
  cost: number;
  steps: number;
}

// Cell-flip min-conflicts: total cost is the sum over every row and column
// of its min-flips distance to its clue. A step picks a violated line,
// tries flipping a few of its cells — guided by the line's nearest valid
// placement plus random cells — and keeps the best flip under a simulated
// annealing acceptance rule. Restarts perturb the best grid seen (random
// flips, or wholesale replacement of violated lines by their nearest
// valid placement). Deterministic: seeded PRNG only.
function cellMinConflicts(
  p: Puzzle,
  startGrid: Uint8Array,
  stepBudget: number,
  stuckLimit: number,
  seed: number,
): CellMCResult {
  const { w: W, h: H } = p;
  const rnd = mulberry32(seed);
  const grid = new Uint8Array(W * H);
  grid.set(startGrid);
  const buf = new Uint8Array(Math.max(W, H));
  const placeOut = new Uint8Array(Math.max(W, H));
  const maxK = Math.max(
    ...p.rows.map((c) => c.length),
    ...p.cols.map((c) => c.length),
  );
  const pref = new Int32Array(Math.max(W, H) + 1);
  const g = new Int32Array((maxK + 1) * (Math.max(W, H) + 1));
  const dRow = new Int32Array(H);
  const dCol = new Int32Array(W);

  const rowFlips = (y: number, flipX: number, flipVal: number): number => {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (flipX >= 0) buf[flipX] = flipVal;
    return lineFlipsScratch(buf, W, p.rows[y], pref, g);
  };
  const colFlips = (x: number, flipY: number, flipVal: number): number => {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (flipY >= 0) buf[flipY] = flipVal;
    return lineFlipsScratch(buf, H, p.cols[x], pref, g);
  };
  const fullCost = (): number => {
    let t = 0;
    for (let y = 0; y < H; y++) {
      dRow[y] = rowFlips(y, -1, 0);
      t += dRow[y];
    }
    for (let x = 0; x < W; x++) {
      dCol[x] = colFlips(x, -1, 0);
      t += dCol[x];
    }
    return t;
  };

  let total = fullCost();
  const best = new Uint8Array(W * H);
  best.set(grid);
  let bestCost = total;
  let steps = 0;
  let sinceImprove = 0;

  while (steps < stepBudget) {
    if (total === 0) break;
    steps++;
    // Pick a violated line, weighted by its distance.
    const pick = Math.floor(rnd() * total);
    let acc = 0;
    let isRow = true;
    let li = 0;
    let found = false;
    for (let y = 0; y < H && !found; y++) {
      acc += dRow[y];
      if (pick < acc) {
        isRow = true;
        li = y;
        found = true;
      }
    }
    if (!found) {
      for (let x = 0; x < W; x++) {
        acc += dCol[x];
        if (pick < acc) {
          isRow = false;
          li = x;
          found = true;
          break;
        }
      }
    }
    if (!found) break;

    // Guided move: take the violated line's nearest valid placement and
    // try flipping a few cells where the line differs from it. Each such
    // flip moves the line one step closer to its clue.
    const L = isRow ? W : H;
    const clue = isRow ? p.rows[li] : p.cols[li];
    if (isRow) {
      for (let x = 0; x < W; x++) buf[x] = grid[li * W + x];
    } else {
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + li];
    }
    let bestDelta = Infinity;
    let bestCell = -1;
    let bestRowV = 0;
    let bestColV = 0;
    if (optimalPlacementScratch(buf, L, clue, pref, g, placeOut)) {
      const diffs: number[] = [];
      for (let c = 0; c < L; c++) if (buf[c] !== placeOut[c]) diffs.push(c);
      // Guided cells (toward the line's nearest placement) plus random
      // cells of the line (which may fix the crossing line instead).
      const candCells: number[] = [];
      const tries = Math.min(diffs.length, 2);
      for (let t = 0; t < tries; t++)
        candCells.push(diffs[Math.floor(rnd() * diffs.length)]);
      for (let t = 0; t < 2; t++) candCells.push(Math.floor(rnd() * L));
      for (const c of candCells) {
        const y = isRow ? li : c;
        const x = isRow ? c : li;
        const v = 1 - grid[y * W + x];
        const rf = rowFlips(y, x, v);
        const cf = colFlips(x, y, v);
        const delta = rf + cf - dRow[y] - dCol[x];
        if (delta < bestDelta || (delta === bestDelta && rnd() < 0.5)) {
          bestDelta = delta;
          bestCell = c;
          bestRowV = rf;
          bestColV = cf;
        }
      }
    }
    // Simulated annealing: improving and sideways moves are always taken;
    // worsening moves are taken with probability exp(-delta / T), where T
    // falls geometrically from 1.2 to 0.02 across the step budget, so the
    // search escapes local minima early and freezes late. The schedule is
    // a function of the step count only, keeping the run deterministic.
    let take = false;
    if (bestDelta <= 0) take = true;
    else {
      const frac = steps / stepBudget;
      const temp = 1.2 * Math.pow(0.02 / 1.2, frac);
      take = rnd() < Math.exp(-bestDelta / temp);
    }
    if (take && bestCell >= 0) {
      const y = isRow ? li : bestCell;
      const x = isRow ? bestCell : li;
      grid[y * W + x] = 1 - grid[y * W + x];
      total += bestDelta;
      dRow[y] = bestRowV;
      dCol[x] = bestColV;
      if (total < bestCost) {
        bestCost = total;
        best.set(grid);
        sinceImprove = 0;
      } else {
        sinceImprove++;
      }
    } else {
      sinceImprove++;
    }

    if (sinceImprove >= stuckLimit) {
      // Perturb the best grid seen (basin hopping), or fresh random.
      // Half the time the perturbation replaces a few violated lines
      // wholesale by their nearest valid placement: a coordinated jump
      // that single-cell flips cannot make.
      if (bestCost < Infinity && rnd() < 0.6) {
        grid.set(best);
        total = fullCost();
        if (rnd() < 0.5) {
          const nLines = 4;
          for (let q = 0; q < nLines; q++) {
            const pick = Math.floor(rnd() * total);
            let acc = 0;
            let isRow = true;
            let li = 0;
            let found = false;
            for (let y = 0; y < H && !found; y++) {
              acc += dRow[y];
              if (pick < acc) {
                isRow = true;
                li = y;
                found = true;
              }
            }
            if (!found) {
              for (let x = 0; x < W; x++) {
                acc += dCol[x];
                if (pick < acc) {
                  isRow = false;
                  li = x;
                  found = true;
                  break;
                }
              }
            }
            if (!found || total === 0) break;
            const L = isRow ? W : H;
            const clue = isRow ? p.rows[li] : p.cols[li];
            if (isRow) {
              for (let x = 0; x < W; x++) buf[x] = grid[li * W + x];
            } else {
              for (let y = 0; y < H; y++) buf[y] = grid[y * W + li];
            }
            if (optimalPlacementScratch(buf, L, clue, pref, g, placeOut)) {
              if (isRow) {
                for (let x = 0; x < W; x++) grid[li * W + x] = placeOut[x];
              } else {
                for (let y = 0; y < H; y++) grid[y * W + li] = placeOut[y];
              }
              total = fullCost();
            }
          }
        } else {
          const nFlip = Math.max(2, Math.floor((W * H) / 100));
          for (let q = 0; q < nFlip; q++) {
            const i = Math.floor(rnd() * (W * H));
            grid[i] = 1 - grid[i];
          }
          total = fullCost();
        }
      } else {
        for (let i = 0; i < W * H; i++) grid[i] = rnd() < 0.5 ? 1 : 0;
        total = fullCost();
      }
      if (total < bestCost) {
        bestCost = total;
        best.set(grid);
      }
      sinceImprove = 0;
    }
  }
  const solved = total === 0 || bestCost === 0;
  if (bestCost < total) grid.set(best);
  if (bestCost < total) {
    return { solved, grid, cost: bestCost, steps };
  }
  return { solved, grid, cost: total, steps };
}

// ------------------------------------------------------------- DFS fallback
// Depth-first search over line placements, with propagation at every node.
// Work-bounded (line solves counted, deterministic); returns a solved grid
// or null. Only lines whose true placement count is at most 64 are
// branched on, so enumeration is never truncated.
function dfsSolve(
  p: Puzzle,
  start: Int8Array,
  workBudget: number,
): { grid: Int8Array | null; nodes: number; work: number } {
  const { w: W, h: H } = p;
  let nodes = 0;
  let work = 0;
  let exhausted = false;
  const lineBuf = new Int8Array(Math.max(W, H));

  const rec = (grid: Int8Array): Int8Array | null => {
    if (exhausted) return null;
    nodes++;
    const g = grid.slice();
    const r = propagate(p, g, workBudget - work);
    work += r.work;
    if (work > workBudget) {
      exhausted = true;
      return null;
    }
    if (r.status === "solved") return g;
    if (r.status !== "stuck") return null;

    // Choose the line with the fewest consistent placements (> 1, <= 64).
    let bestLine = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === 0) unknown++;
      if (unknown === 0) continue;
      for (let x = 0; x < W; x++) lineBuf[x] = g[y * W + x];
      const c = countPlacements(lineBuf.subarray(0, W), p.rows[y], 64);
      if (c > 1 && c <= 64 && c < bestCount) {
        bestCount = c;
        bestLine = y;
        bestIsRow = true;
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === 0) unknown++;
      if (unknown === 0) continue;
      for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + x];
      const c = countPlacements(lineBuf.subarray(0, H), p.cols[x], 64);
      if (c > 1 && c <= 64 && c < bestCount) {
        bestCount = c;
        bestLine = x;
        bestIsRow = false;
      }
    }
    if (bestLine < 0 || bestCount === Infinity) {
      // No line with a countable branching: fall back to one cell.
      for (let i = 0; i < g.length; i++) {
        if (g[i] === 0) {
          for (const v of [1, 2]) {
            const h2 = g.slice();
            h2[i] = v;
            const s = rec(h2);
            if (s) return s;
            if (exhausted) return null;
          }
          return null;
        }
      }
      return null;
    }
    const line = new Int8Array(bestIsRow ? W : H);
    if (bestIsRow) {
      for (let x = 0; x < W; x++) line[x] = g[bestLine * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = g[y * W + bestLine];
    }
    const placements = enumPlacements(
      line,
      bestIsRow ? p.rows[bestLine] : p.cols[bestLine],
      64,
    );
    if (placements.length === 0) return null;
    // Try placements in the order that best serves the crossing lines:
    // a placement scores +need where it fills a line that still needs
    // fills, and +need where it leaves empty a line that needs empties.
    if (placements.length > 1) {
      const clue = bestIsRow ? p.rows[bestLine] : p.cols[bestLine];
      const need = new Int32Array(bestIsRow ? W : H);
      if (bestIsRow) {
        for (let x = 0; x < W; x++) {
          let have = 0;
          let target = 0;
          for (const v of p.cols[x]) target += v;
          for (let y = 0; y < H; y++) if (g[y * W + x] === 1) have++;
          need[x] = target - have;
        }
      } else {
        for (let y = 0; y < H; y++) {
          let have = 0;
          let target = 0;
          for (const v of p.rows[y]) target += v;
          for (let x = 0; x < W; x++) if (g[y * W + x] === 1) have++;
          need[y] = target - have;
        }
      }
      const scoreOf = (st: Int32Array): number => {
        const filled = new Uint8Array(bestIsRow ? W : H);
        for (let j = 0; j < st.length; j++)
          for (let c = st[j]; c < st[j] + clue[j]; c++) filled[c] = 1;
        let s = 0;
        for (let c = 0; c < filled.length; c++)
          s += filled[c] === 1 ? need[c] : -need[c];
        return s;
      };
      placements.sort((a, b) => scoreOf(b) - scoreOf(a));
    }
    for (const st of placements) {
      const h2 = g.slice();
      const clue = bestIsRow ? p.rows[bestLine] : p.cols[bestLine];
      if (bestIsRow) {
        for (let x = 0; x < W; x++) h2[bestLine * W + x] = 2;
        for (let j = 0; j < st.length; j++)
          for (let x = st[j]; x < st[j] + clue[j]; x++)
            h2[bestLine * W + x] = 1;
      } else {
        for (let y = 0; y < H; y++) h2[y * W + bestLine] = 2;
        for (let j = 0; j < st.length; j++)
          for (let y = st[j]; y < st[j] + clue[j]; y++)
            h2[y * W + bestLine] = 1;
      }
      const s = rec(h2);
      if (s) return s;
      if (exhausted) return null;
    }
    return null;
  };

  const grid = rec(start);
  return { grid, nodes, work };
}

// One valid placement of a line maximising a per-cell profit: placing a
// block gains the filled-profit of its cells, leaving a cell empty gains
// its empty-profit. Profits of -INF forbid the corresponding value (used
// for fixed cells). Ties are broken by the seeded PRNG, and small jitter
// in the profits diversifies repeated calls. Max-plus DP over the same
// boundary states as the feasibility table.
function placementByProfit(
  fixed: Int8Array,
  clue: number[],
  profF: Int32Array,
  profE: Int32Array,
  rnd: () => number,
): Int32Array | null {
  const L = fixed.length;
  const k = clue.length;
  const NEG = -1000000;
  const stride = L + 1;
  const preF = new Int32Array(L + 1);
  const preE = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + profF[i];
    preE[i + 1] = preE[i] + profE[i];
  }
  const h = new Int32Array((k + 1) * stride);
  for (let j = 1; j <= k; j++) h[j * stride] = NEG;
  for (let i = 0; i <= L; i++) h[i] = preE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    for (let i = 1; i <= L; i++) {
      let best = NEG;
      const emptyCand = h[base + i - 1];
      if (emptyCand > NEG / 2) best = emptyCand + profE[i - 1];
      const s = i - 1 - len;
      if (s >= 0 && h[prev + s] > NEG / 2) {
        const block = h[prev + s] + (preF[s + len] - preF[s]) + profE[i - 1];
        if (block > best) best = block;
      }
      h[base + i] = best;
    }
  }
  // Answer: last cell empty, or the last block ending exactly at L.
  let ans = NEG;
  let endAtL = false;
  if (k === 0) {
    ans = h[L];
  } else {
    ans = h[k * stride + L];
    const len = clue[k - 1];
    if (L - len >= 0 && h[(k - 1) * stride + (L - len)] > NEG / 2) {
      const cand =
        h[(k - 1) * stride + (L - len)] + (preF[L] - preF[L - len]);
      if (cand > ans) {
        ans = cand;
        endAtL = true;
      } else if (cand === ans && rnd() < 0.5) {
        endAtL = true;
      }
    }
  }
  if (ans <= NEG / 2) return null;
  // Backtrack.
  const starts = new Int32Array(k);
  let j = k;
  let i: number;
  if (k === 0) return starts;
  if (endAtL) {
    const len = clue[k - 1];
    starts[k - 1] = L - len;
    j = k - 1;
    i = L - len;
  } else {
    i = L;
  }
  while (j > 0) {
    if (i <= 0) return null;
    const len = clue[j - 1];
    const base = j * stride;
    const emptyCand =
      h[base + i - 1] > NEG / 2 ? h[base + i - 1] + profE[i - 1] : NEG;
    const s = i - 1 - len;
    let blockCand = NEG;
    if (s >= 0 && h[(j - 1) * stride + s] > NEG / 2)
      blockCand =
        h[(j - 1) * stride + s] + (preF[s + len] - preF[s]) + profE[i - 1];
    const emptyOk = emptyCand === h[base + i];
    const blockOk = blockCand === h[base + i];
    if (emptyOk && blockOk) {
      if (rnd() < 0.5) {
        i--;
        continue;
      }
      starts[j - 1] = s;
      j--;
      i = s;
    } else if (blockOk) {
      starts[j - 1] = s;
      j--;
      i = s;
    } else if (emptyOk) {
      i--;
    } else {
      return null;
    }
  }
  return starts;
}

// --------------------------------------- row-by-row construction
// Column automaton for building a grid top to bottom: a state (j, r) means
// j blocks are finished and the current run inside block j has length r
// (r = 0: between blocks). A column prefix is feasible exactly when some
// reachable state can still complete within the rows left. Reachable sets
// are tiny, so checking a candidate row placement against every column
// costs little. Rows are placed in order; at each row a few sampled
// placements are tried, best (most flexible) first, with backtracking.
interface ColAuto {
  nStates: number;
  trans0: Int32Array;
  trans1: Int32Array;
  need: Int32Array;
}

function buildColAuto(clue: number[]): ColAuto {
  const k = clue.length;
  const maxLen = clue.length === 0 ? 0 : Math.max(...clue);
  const stride = maxLen + 1;
  const idx = (j: number, r: number): number => j * stride + r;
  const nStates = k * stride + 1;
  const trans0 = new Int32Array(nStates).fill(-1);
  const trans1 = new Int32Array(nStates).fill(-1);
  for (let j = 0; j < k; j++) {
    for (let r = 0; r <= clue[j]; r++) {
      const s = idx(j, r);
      if (r === 0) {
        trans0[s] = idx(j, 0);
        trans1[s] = idx(j, 1);
      } else {
        if (r === clue[j]) trans0[s] = idx(j + 1, 0);
        if (r + 1 <= clue[j]) trans1[s] = idx(j, r + 1);
      }
    }
  }
  trans0[idx(k, 0)] = idx(k, 0);
  // suf[b]: cells needed for blocks b..k-1, gaps included.
  const suf = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--)
    suf[b] = clue[b] + (b + 1 < k ? 1 + suf[b + 1] : 0);
  const need = new Int32Array(nStates);
  for (let j = 0; j < k; j++) {
    for (let r = 0; r <= clue[j]; r++) {
      let n = 0;
      if (r > 0) {
        n += clue[j] - r;
        if (j + 1 < k) n += 1 + suf[j + 1];
      } else {
        n += suf[j];
      }
      need[idx(j, r)] = n;
    }
  }
  need[idx(k, 0)] = 0;
  return { nStates, trans0, trans1, need };
}

interface ConstructResult {
  grid: Uint8Array | null;
  nodes: number;
}

// Randomised row-by-row construction with column feasibility and
// backtracking. Deterministic: the seeded PRNG drives all sampling.
function constructRows(
  p: Puzzle,
  rowTables: Table[],
  rowFixed: Int8Array[],
  rnd: () => number,
  nodeBudget: number,
): ConstructResult {
  const { w: W, h: H } = p;
  const autos = p.cols.map(buildColAuto);
  const reach: Uint8Array[] = autos.map((a) => {
    const f = new Uint8Array(a.nStates);
    f[0] = 1;
    return f;
  });
  const grid = new Uint8Array(W * H);
  let nodes = 0;
  let exhausted = false;

  const rowCellsOf = (y: number, st: Int32Array): Uint8Array => {
    const row = new Uint8Array(W);
    for (let j = 0; j < st.length; j++)
      for (let x = st[j]; x < st[j] + p.rows[y][j]; x++) row[x] = 1;
    return row;
  };

  const rec = (y: number): Uint8Array | null => {
    if (exhausted) return null;
    if (y === H) {
      return verify(p, Int8Array.from(grid)) ? grid.slice() : null;
    }
    const R = H - y - 1;
    // What each column wants next (0, 1, or 2 = either), from which
    // successors of its reachable set stay completable.
    const want = new Int8Array(W);
    for (let x = 0; x < W; x++) {
      const a = autos[x];
      const cur = reach[x];
      let has0 = false;
      let has1 = false;
      for (let s = 0; s < a.nStates; s++) {
        if (!cur[s]) continue;
        const n0 = a.trans0[s];
        if (n0 >= 0 && a.need[n0] <= R) has0 = true;
        const n1 = a.trans1[s];
        if (n1 >= 0 && a.need[n1] <= R) has1 = true;
      }
      want[x] = has0 && !has1 ? 0 : has1 && !has0 ? 1 : 2;
    }
    // Profits: agreeing with a column's want pays, disagreeing costs.
    const NEGP = -1000000;
    const profF = new Int32Array(W);
    const profE = new Int32Array(W);
    for (let x = 0; x < W; x++) {
      profF[x] = want[x] === 1 ? 10 : want[x] === 0 ? -10 : 0;
      profE[x] = want[x] === 0 ? 10 : want[x] === 1 ? -10 : 0;
      if (rowFixed[y][x] === 2) profF[x] = NEGP;
      if (rowFixed[y][x] === 1) profE[x] = NEGP;
    }
    // Candidate placements: profit-optimal, with jitter for variety.
    const cands: Int32Array[] = [];
    const seen = new Set<string>();
    for (let v = 0; v < 8 && cands.length < 6; v++) {
      const jF = new Int32Array(W);
      const jE = new Int32Array(W);
      for (let x = 0; x < W; x++) {
        const jitF = Math.floor(rnd() * 5) - 2;
        const jitE = Math.floor(rnd() * 5) - 2;
        jF[x] = profF[x] <= NEGP / 2 ? profF[x] : profF[x] + jitF;
        jE[x] = profE[x] <= NEGP / 2 ? profE[x] : profE[x] + jitE;
      }
      const st = placementByProfit(rowFixed[y], p.rows[y], jF, jE, rnd);
      if (!st) continue;
      const key = st.join(",");
      if (seen.has(key)) continue;
      seen.add(key);
      cands.push(st);
    }
    if (cands.length === 0) return null;
    interface Ev {
      st: Int32Array;
      row: Uint8Array;
      score: number;
      next: Uint8Array[];
    }
    const evals: Ev[] = [];
    for (const st of cands) {
      nodes++;
      if (nodes > nodeBudget) {
        exhausted = true;
        return null;
      }
      const row = rowCellsOf(y, st);
      let score = 0;
      let ok = true;
      const next: Uint8Array[] = new Array(W);
      for (let x = 0; x < W; x++) {
        const a = autos[x];
        const cur = reach[x];
        const nx = new Uint8Array(a.nStates);
        const trans = row[x] === 1 ? a.trans1 : a.trans0;
        let cnt = 0;
        for (let s = 0; s < a.nStates; s++) {
          if (!cur[s]) continue;
          const ns = trans[s];
          if (ns < 0) continue;
          if (a.need[ns] > R) continue;
          if (!nx[ns]) {
            nx[ns] = 1;
            cnt++;
          }
        }
        if (cnt === 0) {
          ok = false;
          break;
        }
        if (want[x] !== 2) score += row[x] === want[x] ? 100 : -100;
        score += cnt;
        next[x] = nx;
      }
      if (ok) evals.push({ st, row, score, next });
    }
    evals.sort((a, b) => b.score - a.score);
    for (const ev of evals) {
      const saved = reach.slice();
      for (let x = 0; x < W; x++) reach[x] = ev.next[x];
      grid.set(ev.row, y * W);
      const res = rec(y + 1);
      if (res) return res;
      if (exhausted) return null;
      for (let x = 0; x < W; x++) reach[x] = saved[x];
    }
    return null;
  };

  const g = rec(0);
  return { grid: g, nodes };
}

// ------------------------------------------------------------- one instance
function solveInstance(p: Puzzle, index: number): Uint8Array {
  const { w: W, h: H } = p;
  const cells = W * H;
  const grid0 = new Int8Array(W * H);
  const pr = propagate(p, grid0, 100000);
  if (pr.status === "solved") return Uint8Array.from(grid0);

  const big = Math.max(W, H) > 50;
  const mid = Math.max(W, H) > 30;

  // Probing: settle cells that only one value allows, work-bounded.
  const probeBudget = big ? 40000 : mid ? 200000 : 120000;
  const pb = probe(p, grid0, probeBudget);
  if (pb.status === "solved") return Uint8Array.from(grid0);
  if (pb.status === "contradiction") return Uint8Array.from(grid0);

  // Fixed cells from propagation + probing constrain every row placement.
  const rowFixed: Int8Array[] = [];
  for (let y = 0; y < H; y++) rowFixed.push(grid0.subarray(y * W, (y + 1) * W));
  const tables: Table[] = [];
  for (let y = 0; y < H; y++) tables.push(buildTable(rowFixed[y], p.rows[y]));

  const mcSteps = big ? 5000 : mid ? 15000 : 8000;
  const stuck = big ? 1200 : mid ? 800 : 600;
  const seed = (0x51ab3f29 ^ Math.imul(index + 1, 0x9e3779b1)) >>> 0;

  // Big loose puzzles: try row-by-row construction first (cheap when it
  // works, and the local search below plateaus on them).
  if (big) {
    const cr = constructRows(
      p,
      tables,
      rowFixed,
      mulberry32(seed ^ 0x7e57c0de),
      60000,
    );
    if (cr.grid) return Uint8Array.from(cr.grid);
  }

  const mc = minConflicts(p, grid0, tables, rowFixed, null, mcSteps, stuck, seed);
  if (mc.solved) {
    const out = new Int8Array(W * H);
    for (let i = 0; i < out.length; i++) out[i] = mc.grid[i];
    return Uint8Array.from(out);
  }

  // Cell-flip min-conflicts from the best row-valid grid found, using the
  // true min-flips distance of every line as the cost.
  const cmcSteps = big ? 12000 : mid ? 60000 : 20000;
  const cmcStuck = big ? 1500 : mid ? 1200 : 800;
  const cmc = cellMinConflicts(
    p,
    mc.grid,
    cmcSteps,
    cmcStuck,
    seed ^ 0x5a17c0de,
  );
  if (cmc.solved) return Uint8Array.from(cmc.grid);

  // DFS fallback on the propagated partial grid, work-bounded.
  const dfsBudget = big ? 6000 : mid ? 150000 : 200000;
  const dfs = dfsSolve(p, grid0, dfsBudget);
  if (dfs.grid) return Uint8Array.from(dfs.grid);

  // Last resort: cell min-conflicts again from a different seed, starting
  // from the best grid found so far.
  const cmc2 = cellMinConflicts(
    p,
    cmc.grid,
    Math.floor(cmcSteps / 2),
    cmcStuck,
    seed ^ 0xabcdef,
  );
  if (cmc2.solved) return Uint8Array.from(cmc2.grid);

  // Still unsolved: write the best grid found (valid format; closest by
  // total min-flips distance).
  const best = cmc2.cost < cmc.cost ? cmc2.grid : cmc.grid;
  return Uint8Array.from(best);
}

function gridText(p: Puzzle, grid: Uint8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = "";
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === 1 ? "#" : ".";
    out.push(row);
  }
  return out.join("\n") + "\n";
}

// ------------------------------------------------------------------- main
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const ids = fs
    .readdirSync(inputDir)
    .filter((d) => /^i\d{3}$/.test(d))
    .sort();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const puzzlePath = path.join(inputDir, id, "puzzle.txt");
    const text = fs.readFileSync(puzzlePath, "utf8");
    const p = parsePuzzle(text);
    const grid = solveInstance(p, i);
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, "solution.txt"), gridText(p, grid));
    process.stderr.write(
      `${id}: ${p.w}x${p.h} solved=${verify(p, Int8Array.from(grid))}\n`,
    );
  }
}

main();
