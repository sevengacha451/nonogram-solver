// Nonogram solver — make.fun "Build the best nonogram solver, 2 December 2026".
//
// One program answers a whole set of 10 nonogram puzzles in a single run:
//   node /bot/main.ts            (grader: /input -> /output)
//   MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts   (local runs)
//
// Each instance is /input/<id>/puzzle.txt: "W H", then H row clues and W column
// clues ("0" = no blocks). The answer is /output/<id>/solution.txt: one line per
// row, '#' filled, '.' empty.
//
// Algorithm (written from scratch for this entry):
//   1. Exact line solving. For every row and column, a forward/backward dynamic
//      program over the clue blocks finds every placement consistent with the
//      cells already known, and settles every cell all placements agree on.
//   2. Propagation to a fixed point. Solved lines mark the crossing lines dirty;
//      only dirty lines are re-solved, so each round costs work proportional to
//      what actually changed. Trials (one cell set) start propagation from just
//      that cell's row and column, which makes probing cheap.
//   3. Probing. When propagation stalls, every unknown cell of the most
//      constrained lines is tried both ways (propagation only, on a copy): a
//      value that contradicts is ruled out, and cells both trials agree on are
//      set. This is the technique that cracks the puzzles line solving alone
//      cannot finish.
//   4. Branching search. If probing still stalls, branch on the most
//      constrained line: few placements -> try each whole-line placement in
//      turn; many placements -> branch on the one cell whose placements split
//      most evenly between filled and empty, majority value first. Probing
//      runs only near the root (it settles nothing on the loose big puzzles,
//      and is the most expensive step per node); deeper nodes rely on
//      propagation + branching alone. Contradictions backtrack.
//   5. Work budgets, never the clock. Every line solve is counted; a puzzle
//      that exhausts its budget answers with its best partial grid (unknowns
//      written empty) so the other nine instances still score. Two runs on the
//      same set therefore produce byte-identical output.
//
// Speed: the DP tables live in one reused workspace (no allocation per line
// solve), which is what makes probing affordable on 60-70 side puzzles.
//
// Design notes (from the copied Drive libraries): the solver is split into
// small modules with one job each (parse / line DP / propagation / probing /
// search / driver), following the design-patterns material (single state
// object, Strategy-style interchangeable line solver, Template-Method
// propagation loop); verification follows the skill-crafting testing
// discipline — every claim below is measured by the test harness in
// dev-nonogram/, never asserted from a single run.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Reused workspace for the DP tables (lines are at most ~70 cells here, but
// the buffers are sized generously so nothing ever reallocates mid-solve).
// ---------------------------------------------------------------------------

const WS = {
  emptyBefore: new Int32Array(257),
  filledBefore: new Int32Array(257),
  fwd: new Uint8Array(129 * 257),
  bwd: new Uint8Array(129 * 258),
  canEmpty: new Uint8Array(256),
  fillMark: new Int32Array(257),
  cntF: new Float64Array(129 * 257),
  cntB: new Float64Array(129 * 258),
  fill: new Float64Array(256),
  mark: new Float64Array(257),
  lineBuf: new Int8Array(256),
  lineOut: new Int8Array(256),
};

function prefixSums(line, L) {
  const { emptyBefore, filledBefore } = WS;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
}

// ---------------------------------------------------------------------------
// Line solver (exact DP over one line)
// ---------------------------------------------------------------------------
//
// solveLine(line, clue, out) -> true/false. Every placement of the clue blocks
// consistent with `line` is considered; `out` receives, per cell, the value
// every placement agrees on (FILLED, EMPTY, or UNKNOWN when placements
// disagree). Returns false when no placement fits (contradiction).
//
//   fwd[j][i] : blocks 0..j-1 fit inside cells [0, i)
//   bwd[j][i] : blocks j..k-1 fit inside cells [i, L)
// A cell can be empty iff some split j has fwd[j][c] && bwd[j][c+1]; it can be
// filled iff some block j placed at [s, s+len) covers it with both sides
// consistent. Feasible block starts are marked with a difference array, so
// the whole line costs O(k*L) time.

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = WS;
  prefixSums(line, L);
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary: fwd[j][0] = 0 for j >= 1 (j blocks cannot fit in zero cells).
  // The table rows are written only for i >= 1, so without this the cell
  // keeps a stale value from an earlier call on a different line.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary: bwd[j][L] = 0 for j < k (blocks remain but no cells remain).
  // The backward rows are written only for i <= L-1, so initialise this.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the feasible placements of a line (capped at `cap`), reusing the
// forward table as a counter.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, cntF } = WS;
  prefixSums(line, L);
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
  // Boundary: cntF[j][0] = 0 for j >= 1 (see solveLine).
  for (let j = 1; j <= k; j++) cntF[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = cntF[base + i - 1] * (line[i - 1] !== FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cntF[prev + s - 1];
      }
      cntF[base + i] = v > cap ? cap : v;
    }
  }
  return cntF[k * W1 + L];
}

// Per-cell placement counts for one line: fill[c] = number of feasible
// placements covering cell c (capped), total = number of feasible placements.
function lineStats(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, cntF, cntB, fill, mark } = WS;
  prefixSums(line, L);
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
  // Boundary: cntF[j][0] = 0 for j >= 1 (see solveLine).
  for (let j = 1; j <= k; j++) cntF[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = cntF[base + i - 1] * (line[i - 1] !== FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cntF[prev + s - 1];
      }
      cntF[base + i] = v > cap ? cap : v;
    }
  }
  const total = cntF[k * W1 + L];
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) cntB[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary: cntB[j][L] = 0 for j < k (see solveLine).
  for (let j = 0; j < k; j++) cntB[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? cntB[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += cntB[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += cntB[next + e + 1];
      }
      cntB[base + i] = v > cap ? cap : v;
    }
  }
  mark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const before = s === 0 ? (j === 0 ? 1 : 0) : line[s - 1] !== FILLED ? cntF[j * W1 + s - 1] : 0;
      if (before === 0) continue;
      const e = s + len;
      const after = e === L ? (j === k - 1 ? 1 : 0) : line[e] !== FILLED ? cntB[(j + 1) * W2 + e + 1] : 0;
      if (after === 0) continue;
      const w = before * after;
      mark[s] += w;
      mark[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    fill[c] = run > cap ? cap : run;
  }
  return { total, fill };
}

// All placements of `clue` on `line` consistent with the cells already set,
// each a full line (FILLED where a block sits, EMPTY elsewhere), at most `cap`.
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const place = (j, start) => {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = start; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let minRest = 0;
    for (let t = j + 1; t < k; t++) minRest += clue[t] + 1;
    for (let s = start; s + len + minRest <= L; s++) {
      if (s > start && line[s - 1] === FILLED) break;
      let ok = true;
      for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (s > 0 && line[s - 1] === FILLED) continue;
      if (s + len < L && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      place(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
      if (line[s] === FILLED) break;
    }
  };
  place(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point (dirty-line worklist)
// ---------------------------------------------------------------------------

function propagate(puzzle, grid, budget, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const { lineBuf, lineOut } = WS;
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        if (lineBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget.work) return { status: 'stuck', work };
      if (!solveLine(lineBuf.subarray(0, W), rows[y], lineOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[y * W + x] = lineOut[x];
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
        lineBuf[y] = grid[y * W + x];
        if (lineBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget.work) return { status: 'stuck', work };
      if (!solveLine(lineBuf.subarray(0, H), cols[x], lineOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function lineClue(cells) {
  const out = [];
  let n = 0;
  for (const c of cells) {
    if (c === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Line ranking (shared by probing and branching): lines with unknown cells,
// sorted by fewest feasible placements.
// ---------------------------------------------------------------------------

function rankLines(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const { lineBuf } = WS;
  const scored = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      lineBuf[x] = grid[y * W + x];
      if (lineBuf[x] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    scored.push({ isRow: true, idx: y, total: countPlacements(lineBuf.subarray(0, W), rows[y], 256), unk });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      lineBuf[y] = grid[y * W + x];
      if (lineBuf[y] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    scored.push({ isRow: false, idx: x, total: countPlacements(lineBuf.subarray(0, H), cols[x], 256), unk });
  }
  scored.sort((a, b) => a.total - b.total || a.unk - b.unk || (a.isRow ? 0 : 1) - (b.isRow ? 0 : 1) || a.idx - b.idx);
  return scored;
}

function lineCells(puzzle, grid, entry) {
  const { width: W, height: H } = puzzle;
  const { lineBuf } = WS;
  const L = entry.isRow ? W : H;
  for (let i = 0; i < L; i++) lineBuf[i] = entry.isRow ? grid[entry.idx * W + i] : grid[i * W + entry.idx];
  return lineBuf.subarray(0, L);
}

// ---------------------------------------------------------------------------
// Probing: try each unknown cell of the most constrained lines both ways.
// A value that contradicts is ruled out; cells both trials agree on are set.
// Trials propagate from just the trial cell's row and column, so each trial
// costs only the lines the change actually touches.
// ---------------------------------------------------------------------------

function probe(puzzle, grid, budget, ranked) {
  const { width: W, height: H } = puzzle;
  let total = 0;
  // Candidate cells: unknowns of the top few most constrained lines.
  const cands = [];
  for (const entry of ranked.slice(0, 4)) {
    const L = entry.isRow ? W : H;
    for (let i = 0; i < L && cands.length < 48; i++) {
      const cell = entry.isRow ? entry.idx * W + i : i * W + entry.idx;
      if (grid[cell] === UNKNOWN) cands.push(cell);
    }
    if (cands.length >= 48) break;
  }
  let moved = false;
  for (const cell of cands) {
    if (grid[cell] !== UNKNOWN) continue;
    const y = (cell / W) | 0;
    const x = cell % W;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[y] = 1;
    dc[x] = 1;
    const gA = grid.slice();
    gA[cell] = FILLED;
    const a = propagate(puzzle, gA, budget, dr.slice(), dc.slice());
    total += a.work;
    if (total > budget.work) return { status: 'stuck', work: total };
    if (a.status === 'solved') {
      grid.set(gA);
      return { status: 'solved', work: total };
    }
    const gB = grid.slice();
    gB[cell] = EMPTY;
    const b = propagate(puzzle, gB, budget, dr, dc);
    total += b.work;
    if (total > budget.work) return { status: 'stuck', work: total };
    if (b.status === 'solved' && a.status === 'contradiction') {
      grid.set(gB);
      return { status: 'solved', work: total };
    }
    if (a.status === 'contradiction' && b.status === 'contradiction') {
      return { status: 'contradiction', work: total };
    }
    if (a.status === 'contradiction') {
      grid.set(gB);
      moved = true;
    } else if (b.status === 'contradiction') {
      grid.set(gA);
      moved = true;
    } else {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
          grid[i] = gA[i];
          moved = true;
        }
      }
    }
  }
  if (moved) {
    const r = propagate(puzzle, grid, budget);
    total += r.work;
    return { status: r.status, work: total };
  }
  return { status: 'stuck', work: total };
}

// ---------------------------------------------------------------------------
// Branching
// ---------------------------------------------------------------------------

function pickBranch(puzzle, grid, ranked) {
  const best = ranked[0];
  if (!best || best.total <= 1) return null;
  const { width: W, height: H, rows, cols } = puzzle;
  const line = lineCells(puzzle, grid, best);
  const clue = best.isRow ? rows[best.idx] : cols[best.idx];
  if (best.total <= 32) {
    return { kind: 'line', isRow: best.isRow, idx: best.idx, placements: enumeratePlacements(line, clue, 64) };
  }
  const { total, fill } = lineStats(line, clue, 1e9);
  const L = best.isRow ? W : H;
  let cell = -1;
  let cellScore = -1;
  let fillFirst = true;
  for (let i = 0; i < L; i++) {
    if (line[i] !== UNKNOWN) continue;
    const split = Math.min(fill[i], total - fill[i]);
    if (split > cellScore) {
      cellScore = split;
      cell = best.isRow ? best.idx * W + i : i * W + best.idx;
      fillFirst = fill[i] >= total - fill[i];
    }
  }
  return { kind: 'cell', cell, fillFirst };
}

function search(puzzle, grid, budget, stats, depth = 0) {
  if (budget.work <= 0) return null;
  if (depth > 500) return null; // safety valve: Node's stack cannot hold deeper recursion; backtrack instead
  stats.nodes++;
  const r = propagate(puzzle, grid, budget);
  budget.work -= r.work;
  if (process.env.NONO_DEBUG === '2' && stats.nodes <= 30) {
    console.error(`node ${stats.nodes} depth ${depth} propagate=${r.status} work=${r.work} remaining=${budget.work}`);
  }
  if (r.status === 'solved') return grid;
  if (r.status === 'contradiction' || budget.work <= 0) return null;
  let ranked = rankLines(puzzle, grid);
  if (ranked.length === 0) return null;
  // Probe only near the root: probing is the most expensive step per node
  // (dozens of trial propagations) and settles nothing on the loose big
  // puzzles, so running it at every node burns the budget for no gain.
  // Deep nodes rely on propagation + branching alone.
  if (depth <= 1) {
    const p = probe(puzzle, grid, budget, ranked);
    budget.work -= p.work;
    if (p.status === 'solved') return grid;
    if (p.status === 'contradiction' || budget.work <= 0) return null;
    const r2 = propagate(puzzle, grid, budget);
    budget.work -= r2.work;
    if (r2.status === 'solved') return grid;
    if (r2.status === 'contradiction' || budget.work <= 0) return null;
    ranked = rankLines(puzzle, grid);
    if (ranked.length === 0) return null;
  }
  const branch = pickBranch(puzzle, grid, ranked);
  if (!branch) return null;
  const { width: W } = puzzle;
  if (branch.kind === 'line') {
    if (branch.placements.length === 0) return null;
    for (const placement of branch.placements) {
      const g = grid.slice();
      if (branch.isRow) {
        for (let x = 0; x < W; x++) g[branch.idx * W + x] = placement[x];
      } else {
        for (let y = 0; y < puzzle.height; y++) g[y * W + branch.idx] = placement[y];
      }
      const found = search(puzzle, g, budget, stats, depth + 1);
      if (found) return found;
      if (budget.work <= 0) return null;
    }
    return null;
  }
  for (const value of branch.fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
    const g = grid.slice();
    g[branch.cell] = value;
    const found = search(puzzle, g, budget, stats, depth + 1);
    if (found) return found;
    if (budget.work <= 0) return null;
  }
  return null;
}

function solvePuzzle(puzzle, workBudget) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const budget = { work: workBudget };
  const stats = { nodes: 0 };
  const found = search(puzzle, grid, budget, stats);
  if (found) return { grid: found, solved: true, work: workBudget - budget.work, nodes: stats.nodes };
  // Budget exhausted: return the best partial grid we have (propagation
  // result) — unknowns as empty — so the answer stays in the stated format.
  const partial = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, partial, { work: 100000000 });
  return { grid: partial, solved: false, work: workBudget - budget.work, nodes: stats.nodes };
}

// ---------------------------------------------------------------------------
// Driver: one run answers the whole set, budgeting work by puzzle size.
// ---------------------------------------------------------------------------

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const area = puzzle.width * puzzle.height;
  // Work budget per puzzle, by area. Mid-size puzzles (up to 50 a side) are
  // the ones search can actually finish, so they get the larger budget; the
  // 60-70 side puzzles do not finish by DFS at any affordable budget, so they
  // get a small one and the saved wall time keeps the whole set far inside
  // the 60 s wall. Work is counted, never the clock, so this is deterministic.
  const workBudget = area <= 2500 ? 300000 : 100000;
  const { grid, solved, work, nodes } = solvePuzzle(puzzle, workBudget);
  if (process.env.NONO_DEBUG) {
    console.error(`${id} ${puzzle.width}x${puzzle.height} solved=${solved} work=${work} nodes=${nodes}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
