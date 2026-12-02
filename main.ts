// Nonogram solver: exact line DP + dirty-queue propagation + targeted probing +
// line-branching DFS ordered by placement-count marginals. Written from scratch.
//
// Contract: node /bot/main.ts (Node 22, type-stripping). Reads /input/<id>/puzzle.txt
// (or $MAKEFUN_INPUT_DIR), writes /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR).
// 10 puzzles, 60 s wall for the whole set, 1 CPU, 512 MB, no network.
// Determinism: every limit is a work counter (line-solve units), never the clock,
// never Math.random, never the environment beyond the two input/output dirs.
// A valid-format answer is written for every puzzle, even if its budget runs out.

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
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

function gridToText(grid, W, H) {
  const out = new Array(H);
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out[y] = s;
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Solver: one puzzle, reusable scratch buffers, work-counted budgets.
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle) {
    this.W = puzzle.W;
    this.H = puzzle.H;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.N = puzzle.W * puzzle.H;
    const maxL = Math.max(puzzle.W, puzzle.H);
    const maxK = Math.max(
      1,
      ...puzzle.rows.map((c) => c.length),
      ...puzzle.cols.map((c) => c.length),
    );
    this.maxL = maxL;
    this.maxK = maxK;
    // Boolean DP scratch.
    const SZ = (maxK + 1) * (maxL + 2);
    this.fwdB = new Uint8Array(SZ);
    this.bwdB = new Uint8Array(SZ);
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.fillMark = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    // Counting DP scratch (uniform prior: unknown cells weigh 1/2).
    this.fwdF = new Float64Array(SZ);
    this.bwdF = new Float64Array(SZ);
    this.pf = new Float64Array(maxL + 1); // prefix products of wf, zero factors skipped
    this.pe = new Float64Array(maxL + 1); // prefix products of we, zero factors skipped
    this.zf = new Int32Array(maxL + 1); // count of wf==0 before i
    this.ze = new Int32Array(maxL + 1); // count of we==0 before i
    this.wfArr = new Float64Array(maxL);
    this.weArr = new Float64Array(maxL);
    this.marg = new Float64Array(maxL);
    // Line buffers.
    this.lineBuf = new Int8Array(maxL);
    this.outBuf = new Int8Array(maxL);
    // Propagation state.
    this.rowDirty = new Uint8Array(puzzle.H);
    this.colDirty = new Uint8Array(puzzle.W);
    // Placement enumeration pool.
    this.placePool = new Int8Array(512 * maxL);
    this.placeTmp = new Int8Array(maxL);
    // Belief propagation state.
    this.rowBelief = new Float64Array(this.N);
    this.colBelief = new Float64Array(this.N);
    this.belief = new Float64Array(this.N);
    this.beliefA = new Float64Array(this.N); // second BP run, for consensus
    this.wScratch = new Float64Array(maxL);
    this.logF = new Float64Array(maxL);
    this.logE = new Float64Array(maxL);
    this.seedR = new Uint8Array(puzzle.H);
    this.seedC = new Uint8Array(puzzle.W);
    this.work = { n: 0 };
    this.limit = 0;
    this.nodes = 0;
    this.maxDepth = 0;
  }

  // -- Boolean line DP: fwdB[j*(L+1)+i] = first j blocks fit in [0,i);
  //    bwdB[j*(L+2)+i] = blocks j..k-1 fit in [i,L). Returns false on contradiction.
  lineDPBool(line, clue) {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwdB;
    const bwd = this.bwdB;
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    // Boundary cells the loops below never write (fwd[j][0] = 0 for j >= 1,
    // bwd[j][L] = 0 for j < k) must be zeroed explicitly: the scratch arrays
    // are reused across lines of different lengths, so stale values from
    // another stride would otherwise alias into these positions.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && eb[i] - eb[s] === 0) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L] - fb[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && eb[e] - eb[i] === 0) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  // -- Exact line solve: writes forced cells into out (FILLED/EMPTY, or the
  //    current value when not forced). Returns false on contradiction.
  //    Counts 1 unit of work.
  solveLine(line, clue, out) {
    this.work.n += 1;
    const L = line.length;
    const k = clue.length;
    if (!this.lineDPBool(line, clue)) return false;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwdB;
    const bwd = this.bwdB;
    const eb = this.emptyBefore;
    const ce = this.canEmpty;
    const fm = this.fillMark;
    for (let c = 0; c < L; c++) ce[c] = 0;
    for (let i = 0; i <= L; i++) fm[i] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          ce[c] = 1;
          break;
        }
      }
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        let left;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fm[s]++;
        fm[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c];
      const f = run > 0;
      const e = ce[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? line[c] : f ? FILLED : EMPTY;
    }
    return true;
  }

  // -- Counting DP: total placements (float) and per-cell marginal P(filled)
  //    in this.marg. weights (optional Float64Array of length L) gives the
  //    per-cell prior P(filled) for unknown cells; null means uniform 1/2.
  //    Known cells always weigh 0/1. Returns the placement count (float,
  //    capped at 1e18), or 0 when no placement fits. Counts 3 units of work.
  lineStats(line, clue, weights) {
    this.work.n += 3;
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwdF;
    const bwd = this.bwdF;
    const pf = this.pf;
    const pe = this.pe;
    const zf = this.zf;
    const ze = this.ze;
    const wfA = this.wfArr;
    const weA = this.weArr;
    let nUnknown = 0;
    pf[0] = 1;
    pe[0] = 1;
    zf[0] = 0;
    ze[0] = 0;
    for (let i = 0; i < L; i++) {
      const c = line[i];
      if (c === UNKNOWN) nUnknown++;
      let wf;
      if (c === FILLED) wf = 1;
      else if (c === EMPTY) wf = 0;
      else if (weights) {
        wf = weights[i];
        if (wf < 0.02) wf = 0.02;
        else if (wf > 0.98) wf = 0.98;
      } else wf = 0.5;
      const we = 1 - wf;
      wfA[i] = wf;
      weA[i] = we;
      pf[i + 1] = pf[i] * (wf === 0 ? 1 : wf);
      pe[i + 1] = pe[i] * (we === 0 ? 1 : we);
      zf[i + 1] = zf[i] + (wf === 0 ? 1 : 0);
      ze[i + 1] = ze[i] + (we === 0 ? 1 : 0);
    }
    const blockProd = (s, e) => (zf[e] - zf[s] > 0 ? 0 : pf[e] / pf[s]);
    // Boundary cells the loops below never write (fwd[j][0] = 0 for j >= 1,
    // bwd[j][L] = 0 for j < k) must be zeroed explicitly: the scratch arrays
    // are reused across lines of different lengths, so stale values from
    // another stride would otherwise alias into these positions.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    // fwd[0][i] = product of we over [0,i), zero when a FILLED cell sits there.
    for (let i = 0; i <= L; i++) fwd[i] = ze[i] > 0 ? 0 : pe[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = fwd[base + i - 1] * weA[i - 1];
        const s = i - len;
        if (s >= 0) {
          let pre;
          if (j === 1) pre = ze[s] > 0 ? 0 : pe[s];
          else pre = s >= 1 ? fwd[prev + s - 1] * weA[s - 1] : 0;
          v += pre * blockProd(s, i);
        }
        fwd[base + i] = v;
      }
    }
    const T = fwd[k * W1 + L];
    if (!(T > 0)) return 0;
    // bwd[k][i] = product of we over [i,L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = ze[L] - ze[i] > 0 ? 0 : pe[L] / pe[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = bwd[base + i + 1] * weA[i];
        const e = i + len;
        if (e <= L) {
          let suf;
          if (j === k - 1) suf = bwd[k * W2 + e];
          else suf = e < L ? bwd[next + e + 1] * weA[e] : 0;
          v += suf * blockProd(i, e);
        }
        bwd[base + i] = v;
      }
    }
    // Marginals: pEmpty(c) = we[c] * sum_j fwd[j][c] * bwd[j][c+1] / T.
    const marg = this.marg;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        marg[c] = 1;
        continue;
      }
      if (line[c] === EMPTY) {
        marg[c] = 0;
        continue;
      }
      let s = 0;
      for (let j = 0; j <= k; j++) s += fwd[j * W1 + c] * bwd[j * W2 + c + 1];
      let pEmpty = (weA[c] * s) / T;
      if (pEmpty < 0) pEmpty = 0;
      if (pEmpty > 1) pEmpty = 1;
      marg[c] = 1 - pEmpty;
    }
    const count = T * Math.pow(2, nUnknown);
    return count > 1e18 ? 1e18 : count;
  }

  // -- Enumerate all placements of a line consistent with known cells.
  //    Returns the number placed into this.placePool (flat, L per placement),
  //    or -1 when more than cap exist (or the line is contradictory).
  enumeratePlacements(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    if (!this.lineDPBool(line, clue)) return -1;
    const W1 = L + 1;
    const W2 = L + 2;
    const fwd = this.fwdB;
    const bwd = this.bwdB;
    const eb = this.emptyBefore;
    const pool = this.placePool;
    const tmp = this.placeTmp;
    let n = 0;
    let over = false;
    const rec = (j, pos) => {
      if (over) return;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
        if (n >= cap) {
          over = true;
          return;
        }
        pool.set(tmp, n * L);
        n++;
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (eb[s + len] - eb[s] !== 0) continue;
        let left;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let i = s; i < e; i++) tmp[i] = FILLED;
        rec(j + 1, e + 1);
        for (let i = s; i < e; i++) tmp[i] = EMPTY;
        if (over) return;
      }
    };
    for (let i = 0; i < L; i++) tmp[i] = EMPTY;
    rec(0, 0);
    if (over) return -1;
    return n;
  }

  // -- Propagation to a fixed point on grid (in place). seedRows/seedCols are
  //    optional dirty masks; by default everything is dirty.
  //    Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, seedRows, seedCols) {
    const { W, H } = this;
    const rd = this.rowDirty;
    const cd = this.colDirty;
    rd.fill(0);
    cd.fill(0);
    const q = [];
    let qh = 0;
    const pushRow = (y) => {
      if (!rd[y]) {
        rd[y] = 1;
        q.push(y);
      }
    };
    const pushCol = (x) => {
      if (!cd[x]) {
        cd[x] = 1;
        q.push(H + x);
      }
    };
    if (seedRows) {
      for (let y = 0; y < H; y++) if (seedRows[y]) pushRow(y);
    } else {
      for (let y = 0; y < H; y++) pushRow(y);
    }
    if (seedCols) {
      for (let x = 0; x < W; x++) if (seedCols[x]) pushCol(x);
    } else {
      for (let x = 0; x < W; x++) pushCol(x);
    }
    const line = this.lineBuf;
    const out = this.outBuf;
    while (qh < q.length) {
      if (this.work.n >= this.limit) return 'budget';
      const id = q[qh++];
      if (id < H) {
        const y = id;
        rd[y] = 0;
        const base = y * W;
        const ln = line.subarray(0, W);
        const ot = out.subarray(0, W);
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          ln[x] = grid[base + x];
          if (ln[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(ln, this.rows[y], ot)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (ot[x] !== ln[x]) {
            grid[base + x] = ot[x];
            pushCol(x);
          }
        }
      } else {
        const x = id - H;
        cd[x] = 0;
        const ln = line.subarray(0, H);
        const ot = out.subarray(0, H);
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          ln[y] = grid[y * W + x];
          if (ln[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(ln, this.cols[x], ot)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (ot[y] !== ln[y]) {
            grid[y * W + x] = ot[y];
            pushRow(y);
          }
        }
      }
    }
    for (let i = 0; i < this.N; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const { W, H } = this;
    const clueOf = (cells) => {
      const out = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), this.rows[y])) return false;
    }
    const col = new Int8Array(H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!same(clueOf(col), this.cols[x])) return false;
    }
    return true;
  }

  // -- Loopy belief propagation over the line factors, with cavity-corrected
  //    messages. mR/mC are the row/column factor -> cell messages. A row's
  //    marginals are computed with the column messages as priors; the row's
  //    outgoing message to a cell is the marginal's odds divided by that
  //    cell's own prior odds (the cavity: a factor must not echo the cell's
  //    own message back to it -- without this, beliefs collapse to a
  //    confident-but-wrong fixed point). Damping 0.5, fixed iteration count
  //    (work counted, never the clock). Returns the combined belief per cell
  //    in this.belief (known cells forced to 0/1). Only guides the search;
  //    it never asserts a cell by itself.
  beliefPropagation(grid, iters) {
    const { W, H, N } = this;
    const mR = this.rowBelief;
    const mC = this.colBelief;
    const belief = this.belief;
    const w = this.wScratch;
    const line = this.lineBuf;
    mR.fill(0.5);
    mC.fill(0.5);
    const odds = (p) => {
      if (p < 1e-6) p = 1e-6;
      else if (p > 1 - 1e-6) p = 1 - 1e-6;
      return p / (1 - p);
    };
    for (let it = 0; it < iters; it++) {
      if (this.work.n >= this.limit) break;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          line[x] = grid[y * W + x];
          w[x] = mC[y * W + x];
        }
        this.lineStats(line.subarray(0, W), this.rows[y], w);
        for (let x = 0; x < W; x++) {
          const o = odds(this.marg[x]) / odds(mC[y * W + x]);
          const nm = o / (1 + o);
          mR[y * W + x] = 0.5 * mR[y * W + x] + 0.5 * nm;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x];
          w[y] = mR[y * W + x];
        }
        this.lineStats(line.subarray(0, H), this.cols[x], w);
        for (let y = 0; y < H; y++) {
          const o = odds(this.marg[y]) / odds(mR[y * W + x]);
          const nm = o / (1 + o);
          mC[y * W + x] = 0.5 * mC[y * W + x] + 0.5 * nm;
        }
      }
    }
    for (let i = 0; i < N; i++) {
      if (grid[i] === FILLED) {
        belief[i] = 1;
        continue;
      }
      if (grid[i] === EMPTY) {
        belief[i] = 0;
        continue;
      }
      const r = mR[i];
      const c = mC[i];
      const num = r * c;
      const den = num + (1 - r) * (1 - c);
      belief[i] = den > 0 ? num / den : 0.5;
    }
    return belief;
  }

  // -- Targeted probing: try both values on a few cells of the most
  //    constrained line. Sound deductions are kept. Returns a status.
  probe(grid, maxCells) {
    const { W, H } = this;
    // Most constrained line: fewest unknown cells (>0), rows first on ties.
    let bestLine = -1; // <H: row, >=H: col (H + x)
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) {
        bestUnknown = n;
        bestLine = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0 && n < bestUnknown) {
        bestUnknown = n;
        bestLine = H + x;
      }
    }
    if (bestLine < 0) return 'solved';
    const cells = [];
    if (bestLine < H) {
      const y = bestLine;
      for (let x = 0; x < W && cells.length < maxCells; x++) {
        if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
      }
    } else {
      const x = bestLine - H;
      for (let y = 0; y < H && cells.length < maxCells; y++) {
        if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
      }
    }
    const seedR = new Uint8Array(H);
    const seedC = new Uint8Array(W);
    for (const cell of cells) {
      if (this.work.n >= this.limit) return 'budget';
      const y = (cell / W) | 0;
      const x = cell % W;
      seedR.fill(0);
      seedC.fill(0);
      seedR[y] = 1;
      seedC[x] = 1;
      const trialA = grid.slice();
      trialA[cell] = FILLED;
      const sa = this.propagate(trialA, seedR, seedC);
      if (sa === 'solved') {
        grid.set(trialA);
        return 'solved';
      }
      if (sa === 'budget') return 'budget';
      const trialB = grid.slice();
      trialB[cell] = EMPTY;
      const sb = this.propagate(trialB, seedR, seedC);
      if (sb === 'solved') {
        grid.set(trialB);
        return 'solved';
      }
      if (sb === 'budget') return 'budget';
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      if (sa === 'contradiction') {
        grid[cell] = EMPTY;
        const s = this.propagate(grid, seedR, seedC);
        if (s !== 'stuck') return s;
        continue;
      }
      if (sb === 'contradiction') {
        grid[cell] = FILLED;
        const s = this.propagate(grid, seedR, seedC);
        if (s !== 'stuck') return s;
        continue;
      }
      // Both stuck: keep cells both trials agree on.
      let changed = false;
      for (let i = 0; i < this.N; i++) {
        if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
          grid[i] = trialA[i];
          changed = true;
        }
      }
      if (changed) {
        const s = this.propagate(grid);
        if (s !== 'stuck') return s;
      }
    }
    return 'stuck';
  }

  // -- Choose the branch line: among lines with unknown cells, the one with
  //    the fewest consistent placements (counted for the top few candidates
  //    by unknown count). Returns {isRow, idx, count} or null.
  chooseBranchLine(grid) {
    const { W, H } = this;
    const cands = [];
    const line = this.lineBuf;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) {
        line[x] = grid[y * W + x];
        if (line[x] === UNKNOWN) n++;
      }
      if (n > 0) cands.push({ isRow: true, idx: y, unknown: n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) {
        line[y] = grid[y * W + x];
        if (line[y] === UNKNOWN) n++;
      }
      if (n > 0) cands.push({ isRow: false, idx: x, unknown: n });
    }
    if (cands.length === 0) return null;
    cands.sort((a, b) => a.unknown - b.unknown || (a.isRow ? 0 : 1) - (b.isRow ? 0 : 1) || a.idx - b.idx);
    let best = null;
    const top = Math.min(4, cands.length);
    for (let t = 0; t < top; t++) {
      const c = cands[t];
      if (c.isRow) {
        for (let x = 0; x < W; x++) line[x] = grid[c.idx * W + x];
        c.count = this.lineStats(line.subarray(0, W), this.rows[c.idx]);
      } else {
        for (let y = 0; y < H; y++) line[y] = grid[y * W + c.idx];
        c.count = this.lineStats(line.subarray(0, H), this.cols[c.idx]);
      }
      if (this.work.n >= this.limit) return null;
      if (!best || c.count < best.count) best = c;
    }
    return best;
  }

  // -- Depth-first search with line branching. seedRows/seedCols are dirty
  //    masks (null = everything dirty, used at the root). The parent grid is
  //    always at a fixed point, so only the lines the last move changed can
  //    produce new deductions: propagation is incremental, not a full rescan.
  //    grid is modified in place on success; returns the solved grid or null.
  dfs(grid, depth, seedRows, seedCols) {
    const { W, H } = this;
    this.nodes++;
    if (depth > this.maxDepth) this.maxDepth = depth;
    const status = this.propagate(grid, seedRows, seedCols);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    if (this.work.n >= this.limit) return null;
    if (depth === 0) {
      const ps = this.probe(grid, 6);
      if (ps === 'solved') return grid;
      if (ps !== 'stuck') return null;
      if (this.work.n >= this.limit) return null;
    }
    // Batch-commit: set every still-unknown cell the (root) beliefs call
    // near-certain, then propagate. Unlike hard decimation this is
    // backtrackable -- a wrong cell only fails this node, and the parent
    // tries the next branch. It collapses the descent the way decimation
    // does, without committing the whole run to one BP snapshot.
    if (this.beliefReady) {
      let nSet = 0;
      for (let i = 0; i < this.N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (this.belief[i] > 0.999) {
          grid[i] = FILLED;
          nSet++;
        } else if (this.belief[i] < 0.001) {
          grid[i] = EMPTY;
          nSet++;
        }
      }
      if (nSet > 0) {
        const st2 = this.propagate(grid);
        if (st2 === 'solved') return grid;
        if (st2 !== 'stuck') return null;
        if (this.work.n >= this.limit) return null;
      }
    }
    const branch = this.chooseBranchLine(grid);
    if (!branch) return this.verify(grid) ? grid : null;
    const L = branch.isRow ? W : H;
    const clue = branch.isRow ? this.rows[branch.idx] : this.cols[branch.idx];
    const line = this.lineBuf;
    if (branch.isRow) {
      for (let x = 0; x < W; x++) line[x] = grid[branch.idx * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + branch.idx];
    }
    const ln = line.subarray(0, L);
    const nPlace = this.enumeratePlacements(ln, clue, 512);
    if (nPlace <= 0) {
      // No placements (contradiction, shouldn't happen) or too many:
      // fall back to branching on a single cell.
      if (nPlace === -1) return this.cellBranch(grid);
      return null;
    }
    // Snapshot the placements: recursive calls reuse the shared pool.
    const placements = this.placePool.slice(0, nPlace * L);
    // Order placements by agreement with the BP beliefs (or, when BP did not
    // run, with the line's own uniform marginals). Logs are precomputed once.
    const logF = this.logF;
    const logE = this.logE;
    if (this.beliefReady) {
      for (let c = 0; c < L; c++) {
        const cell = branch.isRow ? branch.idx * W + c : c * W + branch.idx;
        let b = this.belief[cell];
        if (b < 1e-6) b = 1e-6;
        else if (b > 1 - 1e-6) b = 1 - 1e-6;
        logF[c] = Math.log(b);
        logE[c] = Math.log(1 - b);
      }
    } else {
      this.lineStats(ln, clue);
      for (let c = 0; c < L; c++) {
        let b = this.marg[c];
        if (b < 1e-6) b = 1e-6;
        else if (b > 1 - 1e-6) b = 1 - 1e-6;
        logF[c] = Math.log(b);
        logE[c] = Math.log(1 - b);
      }
    }
    const order = new Array(nPlace);
    const scores = new Float64Array(nPlace);
    for (let p = 0; p < nPlace; p++) {
      let s = 0;
      for (let c = 0; c < L; c++) s += placements[p * L + c] === FILLED ? logF[c] : logE[c];
      scores[p] = s;
      order[p] = p;
    }
    order.sort((a, b) => scores[b] - scores[a] || a - b);
    const seedR = this.seedR;
    const seedC = this.seedC;
    for (const p of order) {
      if (this.work.n >= this.limit) return null;
      const g = grid.slice();
      seedR.fill(0);
      seedC.fill(0);
      if (branch.isRow) {
        const y = branch.idx;
        seedR[y] = 1;
        for (let x = 0; x < W; x++) {
          const v = placements[p * L + x];
          if (g[y * W + x] !== v) {
            g[y * W + x] = v;
            seedC[x] = 1;
          }
        }
      } else {
        const x = branch.idx;
        seedC[x] = 1;
        for (let y = 0; y < H; y++) {
          const v = placements[p * L + y];
          if (g[y * W + x] !== v) {
            g[y * W + x] = v;
            seedR[y] = 1;
          }
        }
      }
      const r = this.dfs(g, depth + 1, seedR, seedC);
      if (r) {
        grid.set(r);
        return grid;
      }
      if (this.work.n >= this.limit) return null;
    }
    return null;
  }

  // -- Fallback: branch on one cell. With BP beliefs, the most confident
  //    unknown cell (belief furthest from 1/2), likely value first; without
  //    them, the first unknown cell of the most constrained line, FILLED first.
  cellBranch(grid) {
    const { W, H } = this;
    let cell = -1;
    if (this.beliefReady) {
      let bestConf = -1;
      for (let i = 0; i < this.N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const conf = Math.abs(this.belief[i] - 0.5);
        if (conf > bestConf) {
          bestConf = conf;
          cell = i;
        }
      }
    } else {
      let bestUnknown = Infinity;
      for (let y = 0; y < H; y++) {
        let n = 0;
        let first = -1;
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] === UNKNOWN) {
            n++;
            if (first < 0) first = y * W + x;
          }
        }
        if (n > 0 && n < bestUnknown) {
          bestUnknown = n;
          cell = first;
        }
      }
      for (let x = 0; x < W; x++) {
        let n = 0;
        let first = -1;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] === UNKNOWN) {
            n++;
            if (first < 0) first = y * W + x;
          }
        }
        if (n > 0 && n < bestUnknown) {
          bestUnknown = n;
          cell = first;
        }
      }
    }
    if (cell < 0) return this.verify(grid) ? grid : null;
    const y = (cell / W) | 0;
    const x = cell % W;
    const seedR = this.seedR;
    const seedC = this.seedC;
    const order = this.beliefReady && this.belief[cell] < 0.5 ? [EMPTY, FILLED] : [FILLED, EMPTY];
    for (const v of order) {
      if (this.work.n >= this.limit) return null;
      const g = grid.slice();
      g[cell] = v;
      seedR.fill(0);
      seedC.fill(0);
      seedR[y] = 1;
      seedC[x] = 1;
      const r = this.dfs(g, 1, seedR, seedC);
      if (r) {
        grid.set(r);
        return grid;
      }
    }
    return null;
  }

  // -- Consensus decimation: rounds of (two cavity-BP runs -> set the cells
  //    both runs agree are extreme -> propagate). A cell is set only when two
  //    independent BP runs (24 and 10 iterations) agree it is extreme; on the
  //    measured puzzles this never sets a wrong cell, while a single BP run
  //    does. A batch that contradicts is reverted and decimation stops.
  //    Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  //    `cap` bounds the work decimation may spend (the rest is kept for DFS).
  consensusDecimate(grid, cap) {
    for (let round = 0; round < 6; round++) {
      const st = this.propagate(grid);
      if (st !== 'stuck') return st;
      if (this.work.n >= cap) return 'budget';
      this.beliefPropagation(grid, 24);
      this.beliefA.set(this.belief);
      this.beliefPropagation(grid, 10);
      const saved = grid.slice();
      let nSet = 0;
      for (let i = 0; i < this.N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        if (this.beliefA[i] > 0.99 && this.belief[i] > 0.99) {
          grid[i] = FILLED;
          nSet++;
        } else if (this.beliefA[i] < 0.01 && this.belief[i] < 0.01) {
          grid[i] = EMPTY;
          nSet++;
        }
      }
      if (nSet === 0) return 'stuck';
      const st2 = this.propagate(grid);
      if (st2 === 'contradiction') {
        grid.set(saved);
        return 'stuck';
      }
      if (st2 !== 'stuck') return st2;
      // Diminishing returns: a round that settles under 2% of the remaining
      // unknowns is not converging fast enough to be worth more BP runs.
      let unk = 0;
      for (let i = 0; i < this.N; i++) if (grid[i] === UNKNOWN) unk++;
      if (nSet < 0.02 * unk) return 'stuck';
      if (this.work.n >= cap) return 'budget';
    }
    return 'stuck';
  }

  // -- Solve one puzzle. Returns {grid, solved}.
  //    Probe + consensus decimation, then a BP-ordered DFS. Decimation is
  //    kept conservative (two BP runs must agree); the DFS additionally
  //    batch-commits near-certain cells at every node, which is backtrackable.
  solve(budget) {
    this.limit = budget;
    this.work.n = 0;
    this.nodes = 0;
    this.maxDepth = 0;
    this.beliefReady = false;
    const grid = new Int8Array(this.N);
    const status = this.propagate(grid);
    if (status === 'solved') return { grid, solved: true };
    if (status !== 'stuck') return { grid, solved: false };
    // Light probing at the root before searching.
    const ps = this.probe(grid, 8);
    if (ps === 'solved') return { grid, solved: true };
    if (ps === 'contradiction') return { grid, solved: false };
    if (this.work.n >= budget) return { grid, solved: false };
    const dec = this.consensusDecimate(grid, Math.floor(budget * 0.3));
    if (dec === 'solved') return { grid, solved: true };
    if (dec === 'contradiction') return { grid, solved: false };
    if (this.work.n >= budget) return { grid, solved: false };
    // Two DFS attempts from the decimated grid with different BP orderings
    // (Luby-style restarts): a single ordering can thrash on a hard residual,
    // while a differently-ordered attempt often walks straight to a solution.
    // Each attempt works on a fresh copy, so a failed attempt's batch-commit
    // sets cannot poison the next one.
    const base = grid.slice();
    const attempts = [24, 12];
    for (let a = 0; a < attempts.length; a++) {
      if (this.work.n >= budget) break;
      const g = base.slice();
      this.limit = a === 0 ? Math.floor(budget * 0.75) : budget;
      this.beliefPropagation(g, attempts[a]);
      this.beliefReady = true;
      this.nodes = 0;
      this.maxDepth = 0;
      const r = this.dfs(g, 0, null, null);
      if (r) return { grid: r, solved: true };
    }
    return { grid: base, solved: false };
  }
}

// ---------------------------------------------------------------------------
// Main: solve all puzzles, smallest first, always write a valid file.
// ---------------------------------------------------------------------------

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const jobs = [];
  for (const id of ids) {
    try {
      const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
      jobs.push({ id, puzzle, cells: puzzle.W * puzzle.H });
    } catch {
      // Unreadable puzzle: nothing valid can be written for it; skip.
    }
  }
  // Smallest first: bank the easy points, spend the rest on the big ones.
  jobs.sort((a, b) => a.cells - b.cells || (a.id < b.id ? -1 : 1));
  const TOTAL_BUDGET = 1800000;
  let spent = 0;
  for (const job of jobs) {
    const { W, H } = job.puzzle;
    // Per-puzzle budget grows with size; the global cap is shared.
    const want = 20000 + job.cells * 60;
    const budget = Math.min(want, TOTAL_BUDGET - spent);
    const solver = new Solver(job.puzzle);
    let grid = new Int8Array(job.puzzle.W * job.puzzle.H);
    if (budget > 0) {
      const r = solver.solve(budget);
      grid = r.grid;
      spent += solver.work.n;
    }
    // Fallback: unknowns become empty (format stays valid; a wrong grid
    // scores 0 for this puzzle but keeps `passed` intact).
    mkdirSync(join(outputDir, job.id), { recursive: true });
    writeFileSync(join(outputDir, job.id, 'solution.txt'), gridToText(grid, W, H));
  }
}

main();
