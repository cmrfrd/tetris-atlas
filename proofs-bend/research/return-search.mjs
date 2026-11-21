// Exact bounded online AND/OR search. This host controller supplies no Bend proof terms.
// Memo eviction changes work, never truth. Resource exhaustion is UNKNOWN.
export const pieces = ["O", "I", "S", "Z", "T", "L", "J"];
export const rotations = ["R0", "R90", "R180", "R270"];
const fields = [..."abcdefghij"];
export const WIN = "WIN", LOSE = "LOSE", UNKNOWN = "UNKNOWN";

export function stateKey(state, depth) {
  return `${depth}:${state.remaining}:${fields.map(f => state.board[f] >>> 0).join(",")}`;
}

function popcount(x) {
  x -= x >>> 1 & 0x55555555;
  x = (x & 0x33333333) + (x >>> 2 & 0x33333333);
  return ((x + (x >>> 4) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export function metrics(state) {
  let sum = 0, holes = 0, rough = 0, max = 0, previous = 0;
  for (const f of fields) {
    const x = state.board[f] >>> 0, h = x ? 32 - Math.clz32(x) : 0;
    sum += h; holes += h - popcount(x); rough += Math.abs(h - previous);
    previous = h; max = Math.max(max, h);
  }
  return {height: max, score: sum * 10 + holes * 120 + rough * 3 + max * 7};
}

export function inTarget(state, height) {
  return state.remaining === 0 && metrics(state).height <= height;
}

export function stateFromWords(G, words) {
  if (!Array.isArray(words) || words.length !== 11 ||
      words.some(x => !Number.isInteger(x) || x < 0 || x > 0xffffffff) || words[10] > 127)
    throw Error("invalid state words");
  const initial = G.init(), board = {...initial.board};
  fields.forEach((f, i) => { board[f] = words[i]; });
  if (G.full_rows(board) !== 0 || G.is_lost(board)) throw Error("state is not admitted");
  return {...initial, board, remaining: words[10]};
}

export function play(G, turn, move) {
  return G.play(turn, {$: rotations[Math.floor(move / 10)]}, move % 10);
}

export class ReturnSearch {
  constructor(G, {height, cacheEntries, maxWork}) {
    if (!Number.isInteger(height) || height < 0 || height > 20 ||
        !Number.isSafeInteger(cacheEntries) || cacheEntries < 0 ||
        !Number.isSafeInteger(maxWork) || maxWork < 1) throw Error("invalid search bounds");
    this.G = G; this.height = height; this.cacheEntries = cacheEntries; this.maxWork = maxWork;
    this.memo = new Map();
    this.stats = {work: 0, states: 0, transitions: 0, hits: 0, evictions: 0, peakEntries: 0, peakDepth: 0};
  }

  tick() {
    if (this.stats.work >= this.maxWork) return false;
    this.stats.work++;
    return true;
  }

  remember(key, result) {
    if (!this.cacheEntries || result.status === UNKNOWN) return result;
    if (this.memo.size === this.cacheEntries && !this.memo.has(key)) {
      this.memo.delete(this.memo.keys().next().value); this.stats.evictions++;
    }
    this.memo.set(key, result);
    this.stats.peakEntries = Math.max(this.stats.peakEntries, this.memo.size);
    return result;
  }

  // The move is chosen before recursively quantifying over the next piece.
  draw(state, depth, piece, nesting = 0) {
    const drawn = this.G.draw(state, {$: piece});
    if (drawn.$ === "None") return {status: WIN, move: -1};
    if (!depth) throw Error("draw requires positive depth");
    const candidates = [], seen = new Set();
    for (let move = 0; move < 40; move++) {
      if (!this.tick()) return {status: UNKNOWN};
      this.stats.transitions++;
      const outcome = play(this.G, drawn.value, move);
      if (outcome.$ !== "Played") continue;
      const key = stateKey(outcome.state, depth - 1);
      if (seen.has(key)) continue;
      seen.add(key);
      candidates.push({move, state: outcome.state, score: metrics(outcome.state).score});
    }
    candidates.sort((a, b) => a.score - b.score || a.move - b.move);
    for (const candidate of candidates) {
      const result = this.solve(candidate.state, depth - 1, nesting + 1);
      if (result.status === WIN) return {status: WIN, move: candidate.move};
      if (result.status === UNKNOWN) return {status: UNKNOWN};
    }
    return {status: LOSE, piece};
  }

  solve(state, depth, nesting = 0) {
    if (!Number.isSafeInteger(depth) || depth < 0) throw Error("invalid depth");
    this.stats.peakDepth = Math.max(this.stats.peakDepth, nesting);
    const key = stateKey(state, depth), cached = this.memo.get(key);
    if (cached) { this.stats.hits++; return cached; }
    if (!this.tick()) return {status: UNKNOWN};
    this.stats.states++;
    if (!depth) return this.remember(key, {status: inTarget(state, this.height) ? WIN : LOSE});
    const moves = [];
    for (const piece of pieces) {
      const result = this.draw(state, depth, piece, nesting);
      if (result.status !== WIN) return this.remember(key, result);
      moves.push(result.move);
    }
    return this.remember(key, {status: WIN, moves});
  }
}

// Emit only decisions. Successor boards and target leaves are recomputed, never trusted.
// If a winning memo entry was evicted, recompute it under the same global work cap.
export function emitStrategy(search, state, depth, write) {
  if (!depth) {
    if (!inTarget(state, search.height)) throw Error("non-target leaf");
    return true;
  }
  const result = search.solve(state, depth);
  if (result.status !== WIN) return false;
  write(JSON.stringify(result.moves) + "\n");
  for (let i = 0; i < 7; i++) {
    const drawn = search.G.draw(state, {$: pieces[i]});
    if (drawn.$ === "None") continue;
    const outcome = play(search.G, drawn.value, result.moves[i]);
    if (outcome.$ !== "Played") throw Error("invalid selected move");
    if (!emitStrategy(search, outcome.state, depth - 1, write)) return false;
  }
  return true;
}

// An explicit DFS stack checks all next-piece obligations, with no memo or leaf set.
export class StrategyReplay {
  constructor(G, {depth, height, firstPiece, firstMove, start, onLeaf}) {
    if (!Number.isSafeInteger(depth) || depth < 0 || depth > 70 || !Number.isInteger(height) || height < 0 || height > 20 ||
        (onLeaf !== undefined && typeof onLeaf !== "function"))
      throw Error("invalid replay header");
    this.G = G; this.height = height; this.rows = 0; this.leaves = 0; this.peakPending = 1; this.onLeaf = onLeaf;
    const state = start === undefined ? G.init() : stateFromWords(G, [...fields.map(f => start.board[f]), start.remaining]);
    if (firstPiece === undefined) {
      if (firstMove !== undefined) throw Error("move without a first piece");
      this.pending = [{state, depth}];
      return;
    }
    if (!depth || !pieces.includes(firstPiece) || !Number.isInteger(firstMove) || firstMove < 0 || firstMove >= 40)
      throw Error("invalid first-piece replay header");
    const turn = G.draw(state, {$: firstPiece});
    if (turn.$ !== "Some") throw Error("unavailable first piece");
    const outcome = play(G, turn.value, firstMove);
    if (outcome.$ !== "Played") throw Error("root move did not play");
    this.pending = [{state: outcome.state, depth: depth - 1}];
  }

  nextInternal() {
    while (this.pending.length) {
      const frame = this.pending.pop();
      if (frame.depth) return frame;
      if (!inTarget(frame.state, this.height)) throw Error("certificate misses target");
      this.leaves++;
      if (this.onLeaf) this.onLeaf(frame.state);
    }
    return null;
  }

  row(moves) {
    const frame = this.nextInternal();
    if (!frame) throw Error("extra certificate row");
    if (!Array.isArray(moves) || moves.length !== 7) throw Error("missing piece obligation");
    const children = [];
    for (let i = 0; i < 7; i++) {
      const turn = this.G.draw(frame.state, {$: pieces[i]}), move = moves[i];
      if (turn.$ === "None") {
        if (move !== -1) throw Error("unavailable piece has a move");
        continue;
      }
      if (!Number.isInteger(move) || move < 0 || move >= 40) throw Error("invalid move code");
      const outcome = play(this.G, turn.value, move);
      if (outcome.$ !== "Played") throw Error("selected move did not play");
      children.push({state: outcome.state, depth: frame.depth - 1});
    }
    for (let i = children.length - 1; i >= 0; i--) this.pending.push(children[i]);
    this.peakPending = Math.max(this.peakPending, this.pending.length);
    this.rows++;
  }

  finish() {
    if (this.nextInternal()) throw Error("truncated certificate");
    return {rows: this.rows, leaves: this.leaves, peakPending: this.peakPending};
  }
}
