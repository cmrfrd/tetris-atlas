// Bounded research traversal. Emitted one-step edges are not winning programs.
import assert from 'node:assert/strict';

export const SLOT_COUNT = 40 * 24 * 2;
export const PIECES = ['O', 'I', 'S', 'Z', 'T', 'L', 'J'];
export const ROTATIONS = ['R0', 'R90', 'R180', 'R270'];
const fields = [...'abcdefghij'];
const uint = n => Number.isInteger(n) && n >= 0 && n <= 0xffffffff;
const bounded = (n, lo, hi) => Number.isSafeInteger(n) && n >= lo && n <= hi;

export function stateFromWords(words) {
  assert(Array.isArray(words) && words.length === 11 && words.every(uint), 'STATE_WORDS');
  return {$: 'State', board: Object.fromEntries([['$', 'Board'],
    ...fields.map((key, i) => [key, words[i]])]), remaining: words[10]};
}

export function stateWords(state) {
  assert(state?.$ === 'State' && state.board?.$ === 'Board', 'STATE_CONSTRUCTOR');
  const words = fields.map(key => state.board[key]).concat(state.remaining);
  assert(words.every(uint), 'STATE_WORDS');
  return words;
}

export class InverseLimit extends Error {
  constructor(reason) { super(reason); this.reason = reason; }
}

export class InverseBudget {
  constructor({work = 16000000, milliseconds = 40000, rows = 65536} = {}, now = () => performance.now()) {
    assert(bounded(work, 0, 16000000) && bounded(milliseconds, 0, 40000) &&
      bounded(rows, 0, 65536), 'RESOURCE_BOUNDS');
    this.limits = Object.freeze({work, milliseconds, rows});
    this.now = now; this.started = now(); this.work = 0; this.apiCalls = 0; this.rows = 0;
  }
  check() {
    if (this.now() - this.started >= this.limits.milliseconds) throw new InverseLimit('WALL_LIMIT');
  }
  charge(n) {
    this.check();
    assert(bounded(n, 1, 16000000), 'WORK_CHARGE');
    if (this.work + n > this.limits.work) throw new InverseLimit('WORK_LIMIT');
    this.work += n;
  }
  call(api, name, ...args) {
    // Count two draw/play calls conservatively for accept and replay.
    this.charge(name === 'accept' || name === 'replay' ? 2 : 1);
    this.apiCalls++;
    return api[name](...args);
  }
  emit(visit, edge) {
    this.check();
    if (this.rows === this.limits.rows) throw new InverseLimit('ROW_LIMIT');
    this.rows++; // Count partial/unused emissions against the same command cap.
    const result = visit(edge);
    assert(result === undefined || typeof result === 'boolean', 'SYNCHRONOUS_VISITOR');
    if (result === false) throw new InverseLimit('CONSUMER_STOP');
    this.check();
  }
  stats() {
    return {work: this.work, apiCalls: this.apiCalls, rows: this.rows,
      milliseconds: this.now() - this.started};
  }
}

export function* listValues(list, maximum) {
  let count = 0;
  for (; list?.$ === 'Con'; list = list.tail) {
    assert(count++ < maximum, 'BEND_LIST_BOUND');
    yield list.head;
  }
  assert(list?.$ === 'Nil', 'BEND_LIST_CONSTRUCTOR');
}

export function checkRange(first, count) {
  assert(bounded(first, 0, SLOT_COUNT - 1) && bounded(count, 1, SLOT_COUNT - first), 'SLOT_RANGE');
}

export function slotCoordinates(slot) {
  assert(bounded(slot, 0, SLOT_COUNT - 1), 'SLOT_RANGE');
  return {action: Math.floor(slot / 48), shift: 8 + Math.floor(slot % 48 / 2), bag: slot % 2};
}

// One bounded list is live at a time. The visitor must stream its own output.
export function scanPredecessors(api, childWords, piece, {first = 0, count = SLOT_COUNT} = {}, budget, visit) {
  assert(bounded(piece, 0, 6) && typeof visit === 'function', 'QUERY');
  checkRange(first, count);
  const child = stateFromWords(childWords), current = {$: PIECES[piece]};
  const initial = budget.stats();
  let completed = 0, candidates = 0, gateAccepted = 0, maximumBucket = 0;
  const result = (status, reason = null) => ({status, reason, first, count,
    completedSlots: completed, nextSlot: first + completed, candidates, gateAccepted,
    emitted: budget.rows - initial.rows, maximumBucket,
    work: budget.work - initial.work, apiCalls: budget.apiCalls - initial.apiCalls});
  try {
    const actions = [...listValues(budget.call(api, 'actions'), 40)];
    assert(actions.length === 40 && actions.every((move, i) => move?.$ === 'AtlasMove' &&
      move.rotation?.$ === ROTATIONS[Math.floor(i / 10)] && move.column === i % 10), 'ACTION_CATALOG');
    const shifts = [...listValues(budget.call(api, 'shifts'), 24)];
    assert(shifts.length === 24 && shifts.every((shift, i) => shift === i + 8), 'SHIFT_CATALOG');
    const bags = [...listValues(budget.call(api, 'bags', childWords[10], current), 2)];
    assert(bags.length === 2 && bags.every(uint) && bags[0] === 0 &&
      bags[1] === ((childWords[10] | (1 << piece)) >>> 0), 'BAG_CATALOG');
    for (let slot = first; slot < first + count; slot++) {
      const at = slotCoordinates(slot), move = actions[at.action];
      const bucket = budget.call(api, 'bucket', child, bags[at.bag], current, move, shifts[at.shift - 8]);
      let ordinal = 0;
      for (const parent of listValues(bucket, 16)) {
        budget.check();
        const words = stateWords(parent);
        assert(words[10] === bags[at.bag], 'BUCKET_BAG');
        candidates++; maximumBucket = Math.max(maximumBucket, ordinal + 1);
        const accepted = budget.call(api, 'accept', child, parent, current, move);
        assert(typeof accepted === 'boolean', 'BEND_BOOLEAN');
        if (accepted) {
          assert(words[10] < 128 && words.slice(0, 10).every(w => w < 1048576) &&
            words.slice(0, 10).reduce((a, b) => a & b, 0xffffffff) === 0, 'PARENT_ADMISSION');
          const replay = budget.call(api, 'replay', parent, current, move);
          assert(replay?.$ === 'Played' && bounded(replay.lines, 0, 4), 'REPLAY_OUTCOME');
          assert.deepEqual(stateWords(replay.state), childWords, 'EXACT_CHILD');
          gateAccepted++;
          budget.emit(visit, {slot, ordinal, parent: words, lines: replay.lines});
        }
        ordinal++;
      }
      completed++;
    }
    budget.check();
    return result('COMPLETE_RANGE');
  } catch (error) {
    if (!(error instanceof InverseLimit)) throw error;
    return result('UNKNOWN', error.reason);
  }
}
