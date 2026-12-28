import { expect, test } from 'bun:test';
import { cellCount, COLUMNS, initState, ROWS } from '../src/engine/board';
import { FULL_BAG } from '../src/engine/pieces';
import { stateFromId, stateId } from '../src/engine/state-id';

test('State IDs reserve seven low bits for the next bag and preserve every board cell', () => {
  const state = initState();
  const { board } = state;
  expect(stateId(state)).toBe('3Z');
  expect(stateId({ board, remaining: 0 })).toBe('3Z');
  expect(stateId({ board, remaining: 85 })).toBe('2N');
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLUMNS; x++) {
      board[x] = 1 << y;
      expect(stateFromId(((1n << BigInt(7 + y * COLUMNS + x)) | 127n).toString())).toEqual(state);
      expect(stateFromId(stateId(state))).toEqual(state);
      board[x] = 0;
    }
  }
  board[9] = 1 << (ROWS - 1);
  board[0] = 0b101;
  expect(cellCount(board)).toBe(3);
  const cells = (1n << 199n) | (1n << 20n) | 1n;
  for (let remaining = 1; remaining <= FULL_BAG; remaining++) {
    const id = stateId({ board, remaining });
    expect(stateFromId(((cells << 7n) | BigInt(remaining)).toString())).toEqual({
      board,
      remaining,
    });
    expect(stateFromId(id)).toEqual({ board, remaining });
  }
  const id = stateId(state);
  board[0] = 0b110;
  expect(cellCount(board)).toBe(3);
  expect(stateId(state)).not.toBe(id);
});

test('State IDs reject invalid dimensions, overflow and a zero bag in the encoded number', () => {
  const end = 1n << 207n;
  expect(stateFromId(' 127 ')).toEqual(initState());
  // Up to 64 base-32 digits and a numeric prefix. Decimal inputs use the same cap.
  expect(stateFromId('127'.padStart(65, '0'))).toEqual(initState());
  expect(stateFromId((end - 1n).toString())).toEqual({
    board: new Uint32Array(COLUMNS).fill((1 << ROWS) - 1),
    remaining: FULL_BAG,
  });
  for (const invalid of [
    '',
    '  ',
    '0',
    '128',
    '1.0',
    '3Z!',
    'U',
    'U3Z',
    'U3A1', // After U, every symbol must be numeric.
    'II', // Lookalikes cannot turn an unprefixed code into a number.
    '3ſ', // Non-ASCII input must not become a valid digit after uppercasing.
    'ſZ',
    '1U2',
    '03Z',
    'U03',
    'S00',
    '4000003Z', // An eleventh column.
    '8ZZ', // A redundant leading zero in a variable-length column.
    '3ZZZZZZZ', // A solid column taller than the board.
    '8H24CZZ', // A single occupied cell immediately above the ceiling.
    '1ZZZZZZZZ', // One extra group would expand to a 31-cell solid column.
    'W8H249ZZ', // Too many groups in a single mask.
    'H248H24CZZ', // An overlong mask that would wrap to zero in a 32-bit shift.
    'Z'.repeat(70),
    '-1',
    '+1',
    '0xff',
    '0'.repeat(100),
    '127'.padStart(66, '0'),
    end.toString(),
    (end + 1n).toString(),
  ])
    expect(stateFromId(invalid)).toBeUndefined();

  const { board } = initState();
  expect(() => stateId({ board: board.subarray(1), remaining: 1 })).toThrow(/outside ID range/);
  for (const remaining of [-1, 128, NaN, 0.5])
    expect(() => stateId({ board, remaining })).toThrow(/outside ID range/);
  board[0] = 1 << ROWS;
  expect(() => stateId({ board, remaining: 1 })).toThrow();
});

test('manual entry accepts case and common lookalikes without confusing decimal IDs', () => {
  expect(stateFromId('  3z ')).toEqual(initState());
  expect(stateFromId('93miytn')).toEqual(stateFromId('593613700911480078293'));
  expect(stateFromId('93MLYTN')).toEqual(stateFromId('93M1YTN'));
  expect(stateFromId('3qkvyfgzdmo3')).toEqual(stateFromId('41599291489578162421384074934222595'));
  expect(stateId({ ...initState(), remaining: 35 })).toBe('U13');
  expect(stateFromId('u13')?.remaining).toBe(35);
  expect(stateFromId('13')?.remaining).toBe(13);
  expect(stateId(stateFromId('2045')!)).toBe('297X');
  expect(stateId(stateFromId('41599291489578162421384074934222595')!)).toBe('3QKVYFGZDM03');
});

test('all twelve-row masks round trip with neighbors on either side', () => {
  const state = initState();
  state.board.set([127, 63, 0, 511, 5, 0, 4, 12, 3, 1023]);
  for (let mask = 0; mask < 4096; mask++) {
    state.board[5] = mask;
    const id = stateId(state);
    expect(stateFromId(id)).toEqual(state);
  }
});

test('maximum height, solid runs, and interior empty columns round trip together', () => {
  const board = Uint32Array.of(0, 63, 127, 255, 4095, 0, 1 << 19, 0xfffff, 0xaaaaa, 0x55555);
  for (let i = 0; i < COLUMNS; i++) {
    const state = { board, remaining: 127 - i };
    const id = stateId(state);
    expect(stateFromId(id)).toEqual(state);
    board.set([...board.slice(1), board[0]!]);
  }
});
