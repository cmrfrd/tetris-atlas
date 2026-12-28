// Time the selector and the live worker against the native recording.
// Run with BENCH=1 bun test tests/bench-player.test.ts
import { Session } from '../src/engine/session';
import { expect, test } from 'bun:test';
import { draw, initState, play } from '../src/engine/board';
import { Family } from '../src/engine/family';
import { rustDegrees } from '../src/engine/pieces';
import { choose } from '../src/engine/player';
import { loadGame, readGaps } from './fixture';

test.if(Bun.env.BENCH === '1')(
  'selector speed',
  () => {
    const family = Family.decode(readGaps());
    let state = initState();
    let total = 0;
    let max = 0;
    const byLeft = new Array<number>(7).fill(0);
    const rows = loadGame().slice(0, 700);
    rows.forEach((row, i) => {
      const turn = draw(state, row.piece)!;
      const start = performance.now();
      const move = choose(turn, family);
      const ms = performance.now() - start;
      total += ms;
      max = Math.max(max, ms);
      byLeft[6 - (i % 7)] = byLeft[6 - (i % 7)]! + ms;
      const out = play(turn, move);
      if (out.kind !== 'played') throw new Error('not played');
      expect([rustDegrees(row.piece, move.rotation), move.column, out.lines]).toEqual([
        row.degrees,
        row.column,
        row.lines,
      ]);
      state = out.state;
      expect(state.remaining).toBe(row.remaining);
      expect([...state.board]).toEqual(row.columns);
    });
    console.log(
      `mean_ms=${(total / rows.length).toFixed(1)} max_ms=${max.toFixed(0)} ` +
        `mean_by_pieces_left=${byLeft.map((ms) => (ms / 100).toFixed(1)).join(',')}`,
    );
  },
  600_000,
);

test.if(Bun.env.BENCH === '1')(
  'prepare live choices for ten bags',
  () => {
    const session = new Session(Family.decode(readGaps()));
    const times: number[] = [];
    const rows = loadGame().slice(0, 70);
    for (const row of rows) {
      const start = performance.now();
      const node = session.choices();
      times.push(performance.now() - start);
      const move = node.edges.find((edge) => edge.piece === row.piece)!.move;
      expect([rustDegrees(row.piece, move.rotation), move.column]).toEqual([
        row.degrees,
        row.column,
      ]);
      session.advance(row.piece);
      expect([...session.snapshot.state.board]).toEqual(row.columns);
    }
    console.log(
      `choices_total_ms=${times.reduce((a, b) => a + b, 0).toFixed(0)} worst_ms=${Math.max(...times).toFixed(0)}`,
    );
    session.back(times.length);
    const start = performance.now();
    for (const row of rows) session.advance(row.piece);
    const elapsed = performance.now() - start;
    expect([...session.snapshot.state.board]).toEqual(rows.at(-1)!.columns);
    console.log(`revisit_ms=${elapsed.toFixed(2)}`);
  },
  600_000,
);
