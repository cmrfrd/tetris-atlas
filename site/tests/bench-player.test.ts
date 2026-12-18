// Not a correctness test. Prints how long the selector takes per move on the
// first 700 recorded pieces. Run: BENCH=1 npx vitest run tests/bench-player.test.ts
import { test } from 'vitest';
import { draw, initState, play } from '../src/engine/board';
import { Family } from '../src/engine/family';
import { choose } from '../src/engine/player';
import { loadGame, readGaps } from './fixture';

test.runIf(process.env.BENCH)(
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
      state = out.state;
    });
    console.log(
      `mean_ms=${(total / rows.length).toFixed(1)} max_ms=${max.toFixed(0)} ` +
        `mean_by_pieces_left=${byLeft.map((ms) => (ms / 100).toFixed(1)).join(',')}`,
    );
  },
  600_000,
);
