// Chapter 6 of the parity film, "Two games reach every count": the two games
// of the Lean file, played move by move. The first passes through every
// multiple of four up to 180; the second opens with a clear to 2 cells and
// passes through every count 2 more than a multiple of four, up to 178.
import {Node, Rect} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {LEFT, heading, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {ACCENT, COLOR, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {type Counted, FOURS, TWOS} from './data';
import {CHAPTERS, chapter} from './film';
import {board, countTiles, counter, light, reach} from './parts';

export default chapter(6, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[5]!.title));
  const show = screens(view);
  const well = board();
  const count = counter(21, 5.4);
  const {node: grid, tiles} = countTiles(13, 13.6, 7.6, [1.25, 0.8]);
  [...tiles].forEach(([n, tile]) => tile.opacity(n > 180 ? 0 : STEP_BACK));
  const swatch = (colour: string, words: string, y: number) => {
    const node = hidden(new Node({}));
    node.add(<Rect size={[0.7 * U, 0.5 * U]} fill={colour} stroke={COLOR.ink} lineWidth={LINE} position={px(13.9, y)} />);
    node.add(text({fontSize: TYPE.small, text: words, anchor: LEFT, position: px(14.6, y)}));
    return node;
  };
  const first = swatch(ACCENT.blue, 'reached by the first game', 14.6);
  const second = swatch(ACCENT.yellow, 'reached by the second game', 15.5);
  view.add([head, well.node, count.node, grid, first, second]);

  /** Play `steps`, each piece falling for `each` seconds; the count changes and its tile lights as it lands. */
  function* play(steps: Counted[], each: number, colour: string) {
    for (const step of steps) {
      yield* well.place(step, each);
      if (step.clears.length) yield* well.clear();
      count.set(step.count);
      const tile = tiles.get(step.count);
      if (tile) {
        tile.opacity(1);
        light(tile, colour);
      }
    }
  }

  // "To show a count can happen, we have to play a real game that reaches it, following the bag rules."
  yield* voice.say('need');
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(count.node), to(grid, 1, TIME.move));
  yield* voice.at('real game');
  tiles.get(0)!.opacity(1);
  yield* all(reach(tiles.get(0)!, ACCENT.blue), enter(first));

  // "Here's one. It keeps the left column empty, so no row ever fills, and it
  // never clears anything. Forty five pieces, and it passes through every
  // multiple of four, all the way up to one hundred eighty."
  yield* voice.say('fours');
  yield* play(FOURS, 0.2, ACCENT.blue);

  // "Here's a second game. It opens with L, J, and I, the same line clear we
  // saw before, landing on two cells. Then it again adds four at a time. Two,
  // six, ten, up to one hundred seventy eight."
  yield* voice.say('twos');
  yield* to(well.node, 0, TIME.quick);
  well.set([]);
  count.set(0);
  yield* all(to(well.node, 1, TIME.quick), enter(second));
  yield* voice.at('opens with');
  yield* play(TWOS.slice(0, 3), 0.35, ACCENT.yellow);
  yield* voice.at('adds four');
  yield* play(TWOS.slice(3), 0.1, ACCENT.yellow);

  // "Between them, these two games hit every even number from zero to one
  // hundred eighty. Every candidate is possible."
  const all91 = hidden(text({fontSize: TYPE.large, text: 'Every even count from 0 to 180 is reached.', position: px(21, 16.6)}));
  yield* voice.say('all');
  yield* show([all91]);
  yield* voice.at('every even');
  yield* grid.scale(1.03, TIME.quick).to(1, TIME.quick);
  yield* voice.at('every candidate');
  // The one thing to notice here.
  note(4);
  yield* enter(all91);
});
