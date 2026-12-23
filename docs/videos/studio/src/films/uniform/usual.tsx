// Slide 1, "The usual game": every new piece is one of the seven, each equally
// likely, whatever came before. Nothing is used up, so the same piece can come
// twice in a row. The draw shown is a real one, from a named seed
// (src/films/uniform/tools/check.py).
import {Node} from '@canvas-commons/2d';
import {all, chain, sequence, waitFor} from '@canvas-commons/core';

import {LEFT, formula, heading, text} from '../../components/base/base';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {chapter} from './film';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, bagTile, standing, type PieceName} from '../../components/tetris/pieces';
import {DRAW} from './data';

/** The seven pieces stand across the frame, this far apart. */
const PITCH = 3.7;
/** The draw's tiles: the smallest whose letters stay at the 30 px floor. */
const [TILE, STEP] = [0.8, 0.92];
/** From one draw to the next. Longer than a tile's flash, so a piece drawn twice running flashes twice. */
const BEAT = 0.36;

export default chapter(1, function* (view, voice) {
  view.fill(COLOR.sky);
  const head = hidden(heading('The usual game'));
  // Each piece over its letter and its chance: one node, so that the draw can single it out.
  const seven = new Map<PieceName, Node>();
  BAG.forEach((name, i) => {
    const x = 16 + (i - 3) * PITCH;
    const group = hidden(new Node({}));
    const shape = standing(name, x, 7.4, 0.8 * U);
    shape.opacity(1);
    const tile = bagTile(name);
    tile.position(px(x, 8.6));
    group.add([shape, tile, formula(String.raw`\frac{1}{7}`, TYPE.small, px(x, 10.2))]);
    seven.set(name, group);
  });
  const RULE = 'Each new piece is one of the seven, each equally likely, whatever came before.';
  const rule = hidden(text({text: RULE, position: px(16, 12.1)}));
  const label = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `one draw of ${DRAW.pieces.length} pieces`, anchor: LEFT, position: px(3, 14.5)}));
  const first = 16 - ((DRAW.pieces.length - 1) / 2) * STEP + 1.6;
  const drawn = DRAW.pieces.map((name, i) => {
    const tile = hidden(bagTile(name, {size: TILE * U}));
    tile.position(px(first + i * STEP, 14.5));
    return tile;
  });
  const AGAIN = 'Nothing is used up: the same piece can come twice in a row.';
  const again = hidden(text({text: AGAIN, position: px(16, 16.1)}));
  view.add([head, ...seven.values(), rule, label, ...drawn, again]);

  yield* voice.say('fresh_draw');
  yield* enter(head);
  yield* enterEach([...seven.values()]);
  yield* enter(rule);

  // The draw: each piece in turn is the one at full strength, and its tile joins the row. Every piece stays available.
  yield* voice.say('sample');
  yield* all(...[...seven.values()].map(group => to(group, STEP_BACK)), to(rule, STEP_BACK), enter(label));
  yield* sequence(
    BEAT,
    ...DRAW.pieces.map(function* (name, i) {
      if (i === DRAW.repeat || i === DRAW.repeat + 1) note(2, -21);
      yield* all(enter(drawn[i]!), chain(to(seven.get(name)!, 1, 0.1), waitFor(0.14), to(seven.get(name)!, STEP_BACK, 0.1)));
    }),
  );
  yield* waitFor(TIME.quick);

  // The matching pair stays bright. Only the two tiles that repeat stay at full strength.
  yield* voice.say('repeat_draw');
  note(3, -18);
  yield* all(...drawn.filter((_, i) => i !== DRAW.repeat && i !== DRAW.repeat + 1).map(tile => to(tile, STEP_BACK)), to(label, STEP_BACK), enter(again));
});
