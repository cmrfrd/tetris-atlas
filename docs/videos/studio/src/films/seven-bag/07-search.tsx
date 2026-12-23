// Chapter 7, "Searching backwards": the forward search that did not close,
// the reverse one (start with a pool and delete), why a deletion spreads, why
// no real solution can be deleted, and where it stops.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, box, commas, curvedArrow, disc, heading, text, tint} from '../../components/base/base';
import {drawArrow, enter, enterEach, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {miniBoard} from '../../components/tetris/well';
import {SEARCH} from './data';
import {CHAPTERS, chapter} from './film';
import {EMPTY, removed} from './parts';

type Point = [number, number];
const RADIUS = 0.65 * U;

/** An arrow from one round marker to another, stopping at their edges. */
function between(a: Point, b: Point): Node {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
  const d = Math.hypot(dx, dy);
  const gap = RADIUS + 0.2 * U;
  return undrawnArrow(arrow([a[0] + (dx / d) * gap, a[1] + (dy / d) * gap], [b[0] - (dx / d) * gap, b[1] - (dy / d) * gap]));
}

export default chapter(7, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[6]!.title));
  const {solved, pending, pruned} = SEARCH.forward;

  // Forward from the empty board.
  const origin = hidden(miniBoard(EMPTY, COLOR.sky, 0.5 * U, 4));
  origin.position(px(3, 10.6));
  const reached = [7.6, 9.6, 11.6].map(y => {
    const marker = hidden(disc('?', tint(COLOR.sky)));
    marker.position(px(12, y));
    return {marker, way: undrawnArrow(arrow(px(8.4, 9.6), px(11.1, y)))};
  });
  const counts = [
    [commas(solved), 'starting boards with a way to survive one bag', 8],
    [commas(pending), 'boards their endings left still to check', 11.6],
  ].map(([count, what, y]) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.display, text: count as string, anchor: LEFT, position: px(15.5, y as number)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: what as string, anchor: LEFT, position: px(15.5, (y as number) + 1.4)}));
    return node;
  });
  view.add([head, origin, ...reached.flatMap(r => [r.way, r.marker]), ...counts]);

  // "Our first search grew outwards from empty. For nearly ten thousand
  // starting boards, we knew how to survive a bag. Their endings left over a
  // million more boards to check."
  yield* voice.say('early');
  yield* all(enter(head), enter(origin));
  yield* sequence(0.15, ...reached.map((r, i) => all(drawArrow(r.way), enter(r.marker))));
  yield* voice.at('nearly');
  yield* enter(counts[0]!);
  yield* voice.at('million');
  yield* all(to(counts[0]!, STEP_BACK), enter(counts[1]!));

  // Could we stay among the solved ones?
  const chain = pruned.map((count, i) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.display, text: commas(count), position: px(6 + i * 10, 9.4)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: ['boards with a way through one bag', 'can promise to end on one of them', 'can promise to end on one of those two'][i]!, position: px(6 + i * 10, 11)}));
    return node;
  });
  const steps = [0, 1].map(i => undrawnArrow(arrow(px(9.2 + i * 10, 9.4), px(13.2 + i * 10, 9.4))));
  const still = hidden(text({text: 'The boards not yet explored might still help.', position: px(16, 14.4)}));
  view.add([...chain, ...steps, still]);

  // "Could we stay among those ten thousand boards? Only two could guarantee a
  // return. Restrict the target to those two, and neither could guarantee a
  // return. The unexplored boards might still help."
  yield* voice.say('collapse');
  yield* all(...[origin, ...reached.flatMap(r => [r.way, r.marker]), ...counts].map(node => to(node, 0, TIME.move)));
  yield* enter(chain[0]!);
  yield* voice.at('only two');
  yield* all(drawArrow(steps[0]!), enter(chain[1]!));
  yield* voice.at('neither');
  yield* all(drawArrow(steps[1]!), enter(chain[2]!));
  yield* voice.at('unexplored');
  yield* enter(still);

  // The reverse search: a pool, and what gets deleted from it.
  const pool = hidden(box([24 * U, 8.6 * U], tint(COLOR.sky)));
  pool.position(px(16, 10.2));
  const named = hidden(text({text: 'the pool', anchor: LEFT, position: px(4.1, 5.2)}));
  const at: Record<string, Point> = {A: px(8, 10.2), B: px(14, 10.2), C: px(21, 8.2), D: px(21, 12.2)};
  const marker = Object.fromEntries(
    Object.entries(at).map(([letter, point]) => {
      const node = hidden(disc(letter, COLOR.sky));
      node.position(point);
      return [letter, node];
    }),
  ) as Record<string, Node>;
  const ab = between(at.A!, at.B!);
  const bd = between(at.B!, at.D!);
  const bc = between(at.B!, at.C!);
  const out = undrawnArrow(arrow([at.D![0] + RADIUS + 0.2 * U, at.D![1]], px(29.8, 12.2)));
  const rule = hidden(text({text: 'A board goes if the opponent can force a loss, or an ending outside the pool.', position: px(16, 15.8)}));
  const retest = hidden(text({text: 'A board that relied on it is tested again.', position: px(16, 15.8)}));
  view.add([pool, named, ab, bd, bc, out, ...Object.values(marker), rule, retest]);

  // "Reverse the search. Start with a large pool of boards. Remove a board if
  // the opponent can force a loss or force the bag to end outside the pool."
  yield* voice.say('reverse');
  yield* all(...[...chain, ...steps, still].map(node => to(node, 0, TIME.move)));
  yield* all(enter(pool), enter(named), enterEach(Object.values(marker), 0.08), drawArrow(ab), drawArrow(bd));
  yield* voice.at('remove');
  yield* enter(rule);
  yield* voice.at('outside');
  yield* drawArrow(out);
  yield* all(removed(marker.D!), to(out, 0, TIME.move));

  // "The board on the left used the one we just removed. Check it again. If
  // another strategy keeps every ending inside the pool, keep it. Otherwise,
  // remove this board too."
  yield* voice.say('cascade');
  yield* all(to(marker.A!, STEP_BACK), to(ab, STEP_BACK), to(marker.C!, STEP_BACK), to(rule, 0), enter(retest));
  yield* voice.at('another');
  yield* all(to(marker.C!, 1), drawArrow(bc), to(bd, STEP_BACK));
  yield* voice.at('otherwise');
  yield* all(to(bc, 0), to(bd, 0), to(marker.C!, STEP_BACK));
  yield* removed(marker.B!);

  // A closed family inside the pool cannot lose its first member.
  const inner = hidden(box([11 * U, 5 * U], COLOR.sky));
  inner.position(px(16, 10.4));
  const closed = hidden(text({fontSize: TYPE.small, text: 'a closed family', position: px(16, 8.6)}));
  const [x, y] = [px(13.4, 10.9), px(18.6, 10.9)];
  const members = [['X', x], ['Y', y]].map(([letter, point]) => {
    const node = hidden(disc(letter as string, tint(COLOR.sky)));
    node.position(point as Point);
    return node;
  });
  const loops = [
    undrawnArrow(curvedArrow([x[0] + 0.5 * U, x[1] - 0.6 * U], [x[0] + 1.6 * U, x[1] - 1.5 * U], [y[0] - 1.6 * U, y[1] - 1.5 * U], [y[0] - 0.5 * U, y[1] - 0.72 * U])),
    undrawnArrow(curvedArrow([y[0] - 0.5 * U, y[1] + 0.6 * U], [y[0] - 1.6 * U, y[1] + 1.5 * U], [x[0] + 1.6 * U, x[1] + 1.5 * U], [x[0] + 0.5 * U, x[1] + 0.72 * U])),
  ];
  const others = [px(6.6, 8.2), px(6.6, 12.2), px(25.4, 8.2), px(25.4, 12.2)].map(point => {
    const node = hidden(disc('?', COLOR.sky));
    node.position(point);
    return node;
  });
  const pass = hidden(text({text: 'Every member passes: its endings stay in the family, so in the pool.', position: px(16, 15.8)}));
  const never = hidden(text({text: 'So no member can be the first one deleted.', position: px(16, 15.8)}));
  view.add([inner, closed, ...loops, ...members, ...others, pass, never]);

  // "Could we accidentally delete a solution? Imagine a closed family hiding
  // inside our pool. Every member has a strategy that stays within that family
  // at each refill. They all pass our test. No member can be the first
  // deletion."
  yield* voice.say('sound');
  yield* all(...[...Object.values(marker), ab, retest].map(node => to(node, 0, TIME.move)));
  yield* voice.at('imagine');
  yield* all(enter(inner), enter(closed), enterEach(others, 0.06));
  yield* voice.at('every member');
  yield* all(enterEach(members, 0.1), ...loops.map(loop => drawArrow(loop, TIME.slow)));
  yield* voice.at('they all');
  yield* enter(pass);
  yield* voice.at('no member');
  yield* all(...others.map(removed), to(pass, 0), enter(never));

  // Where it stops.
  const lines = [
    ['Every pass that removes a board shortens the list.', TYPE.text, 7.4],
    ['A pass that removes nothing: a fixed point.', TYPE.large, 9.6],
    ['Is the empty board still in it?', TYPE.large, 12.4],
  ].map(([words, size, at]) => hidden(text({fontSize: size as number, text: words as string, position: px(16, at as number)})));
  view.add(lines);

  // "A pass checks the boards that remain. Every pass that removes a board
  // shortens the list. Eventually a pass removes nothing. We call that a fixed
  // point. Does it still contain the empty board?"
  yield* voice.say('stop');
  yield* all(...[pool, named, inner, closed, ...loops, ...members, ...others, never].map(node => to(node, 0, TIME.move)));
  yield* voice.at('shortens');
  // The one thing to notice here.
  note(4);
  yield* enter(lines[0]!);
  yield* voice.at('nothing');
  yield* all(to(lines[0]!, STEP_BACK), enter(lines[1]!));
  yield* voice.at('does it');
  yield* all(to(lines[1]!, STEP_BACK), enter(lines[2]!));
});
