// Chapter 3, "One decision at a time": the 5,040 orders of a bag, why they
// cannot be solved one by one, and what a strategy that decides as it plays
// looks like.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, heading, text} from '../../components/base/base';
import {draw, drawArrow, enter, enterEach, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {orderTree} from '../../components/tetris/order-tree';
import {bagRow, piece, type PieceName} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import {Well} from '../../components/tetris/well';
import {PLAY} from './data';
import {CHAPTERS, chapter} from './film';

/** A plan made up for the example: the same first piece, put somewhere else. */
const OTHER: Step = {piece: 'L', cells: [[0, 0], [1, 0], [2, 0], [2, 1]], clears: []};

/** An order of the bag as a row of small tiles, centred on `x`. The row is returned as its tiles, each hidden. */
function order(pieces: string, x: number, y: number): {row: Node; tiles: Node[]} {
  const row = bagRow([], undefined, {size: 0.8 * U, pitch: 0.95 * U, order: [...pieces] as PieceName[]});
  row.position(px(x, y));
  const tiles = row.children();
  tiles.forEach(tile => tile.opacity(0));
  return {row, tiles};
}

export default chapter(3, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[2]!.title));
  const tree = orderTree();
  view.add([head, ...tree.nodes]);

  // "The opponent has seven choices for the first piece, six for the second,
  // down to one for the last. Multiply those numbers together. There are five
  // thousand forty possible orders."
  yield* voice.say('orders');
  yield* all(enter(head), enter(tree.bag), enter(tree.counts));
  yield* voice.at('seven');
  yield* tree.grow(0);
  yield* voice.at('six');
  yield* tree.grow(1);
  yield* voice.at('down');
  yield* sequence(0.3, ...[2, 3, 4, 5, 6].map(depth => all(tree.grow(depth))));
  yield* voice.at('five thousand');
  yield* all(...tree.tallies.slice(0, -1).map(tally => to(tally, STEP_BACK)));

  // Two plans that agree on the first piece and not on where it goes.
  const plans = [
    {x: 8, pieces: 'LOIZJTS', step: PLAY.tFirst[0]!, column: 'column 5'},
    {x: 24, pieces: 'LIOZJTS', step: OTHER, column: 'column 0'},
  ].map(plan => {
    const well = new Well(5, 0.9 * U);
    well.node.position(px(plan.x - 4.5, 13.6));
    const wall = undrawn(well.wall);
    const {row, tiles} = order(plan.pieces, plan.x, 6.4);
    const where = hidden(text({text: plan.column, position: px(plan.x, 14.6)}));
    return {...plan, well, wall, row, tiles, where};
  });
  const made = hidden(text({fill: COLOR.second, text: 'Two plans, made up for the example.', anchor: LEFT, position: px(3, 3.9)}));
  const unknown = hidden(text({fontSize: TYPE.display, text: '?', position: px(16, 10.6)}));
  const unseen = hidden(text({text: 'The second piece has not arrived yet.', position: px(16, 16.2)}));
  view.add([made, ...plans.flatMap(plan => [plan.well.node, plan.row, plan.where]), unknown, unseen]);

  // "Could we solve each order separately? Consider these two plans. Both
  // start with the L piece. The plans put it in different places."
  yield* voice.say('trap');
  yield* all(...tree.nodes.map(node => to(node, 0, TIME.move)));
  yield* voice.at('consider');
  yield* all(enter(made), ...plans.flatMap(plan => [draw(plan.wall), enterEach(plan.tiles, 0.04)]));
  yield* voice.at('both');
  yield* all(...plans.flatMap(plan => plan.tiles.slice(1).map(tile => to(tile, STEP_BACK))));
  yield* voice.at('different');
  yield* all(...plans.map((plan, i) => plan.well.place(plan.step, undefined, i === 0 ? 3 : undefined)));
  yield* all(...plans.map(plan => enter(plan.where)));

  // "To choose between these plans, we'd have to see the second piece before
  // it arrives."
  yield* voice.say('future');
  yield* voice.at('second');
  note(4);
  yield* all(...plans.flatMap(plan => [to(plan.tiles[0]!, STEP_BACK), to(plan.tiles[1]!, 1), to(plan.where, STEP_BACK)]), enter(unknown), enter(unseen));

  // One reply to the first piece; the paths part only when the pieces do.
  const first = hidden(piece('L', {cell: 0.8 * U}));
  first.position(px(3, 10.2));
  const reply = new Well(5, 0.7 * U);
  reply.node.position(px(8.4, 11.4));
  reply.set([PLAY.tFirst[0]!]);
  hidden(reply.node);
  const into = undrawnArrow(arrow(px(6, 9.6), px(7.9, 9.6)));
  const one = hidden(text({fill: COLOR.second, text: 'one reply', position: px(11.9, 12.4)}));
  const forks = (['O', 'I'] as const).map((name, i) => {
    const y = i === 0 ? 7.2 : 12;
    const next = hidden(piece(name, {cell: 0.8 * U}));
    next.position(px(20.4, y + 0.8));
    const way = undrawnArrow(arrow(px(16, 9.6 + (i === 0 ? -0.5 : 0.5)), px(19.7, y + (name === 'O' ? 0 : 0.4))));
    const words = hidden(text({text: `if ${name} comes next`, anchor: LEFT, position: px(24.2, y + (name === 'O' ? 0 : 0.4))}));
    return {next, way, words};
  });
  const same = hidden(text({fontSize: TYPE.large, text: 'The same pieces so far, the same reply.', position: px(16, 15.6)}));
  view.add([first, reply.node, into, one, ...forks.flatMap(fork => [fork.way, fork.next, fork.words]), same]);

  // "Our strategy gives the same reply to the same opening. The paths split
  // only when the pieces differ. That's what online means here. We decide as
  // we play."
  yield* voice.say('online');
  yield* all(...[made, unknown, unseen, ...plans.flatMap(plan => [plan.well.node, ...plan.tiles, plan.where])].map(node => to(node, 0, TIME.move)));
  yield* all(enter(first), drawArrow(into), enter(reply.node), enter(one));
  yield* voice.at('split');
  yield* sequence(0.25, ...forks.map((fork, i) => all(drawArrow(fork.way), enter(fork.next), enter(fork.words))));
  yield* voice.at('online');
  yield* enter(same);
});
