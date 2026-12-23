// Chapter 6, "The one-bag test": the question asked of a board and a bag, on
// the position with two pieces left, then on a full bag, and what the answer
// depends on.
import {Line, Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, heading, plate, text, tint} from '../../components/base/base';
import {draw, drawArrow, enter, enterEach, hidden, note, to, undrawn, undrawnArrow} from '../../components/base/motion';
import {COLOR, FINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, standing, type PieceName} from '../../components/tetris/pieces';
import {Well} from '../../components/tetris/well';
import {PLAY} from './data';
import {CHAPTERS, chapter} from './film';
import {family} from './parts';

const SMALL = 0.5 * U;
/** The two branches of the tree: which piece comes, where its column sits, and the moves that follow. */
const BRANCHES = [
  {name: 'T' as PieceName, x: 11.5, play: PLAY.tFirst, left: 'S'},
  {name: 'S' as PieceName, x: 24.5, play: PLAY.sFirst, left: 'T'},
];

export default chapter(6, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[5]!.title));

  // The list under test.
  const {panel, members} = family(11, 9.9);
  const letter = hidden(text({fontSize: TYPE.display, fontStyle: 'italic', text: 'K', position: px(24.5, 8.6)}));
  const allowed = hidden(text({text: 'the boards a bag may end on', position: px(24.5, 10.4)}));
  view.add([head, panel, ...members, letter, allowed]);

  // "Call our proposed list of boards K. To test it, go back to the position
  // with two pieces left."
  yield* voice.say('name');
  yield* all(enter(head), enter(panel), enterEach(members, 0.04));
  yield* voice.at('k');
  note(2);
  yield* all(enter(letter), enter(allowed));

  // The position with two pieces left, and the tree under it.
  const root = new Well(5, SMALL);
  root.node.position(px(15.5, 7.4));
  root.set(PLAY.tFirst.slice(0, 5));
  hidden(root.node);
  const leftOver = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'two pieces left: T and S', anchor: LEFT, position: px(21.2, 6.2)}));
  const passes = hidden(text({fontSize: TYPE.large, text: 'This position passes.', anchor: LEFT, position: px(21.2, 6.2)}));
  const branches = BRANCHES.map(({name, x, play, left}, i) => {
    const comes = undrawnArrow(arrow(px(i === 0 ? 16.6 : 19.4, 7.9), px(i === 0 ? x + 0.9 : x - 0.9, 9.5)));
    const shape = standing(name, x, 10.9, 0.6 * U);
    // Where it could land: three ways drawn, one of them taken.
    const others = [-2.2, 2.2].map(dx => undrawn((<Line points={[px(x, 11.3), px(x + dx, 12.3)]} stroke={COLOR.ink} lineWidth={FINE} lineCap="round" />) as Line));
    const taken = undrawnArrow(arrow(px(x, 11.3), px(x, 12.5)));
    const board = new Well(5, SMALL);
    board.node.position(px(x - 2.5, 15.2));
    board.set(play.slice(0, 6));
    hidden(board.node);
    const under = [`${left} left`, 'in K?', 'in K: yes'].map(words => hidden(text({text: words, position: px(x, 16.1)})));
    return {comes, shape, others, taken, board, under, last: play[6]!};
  });
  const roles = [
    ['the opponent picks', 'both must be handled', 9.9],
    ['we pick where it lands', 'one is enough', 12.2],
  ].map(([role, rule, y]) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.small, text: role as string, anchor: LEFT, position: px(1.6, y as number)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: rule as string, anchor: LEFT, position: px(1.6, (y as number) + 0.8)}));
    return node;
  });
  const again = hidden(text({text: 'Can the rest of the bag be finished?', position: px(18, 17.2)}));
  view.add([root.node, leftOver, passes, ...roles, again, ...branches.flatMap(b => [b.comes, b.shape, ...b.others, b.taken, b.board.node, ...b.under])]);

  yield* voice.at('go back');
  yield* all(...[panel, ...members, letter, allowed].map(node => to(node, 0, TIME.move)));
  yield* all(to(root.node, 1, TIME.move), enter(leftOver));

  // "Each branch shows a choice. The opponent can choose either piece, so we
  // must handle both. For each piece, we pick where it lands. One successful
  // placement is enough."
  yield* voice.say('all');
  yield* voice.at('opponent');
  yield* sequence(0.2, ...branches.map((b, i) => all(drawArrow(b.comes), enter(b.shape))));
  yield* voice.at('both');
  yield* enter(roles[0]!);
  yield* voice.at('pick');
  yield* all(to(roles[0]!, STEP_BACK), enter(roles[1]!), ...branches.flatMap(b => [...b.others.map(line => draw(line)), drawArrow(b.taken)]));
  yield* voice.at('one successful');
  yield* all(...branches.flatMap(b => b.others.map(line => to(line, STEP_BACK))));

  // "Try a drop. Clear full rows. Discard the move if it loses. Remove the
  // piece from the bag and ask the same question with one fewer piece."
  yield* voice.say('step');
  yield* all(to(roles[1]!, STEP_BACK), ...branches.map(b => to(b.board.node, 1, TIME.move)));
  yield* voice.at('remove');
  yield* all(...branches.map(b => enter(b.under[0]!)));
  yield* voice.at('same question');
  yield* enter(again);

  // "When the bag runs out, stop before refilling it. Is this exact board in
  // our list? Here both answers are yes. Follow the answers back up, and this
  // position passes."
  yield* voice.say('leaf');
  yield* all(to(again, 0), ...branches.map(b => to(b.under[0]!, 0)));
  yield* all(...branches.map((b, i) => b.board.drop(b.last, undefined, i === 0 ? 0 : undefined)));
  yield* voice.at('exact');
  yield* all(...branches.map(b => enter(b.under[1]!)));
  yield* voice.at('yes');
  yield* all(...branches.flatMap(b => [to(b.under[1]!, 0), to(b.under[2]!, 1)]));
  yield* voice.at('back up');
  yield* all(to(leftOver, 0), enter(passes));

  // A full bag: the same test, seven deep.
  const deep = hidden(text({text: 'A full bag: the same question, seven deep.', position: px(16, 5.6)}));
  const seven = BAG.map((name, i) => {
    const x = 16 + (i - 3) * 3.7;
    const shape = standing(name, x, 8.6, 0.8 * U);
    const reply = hidden(plate('a reply', [2.6 * U, 0.95 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
    reply.position(px(x, 10.2));
    return {shape, reply};
  });
  const none = hidden(plate('none', [2.6 * U, 0.95 * U], null, {open: true, fontSize: TYPE.small}));
  none.position(px(16 + 1 * 3.7, 10.2));
  const fails = hidden(text({text: 'One piece with no reply, and the position fails.', position: px(16, 13)}));
  const keeps = hidden(text({text: 'Otherwise it passes, and we keep one good reply for each piece.', position: px(16, 13)}));
  view.add([deep, ...seven.flatMap(entry => [entry.shape, entry.reply]), none, fails, keeps]);

  // "With a full bag, repeat that logic seven levels deep. If even one
  // possible piece has no good reply, the position fails. Otherwise, save a
  // good reply for each piece."
  yield* voice.say('recursion');
  yield* all(...[root.node, passes, ...roles, ...branches.flatMap(b => [b.comes, b.shape, ...b.others, b.taken, b.board.node, b.under[2]!])].map(node => to(node, 0, TIME.move)));
  yield* all(enter(deep), enterEach(seven.map(entry => entry.shape), 0.06));
  yield* voice.at('even one');
  yield* all(enterEach(seven.filter((_, i) => i !== 4).map(entry => entry.reply), 0.04), enter(none));
  yield* voice.at('fails');
  yield* enter(fails);
  yield* voice.at('otherwise');
  yield* all(to(none, 0), to(seven[4]!.reply, 1), to(fails, 0), enter(keeps));

  // What the answer depends on.
  const board = new Well(5, 0.6 * U);
  board.node.position(px(4, 11.4));
  board.set(PLAY.tFirst.slice(0, 5));
  hidden(board.node);
  const theBoard = hidden(text({text: 'the board', position: px(7, 12.4)}));
  const leftPieces = (['T', 'S'] as const).map((name, i) => standing(name, 17 + i * 3.2, 10.6, 0.7 * U));
  const thePieces = hidden(text({text: 'the pieces left', position: px(18.6, 12.4)}));
  const sets = hidden(new Node({}));
  // Every set of pieces left but the empty one: 2^7 - 1.
  sets.add(text({fontSize: TYPE.display, text: `${2 ** BAG.length - 1}`, position: px(26.6, 9.6)}));
  sets.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'possible sets of pieces left', position: px(26.6, 11.2)}));
  const once = hidden(text({fontSize: TYPE.large, text: 'The same board with the same pieces left: one answer.', position: px(16, 15.6)}));
  const asks = hidden(text({text: 'What does the answer depend on?', position: px(16, 5.6)}));
  view.add([asks, board.node, theBoard, ...leftPieces, thePieces, sets, once]);

  // "Do we need a separate answer for each of the five thousand forty orders?
  // No, the answer depends only on the board and on which pieces are left.
  // There are only one hundred twenty seven possible sets of pieces left. When
  // two orders reach the same board with the same pieces left, we answer once."
  yield* voice.say('states');
  yield* all(...[deep, keeps, ...seven.flatMap(entry => [entry.shape, entry.reply])].map(node => to(node, 0, TIME.move)));
  yield* enter(asks);
  yield* voice.at('board');
  yield* all(to(board.node, 1, TIME.move), enter(theBoard));
  yield* voice.at('which pieces');
  yield* all(enterEach(leftPieces, 0.1), enter(thePieces));
  yield* voice.at('one hundred');
  note(4);
  yield* enter(sets);
  yield* voice.at('answer once');
  yield* all(to(sets, STEP_BACK), enter(once));
});
