// Chapter 11, "Recording the replies": with the list fixed, the winning moves
// are found again and saved. A record holds one bag's replies from one board;
// each reply is a byte, four bits for the rotation and four for the column;
// two orders that meet share what follows; and the opening record's size.
//
// The boards, replies, byte and rotations are the certificate's own, read by
// src/films/seven-bag/tools/check.py.
import {Node, Txt} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, box, commas, heading, mono, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, enterEach, hidden, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {BAG, PIECE_COLOR, bagTile, block} from '../../components/tetris/pieces';
import {Well, miniBoard} from '../../components/tetris/well';
import {PLAY, RECORD, SAMPLES, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {bagAbove, family, glyph, pieceArrow, screens, smallWell} from './parts';

export default chapter(11, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[10]!.title));
  const show = screens(view);
  view.add(head);

  // The list is fixed; the moves that reach it are found again and saved.
  const {panel, members} = family(9.6, 9.9);
  const listName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the list: where each bag must finish', position: px(9.6, 4.5)}));
  const fixed = hidden(plate('fixed', [2.6 * U, 1 * U], COLOR.sky, {fontSize: TYPE.small}));
  fixed.position(px(15.9, 5.2));
  const cards = hidden(new Node({position: px(24.4, 9.6)}));
  for (const offset of [0.5, 0.25]) {
    const card = box([6.4 * U, 3 * U], tint(COLOR.sky));
    card.position([offset * U, -offset * U]);
    cards.add(card);
  }
  const front = hidden(plate('saved replies', [6.4 * U, 3 * U], tint(COLOR.sky)));
  cards.add(front);
  const unsaved = hidden(plate('the moves?', [6.4 * U, 3 * U], null, {open: true}));
  unsaved.position(px(24.4, 9.6));
  const again = undrawnArrow(arrow(px(17.6, 9.9), px(20.6, 9.9)));
  const everyReply = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'searched again, every winning reply kept', position: px(24.4, 12.4)}));

  // "The list tells us where to finish. We need the moves that get us there.
  // We fixed the list in place and generated the winning moves again, saving
  // each reply."
  yield* voice.say('list');
  yield* show([panel, ...members, listName, fixed, unsaved, again, cards, everyReply]);
  yield* all(enter(head), enter(panel), enterEach(members, 0.04), enter(listName));
  yield* voice.at('moves');
  yield* enter(unsaved);
  yield* voice.at('fixed');
  yield* enter(fixed);
  yield* voice.at('generated');
  yield* drawArrow(again);
  yield* all(to(unsaved, 0), to(cards, 1), to(front, 1), enter(everyReply));

  // One record: the replies for one bag from one board. The first level of the opening record.
  const start = smallWell([], 13.75, 6.6);
  const startName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the empty board', anchor: LEFT, position: px(18.8, 5.7)}));
  const xs = BAG.map((_, i) => 16 + (i - 3) * 3.8);
  const branches = xs.map(x => undrawnArrow(arrow(px(16, 7.0), px(x, 9.0))));
  const seen = BAG.map((name, i) => {
    const tile = hidden(bagTile(name, {size: 0.8 * U}));
    tile.position(px(xs[i]!, 9.7));
    return tile;
  });
  const replies = PLAY.firsts.map((step, i) => {
    const well = new Well(4, 0.3 * U);
    well.set([step]);
    well.node.position(px(xs[i]! - 1.5, 12.0));
    return hidden(well.node);
  });
  const oneRecord = hidden(text({text: 'One record: the replies for one bag, from one starting board.', position: px(16, 13.6)}));
  const picks = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'The piece we see picks the branch.', position: px(16, 14.6)}));
  const branchOf = (i: number) => [branches[i]!, seen[i]!, replies[i]!];

  // "A record holds the instructions for one bag from one starting board.
  // From empty, seven branches give seven replies. The piece we see tells us
  // which branch to follow."
  yield* voice.say('record');
  yield* show([start, startName, ...branches, ...seen, ...replies, oneRecord, picks]);
  yield* all(enter(start), enter(startName));
  yield* voice.at('instructions');
  yield* enter(oneRecord);
  yield* voice.at('seven branches');
  yield* sequence(0.08, ...BAG.map((_, i) => all(drawArrow(branches[i]!, TIME.quick), enter(seen[i]!))));
  yield* voice.at('seven replies');
  yield* enterEach(replies, 0.06);
  yield* voice.at('piece we see');
  const L = BAG.indexOf('L');
  yield* all(...BAG.flatMap((_, i) => (i === L ? [] : branchOf(i).map(node => to(node, STEP_BACK)))), to(oneRecord, STEP_BACK), enter(picks));

  // A reply is a byte: four bits for the rotation, four for the column.
  const fork = new Well(7, 0.8 * U);
  fork.node.position(px(2.6, 14.6));
  fork.set(PLAY.tFirst.slice(0, 5));
  hidden(fork.node);
  const forkName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'our fork: T and S left', position: px(6.6, 8.3)}));
  const columns = fork.under([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], {size: TYPE.fine, below: 0.75 * U, fill: Array.from({length: 10}, (_, col) => (col === 2 ? COLOR.ink : COLOR.second))});
  const tPiece = glyph('T', [13.7, 6.0], 0.5 * U);
  const toBits = undrawnArrow(arrow(px(15.2, 6.0), px(16.4, 6.0)));
  const reply = T_FIRST[5]!;
  const bits = [...reply.byte.toString(2).padStart(8, '0')];
  const bitX = (i: number) => (i < 4 ? 17.2 + i : 19.6 + i);
  const digits = bits.map((bit, i) => hidden((<Txt {...mono} fontSize={1.1 * U} text={bit} position={px(bitX(i), 6.0)} />) as Txt));
  const weights = bits.map((_, i) => hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `${8 >> i % 4}`, position: px(bitX(i), 4.8)})));
  const groupX = [(bitX(0) + bitX(3)) / 2, (bitX(4) + bitX(7)) / 2];
  const aBit = hidden(text({fontSize: TYPE.small, text: 'each digit: one bit', position: px((groupX[0]! + groupX[1]!) / 2, 7.3)}));
  const aByte = hidden(text({fontSize: TYPE.small, text: 'eight bits: one byte', position: px((groupX[0]! + groupX[1]!) / 2, 7.3)}));
  const rotationName = hidden(text({fontSize: TYPE.small, text: 'rotation', position: px(groupX[0]!, 7.3)}));
  const columnName = hidden(text({fontSize: TYPE.small, text: 'column', position: px(groupX[1]!, 7.3)}));
  const rank = reply.byte >> 4;
  const column = reply.byte & 15;
  const sum = hidden(text({fontSize: TYPE.large, text: '2 + 1 = 3', position: px(groupX[0]!, 8.7)}));
  const columnIs = hidden(text({fontSize: TYPE.large, text: `${column}`, position: px(groupX[1]!, 8.7)}));
  if (rank !== 3 || column !== 2) throw new Error(`the fork's T reply is rotation ${rank}, column ${column}; the narration says 3 and 2`);
  const turns = PLAY.tRotations.map((cells, i) => {
    const node = hidden(new Node({}));
    const shape = block(cells, PIECE_COLOR.T, {cell: 0.42 * U});
    const width = (Math.max(...cells.map(([c]) => c)) + 1) * 0.42 * U;
    shape.position([px(14.6 + i * 2.6, 11.4)[0] - width / 2, px(0, 11.4)[1]]);
    node.add(shape);
    node.add(text({fontSize: TYPE.small, text: `${i}`, position: px(14.6 + i * 2.6, 12.2)}));
    return node;
  });
  const chosen = hidden(box([2.3 * U, 2.9 * U], null));
  chosen.position(px(14.6 + rank * 2.6, 11.1));

  // "At our fork, the move for the T is eight digits, each zero or one.
  // Each digit is a bit. Eight bits make a byte. The first four select a
  // rotation. The last four give the column."
  yield* voice.say('byte');
  yield* show([fork.node, forkName, tPiece, toBits, ...digits, ...weights, aBit, aByte, rotationName, columnName, sum, columnIs, ...turns, chosen]);
  yield* all(to(fork.node, 1, TIME.move), enter(forkName));
  yield* voice.at('the move for');
  yield* enter(tPiece);
  yield* voice.at('eight digits');
  yield* drawArrow(toBits, TIME.quick);
  yield* sequence(0.06, ...digits.map((digit, i) => all(to(digit, 1))));
  yield* voice.at('bit');
  yield* enter(aBit);
  yield* voice.at('byte');
  yield* all(to(aBit, 0), enter(aByte));
  yield* voice.at('first four');
  yield* all(to(aByte, 0), enter(rotationName), ...digits.slice(4).map(digit => to(digit, STEP_BACK)));
  yield* voice.at('last four');
  yield* all(enter(columnName), ...digits.slice(4).map(digit => to(digit, 1)));

  // "The ones in the first group stand for two and one. They add to three.
  // Count rotations from zero and we get this shape. The second group gives
  // column two. Drop it and the row clears."
  yield* voice.say('decode');
  yield* all(...weights.slice(0, 4).map(weight => to(weight, 1)), ...digits.slice(4).map(digit => to(digit, STEP_BACK)), to(columnName, STEP_BACK));
  yield* voice.at('add');
  yield* enter(sum);
  yield* voice.at('count');
  yield* enterEach(turns, 0.12);
  yield* voice.at('this shape');
  yield* all(enter(chosen), ...turns.filter((_, i) => i !== rank).map(turn => to(turn, STEP_BACK)));
  yield* voice.at('second group');
  yield* all(...digits.slice(4).map(digit => to(digit, 1)), ...weights.slice(4).map(weight => to(weight, 1)), to(columnName, 1), enter(columnIs), enterEach(columns, 0.02));
  yield* voice.at('drop');
  yield* all(to(tPiece, STEP_BACK), fork.drop(PLAY.tFirst[5]!, undefined, [5, -11, -1]));

  // Two orders that meet: what follows is stored once.
  const [ij, ji] = [PLAY.ij, PLAY.ji];
  const empty = smallWell([], 3.25, 10);
  const emptyBag = bagAbove([], 5.5, 7.4);
  const iFirst = smallWell([ij[0]!], 12.5, 7.4);
  const jFirst = smallWell([ji[0]!], 12.5, 12.6);
  const met = smallWell(ij, 21.75, 10);
  const metBag = bagAbove(['I', 'J'], 24, 7.4);
  const iWay = [pieceArrow([8.1, 9.0], [12.2, 6.6], 'I', true, 0.7), pieceArrow([17.3, 6.6], [21.4, 9.0], 'J', true)];
  const jWay = [pieceArrow([8.1, 9.6], [12.2, 11.7], 'J', false), pieceArrow([17.3, 11.7], [21.4, 9.6], 'I', false, 0.3)];
  const sameBoard = hidden(text({fontSize: TYPE.small, text: 'the same board, the same pieces left', position: px(24.9, 11.3)}));
  const storedOnce = hidden(plate('the replies from here are stored once', [10.4 * U, 1.2 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
  storedOnce.position(px(24, 13.7));

  // "The I and the J can arrive in either order. These two
  // paths reach exactly the same board with the same pieces left. We store
  // the remaining replies once."
  yield* voice.say('share');
  yield* show([empty, emptyBag, iFirst, jFirst, met, metBag, ...iWay.flatMap(w => [w.way, w.piece]), ...jWay.flatMap(w => [w.way, w.piece]), sameBoard, storedOnce]);
  yield* all(enter(empty), enter(emptyBag));
  yield* voice.at('either order');
  yield* all(drawArrow(iWay[0]!.way, TIME.quick), enter(iWay[0]!.piece), drawArrow(jWay[0]!.way, TIME.quick), enter(jWay[0]!.piece));
  yield* all(enter(iFirst), enter(jFirst));
  yield* voice.at('two paths');
  yield* all(drawArrow(iWay[1]!.way, TIME.quick), enter(iWay[1]!.piece), drawArrow(jWay[1]!.way, TIME.quick), enter(jWay[1]!.piece));
  yield* voice.at('exactly');
  yield* all(enter(met), enter(metBag), enter(sameBoard));
  yield* voice.at('remaining replies');
  yield* enter(storedOnce);

  // The size of the opening record.
  const figure = (big: string, small: string, x: number) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.display, text: big, position: px(x, 7.2)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: small, position: px(x, 8.8)}));
    return node;
  };
  const orders = figure(commas(RECORD.orders), 'orders of the first bag', 7);
  const moves = figure(commas(RECORD.moves), 'stored moves', 16);
  const ends = figure(commas(RECORD.landings), 'distinct boards at the end', 25);
  const some = SAMPLES.slice(0, 8).map((masks, i) => {
    const board = hidden(miniBoard(masks, COLOR.sky, 0.3 * U));
    board.position(px(16 + (i - 3.5) * 3.5 - 1.5, 13.2));
    return board;
  });
  const eight = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `eight of the ${RECORD.landings}`, position: px(16, 14.2)}));

  // "So the opening covers all five thousand forty orders with just over four
  // thousand stored moves. Those paths finish on five hundred two distinct
  // boards."
  yield* voice.say('size');
  yield* show([orders, moves, ends, ...some, eight]);
  yield* voice.at('five thousand');
  yield* enter(orders);
  yield* voice.at('four thousand');
  yield* enter(moves);
  yield* voice.at('five hundred');
  yield* enter(ends);
  yield* all(enterEach(some, 0.06), enter(eight));
});
