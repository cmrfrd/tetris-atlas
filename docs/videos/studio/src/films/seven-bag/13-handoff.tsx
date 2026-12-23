// Chapter 13, "Playing the second bag": the player reaches the film's first
// landing, looks up its record (file 7), and plays the second bag in the order
// I J L O S T Z: four rows cleared, six squares left, and a landing that needs
// a record of its own or one for its reflection.
import {Node} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {RIGHT, arrow, commas, heading, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, enterEach, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {bagAbove, spend, type Chime, type PieceName} from '../../components/tetris/pieces';
import {Well, heightsOf, miniBoard} from '../../components/tetris/well';
import {CERTIFICATE, PLAY, RECORD, SECOND, SECOND_RECORD, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {screens, squares} from './parts';

/** The order the film's opening was played in. */
const OPENING: PieceName[] = ['L', 'O', 'I', 'Z', 'J', 'T', 'S'];

export default chapter(13, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[12]!.title));
  const show = screens(view);

  // The well stays through the first four lines; the screens change beside it.
  const well = new Well(7, 0.75 * U);
  well.node.position(px(3, 14.2));
  well.set(PLAY.tFirst);
  hidden(well.node);
  const tiles = bagAbove([], 6.75, 8.15);
  const bag = tiles.children();
  const bagName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'bag 2', position: px(6.75, 7.25)}));
  view.add([head, well.node, tiles, bagName]);

  // The film's first landing, and how many opening orders reach it.
  const endName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the end of bag 1', position: px(6.75, 15.0)}));
  const ours = bagAbove([], 20.4, 7.4, {order: OPENING});
  const oursName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the order we played', position: px(20.4, 8.5)}));
  const reach = hidden(new Node({}));
  reach.add(text({fontSize: TYPE.display, text: `${commas(RECORD.ours)} of ${commas(RECORD.orders)}`, position: px(20.4, 10.8)}));
  reach.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'orders of the first bag end on this board', position: px(20.4, 12.3)}));

  // "The certificate player follows these instructions. Our first landing
  // occurs in four hundred thirty seven opening orders."
  yield* voice.say('player');
  yield* show([endName, ours, oursName, reach]);
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(endName));
  yield* voice.at('first landing');
  yield* all(enter(ours), enter(oursName));
  yield* voice.at('four hundred');
  note(3);
  yield* enter(reach);

  // The lookup: the board's heights find its record.
  const heights = well.under(heightsOf(T_FIRST[6]!.after), {below: 0.65 * U});
  const lookedUp = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the board, as ten heights', position: px(6.75, 15.6)}));
  const found = hidden(plate(`its record: file ${SECOND_RECORD.file} of ${CERTIFICATE.files}`, [8.4 * U, 1.3 * U], tint(COLOR.sky)));
  found.position(px(20.4, 9.6));
  const any = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the next piece can be any of the seven', position: px(20.4, 6.5)}));

  // "When the bag refills, the player looks up the board. Its record is in
  // file number seven. The next piece can be any of the seven shapes."
  yield* voice.say('lookup');
  yield* show([lookedUp, found, any]);
  yield* voice.at('looks up');
  yield* all(enterEach(heights, 0.04), enter(lookedUp));
  yield* voice.at('file');
  yield* enter(found);
  yield* voice.at('seven shapes');
  yield* all(enter(tiles), enter(bagName), enter(any));

  // The second bag, played in the order I J L O S T Z.
  const second = PLAY.second;
  const start = squares(T_FIRST[6]!.after);
  const cleared = second.reduce((sum, step) => sum + step.clears.length, 0) * 10;
  const remain = start + 4 * second.length - cleared;
  // The narration speaks these numbers, so the data must still give them.
  if (start !== 18 || cleared !== 40 || remain !== 6) throw new Error(`squares: ${start} + ${4 * second.length} - ${cleared} = ${remain}`);
  const counts = [
    [`${start} squares at the start`, 7.6],
    [`+ ${4 * second.length} placed`, 8.8],
    [`− ${cleared} cleared`, 10.0],
  ] as const;
  const sums = counts.map(([words, y]) => hidden(text({text: words, anchor: RIGHT, position: px(24.5, y)})));
  const remains = hidden(text({fontSize: TYPE.large, text: `= ${remain} remain`, anchor: RIGHT, position: px(24.5, 11.6)}));
  /** Play move `i` of the second bag: the piece falls, its rows clear, and its tile in the bag is spent. */
  const play = (i: number, chime: Chime) => all(well.drop(second[i]!, TIME.move, chime), spend(bag[i]!, second[i]!.piece));

  // "Let's follow one. The I clears a row immediately. The next two pieces
  // clear another. Then the O, the S, and the T set up the finish."
  yield* voice.say('next');
  yield* show([...sums, remains]);
  yield* all(...heights.map(label => to(label, 0)));
  for (const [i, cue] of ['the i clears', 'next two', null, 'the o', 'the s', 'the t'].entries()) {
    if (cue) yield* voice.at(cue);
    yield* play(i, [i, -13]);
  }

  // "The last piece clears two rows at once. We started with eighteen squares,
  // added twenty eight, and cleared forty. Six remain."
  yield* voice.say('double');
  yield* play(6, 6);
  for (const [i, cue] of ['eighteen', 'added', 'cleared forty'].entries()) {
    yield* voice.at(cue);
    yield* enter(sums[i]!);
  }
  yield* voice.at('six');
  yield* enter(remains);

  // One landing of seventy-nine: it needs its own record, or one for its reflection.
  const landing = SECOND[6]!.after;
  const own = hidden(miniBoard(landing, COLOR.sky, 0.45 * U));
  own.position(px(4.5, 10.4));
  const ownName = hidden(text({fontSize: TYPE.small, text: `one of ${SECOND_RECORD.landings} boards this bag can end on`, position: px(6.75, 11.3)}));
  const toRecord = undrawnArrow(arrow(px(10.4, 9.0), px(13.2, 9.0)));
  const pair = [landing, [...landing].reverse()].map((masks, i) => {
    const board = hidden(miniBoard(masks, COLOR.sky, 0.35 * U));
    board.position(px(14.2 + i * 6.4, 10.0));
    return board;
  });
  const or = hidden(text({text: 'or', position: px(19.2, 9.0)}));
  const needs = hidden(plate('a record for one of the two', [9.6 * U, 1.3 * U], tint(COLOR.sky)));
  needs.position(px(19.6, 12.2));

  // "This is one of seventy nine possible landings from that start. Each one
  // needs a record of its own, or a record for its reflection."
  yield* voice.say('handoff');
  yield* show([own, ownName, toRecord, ...pair, or, needs]);
  yield* all(to(well.node, 0, TIME.move), to(tiles, 0, TIME.move), to(bagName, 0, TIME.move));
  yield* voice.at('seventy');
  yield* all(enter(own), enter(ownName));
  yield* voice.at('record');
  yield* drawArrow(toRecord);
  yield* all(enter(pair[0]!), enter(needs));
  yield* voice.at('reflection');
  yield* all(enter(or), enter(pair[1]!));
  yield* all(...[own, ownName].map(node => to(node, STEP_BACK)));
});
