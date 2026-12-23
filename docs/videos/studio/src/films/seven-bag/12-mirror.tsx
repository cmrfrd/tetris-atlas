// Chapter 12, "Mirror pairs": a board and its reflection play the same game
// with L and J, and S and Z, trading places, so one record serves both. The
// 664 boards that are their own reflection get a record each; the rest pair
// up. The certificate is the board list and the saved instructions.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {RIGHT, box, commas, heading, plate, text, tint} from '../../components/base/base';
import {draw, enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {type PieceName} from '../../components/tetris/pieces';
import {type Step} from '../../components/tetris/replay';
import {Well, miniBoard} from '../../components/tetris/well';
import {CERTIFICATE, PLAY, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {EMPTY, bagAbove, glyph, mirrorLine, screens, smallWell} from './parts';

/** What each piece becomes in the mirror. */
const MIRROR: Record<PieceName, PieceName> = {I: 'I', O: 'O', T: 'T', L: 'J', J: 'L', S: 'Z', Z: 'S'};

/** A move reflected from left to right: the mirror piece, landing on the mirror cells. */
const reflect = (step: Step): Step => ({piece: MIRROR[step.piece], cells: step.cells.map(([col, row]) => [9 - col, row]), clears: step.clears});

export default chapter(12, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[11]!.title));
  const show = screens(view);
  view.add(head);

  // A board, its reflection, and one drop on each side.
  const cell = 0.6 * U;
  const left = new Well(7, cell);
  left.node.position(px(6.5, 13.2));
  left.set(PLAY.tFirst);
  const right = new Well(7, cell);
  right.node.position(px(19.5, 13.2));
  right.set(PLAY.tFirst.map(reflect));
  hidden(left.node);
  hidden(right.node);
  const line = mirrorLine(7.6, 13.8);
  const aBoard = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a board', position: px(9.5, 14.2)}));
  const itsReflection = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'its reflection', position: px(22.5, 14.2)}));
  const drop = PLAY.second[0]!;

  // "Reflect the board from left to right. A drop down the left wall becomes
  // a drop down the right wall. A full row clears on both sides."
  yield* voice.say('flip');
  yield* show([left.node, right.node, line, aBoard, itsReflection]);
  yield* all(enter(head), enter(left.node), enter(aBoard));
  yield* voice.at('reflect');
  yield* all(draw(line, TIME.quick), enter(right.node), enter(itsReflection));
  yield* voice.at('left wall');
  yield* all(left.place(drop, undefined, 3), right.place(reflect(drop)));
  yield* voice.at('clears');
  yield* all(left.clear(), right.clear());

  // The pieces trade places; so do the remaining bag and the replies.
  const swapLine = mirrorLine(5.2, 13.4);
  const pair = (a: PieceName, y: number) => [glyph(a, [10.5, y], 0.55 * U), glyph(MIRROR[a], [21.5, y], 0.55 * U)];
  const [lPair, sPair] = [pair('L', 6.2), pair('S', 8.0)];
  /** The pieces left, as a row of their tiles. */
  const bagOf = (names: PieceName[], x: number) => bagAbove([], x, 9.9, {order: names});
  const example: PieceName[] = ['L', 'S', 'I'];
  const bags = [bagOf(example, 10.5), bagOf(example.map(name => MIRROR[name]), 21.5)];
  const bagName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the pieces left', anchor: RIGHT, position: px(8.8, 9.9)}));
  const replies = [smallWell([PLAY.firsts[2]!], 8.25, 13.0), smallWell([reflect(PLAY.firsts[2]!)], 19.25, 13.0)];
  const serves = hidden(text({text: 'One record now serves both boards.', position: px(16, 14.6)}));

  // "The L and the J trade places in the mirror. So do the S and the Z.
  // Reflect the remaining bag. Then reflect each reply. One
  // record now serves both boards."
  yield* voice.say('swap');
  yield* show([swapLine, ...lPair, ...sPair, ...bags, bagName, ...replies, serves]);
  yield* draw(swapLine, TIME.quick);
  yield* voice.at('the l and');
  yield* enterEach(lPair, 0.3);
  yield* voice.at('so do');
  yield* enterEach(sPair, 0.3);
  yield* voice.at('remaining bag');
  yield* all(enterEach(bags, 0.3), enter(bagName));
  yield* voice.at('each reply');
  yield* enterEach(replies, 0.3);
  yield* voice.at('one record');
  yield* enter(serves);

  // Records: one for each board that is its own reflection, one for each pair.
  const {family: boards, records, self_mirror: selfMirror} = CERTIFICATE;
  if (selfMirror + (boards - selfMirror) / 2 !== records) throw new Error('the records do not add up');
  const self = hidden(new Node({}));
  self.add(text({fontSize: TYPE.display, text: commas(selfMirror), position: px(16, 6.2)}));
  self.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'boards are their own reflection', position: px(16, 7.7)}));
  const lone = hidden(miniBoard(EMPTY, COLOR.sky, 0.35 * U));
  lone.position(px(6.25, 11.2));
  const loneName = hidden(text({fontSize: TYPE.small, text: 'its own reflection: one record', position: px(8, 12.0)}));
  const ending = T_FIRST[6]!.after;
  const twins = [ending, [...ending].reverse()].map((masks, i) => {
    const board = hidden(miniBoard(masks, COLOR.sky, 0.35 * U));
    board.position(px(17.8 + i * 4.6, 11.2));
    return board;
  });
  const pairName = hidden(text({fontSize: TYPE.small, text: 'a pair: one record', position: px(21.85, 12.0)}));
  const sum = hidden(text({text: `${commas(selfMirror)} + (${commas(boards)} − ${commas(selfMirror)}) ÷ 2 = ${commas(records)} records`, position: px(16, 14.2)}));

  // "Six hundred sixty four boards are their own reflection. Give each of
  // those a record. Group the rest into pairs, with one record per pair."
  yield* voice.say('pairs');
  yield* show([self, lone, loneName, ...twins, pairName, sum]);
  note(0);
  yield* enter(self);
  yield* voice.at('each of those');
  yield* all(enter(lone), enter(loneName));
  yield* voice.at('pairs');
  yield* all(enterEach(twins, 0.2), enter(pairName));
  yield* voice.at('one record per pair');
  yield* enter(sum);

  // The certificate: the records in forty-seven files, with the board list.
  const total = hidden(new Node({}));
  total.add(text({fontSize: TYPE.display, text: commas(records), position: px(16, 5.9)}));
  total.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'records', position: px(16, 7.3)}));
  const files = Array.from({length: CERTIFICATE.files}, (_, i) => {
    const file = hidden(box([0.9 * U, 0.7 * U], tint(COLOR.sky)));
    file.position(px(16 + ((i % 16) - 7.5) * 1.1, 8.9 + Math.floor(i / 16) * 0.95));
    return file;
  });
  const filesName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: `${CERTIFICATE.files} files`, position: px(16, 12.0)}));
  const certificate = hidden(plate('certificate = the board list + the saved instructions', [17 * U, 1.3 * U], tint(COLOR.lilac)));
  certificate.position(px(16, 13.8));
  const anyone = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'anyone can check it without repeating the search', position: px(16, 15.3)}));

  // "That leaves just over two million records in forty seven files. The board
  // list and the saved instructions form a certificate, evidence anyone can
  // check without repeating the search."
  yield* voice.say('files');
  yield* show([total, ...files, filesName, certificate, anyone]);
  yield* voice.at('two million');
  note(0);
  yield* enter(total);
  yield* voice.at('forty seven');
  yield* sequence(0.025, ...files.map(file => to(file, 1, TIME.quick)));
  yield* enter(filesName);
  yield* voice.at('certificate');
  yield* enter(certificate);
  yield* voice.at('anyone');
  yield* enter(anyone);
});
