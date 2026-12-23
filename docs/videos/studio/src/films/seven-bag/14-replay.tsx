// Chapter 14, "Checking the certificate": what a missing record would break,
// the two checks (replay every branch; every board on the list has a record),
// the two independent replays and their matching running numbers, the
// deliberately broken inputs, and how many combinations the records cover.
import {Circle, Line, Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, arrow, commas, disc, heading, plate, text, tint} from '../../components/base/base';
import {drawArrow, enter, enterEach, hidden, note, to, undrawnArrow} from '../../components/base/motion';
import {COLOR, DASH, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {miniBoard} from '../../components/tetris/well';
import {CERTIFICATE, CHECKS, EVIDENCE, RECORD, SECOND, T_FIRST} from './data';
import {CHAPTERS, chapter} from './film';
import {screens, title} from './parts';

/** A check mark, centred on a point in units. It starts hidden. */
function tick(x: number, y: number): Node {
  const s = 0.22 * U;
  const [cx, cy] = px(x, y);
  return hidden(
    (
      <Line points={[[cx - s, cy], [cx - 0.3 * s, cy + 0.75 * s], [cx + 1.1 * s, cy - 0.9 * s]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" lineJoin="round" />
    ) as Line,
  );
}

export default chapter(14, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[13]!.title));
  const show = screens(view);
  view.add(head);
  const start = T_FIRST[6]!.after;
  const landing = SECOND[6]!.after;

  // What a missing record would do.
  const suppose = title('Suppose one record were missing.');
  const from = hidden(miniBoard(start, COLOR.sky, 0.4 * U));
  from.position(px(3.5, 9.6));
  const fromName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a starting board', position: px(5.5, 10.4)}));
  const played = undrawnArrow(arrow(px(8.1, 8.4), px(11.4, 8.4)));
  const to2 = hidden(miniBoard(landing, COLOR.sky, 0.4 * U));
  to2.position(px(12, 9.6));
  const toName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'a legal, safe landing', position: px(14, 10.4)}));
  const next = undrawnArrow(arrow(px(16.6, 8.4), px(19.9, 8.4)));
  const missing = hidden(disc('?', COLOR.sky));
  // Not yet there: a dashed outline, as for a board that was removed.
  (missing.children()[0] as Circle).lineDash(DASH);
  missing.position(px(21.2, 8.4));
  const missingName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'no record for the next bag', position: px(21.2, 10.4)}));
  const stuck = hidden(text({text: 'A safe last move still needs instructions for the next bag.', position: px(16, 13.0)}));

  // "Suppose every stored move is legal, but we forgot the record for one
  // landing. The player could get there and have no instructions for the
  // next bag."
  yield* voice.say('danger');
  yield* show([suppose, from, fromName, played, to2, toName, next, missing, missingName, stuck]);
  yield* all(enter(head), enter(suppose), enter(from), enter(fromName));
  yield* voice.at('legal');
  yield* drawArrow(played);
  yield* all(enter(to2), enter(toName));
  yield* voice.at('forgot');
  yield* drawArrow(next);
  yield* all(enter(missing), enter(missingName));
  yield* voice.at('no instructions');
  yield* enter(stuck);

  // The first check: replay every branch.
  const firstCheck = title('First check: replay every branch of every record.');
  const asks = [
    'Every piece that can come has a legal reply.',
    'Every drop survives once its rows are cleared.',
    'The seventh move lands on a board in the list.',
  ];
  const rows = asks.map((words, i) => ({mark: tick(6, 7 + i * 1.8), words: hidden(text({fontSize: TYPE.large, text: words, anchor: LEFT, position: px(7.2, 7 + i * 1.8)}))}));

  // "First, replay every branch. Does every available piece have a legal
  // reply? Does each drop survive after clearing? Does the seventh move land
  // in the list?"
  yield* voice.say('local');
  yield* show([firstCheck, ...rows.flatMap(row => [row.mark, row.words])]);
  yield* enter(firstCheck);
  for (const [i, cue] of ['every available', 'each drop', 'seventh'].entries()) {
    yield* voice.at(cue);
    yield* all(enter(rows[i]!.words), to(rows[i]!.mark, 1));
  }

  // The second check: every board on the list has a record.
  const secondCheck = title('Second check: every board on the list has a record.');
  const figure = (big: string, small: string, y: number) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.display, text: big, position: px(8.6, y)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: small, position: px(8.6, y + 1.5)}));
    return node;
  };
  const patterns = figure(commas(CHECKS.patterns), 'patterns of ten heights examined', 6.8);
  const listed = figure(commas(CERTIFICATE.family), 'boards on the list', 11.0);
  const pair = [start, [...start].reverse()].map((masks, i) => {
    const board = hidden(miniBoard(masks, COLOR.sky, 0.4 * U));
    board.position(px(16.4 + i * 6.6, 10.2));
    return board;
  });
  const or = hidden(text({text: 'or', position: px(21.6, 9.0)}));
  const either = hidden(text({fontSize: TYPE.small, text: 'a record for the board or its mirror image', position: px(21.6, 11.2)}));
  const empty = hidden(plate('the empty board is on the list', [9.6 * U, 1.3 * U], tint(COLOR.sky)));
  empty.position(px(21.6, 13.6));

  // "Second, check coverage. The program examines every possible sequence of
  // ten heights. For each board on the list, it must find a record for that
  // board or its mirror image. It also checks that the empty board is
  // included."
  yield* voice.say('global');
  yield* show([secondCheck, patterns, listed, ...pair, or, either, empty]);
  yield* enter(secondCheck);
  yield* voice.at('every possible');
  yield* enter(patterns);
  yield* voice.at('on the list');
  yield* all(to(patterns, STEP_BACK), enter(listed));
  yield* voice.at('find');
  yield* all(enter(pair[0]!), enter(either));
  yield* voice.at('mirror');
  yield* all(enter(or), enter(pair[1]!));
  yield* voice.at('empty board');
  yield* enter(empty);

  // Two programs, replaying independently.
  const twoPrograms = title('Two programs replayed every record independently.');
  const column = (name: string, what: string, x: number) => {
    const node = hidden(new Node({}));
    node.add(plate(name, [10 * U, 1.4 * U], tint(COLOR.sky)));
    node.children()[0]!.position(px(x, 7.2));
    node.add(text({fontSize: TYPE.small, text: what, position: px(x, 8.8)}));
    return node;
  };
  const rust = column('Rust: our game engine', 'played every stored move and its reflection', 9.4);
  const bend = column('Bend: a second program', 'read the files; dropped and cleared by its own rules', 22.6);
  const replayed = hidden(new Node({}));
  replayed.add(text({fontSize: TYPE.display, text: commas(CHECKS.moves), position: px(16, 12.2)}));
  replayed.add(text({fontSize: TYPE.small, fill: COLOR.second, text: `moves replayed by each program, over ${CERTIFICATE.files} files`, position: px(16, 13.7)}));

  // "Two programs checked the moves independently. Our game engine, written in
  // Rust, played every stored move and its reflection. A second program,
  // written in Bend, read the files and played the moves using its own rules
  // for dropping and clearing."
  yield* voice.say('checks');
  yield* show([twoPrograms, rust, bend, replayed]);
  yield* enter(twoPrograms);
  yield* voice.at('rust');
  yield* enter(rust);
  yield* voice.at('second program');
  yield* enter(bend);
  yield* voice.at('its own rules');
  note(5);
  yield* enter(replayed);

  // The running numbers agree, file by file.
  const running = title('After every move, each program updates a running number.');
  const inputs = ['the board', 'the pieces left', 'the rows cleared'].map((words, i) => {
    const node = hidden(plate(words, [5.4 * U, 1.2 * U], tint(COLOR.sky), {fontSize: TYPE.small}));
    node.position(px(6.2 + i * 6.2, 6.4));
    return node;
  });
  const into = undrawnArrow(arrow(px(21.3, 6.4), px(23.2, 6.4)));
  const number = hidden(plate('running number', [5.4 * U, 1.2 * U], null, {fontSize: TYPE.small}));
  number.position(px(26.2, 6.4));
  const header = hidden(new Node({}));
  ['file', 'Rust', 'Bend'].forEach((words, i) => header.add(text({fontSize: TYPE.small, fill: COLOR.second, text: words, position: px([9, 15, 21][i]!, 8.6)})));
  const lines = EVIDENCE.digests.slice(0, 3).map((digest, row) => {
    const node = hidden(new Node({}));
    const y = 9.6 + row * 0.95;
    node.add(text({fontSize: TYPE.small, text: String(row).padStart(3, '0'), position: px(9, y)}));
    node.add(text({fontSize: TYPE.small, text: commas(digest), position: px(15, y)}));
    node.add(text({fontSize: TYPE.small, text: commas(digest), position: px(21, y)}));
    const mark = tick(24.4, y);
    mark.opacity(1);
    node.add(mark);
    return node;
  });
  const more = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: '…', position: px(15, 12.3)}));
  const match = hidden(plate(`all ${EVIDENCE.digests.length} files match, numbers and counts`, [12 * U, 1.3 * U], tint(COLOR.sky)));
  match.position(px(16, 14.2));

  // "After each move, each program updated a running number using the board,
  // the pieces left and the rows cleared. A different result could change
  // that number. All forty seven files matched on both the numbers and the
  // counts."
  yield* voice.say('digest');
  yield* show([running, ...inputs, into, number, header, ...lines, more, match]);
  yield* enter(running);
  yield* voice.at('board');
  yield* enterEach(inputs, 0.25);
  yield* drawArrow(into, TIME.quick);
  yield* enter(number);
  yield* voice.at('different');
  yield* all(enter(header), sequence(0.2, ...lines.map(line => enter(line))), enter(more));
  yield* voice.at('forty seven');
  yield* enter(match);

  // Broken inputs, all rejected.
  const broken = title('We broke the certificate on purpose, in separate tests.');
  const kinds = ['a move left out', 'a landing changed to one off the list', 'a required record removed'].map((words, i) => {
    const node = hidden(new Node({}));
    node.add(text({fontSize: TYPE.large, text: words, anchor: LEFT, position: px(5, 6.8 + i * 1.6)}));
    const verdict = plate('rejected', [4.2 * U, 1.1 * U], tint(COLOR.sky), {fontSize: TYPE.small});
    verdict.position(px(24.4, 6.8 + i * 1.6));
    node.add(verdict);
    return node;
  });
  const all21 = hidden(new Node({}));
  all21.add(text({fontSize: TYPE.display, text: `${CHECKS.rejected} of ${CHECKS.rejected}`, position: px(16, 12.4)}));
  all21.add(text({fontSize: TYPE.small, fill: COLOR.second, text: `broken inputs of ${CHECKS.kinds.length} kinds, each one rejected`, position: px(16, 13.9)}));

  // "Could the checks catch errors? We left out a move, changed a landing,
  // and removed a required record in separate tests. The checks caught all
  // twenty one deliberately introduced errors."
  yield* voice.say('negative');
  yield* show([broken, ...kinds, all21]);
  yield* enter(broken);
  for (const [i, cue] of ['left out', 'changed', 'removed'].entries()) {
    yield* voice.at(cue);
    yield* enter(kinds[i]!);
  }
  yield* voice.at('all twenty');
  note(5);
  yield* enter(all21);

  // How much the records cover, and the question it leaves.
  const combinations = CERTIFICATE.family * RECORD.orders;
  const product = hidden(text({fontSize: TYPE.large, text: `${commas(CERTIFICATE.family)} boards  ×  ${commas(RECORD.orders)} orders of a bag`, position: px(16, 6.8)}));
  const covered = hidden(new Node({}));
  covered.add(text({fontSize: TYPE.display, text: commas(combinations), position: px(16, 9.2)}));
  covered.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'combinations the records cover', position: px(16, 10.7)}));
  const question = hidden(text({fontSize: TYPE.large, text: 'How can a finite check cover a game that never ends?', position: px(16, 13.4)}));

  // "Multiply the number of boards by the orders per bag. The records cover
  // over twenty three billion combinations. How does checking a finite number
  // of cases establish survival forever?"
  yield* voice.say('scaleCheck');
  yield* show([product, covered, question]);
  yield* voice.at('multiply');
  yield* enter(product);
  yield* voice.at('twenty three');
  note(3);
  yield* enter(covered);
  yield* voice.at('how');
  yield* enter(question);
});
