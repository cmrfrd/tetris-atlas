// Chapter 7 of the parity film, "The exact answer": a count occurs on a live
// board exactly when it is even and at most 180, as the Lean theorem
// live_count_iff states; a caution that this is about counts, not boards; and
// the two numbers behind it all, four and ten.
import {Rect, Txt} from '@canvas-commons/2d';
import {all} from '@canvas-commons/core';

import {LEFT, box, commas, heading, mono, superscript, text, tint} from '../../components/base/base';
import {dated, screens} from '../../components/base/film';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {ACCENT, COLOR, LINE, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {silhouette} from '../../components/tetris/well';
import {CANDIDATES, HALF, THEOREM} from './data';
import {CHAPTERS, chapter} from './film';
import {board, expression} from './parts';

/** The theorem as the film sets it: the Lean file's statement, wrapped to fit the frame. */
const LINES = [
  'theorem live_count_iff {c : ℕ} :',
  '    (∃ g, Reachable GameConfig.standard g ∧',
  '        ¬ g.lost GameConfig.standard ∧',
  '        g.board.count = c) ↔',
  '      Even c ∧ c ≤ 180',
];
const words = (lines: string[]) => lines.join(' ').split(/\s+/).filter(Boolean).join(' ');
if (words(LINES) !== words(THEOREM.lines)) throw new Error('the theorem on screen is not the one in the Lean file');


export default chapter(7, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[6]!.title));
  const show = screens(view);
  view.add(head);

  // The answer.
  // The largest count: the last of the even counts 0, 2, 4, ... that tools/check.py found reachable.
  const most = 2 * (CANDIDATES - 1);
  const set = hidden(text({fontSize: TYPE.display, text: `{ 0, 2, 4, 6, …, ${most - 2}, ${most} }`, position: px(16, 7.2)}));
  const rule = hidden(text({fontSize: TYPE.large, text: `even, and at most ${most}`, position: px(16, 9.4)}));
  const count = hidden(text({fill: COLOR.second, text: `${CANDIDATES} possible counts while the game is alive, no more and no fewer`, position: px(16, 10.8)}));

  // "So now we have the exact answer. While the game is alive, a count can
  // occur if, and only if, it's even, and at most one hundred eighty. Ninety
  // one numbers, no more and no fewer."
  yield* voice.say('exact');
  yield* show([set, rule, count]);
  note(0, -11, -1);
  yield* all(enter(head), enter(set));
  yield* voice.at('if and only if');
  yield* enter(rule);
  yield* voice.at('ninety one');
  yield* enter(count);

  // The theorem in Lean.
  const panel = hidden(box([21 * U, 5.6 * U], tint(COLOR.sky)));
  panel.position(px(16, 8.6));
  // The text engine drops leading spaces, so each line's indent becomes a shift of whole monospace columns.
  const column = 0.5 * mono.fontSize;
  const code = LINES.map((line, i) => {
    const indent = line.length - line.trimStart().length;
    const [x, y] = px(6.4, 6.4 + i * 1.1);
    return hidden((<Txt {...mono} text={line.trimStart()} anchor={LEFT} position={[x + indent * column, y]} />) as Txt);
  });
  const where = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `${THEOREM.path}, as of commit ${THEOREM.commit.slice(0, 8)} (${dated(THEOREM.date)})`, position: px(16, 12.0)}));
  const checked = hidden(text({text: 'Lean checks every step, and replays both games move by move.', position: px(16, 13.6)}));

  // "This is not just an argument on a whiteboard. It's a theorem in the Lean
  // proof assistant, which checks every step of the logic and replays both
  // games move by move."
  yield* voice.say('lean');
  yield* show([panel, ...code, where, checked]);
  yield* voice.at('lean proof assistant');
  yield* all(enter(panel), enterEach(code, 0.12), enter(where));
  yield* voice.at('checks every step');
  yield* all(...code.slice(0, 4).map(line => to(line, STEP_BACK)), enter(checked));
  yield* voice.at('replays both games');
  yield* all(...code.map(line => to(line, 1)));

  // Counts, not boards.
  const well = board();
  const floating = Array.from({length: 10}, (_, col) => (col === 4 || col === 5 ? 1 << 16 : 0));
  const cells = hidden(silhouette(floating, COLOR.sky, well.cell));
  well.node.add(cells);
  const caution = hidden(text({fontSize: TYPE.large, text: 'Counts, not boards.', anchor: LEFT, position: px(13.4, 6.0)}));
  const both = [
    hidden(text({text: 'Every reachable board has an even count', anchor: LEFT, position: px(13.4, 7.6)})),
    hidden(text({text: 'and no full row.', anchor: LEFT, position: px(13.4, 8.5)})),
  ];
  const reverse = hidden(text({text: 'The reverse is not true:', anchor: LEFT, position: px(13.4, 10.0)}));
  const floater = hidden(text({text: 'two cells floating high fit both rules,', anchor: LEFT, position: px(13.4, 11.2)}));
  const never = hidden(text({text: 'and no game can ever leave them there.', anchor: LEFT, position: px(13.4, 12.1)}));
  const ring = hidden((<Rect size={[3 * well.cell, 1.8 * well.cell]} radius={0.3 * U} stroke={COLOR.ink} lineWidth={LINE} position={[5 * well.cell, -16.5 * well.cell]} />) as Rect);
  well.node.add(ring);

  // "One caution. This is about counts, not boards. Every reachable board has
  // an even count and no full row, but the reverse isn't true. Two cells
  // floating high above an empty board fit that description, and no game can
  // ever produce them."
  yield* voice.say('boards');
  yield* show([well.node, caution, ...both, reverse, floater, never]);
  yield* to(well.node, 1, TIME.move);
  yield* voice.at('counts not boards');
  yield* enter(caution);
  yield* voice.at('every reachable');
  yield* enterEach(both, 0.3);
  yield* voice.at('reverse');
  yield* enter(reverse);
  yield* voice.at('two cells floating');
  yield* all(to(cells, 1), to(ring, 1), enter(floater));
  yield* voice.at('no game');
  yield* enter(never);

  // About half of all patterns fit the two rules.
  const [x0, width] = [6, 20];
  const whole = hidden(box([width * U, 2.4 * U], null));
  whole.position(px(x0 + width / 2, 8.8));
  const part = hidden((<Rect size={[HALF * width * U, 2.4 * U]} fill={ACCENT.blue} stroke={COLOR.ink} lineWidth={LINE} position={px(x0 + (HALF * width) / 2, 8.8)} />) as Rect);
  const allName = hidden(text({fontSize: TYPE.large, text: 'all 2²⁰⁰ patterns of cells', position: px(x0 + width / 2, 6.6)}));
  const fitName = hidden(text({fontSize: TYPE.small, text: `even count, no full row: about ${HALF.toFixed(2)} of them`, position: px(x0 + (HALF * width) / 2, 11.0)}));
  const outName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'ruled out', position: px(x0 + width * (1 + HALF) / 2, 11.0)}));
  const exact = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `exactly (${2 ** 10 - 1}${superscript(20)} + 1) ÷ 2 patterns fit: each row has ${commas(2 ** 10 - 1)} ways not to be full`, position: px(16, 12.4)}));
  const huge = hidden(text({text: 'The fitting half is still a huge set to understand.', position: px(16, 14.2)}));

  // "Boards that fit those two rules are still about half of all two to the
  // two hundred patterns. So this rules out roughly half of them, and leaves a
  // huge set still to understand."
  yield* voice.say('half');
  yield* show([whole, part, allName, fitName, outName, exact, huge]);
  yield* all(enter(whole), enter(allName));
  yield* voice.at('about half');
  yield* all(to(part, 1), enter(fitName), enter(exact));
  yield* voice.at('rules out');
  yield* enter(outName);
  yield* voice.at('huge set');
  yield* enter(huge);

  // Four and ten.
  const cellsIs = expression(['cells', '=', '4', '~n', '−', '10', '~k'], 16, 9.0);

  // "Still, it's a nice thing to see. Two small numbers, four and ten, and we
  // know every count a living Tetris board can have."
  yield* voice.say('close');
  yield* show([cellsIs.node]);
  yield* enter(cellsIs.node);
  yield* voice.at('four and ten');
  yield* all(...[cellsIs.parts[2]!, cellsIs.parts[5]!].map(number => number.scale(1.25, TIME.quick).to(1, TIME.quick)));
  yield* voice.at(1, 0);
  yield* all(to(cellsIs.node, 0, TIME.slow), to(head, 0, TIME.slow));
});
