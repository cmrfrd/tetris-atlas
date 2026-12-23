// A code listing: real source, real line numbers. Text stays in ink; colour
// arrives as bands behind the lines, each with one meaning named below.
// The line under discussion is the focus, so the other lines step back.
import {Node} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {box, LEFT, mono, RIGHT, text, tint} from '../../components/base/base';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {ACCENT, COLOR, px, STEP_BACK, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

// proofs-bend/Proofs/FamilyVerifier.bend, lines 266 to 271, verbatim.
const FILE = 'Proofs/FamilyVerifier.bend';
const FIRST = 266;
const SOURCE = [
  'law certificate_sound:',
  '  for ~seed: I.BoardList',
  '  for ~lines: +List<String>',
  '  for ~frames: +List<I.Frame>',
  '  for ok: {V.check(seed, lines, frames) == True{} : Bool}',
  '  Branches.InfinitePlay()',
];
// [line index, band colour, what the colour means], in the order discussed.
const BANDS: [number, string, string][] = [
  [4, ACCENT.yellow, 'assumed: the checker accepted the family'],
  [5, ACCENT.green, 'concluded: play never ends'],
];

const CHAR = TYPE.code / 2; // Inconsolata is half as wide as it is tall
const PITCH = 1.25;
const X0 = 6.6;
const Y0 = 4.6;

export default slide(COLOR.sky, function* (view) {
  const sheet = hidden(new Node({}));
  const paper = box([24 * U, 8.3 * U], tint(COLOR.sky));
  paper.position(px(16, 7.75));
  sheet.add(paper);
  sheet.add(text({...mono, fontSize: TYPE.fine, fill: COLOR.second, text: FILE, anchor: LEFT, position: px(4.1, 3.0)}));

  const bands = BANDS.map(([index, colour]) => {
    const line = SOURCE[index]!;
    const indent = line.length - line.trimStart().length;
    const width = (line.length - indent) * CHAR;
    const band = hidden(box([width + 36, 0.9 * U], colour));
    const [x, y] = px(X0, Y0 + PITCH * index);
    band.position([x + indent * CHAR + width / 2, y]);
    return band;
  });
  const lines = SOURCE.map((line, i) => {
    const indent = line.length - line.trimStart().length;
    const [x, y] = px(X0, Y0 + PITCH * i);
    const row = hidden(new Node({}));
    row.add(text({...mono, fontSize: TYPE.code, fill: COLOR.second, text: `${FIRST + i}`, anchor: RIGHT, position: px(5.9, Y0 + PITCH * i)}));
    row.add(text({...mono, fontSize: TYPE.code, text: line.trimStart(), anchor: LEFT, position: [x + indent * CHAR, y]}));
    return row;
  });
  const meanings = BANDS.map(([, colour, meaning], i) => {
    const row = hidden(new Node({}));
    const swatch = box([0.75 * U, 0.75 * U], colour);
    swatch.position(px(8.6, 13.7 + 1.45 * i));
    row.add(swatch);
    row.add(text({fontSize: TYPE.large, text: meaning, anchor: LEFT, position: px(9.6, 13.7 + 1.45 * i)}));
    return row;
  });
  view.add([sheet, ...bands, ...lines, ...meanings]);

  yield* enter(sheet);
  yield* enterEach(lines, 0.1);
  yield* waitFor(TIME.move);

  // Each band arrives with its meaning; its line is the focus and the rest step back.
  for (const [i, [index]] of BANDS.entries()) {
    note(2 + i);
    yield* all(
      enter(bands[i]!),
      enter(meanings[i]!),
      ...lines.map((line, k) => to(line, k === index ? 1 : STEP_BACK, TIME.move)),
      ...(i > 0 ? [to(bands[i - 1]!, STEP_BACK, TIME.move), to(meanings[i - 1]!, STEP_BACK, TIME.move)] : []),
    );
    yield* waitFor(TIME.slow);
  }
  // Both marked lines stand in full at the end.
  yield* all(...BANDS.flatMap(([index], i) => [to(lines[index]!, 1, TIME.move), to(bands[i]!, 1, TIME.move), to(meanings[i]!, 1, TIME.move)]));
});
