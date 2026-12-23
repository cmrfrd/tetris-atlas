// Slide 2, "The paper": Heidi Burgiel, "How to Lose at Tetris". The real first
// page of the author's preprint stands upright beside its citation, the way
// Polylog shows a paper; then a reading window scrolls the real pages to
// Theorem 1 and stops there, the rest of the page stepping back
// (docs/design/style-research.md, "Showing a paper"). Nothing on the pages is
// redrawn: they are cut from the preprint by src/films/uniform/tools/check.py.
import {Node, Rect} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {LEFT, commas, heading, text} from '../../components/base/base';
import {draw, ease, enter, hidden, note, to} from '../../components/base/motion';
import {chapter} from './film';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {standing} from '../../components/tetris/pieces';
import {CITATION, NUMBERS, PAGES, PREPRINT, QUOTES} from './data';
import {highlight, page, pageColumn, paperFrame, rowsAt} from './parts';
import first from './assets/paper/page-1.png';
import read1 from './assets/paper/read-1.png';
import read2 from './assets/paper/read-2.png';
import read3 from './assets/paper/read-3.png';

/** The whole first page: 7.5 units wide, on the right. */
const THUMB = {x: 25.25, y: 9.75, width: 7.5};
/**
 * The reading window: the text column at three pixels to the point, so the paper's 10 pt type is 30 px. Its height
 * holds the theorem with one line above it and two below, and its edges fall between lines of type.
 */
const WINDOW = {x: 11.8, y: 7.55, height: 4.3};
const LEFT_EDGE = WINDOW.x - PAGES.read.width / U / 2;

export default chapter(2, function* (view, voice) {
  view.fill(COLOR.lilac);
  const {read: cut, thumb} = PAGES;
  const [from, to_] = [CITATION.pages[0]!, CITATION.pages[1]!];
  const CITE = `${CITATION.author}, ${CITATION.journal} ${CITATION.volume} (${CITATION.month} ${CITATION.year}), pages ${from} to ${to_}`;
  const head = hidden(heading(CITATION.title, CITE));

  const whole = hidden(page(first, [THUMB.width * U, (THUMB.width * U * thumb.height) / thumb.width]));
  whole.position(px(THUMB.x, THUMB.y));
  const under = THUMB.y + (THUMB.width * thumb.height) / thumb.width / 2;
  const shown = hidden(new Node({}));
  shown.add(text({fontSize: TYPE.fine, fill: COLOR.second, text: `the author's preprint, ${PREPRINT.year}:`, position: px(THUMB.x, under + 0.6)}));
  shown.add(text({fontSize: TYPE.fine, fill: COLOR.second, text: 'first page, shown for citation', position: px(THUMB.x, under + 1.15)}));

  // The reading window: the real pages in a column, seen through a frame that starts on the title.
  const height = WINDOW.height * U;
  const column = pageColumn([read1, read2, read3], cut.width, cut.pageHeight);
  const start = rowsAt(cut.title, cut.pageHeight);
  const stop = rowsAt(cut.theorem1, cut.pageHeight);
  column.node.y(-start.middle);
  const frame = hidden(paperFrame([cut.width, height], column.node));
  frame.position(px(WINDOW.x, WINDOW.y));
  // What is above and below the theorem steps back: a veil of the page's own white, at the strength that leaves 40 percent.
  const veils = [
    [stop.top - height, stop.top - 6],
    [stop.bottom + 6, stop.bottom + height],
  ].map(([top, bottom]) => new Rect({size: [cut.width, bottom! - top!], position: [0, (top! + bottom!) / 2], fill: COLOR.flash, opacity: 0}));
  // The key sentence: a band behind each of its two lines, from the first word of the statement to its last.
  const line = (stop.bottom - stop.top) / 2;
  const bands = cut.theorem1.across.map((across, i) => highlight(across, stop.top + (i + 0.5) * line, line - 2, cut.width));
  column.node.add([...veils, ...bands]);
  const where = (n: number, what: string) => hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: `page ${n} of the preprint${what}`, anchor: LEFT, position: px(LEFT_EDGE, WINDOW.y + WINDOW.height / 2 + 0.55)}));
  const [pageOne, pageThree] = [where(1, ''), where(cut.theorem1.page, ': Theorem 1')];

  // What the paper's words mean in ours.
  const pieces = hidden(new Node({}));
  const [s, z] = [standing('S', 3.75, 12.1, 0.5 * U), standing('Z', 5.55, 12.1, 0.5 * U)];
  [s, z].forEach(shape => shape.opacity(1));
  const NAMES = 'The two “Z-tetrominoes” are our pieces S and Z.';
  pieces.add([s, z, text({text: NAMES, anchor: LEFT, position: px(6.8, 11.6)})]);
  const SO = [`Deal S, Z, S, Z, … on the 10 by 20 board, and every way`, `of playing loses within ${commas(NUMBERS.stated)} pieces.`];
  const so = hidden(new Node({}));
  so.add(SO.map((words, i) => text({text: words, anchor: LEFT, position: px(3, 13.6 + i)})));
  view.add([head, whole, shown, frame, pageOne, pageThree, pieces, so]);

  // The paper arrives: its first page and its citation.
  yield* voice.say('citation');
  yield* all(enter(head), enter(whole), enter(shown));
  // The window opens on the title; the whole page is now context.
  yield* all(enter(frame), enter(pageOne), to(whole, STEP_BACK), to(shown, STEP_BACK));
  yield* waitFor(TIME.move);
  // It scrolls through the real pages and stops on Theorem 1.
  yield* all(column.node.y(-stop.middle, 2.8, ease), to(pageOne, 0, TIME.move));
  // The one sound: the theorem is marked.
  yield* voice.say('theorem');
  note(2, -21);
  yield* all(enter(pageThree), ...veils.map(veil => veil.opacity(1 - STEP_BACK, TIME.move, ease)), draw(bands[0]!, TIME.move));
  note(3, -21);
  yield* draw(bands[1]!, TIME.move);
  yield* voice.say('orientations');
  yield* enter(pieces);
  yield* voice.say('limit');
  yield* all(to(pieces, STEP_BACK), enter(so));
});
