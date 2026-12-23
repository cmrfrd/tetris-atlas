// Motif: the chapter's parts as a running header. Seven-bag chapter 10 has six
// ideas; the header names them and lights the one in play.
import {Layout} from '@canvas-commons/2d';
import {all, waitFor} from '@canvas-commons/core';

import {heading, text} from '../../../components/base/base';
import {enter, hidden, to} from '../../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {read} from './parts';

const PARTS = ['the memo', 'the hole rule', 'mirrors', 'height six', 'passes', 'reuse'];
// What the first three parts say, in the chapter's words.
const SAID = [
  'The same board with the same pieces left: its answer is already in the memo.',
  'A hole has a price: its row must clear before the bag ends.',
  'A board and its mirror image win or lose together.',
];

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('The height-six breakthrough'));
  // The parts in one row on the heading's second line, spaced by their measured widths.
  const crumbs = (<Layout layout direction="row" alignItems="center" gap={0.7 * U} anchor={[-1, 0]} position={px(3, 3.9)} />) as Layout;
  const parts = PARTS.map(words => {
    const part = text({fontSize: TYPE.small, text: words, opacity: 0});
    crumbs.add(part);
    return part;
  });
  // Each statement wraps inside the margins, centred.
  const screens = SAID.map(words => hidden(text({fontSize: TYPE.large, text: words, textWrap: true, textAlign: 'center', width: 24 * U, position: px(16, 9.6)})));
  view.add([head, crumbs, ...screens]);

  yield* enter(head);
  yield* all(...parts.map((part, i) => to(part, i === 0 ? 1 : STEP_BACK, TIME.move)));
  for (const [i, screen] of screens.entries()) {
    if (i > 0) yield* all(to(screens[i - 1]!, 0, TIME.quick), to(parts[i - 1]!, STEP_BACK, TIME.move), to(parts[i]!, 1, TIME.move));
    yield* enter(screen);
    yield* waitFor(read(SAID[i]!));
  }
});
