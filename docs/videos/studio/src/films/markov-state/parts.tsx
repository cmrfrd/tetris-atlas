// Parts that more than one chapter of the Markov-state film uses: a history
// written as a list, words struck through, the hole of the example state, and
// how the Lean source is named on screen. (The bag row is the kit's `bagAbove`.)
import {Line, Node} from '@canvas-commons/2d';

import {LEFT, mono, text} from '../../components/base/base';
import {hidden} from '../../components/base/motion';
import {COLOR, LINE, TYPE, U, px} from '../../components/base/tokens';
import {type Step} from '../../components/tetris/replay';
import {SOURCE} from './data';

/** A history as numbered lines, one placement each: the piece and the column its left edge lands in. Each line starts hidden. */
export function historyList(steps: Step[], x: number, y: number, pitch = 0.95): Node[] {
  return steps.map((step, i) => {
    const column = Math.min(...step.cells.map(([col]) => col));
    return hidden(text({...mono, fontSize: TYPE.code, text: `${i + 1}  ${step.piece} in column ${column}`, anchor: LEFT, position: px(x, y + i * pitch)}));
  });
}

/** Words with a line through them: something the state does not keep. It starts hidden; its line is its second child. */
export function struck(words: string, x: number, y: number, size: number = TYPE.text): Node {
  const node = hidden(new Node({}));
  const label = text({fontSize: size, text: words, anchor: LEFT, position: px(x, y)});
  node.add(label);
  const width = 0.44 * size * words.length;
  node.add(<Line points={[px(x - 0.2, y), [px(x, y)[0] + width + 0.2 * U, px(x, y)[1]]]} stroke={COLOR.ink} lineWidth={LINE} lineCap="round" opacity={0} />);
  return node;
}

/** The Lean source, as a caption: file, branch and commit. */
export const LEAN = `${SOURCE.path}, branch ${SOURCE.branch}, commit ${SOURCE.commit.slice(0, 8)}`;

/** The cell of the example state with a block above it and nothing in it. */
export function holeOf(steps: Step[]): [number, number] {
  const cells = new Set(steps.flatMap(step => step.cells.map(([c, r]) => `${c},${r}`)));
  for (let c = 0; c < 10; c++) {
    const top = Math.max(-1, ...steps.flatMap(step => step.cells.filter(([col]) => col === c).map(([, r]) => r)));
    for (let r = 0; r < top; r++) if (!cells.has(`${c},${r}`)) return [c, r];
  }
  throw new Error('no hole');
}
