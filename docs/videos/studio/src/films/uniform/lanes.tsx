// Slide 3, "S, Z, S, Z, …": the core of the paper's proof, played on the
// standard board. Upright, S and Z fall into five lanes two columns wide; like
// stacks on like; five lanes cannot be shared evenly, so one kind of stack
// outgrows the other; then a piece must go on the other kind's stack, and
// leaves a hole two cells deep (Burgiel, pages 4 and 5, Figure 3). Every piece
// is placed by src/films/uniform/tools/check.py on the board model.
import {Line, Node} from '@canvas-commons/2d';
import {all, createSignal, waitFor} from '@canvas-commons/core';

import {LEFT, faint, heading, text} from '../../components/base/base';
import {enter, enterEach, hidden, to} from '../../components/base/motion';
import {chapter} from './film';
import {COLOR, HAIR, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {bagRow, type PieceName} from '../../components/tetris/pieces';
import {standardWell} from '../../components/tetris/well';
import {enclosed} from '../tetris-slides/motifs/parts';
import {LANES} from './data';

/** The standard board's bottom-left corner, and the column the words start in. */
const BOARD: [number, number] = [4.6, 16.4];
const COLUMN = 13.5;
/** The pieces dropped one by one, each ringing as it lands, before the play runs on. */
const SHOWN = 10;
/** How many pieces the board gains at each redraw while the play runs on. */
const STRIDE = 12;
/** The run as it is dealt: the first eight of it, as tiles. */
const RUN = [...'SZSZSZSZ'] as PieceName[];

export default chapter(3, function* (view, voice) {
  view.fill(COLOR.sky);
  const {steps, forced, holes, zLanes} = LANES;
  const head = hidden(heading('S, Z, S, Z, …'));
  const well = standardWell();
  const board = enclosed(well, BOARD);
  // The five lanes: a guide between each pair of columns, behind the pieces.
  const guides = new Node({});
  for (let k = 1; k < 5; k++) guides.add(<Line points={[[2 * k * well.cell, 0], [2 * k * well.cell, -well.rows * well.cell]]} stroke={faint(COLOR.sky)} lineWidth={HAIR} />);
  well.node.insert(guides, 0);
  // Which kind each lane takes, under the lane.
  const kinds = [0, 1, 2, 3, 4].map(k => hidden(text({fontSize: TYPE.small, text: zLanes.includes(k) ? 'Z' : 'S', position: px(BOARD[0] + ((2 * k + 1) * well.cell) / U, BOARD[1] + 0.6)})));

  const run = hidden(bagRow([], undefined, {size: 0.8 * U, pitch: 1.1 * U, order: RUN}));
  run.position(px(COLUMN + 0.4 + 3.5 * 1.1, 5.4));
  const more = hidden(text({text: '…', position: px(COLUMN + 0.4 + 8 * 1.1, 5.5)}));
  const played = createSignal(0);
  const count = hidden(text({text: () => `${played()} pieces played`, anchor: LEFT, position: px(COLUMN, 7.0)}));
  const lines = (words: string[], y: number) => {
    const node = hidden(new Node({}));
    node.add(words.map((line, i) => text({text: line, anchor: LEFT, position: px(COLUMN, y + i)})));
    return node;
  };
  const LANE = ['Upright, each piece fills one of five lanes.'];
  const LIKE = ['S stacks neatly on S, and Z on Z.'];
  const UNEVEN = ['Five lanes cannot be shared evenly,', 'so one kind of stack grows faster.'];
  const HOLE = [`Piece ${steps.length + 1} is a Z with no room on a Z stack.`, 'On an S stack it leaves a hole two cells deep.'];
  const [lane, like, uneven, hole] = [lines(LANE, 8.6), lines(LIKE, 9.9), lines(UNEVEN, 11.2), lines(HOLE, 13.5)];
  const source = hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: 'the paper’s argument (its Figure 3), played on our board model', anchor: LEFT, position: px(COLUMN, 16.4)}));
  const crosses = holes.map(([col, row]) => well.cross(col, row));
  view.add([head, board, ...kinds, run, more, count, lane, like, uneven, hole, source]);

  yield* voice.say('lanes');
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(run), enter(more));
  yield* all(enter(lane), enter(count));
  // The first pieces, one by one: each rings as it lands.
  for (const [i, step] of steps.slice(0, SHOWN).entries()) {
    if (i === SHOWN / 2) {
      yield* voice.say('stacks');
      yield* all(to(lane, 0), enter(like), enterEach(kinds, 0.05));
    }
    yield* well.drop(step, TIME.quick, [i % 5, -23]);
    played(i + 1);
    yield* waitFor(0.1);
  }

  // The play runs on, too fast to follow piece by piece: thirty pieces a second, silent, the board shown every
  // twelfth piece (each redraw makes hundreds of nodes, which the page keeps until the scene is reset; a redraw
  // for every piece took the page past 2 GB).
  yield* voice.say('imbalance');
  yield* all(to(like, 0), enter(uneven));
  for (let n = SHOWN; n < steps.length; ) {
    n = Math.min(n + STRIDE, steps.length);
    well.set(steps.slice(0, n));
    played(n);
    yield* waitFor((2 * STRIDE) / 60);
  }

  // The piece that no longer fits its own lanes goes on the other kind's stack, and rings as it lands.
  yield* voice.say('forced');
  yield* all(to(uneven, 0), to(run, STEP_BACK), to(more, STEP_BACK), enter(hole));
  yield* well.place(forced, TIME.move, [1, -16]);
  played(steps.length + 1);
  yield* voice.say('holes');
  yield* all(...crosses.map(cross => to(cross, 1, TIME.move)), enter(source));
});
