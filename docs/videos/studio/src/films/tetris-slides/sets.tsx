// Sets, drawn after Morphocular: ovals with flat, part transparent fills,
// so a set inside another takes a mixed colour; the label above the set,
// not in a box; members as dots; a lot of empty ground. Outlines and text
// stay in ink, as everywhere else.
import {Circle, Node} from '@canvas-commons/2d';
import {waitFor} from '@canvas-commons/core';

import {curvedArrow, formula, LEFT, RIGHT, text} from '../../components/base/base';
import {drawArrow, enter, hidden, undrawnArrow} from '../../components/base/motion';
import {ACCENT, COLOR, LINE, px, TIME, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';
import {land} from '../../components/tetris/pieces';
import {playedBoard} from '../../components/tetris/invariant';

export default slide(COLOR.sky, function* (view) {
  const dot = (ux: number, uy: number) => <Circle size={0.34 * U} fill={COLOR.ink} position={px(ux, uy)} />;
  const group = (...parts: unknown[]) => {
    const node = hidden(new Node({}));
    node.add(parts as Node[]);
    return node;
  };

  const all = group(
    text({fontSize: TYPE.large, text: 'hole-free boards up to height 6', position: px(16, 2.9)}),
    <Circle size={[25 * U, 10.6 * U]} fill={`${ACCENT.teal}73`} stroke={COLOR.ink} lineWidth={LINE} position={px(16, 9.5)} />,
  );
  const family = group(
    text({fontSize: TYPE.large, text: 'the family', anchor: RIGHT, position: px(17.7, 5.5)}),
    formula('K', TYPE.large, px(18.3, 5.5)),
    <Circle size={[14 * U, 6.4 * U]} fill={`${ACCENT.yellow}B3`} stroke={COLOR.ink} lineWidth={LINE} position={px(17.2, 10.1)} />,
  );
  const board = group(dot(14.5, 10.0), formula('B', 50, px(13.75, 10.0)));
  const play = undrawnArrow(curvedArrow(px(14.75, 9.75), px(16.4, 7.9), px(19.2, 8.0), px(20.28, 10.22)));
  const result = group(dot(20.4, 10.5), formula(playedBoard, 50, px(20.9, 11.4)));
  const empty = group(dot(13.6, 12.1), text({text: 'the empty board', anchor: LEFT, position: px(14.05, 12.1)}));
  const caption = hidden(text({fontSize: TYPE.text, text: 'Play one bag from a board in the family, in any order. You land in the family.', position: px(16, 16.4)}));
  view.add([all, family, play, board, result, empty, caption]);

  yield* enter(all);
  yield* enter(family);
  yield* waitFor(TIME.quick);
  yield* enter(board);
  yield* drawArrow(play, TIME.slow);
  yield* enter(result);
  yield* enter(empty);
  yield* enter(caption);
});
