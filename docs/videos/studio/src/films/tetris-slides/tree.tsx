// Every order of one bag, as a tree: the tree grows a row at a time, then one
// order is followed from the top. The tree itself is the Tetris kit's
// (src/components/tetris/order-tree.tsx).
import {all, waitFor} from '@canvas-commons/core';

import {heading} from '../../components/base/base';
import {enter, hidden} from '../../components/base/motion';
import {slide} from '../../components/base/slide';
import {COLOR, TIME} from '../../components/base/tokens';
import {orderTree} from '../../components/tetris/order-tree';

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('Every order of one bag', 'Each path from the top to the bottom is one order.'));
  const tree = orderTree();
  view.add([head, ...tree.nodes]);

  yield* enter(head);
  yield* all(enter(tree.bag), enter(tree.counts));

  // The tree grows a row at a time, each row sweeping from left to right.
  for (let depth = 0; depth < 7; depth++) {
    yield* tree.grow(depth);
    yield* waitFor(depth < 2 ? TIME.move : TIME.quick);
  }
  yield* waitFor(TIME.slow);

  // Now one path is the subject: the tree and the counts step back.
  yield* tree.follow();
});
