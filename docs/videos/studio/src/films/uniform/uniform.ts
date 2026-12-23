// The six narrated chapters in playback order.
import {makeProject} from '@canvas-commons/core';

import '../../components/base/fonts';
import bag from './bag?scene';
import lanes from './lanes?scene';
import lean from './lean?scene';
import paper from './paper?scene';
import sooner from './sooner?scene';
import usual from './usual?scene';

export default makeProject({
  scenes: [usual, paper, lanes, lean, sooner, bag],
});
