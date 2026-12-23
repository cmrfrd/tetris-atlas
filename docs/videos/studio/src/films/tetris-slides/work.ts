// The work project: only the slides under development, so that a seek or a
// still never replays the whole deck. Change the list freely; the finished
// slides live in deck.ts.
import {makeProject} from '@canvas-commons/core';

import '../../components/base/fonts';
import corridor from './corridor?scene';
import graph from './graph?scene';
import rate from './rate?scene';

export default makeProject({
  scenes: [rate, corridor, graph],
});
