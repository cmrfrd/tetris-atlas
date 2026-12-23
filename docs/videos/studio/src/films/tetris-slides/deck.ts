// The slides: one short animation per kind of slide, in the house style.
import {makeProject} from '@canvas-commons/core';

import '../../components/base/fonts';
import chapter from './chapter?scene';
import chart from './chart?scene';
import code from './code?scene';
import compare from './compare?scene';
import end from './end?scene';
import flow from './flow?scene';
import number from './number?scene';
import pause from './pause?scene';
import recap from './recap?scene';
import sets from './sets?scene';
import statement from './statement?scene';
import subject from './subject?scene';
import title from './title?scene';
import tree from './tree?scene';

// The order here is the order in the rendered file.
// Slides still being developed (rate, corridor, graph) are in work.ts, so that
// opening this project does not replay them.
export default makeProject({
  scenes: [title, chapter, number, end, subject, compare, pause, recap, tree, statement, code, chart, sets, flow],
});
