// Chapter 11 of the seven-bag film, as a project of its own, so that taking a
// still or rendering it never replays the rest of the film.
import {makeProject} from '@canvas-commons/core';

import '../../components/base/fonts';
import scene from './11-recording?scene';

export default makeProject({scenes: [scene]});
