// Proposed motifs: one example slide each, from the second pass of the style
// research (docs/design/style-research.md). Examples only: no film uses them yet.
// Rendered into artifacts/output/videos/studio/motifs/ and shown on the gallery.
import {makeProject} from '@canvas-commons/core';

import '../../components/base/fonts';
import breadcrumb from './motifs/breadcrumb?scene';
import counter from './motifs/counter?scene';
import ghost from './motifs/ghost?scene';
import ground from './motifs/ground?scene';
import named from './motifs/named?scene';
import ruledOut from './motifs/ruled-out?scene';
import scorecard from './motifs/scorecard?scene';
import spans from './motifs/spans?scene';
import tags from './motifs/tags?scene';

export default makeProject({
  scenes: [tags, ruledOut, ghost, spans, named, counter, breadcrumb, scorecard, ground],
});
