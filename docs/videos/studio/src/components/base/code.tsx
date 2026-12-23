// Code on a panel: a theorem or a few lines of a program, in the monospace
// face, with its indents kept. The text engine drops leading spaces, so each
// line's indent becomes a shift of whole monospace columns.
import {Node, Txt} from '@canvas-commons/2d';

import {LEFT, box, mono, text, tint} from './base';
import {hidden} from './motion';
import {COLOR, TYPE, U, px} from './tokens';

/**
 * A panel of `lines`, its top-left text corner at (x, y) in units, `width`
 * units wide, with an optional caption under it (a path, a commit). The panel
 * and its caption start hidden; the lines start hidden one by one.
 */
export function codePanel(lines: string[], x: number, y: number, width: number, caption?: string, size: number = TYPE.code): {panel: Node; lines: Txt[]; caption: Node | null} {
  const pitch = 1.1 * (size / TYPE.code);
  const height = lines.length * pitch + 1.0;
  const panel = hidden(box([width * U, height * U], tint(COLOR.sky)));
  panel.position(px(x + width / 2 - 0.6, y - 0.5 + height / 2));
  const column = 0.5 * size;
  const nodes = lines.map((line, i) => {
    const indent = line.length - line.trimStart().length;
    const [lx, ly] = px(x, y + i * pitch);
    return hidden((<Txt {...mono} fontSize={size} text={line.trimStart()} anchor={LEFT} position={[lx + indent * column, ly]} />) as Txt);
  });
  const under = caption ? hidden(text({fontSize: TYPE.fine, fill: COLOR.second, text: caption, position: px(x + width / 2 - 0.6, y - 0.5 + height + 0.55)})) : null;
  return {panel, lines: nodes, caption: under};
}
