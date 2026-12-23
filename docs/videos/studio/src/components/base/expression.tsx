// A formula set as a row of parts, so that one part can be singled out, shown
// later or stepped back: cells = 4n − 10k, with n and k in italic.
import {Layout, Txt} from '@canvas-commons/2d';

import {serif} from './base';
import {hidden} from './motion';
import {TYPE, px} from './tokens';

/**
 * A formula as a row of parts, each its own node so that one part can be
 * singled out or shown later. Single letters are variables, set in italic. A
 * part written with a leading ~ sits against the part before it, as the n of
 * 4n does. The row starts hidden; its parts start shown.
 */
export function expression(parts: string[], x: number, y: number, size: number = TYPE.display): {node: Layout; parts: Txt[]} {
  const gap = 0.2 * size;
  const row = hidden(new Layout({layout: true, direction: 'row', alignItems: 'center', gap, position: px(x, y)}));
  const nodes = parts.map(part => {
    const [tight, words] = part.startsWith('~') ? [true, part.slice(1)] : [false, part];
    return new Txt({...serif, fontSize: size, text: words, fontStyle: /^[a-z]$/.test(words) ? 'italic' : 'normal', marginLeft: tight ? -0.85 * gap : 0});
  });
  row.add(nodes);
  return {node: row, parts: nodes};
}
