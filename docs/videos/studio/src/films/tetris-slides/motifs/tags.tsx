// Motif: status tags. Seven-bag chapter 16's three kinds of claim, each with
// the tag that says where it stands.
import {waitFor} from '@canvas-commons/core';

import {commas, heading, plate, tint} from '../../../components/base/base';
import {enter, hidden, note} from '../../../components/base/motion';
import {COLOR, TIME, TYPE, U, px} from '../../../components/base/tokens';
import {slide} from '../../../components/base/slide';
import {CERTIFICATE} from '../../seven-bag/data';
import {read, tag, type Status} from './parts';

const CLAIMS: [string, Status][] = [
  ['if the certificate passes the check, play never ends', 'proved'],
  [`all ${commas(CERTIFICATE.records)} records pass the check`, 'checked'],
  ['the Rust and Bend games agree on every move', 'open'],
];
// The claims are 19.5 units wide with their centres at x 13.25, so they end at 23; every tag starts 0.6 after that.
const [CLAIM_X, CLAIM_WIDTH, TAG_X] = [13.25, 19.5, 23.6];
const rowY = (i: number) => 6.4 + i * 2.8;

export default slide(COLOR.sky, function* (view) {
  const head = hidden(heading('What is proved?'));
  const rows = CLAIMS.map(([words, status], i) => {
    const claim = hidden(plate(words, [CLAIM_WIDTH * U, 1.5 * U], status === 'open' ? null : tint(COLOR.sky), {open: status === 'open', fontSize: TYPE.small}));
    claim.position(px(CLAIM_X, rowY(i)));
    const label = hidden(tag(status, TAG_X, rowY(i), 'left'));
    return {words, claim, label};
  });
  view.add([head, ...rows.flatMap(row => [row.claim, row.label])]);

  yield* enter(head);
  for (const [i, row] of rows.entries()) {
    yield* enter(row.claim);
    // Time to read the claim before its tag says where it stands.
    yield* waitFor(read(row.words) - TIME.move);
    // The one sound: the last tag, the one that says what is still open.
    if (i === rows.length - 1) note(4);
    yield* enter(row.label);
    yield* waitFor(TIME.move);
  }
});
