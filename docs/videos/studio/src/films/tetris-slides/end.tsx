// End slide: room for the platform's own end-screen elements. Dashed slots
// are empty; the platform fills them.
import {Circle, Node} from '@canvas-commons/2d';

import {box, heading, text} from '../../components/base/base';
import {enter, enterEach, hidden} from '../../components/base/motion';
import {COLOR, DASH, LINE, px, TYPE, U} from '../../components/base/tokens';
import {slide} from '../../components/base/slide';

export default slide(COLOR.lilac, function* (view) {
  const head = hidden(heading('The Art of Abstraction', 'Proofs and code are linked in the description.'));
  const slots = ([[9.2, 'next video'], [22.8, 'related video']] as [number, string][]).map(([x, label]) => {
    const slot = hidden(new Node({position: px(x, 9.4)}));
    slot.add(box([11.6 * U, 6.525 * U], null, {open: true}));
    slot.add(text({fill: COLOR.second, text: label}));
    return slot;
  });
  const subscribe = hidden(new Node({position: px(16, 15.2)}));
  subscribe.add(<Circle size={3.2 * U} stroke={COLOR.ink} lineWidth={LINE} lineDash={DASH} lineCap="round" />);
  subscribe.add(text({fill: COLOR.second, fontSize: TYPE.fine, text: 'subscribe'}));
  view.add([head, ...slots, subscribe]);

  yield* enter(head);
  yield* enterEach([...slots, subscribe], 0.25);
});
