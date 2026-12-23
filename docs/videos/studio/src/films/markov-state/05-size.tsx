// Chapter 5 of the Markov-state film, "Two hundred seven bits": a cell is a
// bit and the bag seven more; the encoding loses nothing, so there are exactly
// 2^207 states; a terminal state and the announced piece stay within 2^210;
// far fewer boards are reachable; and the state, unlike a history, is fixed.
import {Node} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, heading, mono, superscript, text} from '../../components/base/base';
import {screens} from '../../components/base/film';
import {enter, hidden, note, to} from '../../components/base/motion';
import {COLOR, STEP_BACK, TIME, TYPE, px} from '../../components/base/tokens';
import {BAG, bagAbove, playedFrom} from '../../components/tetris/pieces';
import {BAG_ABOVE, standardWell} from '../../components/tetris/well';
import {CHAPTERS, chapter} from './film';
import {LOWER} from '../census-bounds/data';
import {BITS, KEEP, KEEP_BAG, LONGER} from './data';
import {historyList} from './parts';

export default chapter(5, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[4]!.title));
  const show = screens(view);
  const well = standardWell(true);
  well.set(KEEP);
  const filled = new Set(KEEP.flatMap(step => step.cells.map(([c, r]) => `${c},${r}`)));
  const bits = hidden(new Node({}));
  for (let c = 0; c < 10; c++) for (let r = 0; r < 20; r++) {
    bits.add(text({fontSize: TYPE.fine, fill: filled.has(`${c},${r}`) ? COLOR.ink : COLOR.second, text: filled.has(`${c},${r}`) ? '1' : '0', position: well.at(c, r)}));
  }
  well.node.add(bits);
  const bag = bagAbove(playedFrom(KEEP_BAG), ...BAG_ABOVE);
  view.add([head, well.node, bag]);

  // A cell is a bit; the bag is seven more.
  const cellBit = hidden(text({text: 'Each cell is one bit: filled or empty.', anchor: LEFT, position: px(13.6, 5.8)}));
  const board = hidden(text({fontSize: TYPE.large, text: `${BITS.board} bits for the board`, anchor: LEFT, position: px(13.6, 7.4)}));
  const bagBits = hidden(text({...mono, text: `+ ${BITS.bag} bits for the bag: ${BAG.map(name => (KEEP_BAG.includes(name) ? 1 : 0)).join(' ')}`, anchor: LEFT, position: px(13.6, 8.8)}));
  const total = hidden(text({fontSize: TYPE.display, text: `= ${BITS.state} bits`, anchor: LEFT, position: px(13.6, 10.8)}));

  // "How big is a state? Each cell is one bit, filled or empty. That's two
  // hundred bits. The bag adds seven more, for two hundred seven."
  yield* voice.say('bits');
  yield* show([cellBit, board, bagBits, total]);
  yield* all(enter(head), to(well.node, 1, TIME.move), enter(bag));
  yield* voice.at('one bit');
  yield* all(to(bits, 1, TIME.move), enter(cellBit));
  yield* voice.at('two hundred bits');
  yield* enter(board);
  yield* voice.at('seven more');
  yield* enter(bagBits);
  yield* voice.at('two hundred seven');
  note(5);
  yield* enter(total);

  // Lossless, so exactly 2^207.
  const there = hidden(text({text: 'state → bits → state: the same state', anchor: LEFT, position: px(13.6, 6.2)}));
  const back = hidden(text({text: 'bits → state → bits: the same bits', anchor: LEFT, position: px(13.6, 7.2)}));
  const exactly = hidden(text({fontSize: TYPE.display, text: `exactly 2${superscript(BITS.state)} states`, anchor: LEFT, position: px(13.6, 9.2)}));
  const names = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'bitsEquiv and standard_state_card in Markov.lean', anchor: LEFT, position: px(13.6, 10.6)}));

  // "Lean proves this encoding loses nothing. Turn a state into bits and back,
  // and you get the same state. Turn bits into a state and back, and you get
  // the same bits. So there are exactly two to the two hundred seven states."
  yield* voice.say('lossless');
  yield* show([there, back, exactly, names]);
  yield* voice.at('into bits');
  yield* enter(there);
  yield* voice.at('bits into');
  yield* enter(back);
  yield* voice.at('exactly');
  note(4);
  yield* all(enter(exactly), enter(names));

  // Game over and the announced piece.
  const over = hidden(text({text: `+ 1 state for game over: 2${superscript(BITS.state)} + 1`, anchor: LEFT, position: px(13.6, 12.4)}));
  const piece = hidden(text({text: `+ ${BITS.piece} bits for the announced piece`, anchor: LEFT, position: px(13.6, 13.4)}));
  const bound = hidden(text({fontSize: TYPE.large, text: `still at most 2${superscript(BITS.bound)}`, anchor: LEFT, position: px(13.6, 14.8)}));

  // "Add one state for game over, and three bits for the announced piece when
  // it's time to choose. That's still at most two to the two hundred ten."
  yield* voice.say('extra');
  view.add([over, piece, bound]);
  yield* voice.at('game over');
  yield* enter(over);
  yield* voice.at('three bits');
  yield* enter(piece);
  yield* voice.at('two hundred ten');
  yield* enter(bound);

  // Far fewer can happen.
  const every = hidden(text({text: 'These count every pattern, reachable or not.', anchor: LEFT, position: px(13.6, 6.2)}));
  // The census film's best proved lower bound, to the whole bit.
  const reach = hidden(text({fontSize: TYPE.display, text: `about 2${superscript(Math.floor(Math.max(...Object.values(LOWER))))}`, anchor: LEFT, position: px(13.6, 8.4)}));
  const census = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'boards can really happen: the census film', anchor: LEFT, position: px(13.6, 9.9)}));

  // "These count every pattern, reachable or not. From our last video, only
  // about two to the one ninety seven boards can really happen."
  yield* voice.say('reach');
  yield* all(...[over, piece, bound].map(node => to(node, 0, TIME.move)));
  yield* show([every, reach, census]);
  yield* voice.at('every pattern');
  yield* enter(every);
  yield* voice.at('one ninety seven');
  note(3);
  yield* all(enter(reach), enter(census));

  // A history grows; the state does not.
  const history = historyList(LONGER, 13.6, 6.2, 0.7);
  const grows = hidden(text({fontSize: TYPE.large, text: 'A history grows forever.', anchor: LEFT, position: px(21.4, 6.2)}));
  const fixed = hidden(text({fontSize: TYPE.large, text: `The state stays ${BITS.state} bits.`, anchor: LEFT, position: px(21.4, 8.0)}));

  // "What matters is that the state is finite, and fixed in size. A history
  // grows forever. The state never does."
  yield* voice.say('fixed');
  yield* show([...history, grows, fixed]);
  yield* voice.at('finite');
  yield* to(bits, STEP_BACK);
  yield* voice.at('grows forever');
  yield* all(enter(grows), sequence(0.18, ...history.map(line => to(line, 1, TIME.quick))));
  yield* voice.at('never does');
  yield* enter(fixed);
});
