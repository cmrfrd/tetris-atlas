// Chapter 6 of the Markov-state film, "Memory never helps": a memoryless
// player and a history player; a history player that survives forever exists
// exactly when a memoryless one does. The proof: horizons, induction with the
// Markov step, compactness (König), and the safe solver.
import {Node, Rect} from '@canvas-commons/2d';
import {all, sequence} from '@canvas-commons/core';

import {LEFT, heading, plate, text, tint} from '../../components/base/base';
import {codePanel} from '../../components/base/code';
import {expression} from '../../components/base/expression';
import {screens} from '../../components/base/film';
import {enter, enterEach, hidden, note, to} from '../../components/base/motion';
import {COLOR, LINE, RADIUS, STEP_BACK, TIME, TYPE, U, px} from '../../components/base/tokens';
import {CHAPTERS, chapter} from './film';
import {STATEMENTS} from './data';
import {LEAN} from './parts';

export default chapter(6, function* (view, voice) {
  const head = hidden(heading(CHAPTERS[5]!.title));
  const show = screens(view);
  view.add(head);

  // Two kinds of player.
  const player = (name: string, sees: string, x: number) => {
    const node = hidden(new Node({}));
    const box = plate(name, [9.6 * U, 1.4 * U], tint(COLOR.sky));
    box.position(px(x, 6.4));
    node.add(box);
    node.add(text({fontSize: TYPE.small, text: `looks at ${sees}`, position: px(x, 7.9)}));
    node.add(text({fontSize: TYPE.small, fill: COLOR.second, text: 'and chooses a placement', position: px(x, 8.8)}));
    return node;
  };
  const memoryless = player('a memoryless player', 'the state and the announced piece', 9.6);
  const historyPlayer = player('a history player', 'the whole past and the announced piece', 22.4);
  const help = hidden(text({fontSize: TYPE.large, text: 'Can memory help?', position: px(16, 10.8)}));

  // "Now the real question. A memoryless player looks only at the state, plus
  // the announced piece. A history player may look at the whole past: every
  // piece, every move. Can memory help?"
  yield* voice.say('players');
  yield* show([memoryless, historyPlayer, help]);
  yield* enter(head);
  yield* voice.at('memoryless');
  yield* enter(memoryless);
  yield* voice.at('history player');
  yield* enter(historyPlayer);
  yield* voice.at('can memory');
  yield* enter(help);

  // What winning means.
  const winning = hidden(text({text: 'Winning: surviving forever, against every deal the bag allows.', position: px(16, 12.8)}));
  const unseen = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'each piece is seen only when it is announced, never before', position: px(16, 13.8)}));

  // "Winning means surviving forever against every deal the bag allows. The
  // player sees each piece only when it's announced, never the future."
  yield* voice.say('win');
  view.add([winning, unseen]);
  yield* to(help, STEP_BACK);
  yield* voice.at('surviving forever');
  yield* enter(winning);
  yield* voice.at('never the future');
  yield* enter(unseen);

  // The theorem.
  const {panel, lines, caption} = codePanel(STATEMENTS.history_survival_iff_memoryless, 4.6, 6.0, 23.4, LEAN, TYPE.fine);
  const easy = hidden(text({text: 'One way is easy: a memoryless player is a history player that ignores the past.', position: px(16, 12.4)}));

  // "Here's the theorem. A history player that survives forever exists, if
  // and only if a memoryless one does."
  yield* voice.say('theorem');
  yield* all(to(winning, 0, TIME.move), to(unseen, 0, TIME.move));
  yield* show([panel, ...lines, caption!, easy]);
  yield* voice.at('if and only if');
  yield* all(enter(panel), enterEach(lines, 0.1), enter(caption!));

  // "One direction is easy. A memoryless player is just a history player that ignores the past."
  yield* voice.say('easy');
  yield* voice.at('ignores');
  yield* enter(easy);

  // Horizons: nested sets of states safe for n moves.
  const ring = (i: number) => {
    const size: [number, number] = [(12.4 - i * 2.6) * U, (9.2 - i * 2.0) * U];
    return hidden((<Rect size={size} radius={RADIUS * 3} stroke={COLOR.ink} lineWidth={LINE} fill={i === 0 ? tint(COLOR.sky) : null} position={px(8.6, 10.4 + i * 0.25)} />) as Rect);
  };
  const rings = [0, 1, 2, 3].map(ring);
  const ringNames = ['safe for 0 moves: not lost', 'safe for 1 move', 'safe for 2 moves', '…'].map((words, i) => hidden(text({fontSize: TYPE.fine, text: words, position: px(8.6, 6.4 + i * 1.25)})));
  const empty = hidden(text({fontSize: TYPE.small, text: '● the empty board', position: px(8.6, 11.6)}));
  const define = [
    'A state is safe for n moves if it is not lost,',
    'and for every piece the bag can deal,',
    'some placement leads to a state safe for n − 1 moves.',
  ].map((words, i) => hidden(text({text: words, anchor: LEFT, position: px(16.2, 6.4 + i * 1.0)})));
  const induct = [
    'A history player survives n moves',
    '⇒ the empty board is safe for n moves:',
    'its move is the placement needed, and the',
    'Markov step lands the longer history on the next state.',
  ].map((words, i) => hidden(text({fontSize: TYPE.small, text: words, anchor: LEFT, position: px(16.2, 10.4 + i * 0.85)})));

  // "For the other direction, think in horizons. Call a state safe for n moves
  // if it isn't lost, and for every piece the bag can deal, some placement
  // leads to a state that's safe for n minus one moves."
  yield* voice.say('horizon');
  yield* show([...rings, ...ringNames, empty, ...define, ...induct]);
  yield* voice.at('horizons');
  yield* sequence(0.2, ...rings.map((r, i) => all(to(r, 1), to(ringNames[i]!, 1))));
  yield* voice.at('safe for n');
  yield* enter(define[0]!);
  yield* voice.at('every piece');
  yield* enter(define[1]!);
  yield* voice.at('n minus one');
  yield* enter(define[2]!);

  // "Suppose a history player survives n moves. By induction on n, the empty
  // board is safe for n moves. The move the player picks is the placement we
  // need, and by the Markov step, the history one move longer ends exactly at
  // the next state."
  yield* voice.say('induction');
  yield* all(...define.map(line => to(line, STEP_BACK)));
  yield* voice.at('survives n');
  yield* enter(induct[0]!);
  yield* voice.at('empty board');
  yield* all(enter(induct[1]!), enter(empty));
  yield* voice.at('the move');
  yield* enter(induct[2]!);
  yield* voice.at('markov step');
  yield* enter(induct[3]!);

  // Every horizon means forever; the solver.
  const forever = hidden(text({fontSize: TYPE.large, text: 'Safe at every horizon ⇒ safe forever.', position: px(16, 6.2)}));
  const konig = hidden(text({text: 'Each state has finitely many placements, so one works at every depth: König’s lemma.', position: px(16, 7.4)}));
  const solver = hidden(plate('in a safe state, for each piece, play a placement that stays safe', [24 * U, 1.4 * U], tint(COLOR.sky)));
  solver.position(px(16, 10.0));
  const solverName = hidden(text({fontSize: TYPE.small, fill: COLOR.second, text: 'the memoryless player, safeSolver: it only ever looks at the state', position: px(16, 11.4)}));

  // "Next, safe at every horizon means safe forever. Each state has only
  // finitely many placements, so some placement works at every depth. This is
  // König's lemma, proved earlier in the library."
  yield* voice.say('compact');
  yield* show([forever, konig, solver, solverName]);
  yield* voice.at('safe forever');
  // The one thing to notice here.
  note(4);
  yield* enter(forever);
  yield* voice.at('finitely');
  yield* enter(konig);

  // "The safe states are the ones where every piece has a placement that
  // stays safe. So the memoryless player is simple to describe: in a safe
  // state, for each piece, play a placement that stays safe. It only ever
  // looks at the state."
  yield* voice.say('solver');
  yield* all(to(forever, STEP_BACK), to(konig, STEP_BACK));
  yield* voice.at('simple to describe');
  yield* enter(solver);
  yield* voice.at('only ever');
  yield* enter(solverName);

  // The chain, as one line.
  const chain = expression(['the history player wins every horizon', '⇒', 'the empty board is safe', '⇒', 'a memoryless player wins forever'], 16, 14.4, TYPE.small);
  chain.parts.forEach(part => part.opacity(0));

  // "Put together: the history player wins every horizon, so the empty board
  // is safe, so a memoryless player wins forever."
  yield* voice.say('chain');
  view.add(chain.node);
  chain.node.opacity(1);
  yield* all(to(solver, STEP_BACK), to(solverName, STEP_BACK));
  for (const [i, cue] of ['wins every', 'empty board', 'memoryless player'].entries()) {
    yield* voice.at(cue);
    yield* all(...chain.parts.slice(Math.max(0, 2 * i - 1), 2 * i + 1).map(part => to(part, 1)));
  }
});
