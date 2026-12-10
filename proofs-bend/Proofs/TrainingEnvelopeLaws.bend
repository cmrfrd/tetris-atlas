import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Reflection.bend as Reflection
import ../Training/BoardEnvelope.bend as Envelope
import ../Training/Metrics.bend as Metrics

# 20. Training search

# Horizontal reflection preserves the measured caps on each settled board.
law training_reflection_preserves_envelope:
  for +limits: Envelope.Limits
  for +board: Game.Board
  {Envelope.accepts(limits,Metrics.surface(Reflection.board(board))) ==
    Envelope.accepts(limits,Metrics.surface(board)) : Bool}

# Reflecting a hard-drop outcome preserves the result of the envelope guard.
law training_reflection_commutes_with_restriction:
  for +limits: Envelope.Limits
  for +outcome: Game.Outcome
  {Reflection.outcome(Envelope.restrict(limits,outcome)) ==
    Envelope.restrict(limits,Reflection.outcome(outcome)) : Game.Outcome}


# A checked equality for the raw reflection also holds after both caps.
law training_reflection_lifts_outcome:
  for +limits: Envelope.Limits
  for +ordinary: Game.Outcome
  for +mirrored: Game.Outcome
  for same: {Reflection.outcome(ordinary) == mirrored : Game.Outcome}
  {Reflection.outcome(Envelope.restrict(limits,ordinary)) ==
    Envelope.restrict(limits,mirrored) : Game.Outcome}
