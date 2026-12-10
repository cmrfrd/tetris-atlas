import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Value.bend as Value

# 15. Value functions and safety

# Guarantees: at a positive threshold, pointwise inclusion of passing turns
# and inclusion of the unavailable-draw fallback preserve a passing
# continuation.
# Why it matters: replacing a score by one that admits more complete visible
# turns cannot invalidate a move already certified safe.
law value_continuation_threshold_monotone:
  for ~DF: Data
  for ~scoreF: DF -> Game.Turn -> Nat
  for ~DG: Data
  for ~scoreG: DG -> Game.Turn -> Nat
  for ~ctxF: DF
  for ~ctxG: DG
  for ~lower: Nat
  for ~capF: Nat
  for ~capG: Nat
  for ~cap_included:
    Value.AtLeast(1n+lower, capF) ->
      Value.AtLeast(1n+lower, capG)
  for ~included:
    @+next: Game.Turn ->
      Value.AtLeast(1n+lower, scoreF(ctxF, next)) ->
        Value.AtLeast(1n+lower, scoreG(ctxG, next))
  for +turn: Game.Turn
  for passing:
    Value.AtLeast(1n+lower,
      Value.continuation(~DF, ~scoreF, ctxF, capF, turn))
  Value.AtLeast(1n+lower,
    Value.continuation(~DG, ~scoreG, ctxG, capG, turn))

# Guarantees: mutual inclusion of passing turns and fallback values makes two
# continuations agree on pass or fail at a positive threshold.
# Why it matters: a compact score and an exact score can represent the same
# safe region without assigning equal numeric values.
law value_continuation_threshold_extensional:
  for ~DF: Data
  for ~scoreF: DF -> Game.Turn -> Nat
  for ~DG: Data
  for ~scoreG: DG -> Game.Turn -> Nat
  for ~ctxF: DF
  for ~ctxG: DG
  for ~lower: Nat
  for ~capF: Nat
  for ~capG: Nat
  for ~cap_fwd:
    Value.AtLeast(1n+lower, capF) ->
      Value.AtLeast(1n+lower, capG)
  for ~cap_bwd:
    Value.AtLeast(1n+lower, capG) ->
      Value.AtLeast(1n+lower, capF)
  for ~fwd:
    @+next: Game.Turn ->
      Value.AtLeast(1n+lower, scoreF(ctxF, next)) ->
        Value.AtLeast(1n+lower, scoreG(ctxG, next))
  for ~bwd:
    @+next: Game.Turn ->
      Value.AtLeast(1n+lower, scoreG(ctxG, next)) ->
        Value.AtLeast(1n+lower, scoreF(ctxF, next))
  for +turn: Game.Turn
  (Value.AtLeast(1n+lower,
      Value.continuation(~DF, ~scoreF, ctxF, capF, turn)) ->
    Value.AtLeast(1n+lower,
      Value.continuation(~DG, ~scoreG, ctxG, capG, turn))) &
  (Value.AtLeast(1n+lower,
      Value.continuation(~DG, ~scoreG, ctxG, capG, turn)) ->
    Value.AtLeast(1n+lower,
      Value.continuation(~DF, ~scoreF, ctxF, capF, turn)))
