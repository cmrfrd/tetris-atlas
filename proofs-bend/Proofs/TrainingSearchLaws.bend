import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Value.bend as Value
import ../Training/Candidates.bend as Candidates
import ../Training/Search.bend as Search
import ../Training/BoardEnvelope.bend as Envelope

# 20. Training search

# Guarantees: A decision node with no surviving placements backs up zero.
# Why it matters: A genuine loss never receives the model's estimate for a search cutoff.
law training_terminal_zero:
  for +turn: Game.Turn
  for +visits: Nat
  for +mass: F32
  for +seed: U32
  for -eval: Search.Evaluation
  {Search.leaf(Search.Node{turn,[],visits,mass},eval,seed) ==
    Search.Visit{eval,Search.Node{turn,[],visits,mass},seed,Some{0.0}} : Search.Visit}

def has_edge(edges: +List<Search.Edge>) -> Bool:
  match edges:
    case Nil{}: False{}
    case Con{head,tail}: True{}

# Guarantees: An in-bounds successful hard drop exists exactly when expansion
# would create an edge, even with successor deduplication.
# Why it matters: A network leaf is evaluated only for a live turn.
law training_deferred_leaf_is_live:
  for +limits: Envelope.Limits
  for +turn: Game.Turn
  for +moves: +List<Policy.AtlasMove>
  {Search.has_play_with(limits,moves,turn,False{}) == has_edge(Search.candidates_with(limits,turn,moves)) : Bool}

# Guarantees: A one-piece draw catalogue contains the result of the canonical draw, when available.
# Why it matters: The learner's probability model cannot insert a piece rejected by the bag rules.
law training_single_draw_catalog:
  for +state: Game.State
  for +piece: Game.Piece
  {Search.legal_draws([piece],state) == Search.keep_draw(Game.draw(state,piece),[]) : +List<Game.Turn>}

# Guarantees: A proposed turn support accepted by the exact checks yields safe finite legal new-game prefixes.
# Why it matters: The result depends only on the exact support and checker, regardless of model weights.
law training_verified_support:
  for +keys: Value.Keys()
  for +pieces: +List<Game.Piece>
  for +checked: {Candidates.verified(keys) == True{} : Bool}
  {Value.run(~Value.Keys(), ~Value.choose_key, keys, pieces)(Game.init()) == True{} : Bool}
