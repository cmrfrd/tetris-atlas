import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Training/Search.bend as Search
import ../Training/BoardEnvelope.bend as Envelope
import ./TrainingSearchLaws.bend as Laws
import ./Equality.bend as Eq
import ./Value.bend as ValueProof
import ./ValueLaws.bend as ValueLaws
import ../Tetris/Value.bend as Value

# 20. Training search

def Laws.training_terminal_zero(turn,visits,mass,seed,eval):
  {==}

def nonempty_if_repeated(move: Policy.AtlasMove, state: Game.State, lines: Nat, head: Search.Edge,
  tail: +List<Search.Edge>, repeated: Bool) ->
  {Laws.has_edge(Search.new_edge(Con{head,tail},move,state,lines,repeated)) == True{} : Bool}:
  match repeated:
    case True{}: {==}
    case False{}: {==}

def nonempty_added(+move: Policy.AtlasMove, +outcome: Game.Outcome, +edges: +List<Search.Edge>) ->
  {Laws.has_edge(Search.add_edge(move,outcome,edges)) == Bool.or(Search.played(outcome),Laws.has_edge(edges)) : Bool}:
  match outcome edges:
    case Game.Invalid{} _: {==}
    case Game.TopOut{} _: {==}
    case Game.Played{state,lines} Nil{}: {==}
    case Game.Played{+state,+lines} Con{+head,+tail}:
      nonempty_if_repeated(move,state,lines,head,tail,Search.already_present(state,lines,Con{head,tail}))

def has_play_after(+limits: Envelope.Limits, +turn: Game.Turn, +moves: +List<Policy.AtlasMove>, +found: Bool) ->
  {Search.has_play_with(limits,moves,turn,found) == Bool.or(found,Search.has_play_with(limits,moves,turn,False{})) : Bool}:
  match moves found:
    case Nil{} False{}: {==}
    case Nil{} True{}: {==}
    case Con{head,tail} False{}: {==}
    case Con{head,tail} True{}: {==}

def Laws.training_deferred_leaf_is_live(limits,turn,moves):
  match moves:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +outcome = Envelope.play(limits,turn,head)
      +played = Search.played(outcome)
      +edges = Search.candidates_with(limits,turn,tail)
      +remaining = Search.has_play_with(limits,tail,turn,False{})
      +combined = Bool.or(played,Laws.has_edge(edges))
      +added = Laws.has_edge(Search.add_edge(head,outcome,edges))
      Equal.trans(Bool,Search.has_play_with(limits,tail,turn,played),Bool.or(played,remaining),added,
        has_play_after(limits,turn,tail,played),
        Equal.trans(Bool,Bool.or(played,remaining),combined,added,
          Equal.cong(Bool,Bool,flag => Bool.or(played,flag),remaining,Laws.has_edge(edges),
            Laws.training_deferred_leaf_is_live(limits,turn,tail)),
          Equal.sym(Bool,added,combined,nonempty_added(head,outcome,edges))))

def Laws.training_single_draw_catalog(state,piece):
  {==}

def Laws.training_verified_support(keys,pieces,checked):
  +closed = Value.keys_closed(keys,keys)
  +entry = Value.keys_entry(keys)
  ValueLaws.value_keys_verified_new_game(keys,pieces,
    Eq.and_left(closed,entry,checked),Eq.and_right(closed,entry,checked))
