import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/Equality.bend as Exact
import ./Equality.bend as E
import ./Policy.bend as Policy
import ./ReturnRowAddress.bend as NatProof
import ../Tetris/Predecessor.bend as Pre
import ../Tetris/Placement.bend as Placement
import ./Predecessor.bend as PreProof
import ./ReturnSearch.bend as SearchProof

def admit_spec(+move: P.AtlasMove, +state: G.State, +lines: Nat, +prior: +List<S.Placement>,
  +fits: Bool) ->
  {S.admit(move, state, lines, prior, fits) ==
    S.keep(move, state, lines, prior, Bool.and(fits, Bool.not(S.seen(state, lines, prior)))) : +List<S.Placement>}:
  match fits:
    case False{}: {==}
    case True{}: {==}

def or_later(a: Bool, +b: Bool, yes: {b == True{} : Bool}) ->
  {Bool.or(a, b) == True{} : Bool}:
  match a:
    case False{}: yes
    case True{}: {==}

def keep_preserves(+state: G.State, +lines: Nat, +move: P.AtlasMove,
  +new: G.State, +count: Nat, +prior: +List<S.Placement>, fresh: Bool,
  yes: {S.seen(state, lines, prior) == True{} : Bool}) ->
  {S.seen(state, lines, S.keep(move, new, count, prior, fresh)) == True{} : Bool}:
  match fresh:
    case False{}: yes
    case True{}: or_later(S.same_result(state, lines, S.Placement{move, new, count}),
      S.seen(state, lines, prior), yes)

def add_preserves(+state: G.State, +lines: Nat, +move: P.AtlasMove,
  +outcome: G.Outcome, +prior: +List<S.Placement>, yes: {S.seen(state, lines, prior) == True{} : Bool}) ->
  {S.seen(state, lines, S.add_outcome(move, outcome, prior)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}: yes
    case G.TopOut{}: yes
    case G.Played{+new, +count}:
      +fresh = Bool.and(S.within(new), Bool.not(S.seen(new, count, prior)))
      %Equal.sym(+List<S.Placement>, S.admit(move, new, count, prior, S.within(new)),
        S.keep(move, new, count, prior, fresh), admit_spec(move, new, count, prior, S.within(new))) :
        {S.seen(state, lines, _) == True{} : Bool}
      keep_preserves(state, lines, move, new, count, prior, fresh, yes)

def scan_preserves(+moves: +List<P.AtlasMove>, +turn: G.Turn, +state: G.State,
  +lines: Nat, +prior: +List<S.Placement>, yes: {S.seen(state, lines, prior) == True{} : Bool}) ->
  {S.seen(state, lines, S.scan(moves, turn, prior)) == True{} : Bool}:
  match moves:
    case Nil{}: yes
    case Con{+move, rest}:
      scan_preserves(rest, turn, state, lines, S.add_outcome(move, P.play_move(turn, move), prior),
        add_preserves(state, lines, move, P.play_move(turn, move), prior, yes))

def keep_seen(+state: G.State, +lines: Nat, +move: P.AtlasMove, +prior: +List<S.Placement>,
  seen: Bool, aligned: {S.seen(state, lines, prior) == seen : Bool}) ->
  {S.seen(state, lines, S.keep(move, state, lines, prior, Bool.not(seen))) == True{} : Bool}:
  match seen:
    case True{}: aligned
    case False{}:
      %Equal.sym(Bool, S.same_result(state, lines, S.Placement{move, state, lines}), True{},
        Policy.and_intro(Exact.state_same(state, state), Nat.is_eq(lines, lines),
          E.state_refl(state), NatProof.eq_refl(lines))) :
        {Bool.or(_, S.seen(state, lines, prior)) == True{} : Bool}
      {==}

def add_seen(+state: G.State, +lines: Nat, +move: P.AtlasMove, +prior: +List<S.Placement>,
  fits: {S.within(state) == True{} : Bool}) ->
  {S.seen(state, lines, S.add_outcome(move, G.Played{state, lines}, prior)) == True{} : Bool}:
  %Equal.sym(Bool, S.within(state), True{}, fits) :
    {S.seen(state, lines, S.admit(move, state, lines, prior, _)) == True{} : Bool}
  keep_seen(state, lines, move, prior, S.seen(state, lines, prior), {==})

def scan_covers(+moves: +List<P.AtlasMove>, +turn: G.Turn, +move: P.AtlasMove,
  +state: G.State, +lines: Nat, +prior: +List<S.Placement>,
  listed: Exact.Member(P.AtlasMove, move, moves),
  played: {P.play_move(turn, move) == G.Played{state, lines} : G.Outcome},
  fits: {S.within(state) == True{} : Bool}) ->
  {S.seen(state, lines, S.scan(moves, turn, prior)) == True{} : Bool}:
  match moves:
    case Nil{}: Empty.absurd({S.seen(state, lines, prior) == True{} : Bool}, listed)
    case Con{+head, +tail}:
      match listed:
        case Inl{same}:
          %same : {S.seen(state, lines, S.scan(tail, turn, S.add_outcome(_, P.play_move(turn, _), prior))) == True{} : Bool}
          %Equal.sym(G.Outcome, P.play_move(turn, move), G.Played{state, lines}, played) :
            {S.seen(state, lines, S.scan(tail, turn, S.add_outcome(move, _, prior))) == True{} : Bool}
          scan_preserves(tail, turn, state, lines, S.add_outcome(move, G.Played{state, lines}, prior),
            add_seen(state, lines, move, prior, fits))
        case Inr{rest}:
          scan_covers(tail, turn, move, state, lines, S.add_outcome(head, P.play_move(turn, head), prior),
            rest, played, fits)

def legal_covered(+board: G.Board, +bag: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +state: G.State, +lines: Nat,
  valid: {Nat.is_le(column, Nat.sub(10n, Placement.shape_width(G.shape(piece, rotation)))) == True{} : Bool},
  played: {G.play(G.Turn{board, bag, piece}, rotation, column) == G.Played{state, lines} : G.Outcome},
  fits: {S.within(state) == True{} : Bool}) ->
  {S.seen(state, lines, S.unique_placements(G.Turn{board, bag, piece}, piece)) == True{} : Bool}:
  +turn : G.Turn = G.Turn{board, bag, piece}
  +rep : P.AtlasMove = P.AtlasMove{Pre.representative_rotation(piece, rotation), column}
  %Equal.sym(+List<S.Placement>, S.unique_placements(turn, piece), S.scan(Pre.actions(piece), turn, []), SearchProof.direct_scan(piece, turn)) : {S.seen(state, lines, _) == True{} : Bool}
  scan_covers(Pre.actions(piece), turn, rep, state, lines, [],
    PreProof.actions_complete(piece, rotation, column, valid),
    Equal.trans(G.Outcome, P.play_move(turn, rep), G.play(turn, rotation, column), G.Played{state, lines},
      PreProof.play_representative(board, bag, piece, rotation, column), played), fits)

def keep_distinct(+move: P.AtlasMove, +state: G.State, +lines: Nat,
  +prior: +List<S.Placement>, +fresh: Bool,
  justified: {fresh == True{} : Bool} -> {Bool.not(S.seen(state, lines, prior)) == True{} : Bool},
  +distinct: {S.distinct(prior) == True{} : Bool}) ->
  {S.distinct(S.keep(move, state, lines, prior, fresh)) == True{} : Bool}:
  match fresh:
    case False{}: distinct
    case True{}: Policy.and_intro(Bool.not(S.seen(state, lines, prior)), S.distinct(prior),
      justified({==}), distinct)

def add_distinct(+move: P.AtlasMove, +outcome: G.Outcome, +prior: +List<S.Placement>,
  distinct: {S.distinct(prior) == True{} : Bool}) ->
  {S.distinct(S.add_outcome(move, outcome, prior)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}: distinct
    case G.TopOut{}: distinct
    case G.Played{+state, +lines}:
      +new = Bool.not(S.seen(state, lines, prior))
      +fresh = Bool.and(S.within(state), new)
      %Equal.sym(+List<S.Placement>, S.admit(move, state, lines, prior, S.within(state)),
        S.keep(move, state, lines, prior, fresh), admit_spec(move, state, lines, prior, S.within(state))) :
        {S.distinct(_) == True{} : Bool}
      keep_distinct(move, state, lines, prior, fresh,
        yes => E.and_right(S.within(state), new, yes), distinct)

def scan_distinct(+moves: +List<P.AtlasMove>, +turn: G.Turn, +prior: +List<S.Placement>,
  distinct: {S.distinct(prior) == True{} : Bool}) ->
  {S.distinct(S.scan(moves, turn, prior)) == True{} : Bool}:
  match moves:
    case Nil{}: distinct
    case Con{+move, rest}:
      +outcome = P.play_move(turn, move)
      scan_distinct(rest, turn, S.add_outcome(move, outcome, prior),
        add_distinct(move, outcome, prior, distinct))

def unique(+turn: G.Turn, +piece: G.Piece) ->
  {S.distinct(S.unique_placements(turn, piece)) == True{} : Bool}:
  %Equal.sym(+List<S.Placement>, S.unique_placements(turn, piece), S.scan(Pre.actions(piece), turn, []), SearchProof.direct_scan(piece, turn)) : {S.distinct(_) == True{} : Bool}
  scan_distinct(Pre.actions(piece), turn, [], {==})
