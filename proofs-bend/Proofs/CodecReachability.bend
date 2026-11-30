import Base
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Cells.bend as Cells
import ../Tetris/Equality.bend as E
import ../Tetris/Game.bend as G
import ../Tetris/InverseGrid.bend as Grid
import ../Tetris/Placement.bend as Place
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as Placements
import ../Tetris/State.bend as S
import ../Tetris/History.bend as H
import ../Tetris/Occupancy.bend as O
import ./Arithmetic.bend as A
import ./Bag.bend as Bag
import ./Equality.bend as Eq
import ./InverseGrid.bend as Geometry
import ./GameHistory.bend as GameHistory
import ./OccupancyDrop.bend as Packed
import ./Predecessor.bend as Legal
import ./StateHistory.bend as StateHistory
import ./CodecReachabilityLaws.bend as Laws
import ./CapFamily.bend as Caps
import ../Examples/CodecReachability.bend as Fixture

def any_left(rest: Unit -> Bool, hit: Bool, ok: {hit == True{} : Bool}) ->
  {List.any.if(rest, hit) == True{} : Bool}:
  match hit:
    case True{}: {==}
    case False{}: Empty.absurd({List.any.if(rest, False{}) == True{} : Bool}, A.false_true(ok))

def any_right(rest: Unit -> Bool, hit: Bool, found: {rest(Unit{}) == True{} : Bool}) ->
  {List.any.if(rest, hit) == True{} : Bool}:
  match hit:
    case True{}: {==}
    case False{}: found

def any_member(~X: Data, ~D: Data, ~test: @+context: D -> @+value: X -> Bool, +context: D,
  +value: X, +values: +List<X>, member: E.Member(X, value, values),
  yes: {test(context, value) == True{} : Bool}) ->
  {Reach.any(~X, ~D, ~test, context, values) == True{} : Bool}:
  match values:
    case Nil{}: Empty.absurd({Reach.any(~X, ~D, ~test, context, []) == True{} : Bool}, member)
    case Con{+head, +rest}:
      match member:
        case Inl{same}:
          %same : {Reach.any(~X, ~D, ~test, context, Con{_, rest}) == True{} : Bool}
          any_left(unit => Reach.any(~X, ~D, ~test, context, rest), test(context, value), yes)
        case Inr{in_tail}:
          any_right(unit => Reach.any(~X, ~D, ~test, context, rest), test(context, head),
            any_member(~X, ~D, ~test, context, value, rest, in_tail, yes))

def all_pieces(piece: G.Piece) -> E.Member(G.Piece, piece, G.pieces()):
  match piece:
    case G.O{}: Inl{{==}}
    case G.I{}: Inr{Inl{{==}}}
    case G.S{}: Inr{Inr{Inl{{==}}}}
    case G.Z{}: Inr{Inr{Inr{Inl{{==}}}}}
    case G.T{}: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case G.L{}: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case G.J{}: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}

def finish_ignores_bag(+target: G.Board, +bag: U32, +board: G.Board, +lines: Nat, lost: Bool) ->
  {Reach.matches(target, G.finish_if(board, bag, lines, lost)) ==
    Reach.matches(target, G.finish_if(board, 0, lines, lost)) : Bool}:
  match lost:
    case True{}: {==}
    case False{}: {==}

def cleared_ignores_bag(+target: G.Board, +bag: U32, cleared: G.Board & Nat) ->
  {Reach.matches(target, G.finish(bag, cleared)) == Reach.matches(target, G.finish(0, cleared)) : Bool}:
  (+board, lines) = cleared
  finish_ignores_bag(target, bag, board, lines, G.is_lost(board))

def place_ignores_bag(+target: G.Board, +board: G.Board, +bag: U32, +shape: G.Shape, +column: Nat, valid: Bool) ->
  {Reach.matches(target, G.play_if(board, bag, shape, column, valid)) ==
    Reach.matches(target, G.play_if(board, 0, shape, column, valid)) : Bool}:
  match valid:
    case False{}: {==}
    case True{}:
      +merged = G.merge(board, shape, column)
      +rows = G.full_rows(merged)
      cleared_ignores_bag(target, bag, G.clear(4n, rows, merged, 0n, U32.is_zero(rows)))

def shape_ignores_bag(+target: G.Board, +board: G.Board, +bag: U32, +shape: G.Shape, +column: Nat) ->
  {Reach.matches(target, G.play_shape(board, bag, shape, column)) ==
    Reach.matches(target, G.play_shape(board, 0, shape, column)) : Bool}:
  match shape:
    case G.Shape{a, b, c, d, +width}:
      place_ignores_bag(target, board, bag, G.Shape{a, b, c, d, width}, column, Nat.is_le(column, Nat.sub(10n, width)))

def admissible_normal(+cap: Nat, +board: G.Board, allowed: {Reach.parent_allowed(cap, board) == True{} : Bool}) ->
  {G.full_rows(board) == 0 : U32}:
  +fits = Reach.fits(cap, board)
  +zero = U32.is_zero(G.full_rows(board))
  +extra = Bool.and(Bool.not(G.is_lost(board)), O.packed(board))
  Eq.column_sound(G.full_rows(board), 0, Eq.and_left(zero, extra, Eq.and_right(fits, Bool.and(zero, extra), allowed)))

def not_not_false(flag: Bool, ok: {Bool.not(flag) == True{} : Bool}) -> {flag == False{} : Bool}:
  match flag:
    case True{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(ok))
    case False{}: {==}

def admissible_live(+cap: Nat, +board: G.Board, allowed: {Reach.parent_allowed(cap, board) == True{} : Bool}) ->
  {G.is_lost(board) == False{} : Bool}:
  +fits = Reach.fits(cap, board)
  +zero = U32.is_zero(G.full_rows(board))
  +not_lost = Bool.not(G.is_lost(board))
  +packed = O.packed(board)
  not_not_false(G.is_lost(board), Eq.and_left(not_lost, packed,
    Eq.and_right(zero, Bool.and(not_lost, packed), Eq.and_right(fits, Bool.and(zero, Bool.and(not_lost, packed)), allowed))))

def replay_match(+parent: G.Board, +bag: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +child: G.State, +lines: Nat,
  replay: {G.play(G.Turn{parent, bag, piece}, rotation, column) == G.Played{child, lines} : G.Outcome}) ->
  {Reach.matches(S.state_board(child), G.play(G.Turn{parent, 0, piece}, rotation, column)) == True{} : Bool}:
  match child:
    case G.State{+child_board, child_bag}:
      +original = G.play(G.Turn{parent, bag, piece}, rotation, column)
      +target = G.play(G.Turn{parent, 0, piece}, rotation, column)
      %shape_ignores_bag(child_board, parent, bag, G.shape(piece, rotation), column) : {_ == True{} : Bool}
      %Equal.sym(G.Outcome, original, G.Played{G.State{child_board, child_bag}, lines}, replay) :
        {Reach.matches(child_board, _) == True{} : Bool}
      Eq.board_refl(child_board)

def legal_hit(+cap: Nat, +parent: G.Board, +piece: G.Piece, +move: P.AtlasMove, +child: G.Board,
  allowed: {Reach.parent_allowed(cap, parent) == True{} : Bool},
  matches: {Reach.matches(child, P.play_move(G.Turn{parent, 0, piece}, move)) == True{} : Bool}) ->
  {Reach.replay_if(child, parent, piece, move, Reach.parent_allowed(cap, parent)) == True{} : Bool}:
  %Equal.sym(Bool, Reach.parent_allowed(cap, parent), True{}, allowed) :
    {Reach.replay_if(child, parent, piece, move, _) == True{} : Bool}
  matches

def replay_candidate(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +cap: Nat, +parent: G.Board, +piece: G.Piece, +move: P.AtlasMove, +child: G.Board,
  allowed: {Reach.parent_allowed(cap, parent) == True{} : Bool},
  keep: {consider(child, parent) == True{} : Bool},
  matches: {Reach.matches(child, P.play_move(G.Turn{parent, 0, piece}, move)) == True{} : Bool}) ->
  {Reach.candidate(~consider, Reach.MoveQuery{Reach.PieceQuery{Reach.Target{cap, child}, piece}, move}, parent) == True{} : Bool}:
  +hit = Reach.replay_if(child, parent, piece, move, Reach.parent_allowed(cap, parent))
  %Equal.sym(Bool, hit, True{}, legal_hit(cap, parent, piece, move, child, allowed, matches)) :
    {Reach.keep_hit(~consider, child, parent, _) == True{} : Bool}
  keep

def at_shift(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +cap: Nat, +child: G.Board, +piece: G.Piece, +parent: G.Board, +move: P.AtlasMove, +shift: Nat,
  board: Grid.BoardMember(parent, Grid.parents(child, piece, move, shift)),
  replay: {Reach.candidate(~consider, Reach.MoveQuery{Reach.PieceQuery{Reach.Target{cap, child}, piece}, move}, parent) == True{} : Bool}) ->
  {Reach.shift_has_parent(~consider, Reach.MoveQuery{Reach.PieceQuery{Reach.Target{cap, child}, piece}, move}, shift) == True{} : Bool}:
  any_member(~G.Board, ~Reach.MoveQuery, ~Reach.candidate(~consider), Reach.MoveQuery{Reach.PieceQuery{Reach.Target{cap, child}, piece}, move},
    parent, Grid.parents(child, piece, move, shift), board, replay)

def at_move(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +query: Reach.PieceQuery, +move: P.AtlasMove, +shift: Nat,
  landing: Grid.ShiftMember(shift, Grid.shifts()),
  found: {Reach.shift_has_parent(~consider, Reach.MoveQuery{query, move}, shift) == True{} : Bool}) ->
  {Reach.move_has_parent(~consider, query, move) == True{} : Bool}:
  any_member(~Nat, ~Reach.MoveQuery, ~Reach.shift_has_parent(~consider), Reach.MoveQuery{query, move}, shift, Grid.shifts(), landing, found)

def at_piece(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +target: Reach.Target, +piece: G.Piece, +move: P.AtlasMove,
  action: Placements.ActionMember(move, Placements.actions(piece)),
  found: {Reach.move_has_parent(~consider, Reach.PieceQuery{target, piece}, move) == True{} : Bool}) ->
  {Reach.piece_has_parent(~consider, target, piece) == True{} : Bool}:
  any_member(~P.AtlasMove, ~Reach.PieceQuery, ~Reach.move_has_parent(~consider), Reach.PieceQuery{target, piece}, move, Placements.actions(piece), action, found)

def at_target(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +cap: Nat, +child: G.Board, +piece: G.Piece, +pieces: +List<G.Piece>,
  member: E.Member(G.Piece, piece, pieces),
  found: {Reach.piece_has_parent(~consider, Reach.Target{cap, child}, piece) == True{} : Bool}) ->
  {Reach.scan_where(~consider, cap, child, pieces) == True{} : Bool}:
  any_member(~G.Piece, ~Reach.Target, ~Reach.piece_has_parent(~consider), Reach.Target{cap, child}, piece, pieces, member, found)

def found(~consider: @+target: G.Board -> @+parent: G.Board -> Bool, +cap: Nat, +child: G.Board, +piece: G.Piece, +parent: G.Board, +move: P.AtlasMove, +shift: Nat,
  action: Placements.ActionMember(move, Placements.actions(piece)),
  landing: Grid.ShiftMember(shift, Grid.shifts()),
  board: Grid.BoardMember(parent, Grid.parents(child, piece, move, shift)),
  matches: {Reach.candidate(~consider, Reach.MoveQuery{Reach.PieceQuery{Reach.Target{cap, child}, piece}, move}, parent) == True{} : Bool}) ->
  {Reach.scan_where(~consider, cap, child, G.pieces()) == True{} : Bool}:
  at_target(~consider, cap, child, piece, G.pieces(), all_pieces(piece), at_piece(~consider, Reach.Target{cap, child}, piece, move, action,
    at_move(~consider, Reach.PieceQuery{Reach.Target{cap, child}, piece}, move, shift, landing,
      at_shift(~consider, cap, child, piece, parent, move, shift, board, matches))))

def Laws.codec_predecessor_scan_where_complete(consider, cap, parent, bag, piece, move, child, lines, allowed, keep, replay):
  match move:
    case P.AtlasMove{+rotation, +column}:
      +canonical = Placements.representative_rotation(piece, rotation)
      +move = {P.AtlasMove{canonical, column} : P.AtlasMove}
      +shape = G.shape(piece, canonical)
      +live = admissible_live(cap, parent, allowed)
      +selected = Equal.trans(G.Outcome,
        G.play(G.Turn{parent, bag, piece}, canonical, column),
        G.play(G.Turn{parent, bag, piece}, rotation, column),
        G.Played{child, lines}, Legal.play_representative(parent, bag, piece, rotation, column), replay)
      found(~consider, cap, S.state_board(child), piece, parent, move,
        Place.landing_shift(G.read_window(column, parent), shape),
        Legal.actions_complete(piece, rotation, column,
          Geometry.play_shape_fits(parent, bag, G.shape(piece, rotation), column, child, lines, replay)),
        Geometry.live_shift(parent, piece, canonical, column, live),
        Geometry.bucket_contains(parent, bag, piece, canonical, column, child, lines, live, admissible_normal(cap, parent, allowed), selected),
        replay_candidate(~consider, cap, parent, piece, move, S.state_board(child), allowed, keep,
          replay_match(parent, bag, piece, canonical, column, child, lines, selected)))

def forget_filter(+cap: Nat, +board: G.Board, +pieces: +List<G.Piece>,
  exact: {Reach.scan_where(~Reach.all_parents, cap, board, pieces) == True{} : Bool}) ->
  {Reach.scan(cap, board, pieces) == True{} : Bool}:
  exact

def Laws.codec_predecessor_scan_complete(cap, parent, bag, piece, move, child, lines, allowed, replay):
  forget_filter(cap, S.state_board(child), G.pieces(),
    Laws.codec_predecessor_scan_where_complete(~Reach.all_parents, cap, parent, bag, piece, move, child, lines, allowed, {==}, replay))

type LastDropAt<-cap: Nat, -child: G.State, +origin: G.Board> is Type:
  LastDropAt{parent: G.Board, parent_same: {parent == origin : G.Board}, bag: U32, piece: G.Piece,
    move: P.AtlasMove, lines: Nat,
    allowed: {Reach.parent_allowed(cap, parent) == True{} : Bool},
    replay: {P.play_move(G.Turn{parent, bag, piece}, move) == G.Played{child, lines} : G.Outcome}}

type LastDrop<-cap: Nat, -child: G.State> is Type:
  LastDrop{origin: G.Board, witness: LastDropAt<cap, child, origin>}

def through_draw_at(+cap: Nat, +parent: G.Board, +drawn: Maybe<&2, G.Turn>, +rotation: G.Rotation, +column: Nat,
  +child: G.State, +lines: Nat,
  allowed: {Reach.parent_allowed(cap, parent) == True{} : Bool},
  effect: GameHistory.DrawBoard(parent, drawn),
  accepted: {S.play_draw(drawn, rotation, column) == G.Played{child, lines} : G.Outcome}) -> LastDropAt<cap, child, parent>:
  match drawn:
    case None{}:
      Empty.absurd(LastDropAt<cap, child, parent>,
        A.false_true(Equal.cong(G.Outcome, Bool, GameHistory.played, G.Invalid{}, G.Played{child, lines}, accepted)))
    case Some{G.Turn{+actual, bag, piece}}:
      +same = {effect : {actual == parent : G.Board}}
      LastDropAt{actual, same, bag, piece, P.AtlasMove{rotation, column}, lines,
        Equal.trans(Bool, Reach.parent_allowed(cap, actual), Reach.parent_allowed(cap, parent), True{},
          Equal.cong(G.Board, Bool, board => Reach.parent_allowed(cap, board), actual, parent, same), allowed), accepted}

def entry_allowed(+cap: Nat, +board: G.Board, valid: S.BoardValid(board),
  fits: {Reach.fits(cap, board) == True{} : Bool},
  packed: {O.packed(board) == True{} : Bool}) -> {Reach.parent_allowed(cap, board) == True{} : Bool}:
  (normalized, live) = valid
  %Equal.sym(Bool, Reach.fits(cap, board), True{}, fits) :
    {Bool.and(_, Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(G.is_lost(board)), O.packed(board)))) == True{} : Bool}
  %Equal.sym(U32, G.full_rows(board), 0, normalized) :
    {Bool.and(U32.is_zero(_), Bool.and(Bool.not(G.is_lost(board)), O.packed(board))) == True{} : Bool}
  %Equal.sym(Bool, G.is_lost(board), False{}, live) :
    {Bool.and(Bool.not(_), O.packed(board)) == True{} : Bool}
  packed

def actual_last_at(+cap: Nat, +start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +child: G.State, +lines: Nat, valid: S.StateValid(start),
  fits: {Reach.fits(cap, S.state_board(start)) == True{} : Bool},
  packed: {O.packed(S.state_board(start)) == True{} : Bool},
  accepted: {S.play_draw(G.draw(start, piece), rotation, column) == G.Played{child, lines} : G.Outcome}) ->
  LastDropAt<cap, child, S.state_board(start)>:
  match start:
    case G.State{+board, +bag}:
      (board_valid, bag_valid) = valid
      +drawn = G.draw(G.State{board, bag}, piece)
      through_draw_at(cap, board, drawn, rotation, column, child, lines, entry_allowed(cap, board, board_valid, fits, packed),
        GameHistory.draw_board(board, piece, drawn, Bag.draw_effect(board, bag, piece)), accepted)

def actual_last(+cap: Nat, +start: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +child: G.State, +lines: Nat, valid: S.StateValid(start),
  fits: {Reach.fits(cap, S.state_board(start)) == True{} : Bool},
  packed: {O.packed(S.state_board(start)) == True{} : Bool},
  accepted: {S.play_draw(G.draw(start, piece), rotation, column) == G.Played{child, lines} : G.Outcome}) ->
  LastDrop<cap, child>:
  +origin = {S.state_board(start) : G.Board}
  LastDrop{origin, actual_last_at(cap, start, piece, rotation, column, child, lines, valid, fits, packed, accepted)}

def LastResult(+cap: Nat, records: +List<H.PlayRecord>, +end: G.State) -> Type:
  match records:
    case Nil{}: Unit
    case Con{head, tail}: LastDrop<cap, end>

def FitsPath(+cap: Nat, full_height: Bool, +start: G.State, records: +List<H.PlayRecord>) -> Type:
  match full_height:
    case True{}: {cap == 20n : Nat}
    case False{}: Laws.ParentsFit(cap, start, records)

def live_fits(+board: G.Board, live: {G.is_lost(board) == False{} : Bool}) ->
  {Reach.fits(20n, board) == True{} : Bool}:
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      Equal.cong(Bool, Bool, flag => Bool.not(flag), G.is_lost(G.Board{a, b, c, d, e, f, g, h, i, j}), False{}, live)

def using_fit(+cap: Nat, +full_height: Bool, +start: G.State, +first: H.PlayRecord, +tail: +List<H.PlayRecord>,
  live: {G.is_lost(S.state_board(start)) == False{} : Bool}, proof: FitsPath(cap, full_height, start, Con{first, tail}),
  -result: Type, next: {Reach.fits(cap, S.state_board(start)) == True{} : Bool} ->
    FitsPath(cap, full_height, Laws.record_next(first), tail) -> result) -> result:
  match full_height:
    case True{}:
      +at_full = {proof : {cap == 20n : Nat}}
      next(Equal.trans(Bool, Reach.fits(cap, S.state_board(start)), Reach.fits(20n, S.state_board(start)), True{},
        Equal.cong(Nat, Bool, h => Reach.fits(h, S.state_board(start)), cap, 20n, at_full),
        live_fits(S.state_board(start), live)), at_full)
    case False{}:
      (fit, rest) = proof
      next(fit, rest)

def using_valid(+state: G.State, valid: S.StateValid(state), -result: Type,
  next: {G.full_rows(S.state_board(state)) == 0 : U32} -> {G.is_lost(S.state_board(state)) == False{} : Bool} ->
    S.BagValid(S.state_bag(state)) -> result) -> result:
  match state:
    case G.State{board, bag}:
      ((normal, live), bag_valid) = valid
      next(normal, live, bag_valid)

def join_valid(+state: G.State, normal: {G.full_rows(S.state_board(state)) == 0 : U32},
  live: {G.is_lost(S.state_board(state)) == False{} : Bool}, bag: S.BagValid(S.state_bag(state))) -> S.StateValid(state):
  match state:
    case G.State{board, remaining}: ((normal, live), bag)

def last_record(+cap: Nat, +full_height: Bool, +records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  normalized: {G.full_rows(S.state_board(start)) == 0 : U32},
  +live: {G.is_lost(S.state_board(start)) == False{} : Bool},
  bag_valid: S.BagValid(S.state_bag(start)), +packed: {O.packed(S.state_board(start)) == True{} : Bool},
  fits: FitsPath(cap, full_height, start, records),
  history: H.GameHistory(records, start, end)) -> LastResult(cap, records, end):
  match records:
    case Nil{}: Unit{}
    case Con{H.PlayRecord{+piece, +rotation, +column, +next, +lines}, +tail}:
      match tail:
        case Nil{}:
          (accepted, rest) = history
          %rest : LastDrop<cap, _>
          +first = {H.PlayRecord{piece, rotation, column, next, lines} : H.PlayRecord}
          using_fit(cap, full_height, start, first, [], live, fits, LastDrop<cap, next>,
            fit => unused => actual_last(cap, start, piece, rotation, column, next, lines, join_valid(start, normalized, live, bag_valid), fit, packed, accepted))
        case Con{head, rest_records}:
          (+accepted, rest) = history
          +first = {H.PlayRecord{piece, rotation, column, next, lines} : H.PlayRecord}
          using_fit(cap, full_height, start, first, tail, live, fits, LastDrop<cap, end>, unused => fits_rest =>
            using_valid(next, StateHistory.step(start, piece, rotation, column, next, lines, join_valid(start, normalized, live, bag_valid), accepted),
              LastDrop<cap, end>, next_normal => next_live => next_bag =>
                last_record(cap, full_height, tail, next, end, next_normal, next_live, next_bag,
                  Packed.step(start, piece, rotation, column, next, lines, packed, accepted), fits_rest, rest)))

def deny(+flag: Bool, no: {flag == False{} : Bool}, yes: {flag == True{} : Bool}) -> Empty:
  match flag:
    case False{}: A.false_true(yes)
    case True{}: A.false_true(Equal.sym(Bool, True{}, False{}, no))

def missing_contradiction(+cap: Nat, +child: G.State, last: LastDrop<cap, child>,
  missing: {Reach.scan(cap, S.state_board(child), G.pieces()) == False{} : Bool}) -> Empty:
  LastDrop{origin, witness} = last
  LastDropAt{parent, parent_same, bag, piece, move, lines, allowed, replay} = witness
  deny(Reach.scan(cap, S.state_board(child), G.pieces()), missing,
    Laws.codec_predecessor_scan_complete(cap, parent, bag, piece, move, child, lines, allowed, replay))

type RootResult<-cap: Nat, -end: G.State> is Type:
  Initial{same: {G.init() == end : G.State}}
  Arrived{last: LastDrop<cap, end>}

def root_result(+cap: Nat, full_height: Bool, +records: +List<H.PlayRecord>, +end: G.State,
  fits: FitsPath(cap, full_height, G.init(), records),
  history: H.GameHistory(records, G.init(), end)) -> RootResult<cap, end>:
  match records:
    case Nil{}: Initial{history}
    case Con{head, tail}:
      Arrived{last_record(cap, full_height, records, G.init(), end, {==}, {==}, {==}, {==}, fits, history)}

def exclude(+cap: Nat, +end: G.State, result: RootResult<cap, end>,
  different: {E.board_same(S.state_board(end), G.empty()) == False{} : Bool},
  missing: {Reach.scan(cap, S.state_board(end), G.pieces()) == False{} : Bool}) -> Empty:
  match result:
    case Initial{same}:
      deny(E.board_same(S.state_board(end), G.empty()), different,
        Equal.sym(Bool, True{}, E.board_same(S.state_board(end), G.empty()),
          Equal.cong(G.State, Bool, state => E.board_same(S.state_board(state), G.empty()), G.init(), end, same)))
    case Arrived{last}: missing_contradiction(cap, end, last, missing)

def Laws.codec_no_capped_parent_unreachable(cap, records, end, different, missing, fits, history):
  exclude(cap, end, root_result(cap, False{}, records, end, fits, history), different, missing)

def Laws.codec_no_parent_unreachable(records, end, different, missing, history):
  exclude(20n, end, root_result(20n, True{}, records, end, {==}, history), different, missing)

def outside(flag: Bool, impossible: {flag == True{} : Bool} -> Empty) -> {flag == False{} : Bool}:
  match flag:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool}, impossible({==}))

def not_false_true(flag: Bool, no: {Bool.not(flag) == False{} : Bool}) -> {flag == True{} : Bool}:
  match flag:
    case True{}: {==}
    case False{}: Empty.absurd({False{} == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, no)))

def closed_parent_from_scan(~excluded: G.Board -> Bool,
  ~no_escape: Laws.NoEscapingPredecessors(~excluded), +child: G.State, +origin: G.Board,
  in_family: {excluded(S.state_board(child)) == True{} : Bool},
  last: LastDropAt<20n, child, origin>) -> {excluded(origin) == True{} : Bool}:
  LastDropAt{parent, parent_same, bag, piece, move, lines, allowed, replay} = last
  +not_outside = outside(Bool.not(excluded(origin)), outside =>
    +escapes = Equal.trans(Bool, Bool.not(excluded(parent)), Bool.not(excluded(origin)), True{},
      Equal.cong(G.Board, Bool, board => Bool.not(excluded(board)), parent, origin, parent_same), outside)
    deny(Reach.scan_where(~Laws.escaping_parent(~excluded), 20n, S.state_board(child), G.pieces()),
      no_escape(S.state_board(child), in_family),
      Laws.codec_predecessor_scan_where_complete(~Laws.escaping_parent(~excluded), 20n, parent, bag, piece, move,
        child, lines, allowed, escapes, replay)))
  not_false_true(excluded(origin), not_outside)

def scanner_closed_step(~excluded: G.Board -> Bool,
  ~no_escape: Laws.NoEscapingPredecessors(~excluded), +parent: G.State, +piece: G.Piece,
  +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  normalized: {G.full_rows(S.state_board(parent)) == 0 : U32},
  +live: {G.is_lost(S.state_board(parent)) == False{} : Bool},
  bag: S.BagValid(S.state_bag(parent)),
  +packed: {O.packed(S.state_board(parent)) == True{} : Bool},
  +replay: {S.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome},
  in_family: {excluded(S.state_board(next)) == True{} : Bool}) ->
  {excluded(S.state_board(parent)) == True{} : Bool}:
  closed_parent_from_scan(~excluded, ~no_escape, next, S.state_board(parent), in_family,
    actual_last_at(20n, parent, piece, rotation, column, next, lines, join_valid(parent, normalized, live, bag),
      live_fits(S.state_board(parent), live), packed, replay))

def Laws.codec_no_escape_scan_backward_closed(excluded, no_escape):
  +parent => +piece => +rotation => +column => +next => +lines =>
  normalized => live => bag => packed => replay => in_family =>
    scanner_closed_step(~excluded, ~no_escape, parent, piece, rotation, column, next, lines,
      normalized, live, bag, packed, replay, in_family)

def pair_right_true(+left: Bool, +right: Bool,
  left_false: {left == False{} : Bool}, member: {Bool.or(left, right) == True{} : Bool}) ->
  {right == True{} : Bool}:
  match left:
    case True{}: Empty.absurd({right == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, left_false)))
    case False{}: member

def pair_test_choose(~left: G.Board, ~right: G.Board, ~test: G.Board -> Bool, +child: G.Board,
  +left_same: Bool, left_matches: {E.board_same(child, left) == left_same : Bool},
  member: {Bool.or(left_same, E.board_same(child, right)) == True{} : Bool},
  left_missing: {test(left) == False{} : Bool},
  right_missing: {test(right) == False{} : Bool}) ->
  {test(child) == False{} : Bool}:
  match left_same:
    case True{}:
      +same_flag = Equal.trans(Bool, E.board_same(child, left), left_same, True{}, left_matches, {==})
      +same = Eq.board_sound(child, left, same_flag)
      +test_same = Equal.cong(G.Board, Bool, test, child, left, same)
      Equal.trans(Bool, test(child), test(left), False{}, test_same, left_missing)
    case False{}:
      +right_same = pair_right_true(left_same, E.board_same(child, right), {==}, member)
      +same = Eq.board_sound(child, right, right_same)
      +test_same = Equal.cong(G.Board, Bool, test, child, right, same)
      Equal.trans(Bool, test(child), test(right), False{}, test_same, right_missing)

def pair_test_member(~left: G.Board, ~right: G.Board, ~test: G.Board -> Bool, +child: G.Board,
  member: {Reach.pair_member(left, right, child) == True{} : Bool},
  left_missing: {test(left) == False{} : Bool},
  right_missing: {test(right) == False{} : Bool}) ->
  {test(child) == False{} : Bool}:
  match child:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      +board = {G.Board{a, b, c, d, e, f, g, h, i, j} : G.Board}
      +left_same = E.board_same(board, left)
      pair_test_choose(~left, ~right, ~test, child, left_same, {==}, member, left_missing, right_missing)

def Laws.codec_two_board_pair_scan_reduction(left, right, left_missing, right_missing):
  child => member => pair_test_member(~left, ~right,
        ~(target => Reach.scan_where(~Laws.escaping_parent(~Laws.pair_family(left, right)), 20n, target, G.pieces())),
    child, member, left_missing, right_missing)

def outside_history_for(~Context: Data, ~excluded: Context -> G.Board -> Bool,
  ~closed: @+context: Context -> Laws.BackwardClosed(~(board => excluded(context, board))),
  +context: Context,
  +records: +List<H.PlayRecord>, +start: G.State, +end: G.State,
  +normalized: {G.full_rows(S.state_board(start)) == 0 : U32},
  +live: {G.is_lost(S.state_board(start)) == False{} : Bool},
  +bag: {U32.shrn(S.state_bag(start), 7n) == 0 : U32}, +packed: {O.packed(S.state_board(start)) == True{} : Bool},
  outside_start: {excluded(context, S.state_board(start)) == False{} : Bool},
  history: H.GameHistory(records, start, end)) -> {excluded(context, S.state_board(end)) == False{} : Bool}:
  match records:
    case Nil{}:
      %history : {excluded(context, S.state_board(_)) == False{} : Bool}
      outside_start
    case Con{H.PlayRecord{+piece, +rotation, +column, +next, +lines}, tail}:
      (+played, remaining) = history
      +next_outside = outside(excluded(context, S.state_board(next)), yes =>
        deny(excluded(context, S.state_board(start)), outside_start,
          closed(context, start, piece, rotation, column, next, lines, normalized, live, bag, packed, played, yes)))
      +next_packed = Packed.step(start, piece, rotation, column, next, lines, packed, played)
      using_valid(next, StateHistory.step(start, piece, rotation, column, next, lines, join_valid(start, normalized, live, bag), played),
        {excluded(context, S.state_board(end)) == False{} : Bool}, normal => safe => mask =>
          outside_history_for(~Context, ~excluded, ~closed, context, tail, next, end, normal, safe, mask, next_packed, next_outside, remaining))

def Laws.codec_game_history_avoids_closed_family(excluded, closed, records, end, seed, history):
  outside_history_for(~Unit, ~(_ => board => excluded(board)), ~(_ => closed), Unit{},
    records, G.init(), end, {==}, {==}, {==}, {==}, seed, history)

def geometry_closed(+pattern: Caps.Pattern) -> Laws.BackwardClosed(~(board => Caps.member(pattern, board))):
  parent => piece => rotation => column => next => lines => normalized => live => bag => packed => played => member =>
    Caps.predecessor(pattern, parent, piece, rotation, column, next, lines,
      live, normalized, packed, played, member)

def Laws.codec_two_cap_geometry_backward_closed(pattern):
  geometry_closed(pattern)

def Laws.codec_two_cap_geometry_unreachable(pattern, records, end, history):
  outside_history_for(~Caps.Pattern, ~(key => board => Caps.member(key, board)), ~(key => geometry_closed(key)), pattern,
    records, G.init(), end, {==}, {==}, {==}, {==}, Caps.empty_outside(pattern), history)

def Laws.codec_counted_two_cap_unreachable(pattern, records, end, history):
  Caps.counted_outside(pattern, S.state_board(end),
    Laws.codec_two_cap_geometry_unreachable(pattern, records, end, history))

# An old audited layout and its positive predecessor control both belong
# to the larger symbolic exclusion. The positions and highest hole are fixed.
def audited_pair_matches_counted_family() ->
  {Caps.counted_member(Caps.Pattern{0n, 0n, 2n, False{}}, Fixture.full_target()) == True{} : Bool} &
  {Caps.counted_member(Caps.Pattern{0n, 0n, 2n, False{}}, Fixture.full_target_o_lift()) == True{} : Bool}:
  ({==}, {==})

# The opposite orientation at the right edge also qualifies.
def mirrored_right_edge_matches_counted_family() ->
  {Caps.counted_member(Caps.Pattern{7n, 0n, 2n, True{}},
    G.Board{0, 0, 0, 0, 3, 3, 0, 786429, 0, 1048575}) == True{} : Bool}:
  {==}

def wrong_highest_hole_or_odd_height_is_rejected() ->
  {Caps.counted_member(Caps.Pattern{0n, 0n, 1n, False{}}, Fixture.full_target()) == False{} : Bool} &
  {Caps.counted_member(Caps.Pattern{0n, 0n, 2n, False{}},
    G.Board{1048575, 0, 786429, 0, 1, 0, 0, 0, 0, 0}) == False{} : Bool}:
  ({==}, {==})


def Laws.codec_split_two_cap_unreachable(pattern, records, end, history):
  Caps.split_outside(pattern, S.state_board(end),
    Laws.codec_two_cap_geometry_unreachable(pattern, records, end, history))

def split_right_gap() -> G.Board:
  G.Board{1048573, 0, 786431, 0, 3, 3, 0, 0, 0, 0}

def split_left_gap() -> G.Board:
  G.Board{0, 0, 0, 0, 3, 3, 0, 983039, 0, 1048574}

def split_caps_control() ->
  {Caps.split_member(Caps.Pattern{0n, 0n, 2n, False{}}, split_right_gap()) == True{} : Bool} &
  {Caps.split_member(Caps.Pattern{7n, 0n, 0n, True{}}, split_left_gap()) == True{} : Bool}:
  ({==}, {==})

def split_caps_structural() ->
  {Catalog.accepts_stats(10n, 2n, Catalog.measure(Cells.columns(split_right_gap()))) == True{} : Bool} &
  {Catalog.accepts_stats(10n, 2n, Catalog.measure(Cells.columns(split_left_gap()))) == True{} : Bool}:
  ({==}, {==})

def split_caps_wrong_role_or_solid_rejected() ->
  {Caps.split_member(Caps.Pattern{0n, 0n, 2n, True{}}, split_right_gap()) == False{} : Bool} &
  {Caps.split_member(Caps.Pattern{0n, 0n, 2n, False{}}, Fixture.full_target_o_lift()) == False{} : Bool}:
  ({==}, {==})

def Laws.codec_one_hole_two_cap_unreachable(pattern, records, end, history):
  Caps.one_hole_outside(pattern, S.state_board(end), Laws.codec_two_cap_geometry_unreachable(pattern, records, end, history))

def one_hole_control() -> G.Board:
  G.Board{1048575, 0, 786431, 0, 1, 0, 0, 0, 0, 0}

def one_hole_controls() ->
  {Caps.one_hole_member(Caps.Pattern{0n, 0n, 2n, False{}}, one_hole_control()) == True{} : Bool} &
  {Catalog.accepts_stats(10n, 1n, Catalog.measure(Cells.columns(one_hole_control()))) == True{} : Bool} &
  {Caps.one_hole_member(Caps.Pattern{0n, 0n, 2n, False{}}, G.Board{1048575, 0, 786431, 0, 0, 0, 0, 0, 0, 0}) == False{} : Bool}:
  ({==}, {==}, {==})
