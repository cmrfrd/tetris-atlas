import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as Cells

import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ./BagSurvivalLaws.bend as Laws
import ./BagSubsetLaws.bend as Bags
import ./BagSubset.bend as BagProof
import ./BagHistory.bend as BagHistory
import ./Bag.bend as Bag
import ./SafetySymmetry.bend as Rows
import ./ActionCoverage.bend as Coverage
import ./Safety.bend as H
import ./ChoicePrefix.bend as Choice
import ./Policy.bend as Policy
import ./Equality.bend as E
import ./Arithmetic.bend as A
import ./FullClear.bend as Clear
import ./Process.bend as Process
import ./MaskHistory.bend as Mask

def rebag(replacement: U32, outcome: G.Outcome) -> G.Outcome:
  match outcome:
    case G.Played{G.State{board, mask}, lines}: G.Played{G.State{board, replacement}, lines}
    case G.Invalid{}: G.Invalid{}
    case G.TopOut{}: G.TopOut{}

def rebag_finish(+small: U32, +large: U32, +board: G.Board, +lines: Nat, lost: Bool) ->
  {rebag(small, G.finish_if(board, large, lines, lost)) == G.finish_if(board, small, lines, lost) : G.Outcome}:
  match lost:
    case False{}: {==}
    case True{}: {==}

def rebag_cleared(+small: U32, +large: U32, result: G.Board & Nat) ->
  {rebag(small, G.finish(large, result)) == G.finish(small, result) : G.Outcome}:
  (+board, lines) = result
  rebag_finish(small, large, board, lines, G.is_lost(board))

def rebag_placed(+small: U32, +large: U32, +board: G.Board, +shape: G.Shape, +column: Nat, legal: Bool) ->
  {rebag(small, G.play_if(board, large, shape, column, legal)) == G.play_if(board, small, shape, column, legal) : G.Outcome}:
  match legal:
    case True{}:
      +placed = G.merge(board, shape, column)
      +rows = G.full_rows(placed)
      rebag_cleared(small, large, G.clear(4n, rows, placed, 0n, U32.is_zero(rows)))
    case False{}: {==}

def rebag_shape(+small: U32, +large: U32, +board: G.Board, shape: G.Shape, +column: Nat) ->
  {rebag(small, G.play_shape(board, large, shape, column)) == G.play_shape(board, small, shape, column) : G.Outcome}:
  match shape:
    case G.Shape{a,b,c,d,+width}:
      rebag_placed(small, large, board, G.Shape{a,b,c,d,width}, column, Nat.is_le(column, Nat.sub(10n, width)))

def rebag_move(+small: U32, +large: U32, +board: G.Board, +piece: G.Piece, move: P.AtlasMove) ->
  {rebag(small, P.play_move(G.Turn{board, large, piece}, move)) == P.play_move(G.Turn{board, small, piece}, move) : G.Outcome}:
  match move:
    case P.AtlasMove{rotation, column}: rebag_shape(small, large, board, G.shape(piece, rotation), column)

def Continue(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +small: U32, +large: U32) -> Type:
  @+board: G.Board -> {S.survives(~D, ~admit, n, ctx, G.State{board, large}) == True{} : Bool} ->
    {S.survives(~D, ~admit, n, ctx, G.State{board, small}) == True{} : Bool}

def row_flag(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2,G.Turn>) -> Bool:
  match draw:
    case None{}: True{}
    case Some{turn}: Rows.row(~D, ~admit, n, ctx, turn)

def absent_row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, draw: Maybe<&2,G.Turn>,
  exact: {draw == None{} : Maybe<&2,G.Turn>}) -> Rows.HasRow(~D, ~admit, n, ctx, draw):
  match draw:
    case None{}: Unit{}
    case Some{+turn}: Empty.absurd({Rows.row(~D, ~admit, n, ctx, turn) == True{} : Bool},
      A.false_true(Equal.sym(Bool, True{}, False{}, Equal.cong(Maybe<&2,G.Turn>, Bool, BagHistory.is_some, Some{turn}, None{}, exact))))

def draw_row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +draw: Maybe<&2,G.Turn>, +turn: G.Turn,
  exact: {draw == Some{turn} : Maybe<&2,G.Turn>}, live: Rows.HasRow(~D, ~admit, n, ctx, draw)) ->
  {Rows.row(~D, ~admit, n, ctx, turn) == True{} : Bool}:
  match draw:
    case None{}:
      Empty.absurd({Rows.row(~D, ~admit, n, ctx, turn) == True{} : Bool},
        A.false_true(Equal.cong(Maybe<&2,G.Turn>, Bool, BagHistory.is_some, None{}, Some{turn}, exact)))
    case Some{+actual}:
      Choice.truth_to_equal(Rows.row(~D, ~admit, n, ctx, actual), Rows.row(~D, ~admit, n, ctx, turn),
        Equal.cong(Maybe<&2,G.Turn>, Bool, value => row_flag(~D, ~admit, n, ctx, value), Some{actual}, Some{turn}, exact), live)

def put_row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, drawn: Maybe<&2,G.Turn>, +turn: G.Turn,
  exact: {drawn == Some{turn} : Maybe<&2,G.Turn>},
  live: {Rows.row(~D, ~admit, n, ctx, turn) == True{} : Bool}) ->
  Rows.HasRow(~D, ~admit, n, ctx, drawn):
  match drawn:
    case None{}: Unit{}
    case Some{+actual}:
      Choice.truth_from_equal(Rows.row(~D, ~admit, n, ctx, actual), Rows.row(~D, ~admit, n, ctx, turn),
        Equal.cong(Maybe<&2,G.Turn>, Bool, value => row_flag(~D, ~admit, n, ctx, value), Some{actual}, Some{turn}, exact), live)

def move_mask(+board: G.Board, +large: U32, +piece: G.Piece, move: P.AtlasMove, +after: G.Board, +bag: U32, +lines: Nat,
  exact: {P.play_move(G.Turn{board, large, piece}, move) == G.Played{G.State{after, bag}, lines} : G.Outcome}) ->
  {bag == large : U32}:
  match move:
    case P.AtlasMove{+rotation, +column}:
      +turn = {G.Turn{board, large, piece} : G.Turn}
      Mask.played_mask(large, G.play(turn, rotation, column), G.State{after, bag}, lines, exact, Mask.play(turn, rotation, column))

def finish_move(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +piece: G.Piece,
  +small: U32, +large: U32, +move: P.AtlasMove, +after: G.Board, +bag: U32, +lines: Nat,
  +same: {P.play_move(G.Turn{board, large, piece}, move) == G.Played{G.State{after, bag}, lines} : G.Outcome},
  yes: {S.survives(~D, ~admit, n, ctx, G.State{after, bag}) == True{} : Bool},
  advance: Continue(~D, ~admit, n, ctx, small, large)) ->
  {T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), Rows.Query{n, ctx}, P.play_move(G.Turn{board, small, piece}, move)) == True{} : Bool}:
  +big_turn = {G.Turn{board, large, piece} : G.Turn}
  +small_turn = {G.Turn{board, small, piece} : G.Turn}
  +a = P.play_move(small_turn, move)
  +b = rebag(small, P.play_move(big_turn, move))
  +c = {G.Played{G.State{after, small}, lines} : G.Outcome}
  +query = {Rows.Query{n, ctx} : Rows.Query<D>}
  +hit = Equal.trans(G.Outcome, a, b, c, Equal.sym(G.Outcome, b, a, rebag_move(small, large, board, piece, move)),
    Equal.cong(G.Outcome, G.Outcome, rebag(small), P.play_move(big_turn, move), G.Played{G.State{after, bag}, lines}, same))
  +source = S.survives(~D, ~admit, n, ctx, G.State{after, bag})
  +aligned = S.survives(~D, ~admit, n, ctx, G.State{after, large})
  Choice.truth_from_equal(T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), query, a),
    S.survives(~D, ~admit, n, ctx, G.State{after, small}),
    Equal.cong(G.Outcome, Bool, T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), query), a, c, hit),
    advance(after, Choice.truth_to_equal(source, aligned,
      Equal.cong(U32, Bool, mask => S.survives(~D, ~admit, n, ctx, G.State{after, mask}), bag, large,
        move_mask(board, large, piece, move, after, bag, lines, same)), yes)))

def transfer_move(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +piece: G.Piece,
  +small: U32, +large: U32, +move: P.AtlasMove, outcome: G.Outcome,
  same: {P.play_move(G.Turn{board, large, piece}, move) == outcome : G.Outcome},
  yes: {T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), Rows.Query{n, ctx}, outcome) == True{} : Bool},
  advance: Continue(~D, ~admit, n, ctx, small, large)) ->
  {T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), Rows.Query{n, ctx}, P.play_move(G.Turn{board, small, piece}, move)) == True{} : Bool}:
  match outcome:
    case G.Invalid{}:
      Empty.absurd({T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), Rows.Query{n, ctx}, P.play_move(G.Turn{board, small, piece}, move)) == True{} : Bool},
        A.false_true(yes))
    case G.TopOut{}:
      Empty.absurd({T.reaches(~Rows.Query<D>, ~Rows.target(~D, ~admit), Rows.Query{n, ctx}, P.play_move(G.Turn{board, small, piece}, move)) == True{} : Bool},
        A.false_true(yes))
    case G.Played{G.State{+after, +bag}, +lines}:
      finish_move(~D, ~admit, n, ctx, board, piece, small, large, move, after, bag, lines, same, yes, advance)

def found_reply(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +piece: G.Piece,
  +small: U32, +large: U32, hit: Coverage.Hit(~Rows.Query<D>, ~Rows.target(~D, ~admit), Rows.Query{n, ctx}, C.actions(piece), G.Turn{board, large, piece}),
  advance: Continue(~D, ~admit, n, ctx, small, large)) ->
  {Rows.row(~D, ~admit, n, ctx, G.Turn{board, small, piece}) == True{} : Bool}:
  (+move, evidence) = hit
  (member, yes) = evidence
  +turn = {G.Turn{board, small, piece} : G.Turn}
  +query = {Rows.Query{n, ctx} : Rows.Query<D>}
  +found = transfer_move(~D, ~admit, n, ctx, board, piece, small, large, move,
    P.play_move(G.Turn{board, large, piece}, move), {==}, yes, advance)
  Choice.truth_from_equal(Rows.row(~D, ~admit, n, ctx, turn),
    Coverage.any(~Rows.Query<D>, ~Rows.target(~D, ~admit), query, C.actions(piece), turn),
    Rows.row_exact(~D, ~admit, n, ctx, turn, C.actions(piece)),
    Coverage.use_hit(~Rows.Query<D>, ~Rows.target(~D, ~admit), query, C.actions(piece), turn, move, member, found))

def transfer_reply(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +piece: G.Piece,
  +small: U32, +large: U32, yes: {Rows.row(~D, ~admit, n, ctx, G.Turn{board, large, piece}) == True{} : Bool},
  advance: Continue(~D, ~admit, n, ctx, small, large)) ->
  {Rows.row(~D, ~admit, n, ctx, G.Turn{board, small, piece}) == True{} : Bool}:
  +turn = {G.Turn{board, large, piece} : G.Turn}
  +query = {Rows.Query{n, ctx} : Rows.Query<D>}
  found_reply(~D, ~admit, n, ctx, board, piece, small, large,
    Coverage.find_hit(~Rows.Query<D>, ~Rows.target(~D, ~admit), query, C.actions(piece), turn,
      Choice.truth_to_equal(Rows.row(~D, ~admit, n, ctx, turn),
        Coverage.any(~Rows.Query<D>, ~Rows.target(~D, ~admit), query, C.actions(piece), turn),
        Rows.row_exact(~D, ~admit, n, ctx, turn, C.actions(piece)), yes)), advance)

def specified_row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +small: U32, +large: U32,
  +piece: G.Piece, availability: Bool, +exact: {Bags.present(small, piece) == availability : Bool},
  inside: {U32.is_zero(small) == False{} : Bool}, subset: Bags.Included(small, large),
  live: {S.evaluate(~D, ~admit, n, S.choices(G.pieces(), G.State{board, large}), ctx) == True{} : Bool},
  next: @+piece:G.Piece -> {Bags.present(small, piece) == True{} : Bool} ->
    Continue(~D, ~admit, n, ctx, Bags.consume(small, piece), Bags.consume(large, piece))) ->
  Rows.HasRow(~D, ~admit, n, ctx, G.draw(G.State{board, small}, piece)):
  match availability:
    case False{}:
      absent_row(~D, ~admit, n, ctx, G.draw(G.State{board, small}, piece),
        Bag.reject_absent(board, small, piece, inside, BagProof.zero_word(U32.and(small, G.piece_mask(piece)), exact)))
    case True{}:
      +sa = Bags.consume(small, piece)
      +la = Bags.consume(large, piece)
      +from_small = Bag.accept_present(board, small, piece, inside, exact)
      +present = Bags.bag_subset_available(small, large, piece, subset, exact)
      +from_large = Bag.accept_present(board, large, piece,
        BagProof.draw_nonempty(large, piece, present, U32.is_zero(large), {==}), present)
      +old = Rows.at_draw(~D, ~admit, n, ctx, G.State{board, large}, piece, G.pieces(), Bag.piece_member(piece), live)
      put_row(~D, ~admit, n, ctx, G.draw(G.State{board, small}, piece), G.Turn{board, sa, piece}, from_small,
        transfer_reply(~D, ~admit, n, ctx, board, piece, sa, la,
          draw_row(~D, ~admit, n, ctx, G.draw(G.State{board, large}, piece), G.Turn{board, la, piece}, from_large, old),
          next(piece, exact)))

def EachReply(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +small: U32, +large: U32) -> Type:
  @+piece: G.Piece -> {Bags.present(small, piece) == True{} : Bool} ->
    Continue(~D, ~admit, n, ctx, Bags.consume(small, piece), Bags.consume(large, piece))

def one_row(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +small: U32, +large: U32,
  +piece: G.Piece, inside: {U32.is_zero(small) == False{} : Bool}, subset: Bags.Included(small, large),
  live: {S.evaluate(~D, ~admit, n, S.choices(G.pieces(), G.State{board, large}), ctx) == True{} : Bool},
  step: EachReply(~D, ~admit, n, ctx, small, large)) ->
  Rows.HasRow(~D, ~admit, n, ctx, G.draw(G.State{board, small}, piece)):
  specified_row(~D, ~admit, n, ctx, board, small, large, piece, Bags.present(small, piece), {==}, inside, subset, live, step)

def SelectedRows(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +small: U32,
  pieces: +List<G.Piece>) -> Type:
  match pieces:
    case Nil{}: Unit
    case Con{piece, rest}:
      Rows.HasRow(~D, ~admit, n, ctx, G.draw(G.State{board, small}, piece)) &
        SelectedRows(~D, ~admit, n, ctx, board, small, rest)

def join_rows(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +small: U32,
  pieces: +List<G.Piece>, rows: SelectedRows(~D, ~admit, n, ctx, board, small, pieces)) ->
  {S.evaluate(~D, ~admit, n, S.choices(pieces, G.State{board, small}), ctx) == True{} : Bool}:
  match pieces:
    case Nil{}: Choice.truth_from_equal(S.evaluate(~D, ~admit, n, T.Known{True{}}, ctx), True{}, H.known(~D, ~admit, n, True{}, ctx), {==})
    case Con{piece, +rest}:
      (first, later) = rows
      Rows.write_draw(~D, ~admit, n, ctx, G.draw(G.State{board, small}, piece), S.choices(rest, G.State{board, small}),
        first, join_rows(~D, ~admit, n, ctx, board, small, rest, later))

def seven(~D: Data, ~admit: D -> G.State -> Bool, +n: Nat, +ctx: D, +board: G.Board, +small: U32, +large: U32,
  +inside: {U32.is_zero(small) == False{} : Bool}, +subset: Bags.Included(small, large),
  +live: {S.evaluate(~D, ~admit, n, S.choices(G.pieces(), G.State{board, large}), ctx) == True{} : Bool},
  o: EachReply(~D, ~admit, n, ctx, small, large), i: EachReply(~D, ~admit, n, ctx, small, large),
  s: EachReply(~D, ~admit, n, ctx, small, large), z: EachReply(~D, ~admit, n, ctx, small, large),
  t: EachReply(~D, ~admit, n, ctx, small, large), l: EachReply(~D, ~admit, n, ctx, small, large),
  j: EachReply(~D, ~admit, n, ctx, small, large)) ->
  SelectedRows(~D, ~admit, n, ctx, board, small, G.pieces()):
  (one_row(~D, ~admit, n, ctx, board, small, large, G.O{}, inside, subset, live, o),
    (one_row(~D, ~admit, n, ctx, board, small, large, G.I{}, inside, subset, live, i),
    (one_row(~D, ~admit, n, ctx, board, small, large, G.S{}, inside, subset, live, s),
    (one_row(~D, ~admit, n, ctx, board, small, large, G.Z{}, inside, subset, live, z),
    (one_row(~D, ~admit, n, ctx, board, small, large, G.T{}, inside, subset, live, t),
    (one_row(~D, ~admit, n, ctx, board, small, large, G.L{}, inside, subset, live, l),
    (one_row(~D, ~admit, n, ctx, board, small, large, G.J{}, inside, subset, live, j),
    Unit{})))))))

def next_count(+small: U32, +piece: G.Piece, +n: Nat, present: {Bags.present(small, piece) == True{} : Bool},
  within: {Nat.is_le(1n+n, Cells.column_count(small)) == True{} : Bool},
  +inside: {U32.is_zero(small) == False{} : Bool}) ->
  {Nat.is_le(n, Cells.column_count(Bags.consume(small, piece))) == True{} : Bool}:
  +after = Bags.consume(small, piece)
  +refill = G.refill(small, U32.is_zero(small))
  +first = Process.accepted_count(small, piece, after, Bag.accept_present(G.empty(), small, piece, inside, present))
  +second = Equal.cong(Bool, Nat, flag => Cells.column_count(G.refill(small, flag)), U32.is_zero(small), False{}, inside)
  +total = Equal.trans(Nat, 1n+Cells.column_count(after), Cells.column_count(refill), Cells.column_count(small), first, second)
  A.le_right(1n+n, Cells.column_count(small), 1n+Cells.column_count(after),
    Equal.sym(Nat, 1n+Cells.column_count(after), Cells.column_count(small), total), within)

def has_bag(+small: U32, +n: Nat, zero: Bool, observed: {U32.is_zero(small) == zero : Bool},
  within: {Nat.is_le(1n+n, Cells.column_count(small)) == True{} : Bool}) -> {zero == False{} : Bool}:
  match zero:
    case False{}: {==}
    case True{}:
      +clear = Clear.zero_true(small, observed)
      +impossible = A.le_right(1n+n, Cells.column_count(small), 0n,
        Equal.cong(U32, Nat, Cells.column_count, small, 0, clear), within)
      Empty.absurd({True{} == False{} : Bool}, A.false_true(impossible))


def Laws.bag_subset_survival(D, admit, board_admits, depth, ctx, board, small, large, subset, within, live):
  match depth:
    case 0n: board_admits(ctx, board, small, large, live)
    case 1n+n:
      +big_state = {G.State{board, large} : G.State}
      +small_state = {G.State{board, small} : G.State}
      +a = admit(ctx, big_state)
      +b = S.evaluate(~D, ~admit, n, S.choices(G.pieces(), big_state), ctx)
      +c = admit(ctx, small_state)
      +d = S.evaluate(~D, ~admit, n, S.choices(G.pieces(), small_state), ctx)
      +passed = H.both_to_and(a, b, live)
      +inside = has_bag(small, n, U32.is_zero(small), {==}, within)
      H.both_from_and(c, d, Policy.and_intro(c, d,
        board_admits(ctx, board, small, large, E.and_left(a, b, passed)),
        join_rows(~D, ~admit, n, ctx, board, small, G.pieces(),
          seven(~D, ~admit, n, ctx, board, small, large, inside, subset, E.and_right(a, b, passed),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes),
            +piece => present => +after => yes =>
              Laws.bag_subset_survival(~D, ~admit, ~board_admits, n, ctx, after, Bags.consume(small, piece), Bags.consume(large, piece),
                BagProof.remain_included(small, large, U32.not(G.piece_mask(piece)), subset),
                next_count(small, piece, n, present, within, inside), yes)))))
