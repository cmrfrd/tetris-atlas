import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ../Tetris/Occupancy.bend as Occupancy
import ../Tetris/Placement.bend as Placement
import ../Tetris/State.bend as State
import ./Arithmetic.bend as NatProofs
import ./BoardHeight.bend as BoardHeight
import ./Budget.bend as Budget
import ./CapPersistence.bend as Geometry
import ./CodecRoofLaws.bend as Laws
import ./FloorBarrier.bend as Column
import ./FullClear.bend as FullClear
import ./Height.bend as Height
import ./InverseGrid.bend as Inverse
import ./LandedSupport.bend as Support
import ./Merge.bend as Merge
import ./OverflowAttribution.bend as Overflow
import ./Predecessor.bend as Predecessor
import ./Scan.bend as Scan

def cons_monotone(+filled: Bool, +a: Nat, +b: Nat, ordered: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.is_le(Cells.height_cons(filled, a), Cells.height_cons(filled, b)) == True{} : Bool}:
  match filled a b:
    case False{} 0n bv: NatProofs.zero_le(Cells.height_cons(False{}, bv))
    case True{} 0n 0n: {==}
    case True{} 0n 1n+k: NatProofs.zero_le(1n+k)
    case fv 1n+k 0n: Empty.absurd({Nat.is_le(Cells.height_cons(fv, 1n+k), Cells.height_cons(fv, 0n)) == True{} : Bool}, NatProofs.false_true(ordered))
    case fv 1n+a 1n+b: ordered

def below_cons(+head: Bool, +height: Nat) -> {Nat.is_le(height, Cells.height_cons(head, height)) == True{} : Bool}:
  match height:
    case 0n: NatProofs.zero_le(Cells.height_cons(head, 0n))
    case 1n+k: NatProofs.le_step(k, k, NatProofs.le_refl(k))

def filter_height(+n: Nat, +word: Word(n), +mask: Word(n)) ->
  {Nat.is_le(Cells.height(n, Cells.filter(n, word, mask)), Cells.height(n, word)) == True{} : Bool}:
  match n word mask:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{+bit, +tail} WCon{False{}, +rest}:
      cons_monotone(bit, Cells.height(k, Cells.filter(k, tail, rest)), Cells.height(k, tail), filter_height(k, tail, rest))
    case 1n+k WCon{+bit, +tail} WCon{True{}, +rest}:
      +filtered = Cells.filter(k, tail, rest)
      NatProofs.le_left(Cells.height(k, filtered), Cells.height(1n+k, Word.shr.pad(k, filtered)),
        Cells.height_cons(bit, Cells.height(k, tail)), Equal.sym(Nat, Cells.height(1n+k, Word.shr.pad(k, filtered)),
          Cells.height(k, filtered), Height.padded_height(k, filtered)),
        NatProofs.le_trans(Cells.height(k, filtered), Cells.height(k, tail), Cells.height_cons(bit, Cells.height(k, tail)),
          filter_height(k, tail, rest), below_cons(bit, Cells.height(k, tail))))

def Laws.codec_roof_filter_height(mask, before):
  match mask before:
    case U32{+rows} U32{+word}:
      +filtered = Cells.filter_column(before, mask)
      NatProofs.le_left(Cells.column_height(filtered), Game.height(filtered), Game.height(before),
        Equal.sym(Nat, Game.height(filtered), Cells.column_height(filtered), Height.exact(filtered)),
        NatProofs.le_right(Cells.column_height(filtered), Cells.column_height(before), Game.height(before),
          Equal.sym(Nat, Game.height(before), Cells.column_height(before), Height.exact(before)),
          filter_height(32n, word, rows)))

def max_right(+a: Nat, +b: Nat, ordered: {Nat.is_le(a, b) == True{} : Bool}) ->
  {Nat.max(a, b) == b : Nat}:
  match a b:
    case 0n _: {==}
    case 1n+k 0n: Empty.absurd({Nat.max(1n+k, 0n) == 0n : Nat}, NatProofs.false_true(ordered))
    case 1n+a 1n+b:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.max(a, b), b, max_right(a, b, ordered))

def lane_height(+old: U32, +sprite: U32, +touched: {U32.is_zero(sprite) == False{} : Bool},
  support: Support.ColumnSupport(old, sprite), side: NatProofs.RowCut(Game.height(sprite), Game.height(old))) ->
  {Game.height(U32.or(old, sprite)) == Game.height(sprite) : Nat}:
  match side:
    case Inr{ordered}:
      Equal.trans(Nat, Game.height(U32.or(old, sprite)), Nat.max(Game.height(old), Game.height(sprite)),
        Game.height(sprite), BoardHeight.column_or(old, sprite), max_right(Game.height(old), Game.height(sprite), ordered))
    case Inl{below}:
      +row = U32.ctz(sprite)
      +seen = Scan.selected(sprite, touched)
      +lower = NatProofs.le_trans(1n+row, Game.height(sprite), Game.height(old),
        Geometry.cell_lifts_height(sprite, row, seen),
        NatProofs.le_trans(Game.height(sprite), 1n+Game.height(sprite), Game.height(old),
          NatProofs.le_step(Game.height(sprite), Game.height(sprite), NatProofs.le_refl(Game.height(sprite))),
          NatProofs.lt_succ_le(Game.height(sprite), Game.height(old), below)))
      +absent = support(row, Predecessor.le_lt(1n+row, Game.height(old), lower))
      Empty.absurd({Game.height(U32.or(old, sprite)) == Game.height(sprite) : Nat},
        NatProofs.false_true(Equal.trans(Bool, False{}, Cells.cell(sprite, row), True{},
          Equal.sym(Bool, Cells.cell(sprite, row), False{}, absent), seen)))

def filter_at(+board: Game.Board, +mask: U32, +column: Nat) ->
  {Nat.is_le(Game.height(Column.at(Cells.filter_board(board, mask), column)), Game.height(Column.at(board, column))) == True{} : Bool}:
  match board column:
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 0n: Laws.codec_roof_filter_height(mask, a)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 1n: Laws.codec_roof_filter_height(mask, b)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 2n: Laws.codec_roof_filter_height(mask, c)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 3n: Laws.codec_roof_filter_height(mask, d)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 4n: Laws.codec_roof_filter_height(mask, e)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 5n: Laws.codec_roof_filter_height(mask, f)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 6n: Laws.codec_roof_filter_height(mask, g)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 7n: Laws.codec_roof_filter_height(mask, h)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 8n: Laws.codec_roof_filter_height(mask, i)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 9n: Laws.codec_roof_filter_height(mask, j)
    case Game.Board{a,b,c,d,e,f,g,h,i,j} 10n+k: {==}

def projected_filter(+board: Game.Board, +mask: U32, +column: Nat, +child: Game.Board,
  exact: {child == Cells.filter_board(board, mask) : Game.Board}) ->
  {Nat.is_le(Game.height(Column.at(child, column)), Game.height(Column.at(board, column))) == True{} : Bool}:
  +filtered = Cells.filter_board(board, mask)
  NatProofs.le_left(Game.height(Column.at(filtered, column)), Game.height(Column.at(child, column)),
    Game.height(Column.at(board, column)),
    Equal.cong(Game.Board, Nat, state => Game.height(Column.at(state, column)), filtered, child,
      Equal.sym(Game.Board, child, filtered, exact)), filter_at(board, mask, column))

def filtered_board(+merged: Game.Board, +mask: U32, +child: Game.Board, cleared: Game.Board & Nat,
  exact: {child == Occupancy.result(cleared) : Game.Board}, complete: FullClear.Complete(merged, mask, 0n, cleared)) ->
  {child == Cells.filter_board(merged, mask) : Game.Board}:
  match cleared:
    case (+result, lines):
      (_, filtered, _, _) = complete
      Equal.trans(Game.Board, child, result, Cells.filter_board(merged, mask), exact, filtered)

def Laws.codec_roof_successor_height(parent, piece, rotation, origin, next, lines, column, normalized, live, played, touched):
  +old = State.state_board(parent)
  +child = State.state_board(next)
  +shape = Game.shape(piece, rotation)
  +sprite = Placement.sprite(old, shape, origin)
  +merged = Game.merge(old, shape, origin)
  +mask = Game.full_rows(merged)
  +prior = Column.at(old, column)
  +landed = Column.at(sprite, column)
  +before = Column.at(merged, column)
  exact = Pair.fst(
    {child == Inverse.exact_clear_board(old, piece, rotation, origin) : Game.Board},
    {lines == Inverse.exact_clear_lines(old, piece, rotation, origin) : Nat},
    Inverse.successful_draw_clear_exact(parent, piece, rotation, origin, next, lines, normalized, played))
  +height = projected_filter(merged, mask, column, child,
    filtered_board(merged, mask, child, Game.clear(4n, mask, merged, 0n, U32.is_zero(mask)),
      exact, Budget.clear_exact(old, shape, origin, normalized)))
  +joined = U32.or(prior, landed)
  +merge_height = Equal.cong(U32, Nat, bits => Game.height(bits), before, joined,
    Geometry.successor_column_union(old, sprite, merged, column, Merge.actual(old, shape, origin)))
  +exact_height = Equal.trans(Nat, Game.height(before), Game.height(joined), Game.height(landed), merge_height,
    lane_height(prior, landed, touched, Support.at(column, old, sprite, Support.actual(old, piece, rotation, origin, live)),
      NatProofs.cut(Game.height(landed), Game.height(prior))))
  NatProofs.le_right(Game.height(Column.at(child, column)), Game.height(before), Game.height(landed),
    exact_height, height)

def Laws.codec_gapped_ceiling_landed_lane_height_exact(parent, piece, rotation, origin, next, lines, column, normalized, live, played, gap, touched):
  +old = State.state_board(parent)
  +child = State.state_board(next)
  +shape = Game.shape(piece, rotation)
  +sprite = Placement.sprite(old, shape, origin)
  +prior = Column.at(old, column)
  +landed = Column.at(sprite, column)
  zero = Equal.trans(Game.Outcome, State.play_draw(Game.draw(parent, piece), rotation, origin),
    Game.Played{next, lines}, Game.Played{next, 0n}, played,
    Equal.cong(Nat, Game.Outcome, count => Game.Played{next, count}, lines, 0n,
      Overflow.successful_draw_row_19_gap_implies_zero_lines(parent, piece, rotation, origin, next, lines, live, normalized, played, gap)))
  Equal.trans(Nat, Game.height(Column.at(child, column)), Game.height(U32.or(prior, landed)), Game.height(landed),
    Equal.cong(U32, Nat, bits => Game.height(bits), Column.at(child, column), U32.or(prior, landed),
      Geometry.successor_column_union(old, sprite, child, column,
        Inverse.successful_zero_clear_union(parent, piece, rotation, origin, next, normalized, zero))),
    lane_height(prior, landed, touched, Support.at(column, old, sprite, Support.actual(old, piece, rotation, origin, live)),
      NatProofs.cut(Game.height(landed), Game.height(prior))))
