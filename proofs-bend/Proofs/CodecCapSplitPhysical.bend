import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapGeometry.bend as GeometryProofs
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapHistory.bend as HistoryProofs
import ./CodecCapSplit.bend as SplitProofs
import ./CodecCapSplitLaws.bend as Split
import ./CodecCapSplitPhysicalLaws.bend as Laws
import ./CodecMaskLayout.bend as MaskProofs
import ./CodecMaskLayoutLaws.bend as Mask

# The scanner's solid role is the cap with a physical hole at y.
# Its gapped role has a filled cell at y and a hole farther down.
def physical_form(form: Column.Form) -> Column.Form:
  match form:
    case Column.SolidCap{}: Column.GappedCap{}
    case Column.GappedCap{}: Column.SolidCap{}
    case other: other

def swap_roles(roles: Gap.Roles) -> Gap.Roles:
  match roles:
    case Gap.NeedGap{near}: Gap.NeedSolid{near}
    case Gap.NeedSolid{near}: Gap.NeedGap{near}
    case other: other

def swap_phase(phase: Board.Phase) -> Board.Phase:
  match phase:
    case Board.Rejected{}: Board.Rejected{}
    case Board.Between{roles, odd, need}: Board.Between{swap_roles(roles), odd, need}

def swap_empty(+roles: Gap.Roles) ->
  {swap_roles(Gap.empty_column(roles)) == Gap.empty_column(swap_roles(roles)) : Gap.Roles}:
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedGap{_}: {==}
    case Gap.NeedSolid{_}: {==}
    case Gap.Complete{}: {==}
    case Gap.Rejected{}: {==}

def swap_solid(+roles: Gap.Roles) ->
  {swap_roles(Gap.solid_column(roles)) == Gap.gap_column(swap_roles(roles)) : Gap.Roles}:
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedGap{_}: {==}
    case Gap.NeedSolid{False{}}: {==}
    case Gap.NeedSolid{True{}}: {==}
    case Gap.Complete{}: {==}
    case Gap.Rejected{}: {==}

def swap_gap(+roles: Gap.Roles) ->
  {swap_roles(Gap.gap_column(roles)) == Gap.solid_column(swap_roles(roles)) : Gap.Roles}:
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedSolid{_}: {==}
    case Gap.NeedGap{False{}}: {==}
    case Gap.NeedGap{True{}}: {==}
    case Gap.Complete{}: {==}
    case Gap.Rejected{}: {==}

def swap_apply(+phase: Board.Phase, +form: Column.Form) ->
  {swap_phase(Board.apply_column(phase, form)) ==
    Board.apply_column(swap_phase(phase), physical_form(form)) : Board.Phase}:
  match phase form:
    case Board.Rejected{} _: {==}
    case Board.Between{roles, odd, need} Column.Invalid{}: {==}
    case Board.Between{+roles, odd, need} Column.Ordinary{0n}:
      Equal.cong(Gap.Roles, Board.Phase, r => Board.Between{r, odd, False{}},
        swap_roles(Gap.empty_column(roles)), Gap.empty_column(swap_roles(roles)), swap_empty(roles))
    case Board.Between{+roles, odd, need} Column.Ordinary{1n+h}:
      Equal.cong(Gap.Roles, Board.Phase, r => Board.Between{r, HoleFree.flip(odd, Arithmetic.odd_rows(1n+h)), need},
        swap_roles(Gap.empty_column(roles)), Gap.empty_column(swap_roles(roles)), swap_empty(roles))
    case Board.Between{+roles, odd, need} Column.SolidCap{}:
      Equal.cong(Gap.Roles, Board.Phase, r => Board.Between{r, odd, need},
        swap_roles(Gap.solid_column(roles)), Gap.gap_column(swap_roles(roles)), swap_solid(roles))
    case Board.Between{+roles, odd, need} Column.GappedCap{}:
      Equal.cong(Gap.Roles, Board.Phase, r => Board.Between{r, odd, need},
        swap_roles(Gap.gap_column(roles)), Gap.solid_column(swap_roles(roles)), swap_gap(roles))

def swap_accept(+phase: Board.Phase) ->
  {Board.phase_accepts(swap_phase(phase)) == Board.phase_accepts(phase) : Bool}:
  match phase:
    case Board.Rejected{}: {==}
    case Board.Between{roles, odd, need}:
      match roles:
        case Gap.NeedBoth{}: {==}
        case Gap.NeedGap{_}: {==}
        case Gap.NeedSolid{_}: {==}
        case Gap.Complete{}: {==}
        case Gap.Rejected{}: {==}

def role_word(+upper: Nat, +y: Nat, filled: Bool, lower: Word(y)) -> Word(1n+Nat.add(upper, y)):
  match upper:
    case 0n: WCon{filled, lower}
    case 1n+a: WCon{True{}, role_word(a, y, filled, lower)}

def required(filled: Bool) -> Nat:
  match filled:
    case False{}: 0n
    case True{}: 1n

type RoleShape<-upper: Nat, -y: Nat, -filled: Bool, -word: Word(1n+Nat.add(upper, y))> is Data:
  RoleShape{lower: Word(y), exact: {word == role_word(upper, y, filled, lower) : Word(1n+Nat.add(upper, y))},
    holes: {Nat.is_eq(Column.holes(y, lower), required(filled)) == True{} : Bool}}

def Shape(+upper: Nat, +y: Nat, +word: Word(1n+Nat.add(upper, y)), form: Column.Form) -> Data:
  match form:
    case Column.Invalid{}: Unit
    case Column.Ordinary{_}: Empty
    case Column.SolidCap{}: RoleShape<upper, y, False{}, word>
    case Column.GappedCap{}: RoleShape<upper, y, True{}, word>

def at_role(+y: Nat, +filled: Bool, +lower: Word(y), +form: Column.Form, ok: Bool,
  same: {Nat.is_eq(Column.holes(y, lower), required(filled)) == ok : Bool},
  use: {Nat.is_eq(Column.holes(y, lower), required(filled)) == True{} : Bool} ->
    Shape(0n, y, WCon{filled, lower}, form)) -> Shape(0n, y, WCon{filled, lower}, Column.if_form(ok, form)):
  match ok:
    case False{}: Unit{}
    case True{}: use(same)

def add_ceiling(+upper: Nat, +y: Nat, +word: Word(1n+Nat.add(upper, y)), +filled: Bool,
  shape: RoleShape<upper, y, filled, word>) -> RoleShape<1n+upper, y, filled, WCon{True{}, word}>:
  match shape:
    case RoleShape{+lower, exact, holes}:
      RoleShape{lower,
        Equal.cong(Word(1n+Nat.add(upper, y)), Word(2n+Nat.add(upper, y)), tail => WCon{True{}, tail},
          word, role_word(upper, y, filled, lower), exact), holes}

def extend_shape(+upper: Nat, +y: Nat, +word: Word(1n+Nat.add(upper, y)), form: Column.Form,
  shape: Shape(upper, y, word, form)) -> Shape(1n+upper, y, WCon{True{}, word}, form):
  match form:
    case Column.Invalid{}: Unit{}
    case Column.Ordinary{_}: shape
    case Column.SolidCap{}: add_ceiling(upper, y, word, False{}, shape)
    case Column.GappedCap{}: add_ceiling(upper, y, word, True{}, shape)

def cap_shape(+a: Nat, +y: Nat, +word: Word(1n+Nat.add(a, y))) ->
  Shape(a, y, word, Column.cap_mode(a, y, True{}, word)):
  match a word:
    case 0n WCon{False{}, +lower}:
      at_role(y, False{}, lower, Column.SolidCap{}, Nat.is_eq(Column.holes(y, lower), 0n), {==},
        holes => RoleShape{lower, {==}, holes})
    case 0n WCon{True{}, +lower}:
      at_role(y, True{}, lower, Column.GappedCap{}, Nat.is_eq(Column.holes(y, lower), 1n), {==},
        holes => RoleShape{lower, {==}, holes})
    case 1n+k WCon{False{}, _}: Unit{}
    case 1n+k WCon{True{}, +tail}:
      extend_shape(k, y, tail, Column.cap_mode(k, y, True{}, tail), cap_shape(k, y, tail))

def head_cell(+tail: Word(19n)) ->
  {Cells.cell(Mask.word_mask(20n, WCon{True{}, tail}), 19n) == True{} : Bool}:
  Mask.codec_catalog_mask_join_cell_exact(0n, 19n, WNil{}, True{}, tail, {==}, {==})

def role_cells(+mask: U32, +y: Nat, filled: Bool, top: {Cells.cell(mask, 19n) == True{} : Bool},
  cell: {Cells.cell(mask, y) == filled : Bool}) -> Geometry.CapCells<y, Bool.not(filled), mask>:
  match filled:
    case False{}: Geometry.CapCells{top, cell}
    case True{}: Geometry.CapCells{top, {==}}

def rows16(+word: Word(20n), +filled: Bool, shape: RoleShape<3n, 16n, filled, word>) ->
  Geometry.CapCells<16n, Bool.not(filled), Mask.word_mask(20n, word)>:
  match shape:
    case RoleShape{+lower, exact, _}:
      +canonical = role_word(3n, 16n, filled, lower)
      %Equal.sym(Word(20n), word, canonical, exact) :
        Geometry.CapCells<16n, Bool.not(filled), Mask.word_mask(20n, _)>
      role_cells(Mask.word_mask(20n, canonical), 16n, filled, head_cell(role_word(2n, 16n, filled, lower)),
        Mask.codec_catalog_mask_join_cell_exact(3n, 16n, Word.not(3n, Word.zero(3n)), filled, lower, {==}, {==}))

def rows17(+word: Word(20n), +filled: Bool, shape: RoleShape<2n, 17n, filled, word>) ->
  Geometry.CapCells<17n, Bool.not(filled), Mask.word_mask(20n, word)>:
  match shape:
    case RoleShape{+lower, exact, _}:
      +canonical = role_word(2n, 17n, filled, lower)
      %Equal.sym(Word(20n), word, canonical, exact) :
        Geometry.CapCells<17n, Bool.not(filled), Mask.word_mask(20n, _)>
      role_cells(Mask.word_mask(20n, canonical), 17n, filled, head_cell(role_word(1n, 17n, filled, lower)),
        Mask.codec_catalog_mask_join_cell_exact(2n, 17n, Word.not(2n, Word.zero(2n)), filled, lower, {==}, {==}))

def rows18(+word: Word(20n), +filled: Bool, shape: RoleShape<1n, 18n, filled, word>) ->
  Geometry.CapCells<18n, Bool.not(filled), Mask.word_mask(20n, word)>:
  match shape:
    case RoleShape{+lower, exact, _}:
      +canonical = role_word(1n, 18n, filled, lower)
      %Equal.sym(Word(20n), word, canonical, exact) :
        Geometry.CapCells<18n, Bool.not(filled), Mask.word_mask(20n, _)>
      role_cells(Mask.word_mask(20n, canonical), 18n, filled, head_cell(role_word(0n, 18n, filled, lower)),
        Mask.codec_catalog_mask_join_cell_exact(1n, 18n, Word.not(1n, Word.zero(1n)), filled, lower, {==}, {==}))

def physical_shape(+a: Nat, +y: Nat, +word: Word(2n+Nat.add(a, y)), form: Column.Form,
  shape: Shape(1n+a, y, word, form),
  read_cells: @+filled: Bool -> RoleShape<1n+a, y, filled, word> ->
    Geometry.CapCells<y, Bool.not(filled), Mask.word_mask(2n+Nat.add(a, y), word)>) ->
  GeometryProofs.PhysicalColumn(y, Mask.word_mask(2n+Nat.add(a, y), word), physical_form(form)):
  match form:
    case Column.Invalid{}: Unit{}
    case Column.Ordinary{_}: Empty.absurd(GeometryProofs.PhysicalColumn(y, Mask.word_mask(2n+Nat.add(a, y), word), form), shape)
    case Column.SolidCap{}: read_cells(False{}, shape)
    case Column.GappedCap{}: read_cells(True{}, shape)

def ordinary_form(+y: Nat, +mask: U32, form: Column.Form, geom: GeometryProofs.PhysicalColumn(y, mask, form),
  top_clear: {Cells.cell(mask, 19n) == False{} : Bool}) -> GeometryProofs.PhysicalColumn(y, mask, physical_form(form)):
  match form geom:
    case Column.Invalid{} _: Unit{}
    case Column.Ordinary{_} fits: fits
    case Column.SolidCap{} Geometry.CapCells{top, _}:
      Empty.absurd(Geometry.CapCells<y, True{}, mask>,
        A.false_true(Equal.trans(Bool, False{}, Cells.cell(mask, 19n), True{},
          Equal.sym(Bool, Cells.cell(mask, 19n), False{}, top_clear), top)))
    case Column.GappedCap{} Geometry.CapCells{top, _}:
      Geometry.CapCells{top, {==}}

def split_ordinary(+bucket: Board.Bucket, +tail: Word(19n), same: {
  Board.classify_mode(bucket, True{}, WCon{False{}, tail}) == Board.classify(bucket, WCon{False{}, tail}) : Column.Form}) ->
  GeometryProofs.PhysicalColumn(Board.highest(bucket), Mask.word_mask(20n, WCon{False{}, tail}),
    physical_form(Board.classify_mode(bucket, True{}, WCon{False{}, tail}))):
  +word : Word(20n) = WCon{False{}, tail}
  %Equal.sym(Column.Form, Board.classify_mode(bucket, True{}, word), Board.classify(bucket, word), same) :
    GeometryProofs.PhysicalColumn(Board.highest(bucket), Mask.word_mask(20n, word), physical_form(_))
  ordinary_form(Board.highest(bucket), Mask.word_mask(20n, word), Board.classify(bucket, word),
    GeometryProofs.column_geometry(bucket, word, Board.classify(bucket, word), {==}),
    Mask.codec_catalog_mask_join_cell_exact(0n, 19n, WNil{}, False{}, tail, {==}, {==}))

def split_column_geometry(+bucket: Board.Bucket, +word: Word(20n)) ->
  GeometryProofs.PhysicalColumn(Board.highest(bucket), Mask.word_mask(20n, word),
    physical_form(Board.classify_mode(bucket, True{}, word))):
  match bucket word:
    case Board.Hole16{} WCon{False{}, tail}: split_ordinary(Board.Hole16{}, tail, {==})
    case Board.Hole17{} WCon{False{}, tail}: split_ordinary(Board.Hole17{}, tail, {==})
    case Board.Hole18{} WCon{False{}, tail}: split_ordinary(Board.Hole18{}, tail, {==})
    case Board.Hole16{} WCon{True{}, +tail}:
      physical_shape(2n, 16n, WCon{True{}, tail}, Column.cap_mode(2n, 16n, True{}, tail),
        extend_shape(2n, 16n, tail, Column.cap_mode(2n, 16n, True{}, tail), cap_shape(2n, 16n, tail)),
        +filled => shape => rows16(WCon{True{}, tail}, filled, shape))
    case Board.Hole17{} WCon{True{}, +tail}:
      physical_shape(1n, 17n, WCon{True{}, tail}, Column.cap_mode(1n, 17n, True{}, tail),
        extend_shape(1n, 17n, tail, Column.cap_mode(1n, 17n, True{}, tail), cap_shape(1n, 17n, tail)),
        +filled => shape => rows17(WCon{True{}, tail}, filled, shape))
    case Board.Hole18{} WCon{True{}, +tail}:
      physical_shape(0n, 18n, WCon{True{}, tail}, Column.cap_mode(0n, 18n, True{}, tail),
        extend_shape(0n, 18n, tail, Column.cap_mode(0n, 18n, True{}, tail), cap_shape(0n, 18n, tail)),
        +filled => shape => rows18(WCon{True{}, tail}, filled, shape))

def start_layout(+y: Nat, +phase: Board.Phase, accepted: {Board.phase_accepts(phase) == True{} : Bool}) ->
  Geometry.NeedForPhase(y, [], swap_phase(phase)):
  GeometryProofs.finished_geometry(y, swap_phase(phase),
    Equal.trans(Bool, Board.phase_accepts(swap_phase(phase)), Board.phase_accepts(phase), True{},
      swap_accept(phase), accepted))

def prepend_split(+y: Nat, +phase: Board.Phase, +form: Column.Form, +head: U32, +tail: +List<U32>,
  local: GeometryProofs.PhysicalColumn(y, head, physical_form(form)),
  rest: Geometry.NeedForPhase(y, tail, swap_phase(Board.apply_column(phase, form)))) ->
  Geometry.NeedForPhase(y, Con{head, tail}, swap_phase(phase)):
  GeometryProofs.prepend_geometry(y, swap_phase(phase), physical_form(form), head, tail, local,
    %swap_apply(phase, form) : Geometry.NeedForPhase(y, tail, _)
    rest)

def grammar_geometry(+columns: Nat, +bucket: Board.Bucket, +phase: Board.Phase, +layout: Geometry.Columns(columns),
  accepted: {Board.phase_accepts(Geometry.parse_columns_mode(columns, bucket, True{}, phase, layout)) == True{} : Bool}) ->
  Geometry.NeedForPhase(Board.highest(bucket), Geometry.masks(columns, layout), swap_phase(phase)):
  match columns layout:
    case 0n Unit{}: start_layout(Board.highest(bucket), phase, accepted)
    case 1n+k Geometry.ColumnCons{+head, +tail}:
      +form = Board.classify_mode(bucket, True{}, head)
      prepend_split(Board.highest(bucket), phase, form, Mask.word_mask(20n, head), Geometry.masks(k, tail),
        split_column_geometry(bucket, head),
        grammar_geometry(k, bucket, Board.apply_column(phase, form), tail, accepted))

def Laws.codec_cap_split_word_physical_member(bucket, word, accepted):
  +layout = Geometry.split_columns(10n, word)
  +state = Board.parse_mode(10n, bucket, True{}, Board.start(), word)
  +parsed = Geometry.parse_columns_mode(10n, bucket, True{}, Board.start(), layout)
  +phase_eq = Geometry.codec_cap_parse_split_mode_exact(10n, bucket, True{}, Board.start(), word)
  +accepted_eq = Split.codec_cap_split_board_acceptance_exact(10n, bucket, word)
  +grammar = Equal.trans(Bool, Board.phase_accepts(parsed), Laws.accepts(bucket, word), True{},
    Equal.sym(Bool, Laws.accepts(bucket, word), Board.phase_accepts(parsed),
      Equal.trans(Bool, Laws.accepts(bucket, word), Board.phase_accepts(state), Board.phase_accepts(parsed),
        accepted_eq, Equal.cong(Board.Phase, Bool, phase => Board.phase_accepts(phase), state, parsed, phase_eq))),
    accepted)
  GeometryProofs.from_bucket(Geometry.decode_columns(layout), bucket,
    GeometryProofs.transplant_masks(bucket, layout, grammar_geometry(10n, bucket, Board.start(), layout, grammar)))

def exclude_if(+bucket: Board.Bucket, +word: Word(200n), +records: +List<History.PlayRecord>, +end: Game.State,
  decoded: {Geometry.decode_board(word) == State.state_board(end) : Game.Board},
  history: History.GameHistory(records, Game.init(), end), accepted: Bool,
  exact: {Laws.accepts(bucket, word) == accepted : Bool}) -> {Laws.accepts(bucket, word) == False{} : Bool}:
  match accepted:
    case False{}: exact
    case True{}: Empty.absurd({Laws.accepts(bucket, word) == False{} : Bool},
      HistoryProofs.cannot_match(Geometry.decode_board(word), records, end, decoded, history,
        Laws.codec_cap_split_word_physical_member(bucket, word, exact)))

def Laws.codec_cap_split_filter_avoids_game_history(bucket, word, records, end, decoded, history):
  exclude_if(bucket, word, records, end, decoded, history, Laws.accepts(bucket, word), {==})
