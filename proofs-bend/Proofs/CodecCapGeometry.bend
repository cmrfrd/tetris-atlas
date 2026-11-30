import Base
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./BoardHeight.bend as BoardHeight
import ./CapFamily.bend as Caps
import ./CapLayout.bend as Layout
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapPhysical.bend as PhysicalProofs
import ./CodecCapPhysicalLaws.bend as Physical
import ./CodecCapDisjoint.bend as DisjointProofs
import ./CodecCapDisjointLaws.bend as Disjoint
import ./CodecMaskLayoutLaws.bend as Mask
import ./Height.bend as Height
import ./FloorBarrier.bend as Columns
import ./Policy.bend as Policy
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ./CodecCapBoard.bend as BoardProofs
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapGeometryLaws.bend as Laws

def visit_put_head(-D: Data, +p: Nat, +n: Nat, +bit: Bool, cut: Laws.Cut<p, n>,
  -visit: @+head: Word(1n+p) -> @+tail: Word(n) -> D) ->
  {Laws.use_cut(D, p, n, cut, +head => +tail => visit(WCon{bit, head}, tail)) ==
    Laws.use_cut(D, 1n+p, n, Laws.put_head(p, n, bit, cut), visit) : D}:
  match cut:
    case Laws.Cut{_, _}: {==}

def visit_cut(~D: Data, +p: Nat, +n: Nat, +word: Word(Nat.add(p, n)),
  -visit: @+head: Word(p) -> @+tail: Word(n) -> D) ->
  {Board.with_head(~D, p, n, word, visit) == Laws.use_cut(D, p, n, Laws.cut_word(p, n, word), visit) : D}:
  match p word:
    case 0n rest: {==}
    case 1n+k WCon{+bit, +tail}:
      +next = Laws.cut_word(k, n, tail)
      Equal.trans(D,
        Board.with_head(~D, k, n, tail, +head => +after => visit(WCon{bit, head}, after)),
        Laws.use_cut(D, k, n, next, +head => +after => visit(WCon{bit, head}, after)),
        Laws.use_cut(D, 1n+k, n, Laws.put_head(k, n, bit, next), visit),
        visit_cut(~D, k, n, tail, +head => +after => visit(WCon{bit, head}, after)),
        visit_put_head(D, k, n, bit, next, visit))

def parsed_cut(+k: Nat, +bucket: Board.Bucket, +split: Bool, +state: Board.Phase, +cut: Laws.Cut<20n, Nat.mul(k, 20n)>) ->
  {Laws.use_cut(Board.Phase, 20n, Nat.mul(k, 20n), cut,
      +head => +tail => Laws.parse_columns_mode(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), Laws.split_columns(k, tail))) ==
    Laws.parse_columns_mode(1n+k, bucket, split, state,
      Laws.use_cut(Laws.Columns(1n+k), 20n, Nat.mul(k, 20n), cut,
        +head => +tail => Laws.ColumnCons{head, Laws.split_columns(k, tail)})) : Board.Phase}:
  match cut:
    case Laws.Cut{_, _}: {==}

def Laws.codec_cap_parse_split_mode_exact(columns, bucket, split, state, word):
  match columns:
    case 0n: {==}
    case 1n+k:
      +n = Nat.mul(k, 20n)
      +grammar = Board.parse_mode(1n+k, bucket, split, state, word)
      +layout = Laws.split_columns(1n+k, word)
      +aligned = Board.with_head(~Board.Phase, 20n, n, word,
        +head => +tail => Laws.parse_columns_mode(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), Laws.split_columns(k, tail)))
      +expected = Laws.parse_columns_mode(1n+k, bucket, split, state, layout)
      +equiv = BoardProofs.with_head_agreement(~Board.Phase, 20n, n, word,
        +head => +tail => Board.parse_mode(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), tail),
        +head => +tail => Laws.parse_columns_mode(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), Laws.split_columns(k, tail)),
        +head => +tail => Laws.codec_cap_parse_split_mode_exact(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), tail))
      +cut = Laws.cut_word(20n, n, word)
      +via_cut = Laws.use_cut(Board.Phase, 20n, n, cut,
        +head => +tail => Laws.parse_columns_mode(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), Laws.split_columns(k, tail)))
      Equal.trans(Board.Phase, grammar, aligned, expected, equiv,
        Equal.trans(Board.Phase, aligned, via_cut, expected,
          visit_cut(~Board.Phase, 20n, n, word,
            +head => +tail => Laws.parse_columns_mode(k, bucket, split, Board.apply_word_mode(bucket, split, state, head), Laws.split_columns(k, tail))),
          parsed_cut(k, bucket, split, state, cut)))

def Laws.codec_cap_parse_split_exact(columns, bucket, state, word):
  Laws.codec_cap_parse_split_mode_exact(columns, bucket, False{}, state, word)

def decoded_masks(+layout: Laws.Columns(10n)) ->
  {Cells.columns(Laws.decode_columns(layout)) == Laws.masks(10n, layout) : +List<U32>}:
  match layout:
    case Laws.ColumnCons{a, Laws.ColumnCons{b, Laws.ColumnCons{c, Laws.ColumnCons{d, Laws.ColumnCons{e, Laws.ColumnCons{f, Laws.ColumnCons{g, Laws.ColumnCons{h, Laws.ColumnCons{i, Laws.ColumnCons{j, Unit{}}}}}}}}}}}: {==}

def PhysicalColumn(+y: Nat, +mask: U32, form: Column.Form) -> Data:
  match form:
    case Column.Invalid{}: Unit
    case Column.Ordinary{_}: {Layout.height_fits(mask, y) == True{} : Bool}
    case Column.SolidCap{}: Laws.CapCells<y, False{}, mask>
    case Column.GappedCap{}: Laws.CapCells<y, True{}, mask>

def ordinary_height(+y: Nat, +h: Nat, +mask: U32, shape: {mask == U32{Cells.low_mask(32n, h)} : U32},
  fits: {Nat.is_le(h, y) == True{} : Bool}) -> {Layout.height_fits(mask, y) == True{} : Bool}:
  +expected : U32 = U32{Cells.low_mask(32n, h)}
  %Equal.sym(U32, mask, expected, shape) : {Layout.height_fits(_, y) == True{} : Bool}
  A.le_trans(Game.height(expected), h, y,
    A.le_left(Cells.column_height(expected), Game.height(expected), h,
      Equal.sym(Nat, Game.height(expected), Cells.column_height(expected), Height.exact(expected)),
      BoardHeight.low_height(32n, h)), fits)

def ordinary_pair(+y: Nat, +h: Nat, +mask: U32,
  evidence: {mask == U32{Cells.low_mask(32n, h)} : U32} & {Nat.is_le(h, y) == True{} : Bool}) ->
  {Layout.height_fits(mask, y) == True{} : Bool}:
  (shape, fits) = evidence
  ordinary_height(y, h, mask, shape, fits)

def gap_pair(+y: Nat, +word: Word(20n), evidence: Physical.GapRows(y, word)) ->
  Laws.CapCells<y, True{}, Mask.word_mask(20n, word)>:
  (top, gap) = evidence
  Laws.CapCells{top, gap}

def column_geometry(+bucket: Board.Bucket, +word: Word(20n), form: Column.Form,
  exact: {Board.classify(bucket, word) == form : Column.Form}) ->
  PhysicalColumn(Board.highest(bucket), Mask.word_mask(20n, word), form):
  match form:
    case Column.Invalid{}: Unit{}
    case Column.Ordinary{+h}:
      ordinary_pair(Board.highest(bucket), h, Mask.word_mask(20n, word), Physical.codec_ordinary_physical_mask(bucket, word, h, exact))
    case Column.SolidCap{}:
      Laws.CapCells{Equal.cong(U32, Bool, mask => Cells.cell(mask, 19n), Mask.word_mask(20n, word), 1048575,
        Physical.codec_solid_cap_physical_mask(bucket, word, exact)), {==}}
    case Column.GappedCap{}:
      gap_pair(Board.highest(bucket), word,
        Physical.codec_gapped_cap_physical_rows(bucket, word,
          Equal.cong(Column.Form, Bool, form => Column.gapped(form), Board.classify(bucket, word), Column.GappedCap{}, exact)))

def put_ordinary_before_one(+y: Nat, +gap: Bool, near: Bool, +head: U32, +tail: +List<U32>,
  fits: {Layout.height_fits(head, y) == True{} : Bool}, proof: Laws.OneCap<y, gap, False{}, tail>) ->
  Laws.OneCap<y, gap, near, Con{head, tail}>:
  match near proof:
    case False{} Laws.OneCap{+free, ordinary, cells}:
      Laws.OneCap{1n+free, Policy.and_intro(Layout.height_fits(head, y), Layout.low_after_first(tail, free, y), fits, ordinary), cells}
    case True{} Laws.OneCap{+free, ordinary, cells}:
      Laws.OneCap{free, Policy.and_intro(Layout.height_fits(head, y), Layout.low_after_first(tail, free, y), fits, ordinary), cells}

def put_ordinary_before_two(+y: Nat, +head: U32, +tail: +List<U32>,
  fits: {Layout.height_fits(head, y) == True{} : Bool}, proof: Laws.TwoCaps<y, tail>) ->
  Laws.TwoCaps<y, Con{head, tail}>:
  match proof:
    case Laws.TwoCaps{+left, +space, gap_left, ordinary, low, high}:
      Laws.TwoCaps{1n+left, space, gap_left,
        Policy.and_intro(Layout.height_fits(head, y), Layout.ordinary_low(tail, left, space, y), fits, ordinary), low, high}

def put_ordinary(+y: Nat, roles: Gap.Roles, +head: U32, +tail: +List<U32>,
  fit: {Layout.height_fits(head, y) == True{} : Bool},
  rest: Laws.Needed(y, tail, Gap.empty_column(roles))) -> Laws.Needed(y, Con{head, tail}, roles):
  match roles:
    case Gap.NeedBoth{}: put_ordinary_before_two(y, head, tail, fit, rest)
    case Gap.NeedSolid{near}: put_ordinary_before_one(y, False{}, near, head, tail, fit, rest)
    case Gap.NeedGap{near}: put_ordinary_before_one(y, True{}, near, head, tail, fit, rest)
    case Gap.Complete{}: Policy.and_intro(Layout.height_fits(head, y), Layout.all_low(tail, y), fit, rest)
    case Gap.Rejected{}: rest

def put_first_cap(+y: Nat, +gap: Bool, +head: U32, +tail: +List<U32>, local: Laws.CapCells<y, gap, head>,
  rest: Laws.OneCap<y, Bool.not(gap), True{}, tail>) -> Laws.TwoCaps<y, Con{head, tail}>:
  match rest:
    case Laws.OneCap{spacer_tail, ordinary, cells}: Laws.TwoCaps{0n, spacer_tail, gap, ordinary, local, cells}

def put_solid(+y: Nat, roles: Gap.Roles, +head: U32, +tail: +List<U32>,
  local: Laws.CapCells<y, False{}, head>, rest: Laws.Needed(y, tail, Gap.solid_column(roles))) ->
  Laws.Needed(y, Con{head, tail}, roles):
  match roles:
    case Gap.NeedBoth{}: put_first_cap(y, False{}, head, tail, local, rest)
    case Gap.NeedSolid{False{}}: Laws.OneCap{0n, rest, local}
    case Gap.NeedSolid{True{}}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Gap.NeedGap{_}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Gap.Complete{}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Gap.Rejected{}: rest

def put_gap(+y: Nat, roles: Gap.Roles, +head: U32, +tail: +List<U32>,
  local: Laws.CapCells<y, True{}, head>, rest: Laws.Needed(y, tail, Gap.gap_column(roles))) ->
  Laws.Needed(y, Con{head, tail}, roles):
  match roles:
    case Gap.NeedBoth{}: put_first_cap(y, True{}, head, tail, local, rest)
    case Gap.NeedGap{False{}}: Laws.OneCap{0n, rest, local}
    case Gap.NeedGap{True{}}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Gap.NeedSolid{_}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Gap.Complete{}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Gap.Rejected{}: rest

def prepend_geometry(+y: Nat, +phase: Board.Phase, +form: Column.Form, +head: U32, +tail: +List<U32>,
  local: PhysicalColumn(y, head, form), rest: Laws.NeedForPhase(y, tail, Board.apply_column(phase, form))) ->
  Laws.NeedForPhase(y, Con{head, tail}, phase):
  match phase form:
    case Board.Rejected{} _: rest
    case Board.Between{roles, _, _} Column.Invalid{}: Empty.absurd(Laws.Needed(y, Con{head, tail}, roles), rest)
    case Board.Between{roles, _, _} Column.Ordinary{0n}: put_ordinary(y, roles, head, tail, local, rest)
    case Board.Between{roles, _, _} Column.Ordinary{1n+h}: put_ordinary(y, roles, head, tail, local, rest)
    case Board.Between{roles, _, _} Column.SolidCap{}: put_solid(y, roles, head, tail, local, rest)
    case Board.Between{roles, _, _} Column.GappedCap{}: put_gap(y, roles, head, tail, local, rest)

def finished_geometry(+y: Nat, +phase: Board.Phase, accepted: {Board.phase_accepts(phase) == True{} : Bool}) ->
  Laws.NeedForPhase(y, [], phase):
  match phase:
    case Board.Rejected{}: A.false_true(accepted)
    case Board.Between{roles, _, _}:
      match roles:
        case Gap.Complete{}: {==}
        case Gap.Rejected{}: A.false_true(accepted)
        case Gap.NeedBoth{}: Empty.absurd(Laws.Needed(y, [], roles), A.false_true(accepted))
        case Gap.NeedSolid{_}: Empty.absurd(Laws.Needed(y, [], roles), A.false_true(accepted))
        case Gap.NeedGap{_}: Empty.absurd(Laws.Needed(y, [], roles), A.false_true(accepted))

def grammar_geometry(+columns: Nat, +bucket: Board.Bucket, +phase: Board.Phase, +layout: Laws.Columns(columns),
  accepted: {Board.phase_accepts(Laws.parse_columns(columns, bucket, phase, layout)) == True{} : Bool}) ->
  Laws.NeedForPhase(Board.highest(bucket), Laws.masks(columns, layout), phase):
  match columns layout:
    case 0n Unit{}: finished_geometry(Board.highest(bucket), phase, accepted)
    case 1n+k Laws.ColumnCons{+word, +tail}:
      +y = Board.highest(bucket)
      +form = Board.classify(bucket, word)
      prepend_geometry(y, phase, form, Mask.word_mask(20n, word), Laws.masks(k, tail),
        column_geometry(bucket, word, form, {==}), grammar_geometry(k, bucket, Board.apply_column(phase, form), tail, accepted))

def board_cell(+board: Game.Board, +index: Nat, +row: Nat, +bit: Bool,
  observed: {Cells.cell(Layout.column_at(Cells.columns(board), index), row) == bit : Bool}) ->
  {Cells.cell(Columns.at(board, index), row) == bit : Bool}:
  +list_mask = Layout.column_at(Cells.columns(board), index)
  +board_mask = Columns.at(board, index)
  Equal.trans(Bool, Cells.cell(board_mask, row), Cells.cell(list_mask, row), bit,
    Equal.cong(U32, Bool, mask => Cells.cell(mask, row), board_mask, list_mask,
      Equal.sym(U32, list_mask, board_mask, Layout.board_at(board, index))), observed)

def witnessed(+board: Game.Board, +left: Nat, +space: Nat, +offset: Nat, +gap_left: Bool,
  within: {Caps.fits_offset(offset) == True{} : Bool},
  low: {Caps.layout_low(board, left, space, offset) == True{} : Bool},
  hole: {Cells.cell(Columns.at(board, Caps.gap_index(left, space, gap_left)), Caps.hole_row(offset)) == False{} : Bool},
  top_left: {Caps.top_at(board, left) == True{} : Bool},
  top_right: {Caps.top_at(board, Layout.right_index(left, space)) == True{} : Bool}) ->
  Laws.PhysicalMember<board>:
  +row = Caps.hole_row(offset)
  +bit = Cells.cell(Columns.at(board, Caps.gap_index(left, space, gap_left)), row)
  Laws.PhysicalMember{Caps.Pattern{left, space, offset, gap_left},
    Caps.member_from_roles(board, left, space, offset, gap_left, within, low,
      Equal.cong(Bool, Bool, flag => Bool.not(flag), bit, False{}, hole), (top_left, top_right))}

def from_pair(+board: Game.Board, +offset: Nat, within: {Caps.fits_offset(offset) == True{} : Bool},
  proof: Laws.TwoCaps<Caps.hole_row(offset), Cells.columns(board)>) -> Laws.PhysicalMember<board>:
  match proof:
    case Laws.TwoCaps{+left, +space, True{}, bounded, Laws.CapCells{top_left, gap}, Laws.CapCells{top_right, _}}:
      +right = Layout.right_index(left, space)
      witnessed(board, left, space, offset, True{}, within, bounded,
        board_cell(board, left, Caps.hole_row(offset), False{}, gap),
        board_cell(board, left, 19n, True{}, top_left), board_cell(board, right, 19n, True{}, top_right))
    case Laws.TwoCaps{+left, +space, False{}, bounded, Laws.CapCells{top_left, _}, Laws.CapCells{top_right, gap}}:
      +right = Layout.right_index(left, space)
      witnessed(board, left, space, offset, False{}, within, bounded,
        board_cell(board, right, Caps.hole_row(offset), False{}, gap),
        board_cell(board, left, 19n, True{}, top_left), board_cell(board, right, 19n, True{}, top_right))

def from_bucket(+board: Game.Board, +bucket: Board.Bucket, proof: Laws.TwoCaps<Board.highest(bucket), Cells.columns(board)>) ->
  Laws.PhysicalMember<board>:
  match bucket:
    case Board.Hole16{}: from_pair(board, 0n, {==}, proof)
    case Board.Hole17{}: from_pair(board, 1n, {==}, proof)
    case Board.Hole18{}: from_pair(board, 2n, {==}, proof)

def transplant_masks(+bucket: Board.Bucket, +layout: Laws.Columns(10n),
  proof: Laws.TwoCaps<Board.highest(bucket), Laws.masks(10n, layout)>) ->
  Laws.TwoCaps<Board.highest(bucket), Cells.columns(Laws.decode_columns(layout))>:
  %Equal.sym(+List<U32>, Cells.columns(Laws.decode_columns(layout)), Laws.masks(10n, layout), decoded_masks(layout)) :
    Laws.TwoCaps<Board.highest(bucket), _>
  proof

def Laws.codec_cap_word_physical_member(bucket, word, accepted):
  +layout = Laws.split_columns(10n, word)
  +board = Laws.decode_columns(layout)
  +from = Prefix.accept(Disjoint.read_root(200n, bucket, word))
  +goal = Board.board_rule(10n, bucket, word)
  +agreement = Board.codec_cap_board_acceptance_exact(10n, bucket, word)
  +grammar = Equal.trans(Bool, goal, from, True{}, Equal.sym(Bool, from, goal, agreement), accepted)
  +state = Board.parse(10n, bucket, Board.start(), word)
  +split_state = Laws.parse_columns(10n, bucket, Board.start(), layout)
  +proof = Equal.trans(Bool, Board.phase_accepts(split_state), Board.phase_accepts(state), True{},
    Equal.cong(Board.Phase, Bool, value => Board.phase_accepts(value), split_state, state,
      Equal.sym(Board.Phase, state, split_state, Laws.codec_cap_parse_split_exact(10n, bucket, Board.start(), word))), grammar)
  from_bucket(board, bucket,
    transplant_masks(bucket, layout, grammar_geometry(10n, bucket, Board.start(), layout, proof)))
