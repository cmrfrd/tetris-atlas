import Base
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapDisjointLaws.bend as Disjoint
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ./CapFamily.bend as Caps
import ./CapLayout.bend as Layout
import ./CodecCapBoardLaws.bend as Board
import ./CodecMaskLayoutLaws.bend as Mask

# 60. Physical board geometry of an accepted two-cap word

type ColumnCons<-remaining: Nat> is Data:
  ColumnCons{head: Word(20n), tail: Columns(remaining)}

def Columns(columns: Nat) -> Data:
  match columns:
    case 0n: Unit
    case 1n+k: ColumnCons<k>

type Cut<-p: Nat, -n: Nat> is Data:
  Cut{head: Word(p), tail: Word(n)}

def put_head(-p: Nat, -n: Nat, bit: Bool, cut: Cut<p, n>) -> Cut<1n+p, n>:
  Cut{head, tail} = cut
  Cut{WCon{bit, head}, tail}

def cut_word(+p: Nat, +n: Nat, word: Word(Nat.add(p, n))) -> Cut<p, n>:
  match p word:
    case 0n rest: Cut{WNil{}, rest}
    case 1n+k WCon{bit, tail}: put_head(k, n, bit, cut_word(k, n, tail))

def use_cut(-D: Data, -p: Nat, -n: Nat, cut: Cut<p, n>, visit: @+head: Word(p) -> @+tail: Word(n) -> D) -> D:
  Cut{head, tail} = cut
  visit(head, tail)

def split_columns(+columns: Nat, word: Word(Nat.mul(columns, 20n))) -> Columns(columns):
  match columns:
    case 0n: Unit{}
    case 1n+k:
      use_cut(Columns(columns), 20n, Nat.mul(k, 20n), cut_word(20n, Nat.mul(k, 20n), word),
        +head => +tail => ColumnCons{head, split_columns(k, tail)})

def masks(+columns: Nat, layout: Columns(columns)) -> +List<U32>:
  match columns layout:
    case 0n Unit{}: []
    case 1n+k ColumnCons{head, tail}: Con{Mask.word_mask(20n, head), masks(k, tail)}

def parse_columns_mode(+columns: Nat, +bucket: Board.Bucket, +split: Bool, phase: Board.Phase, layout: Columns(columns)) -> Board.Phase:
  match columns layout:
    case 0n Unit{}: phase
    case 1n+k ColumnCons{head, tail}:
      parse_columns_mode(k, bucket, split, Board.apply_word_mode(bucket, split, phase, head), tail)

def parse_columns(columns: Nat, bucket: Board.Bucket, phase: Board.Phase, layout: Columns(columns)) -> Board.Phase:
  parse_columns_mode(columns, bucket, False{}, phase, layout)

def decode_columns(layout: Columns(10n)) -> Game.Board:
  match layout:
    case ColumnCons{a, ColumnCons{b, ColumnCons{c, ColumnCons{d, ColumnCons{e, ColumnCons{f, ColumnCons{g, ColumnCons{h, ColumnCons{i, ColumnCons{j, Unit{}}}}}}}}}}}:
      Game.Board{Mask.word_mask(20n, a), Mask.word_mask(20n, b), Mask.word_mask(20n, c),
        Mask.word_mask(20n, d), Mask.word_mask(20n, e), Mask.word_mask(20n, f),
        Mask.word_mask(20n, g), Mask.word_mask(20n, h), Mask.word_mask(20n, i), Mask.word_mask(20n, j)}

def decode_board(word: Word(200n)) -> Game.Board:
  decode_columns(split_columns(10n, word))

# Guarantees: decomposition into typed columns preserves the parser phase in both role-bit modes.
# Why it matters: proofs can reason about the original column masks of a split-hole word.
law codec_cap_parse_split_mode_exact:
  for +columns: Nat
  for +bucket: Board.Bucket
  for +split: Bool
  for +state: Board.Phase
  for +word: Word(Nat.mul(columns, 20n))
  {Board.parse_mode(columns, bucket, split, state, word) ==
    parse_columns_mode(columns, bucket, split, state, split_columns(columns, word)) : Board.Phase}

# Guarantees: the typed column decomposition preserves the exact state of the whole-board parser.
# Why it matters: board roles and physical columns can be recovered by induction without changing the word language.
law codec_cap_parse_split_exact:
  for +columns: Nat
  for +bucket: Board.Bucket
  for +state: Board.Phase
  for +word: Word(Nat.mul(columns, 20n))
  {Board.parse(columns, bucket, state, word) ==
    parse_columns(columns, bucket, state, split_columns(columns, word)) : Board.Phase}

type CapCells<-y: Nat, -gapped: Bool, -mask: U32> is Data:
  CapCells{top: {Cells.cell(mask, 19n) == True{} : Bool},
    hole: {Bool.and(gapped, Cells.cell(mask, y)) == False{} : Bool}}

def cap_index(near: Bool, free: Nat) -> Nat:
  match near:
    case False{}: free
    case True{}: 1n+free

# The index is measured in the unscanned suffix. A pending adjacency
# restriction reserves its first slot before selecting the cap.
type OneCap<-y: Nat, -gapped: Bool, -near: Bool, -rest: +List<U32>> is Data:
  OneCap{free: Nat,
    ordinary: {Layout.low_after_first(rest, cap_index(near, free), y) == True{} : Bool},
    cells: CapCells<y, gapped, Layout.column_at(rest, cap_index(near, free))>}

type TwoCaps<-y: Nat, -rest: +List<U32>> is Data:
  TwoCaps{left: Nat, spacer_tail: Nat, gap_left: Bool,
    ordinary: {Layout.ordinary_low(rest, left, spacer_tail, y) == True{} : Bool},
    low: CapCells<y, gap_left, Layout.column_at(rest, left)>,
    high: CapCells<y, Bool.not(gap_left), Layout.column_at(rest, Layout.right_index(left, spacer_tail))>}

def Needed(+y: Nat, +rest: +List<U32>, roles: Gap.Roles) -> Data:
  match roles:
    case Gap.NeedBoth{}: TwoCaps<y, rest>
    case Gap.NeedSolid{near}: OneCap<y, False{}, near, rest>
    case Gap.NeedGap{near}: OneCap<y, True{}, near, rest>
    case Gap.Complete{}: {Layout.all_low(rest, y) == True{} : Bool}
    case Gap.Rejected{}: Empty

def NeedForPhase(+y: Nat, +rest: +List<U32>, state: Board.Phase) -> Data:
  match state:
    case Board.Rejected{}: Empty
    case Board.Between{roles, _, _}: Needed(y, rest, roles)

type PhysicalMember<-board: Game.Board> is Data:
  PhysicalMember{pattern: Caps.Pattern, evidence: {Caps.member(pattern, board) == True{} : Bool}}

# Guarantees: whenever the actual 200-bit cursor accepts, the decoded board belongs to a full-height backward-closed cap geometry.
# Why it matters: a filtered word has a witness in the family already proved unreachable from empty.
law codec_cap_word_physical_member:
  for +bucket: Board.Bucket
  for +word: Word(200n)
  for accepted: {Prefix.accept(Disjoint.read_root(200n, bucket, word)) == True{} : Bool}
  PhysicalMember<decode_board(word)>
