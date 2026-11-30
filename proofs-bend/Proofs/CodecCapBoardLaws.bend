import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/CodecHoleFree.bend as HoleFree
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapLanguageLaws.bend as Language

# 55. Whole-board column grammar of the two-cap codec

type Bucket is Data:
  Hole16{}
  Hole17{}
  Hole18{}

def highest(bucket: Bucket) -> Nat:
  match bucket:
    case Hole16{}: 16n
    case Hole17{}: 17n
    case Hole18{}: 18n

def classify_mode(bucket: Bucket, split: Bool, word: Word(20n)) -> Column.Form:
  match bucket:
    case Hole16{}: Column.classify_mode(2n, 16n, split, word)
    case Hole17{}: Column.classify_mode(1n, 17n, split, word)
    case Hole18{}: Column.classify_mode(0n, 18n, split, word)

def classify(bucket: Bucket, word: Word(20n)) -> Column.Form:
  classify_mode(bucket, False{}, word)

# Read the column-sized head of a flat word and provide its untouched tail.
def with_head(~D: Data, +p: Nat, +n: Nat, word: Word(Nat.add(p, n)),
  use: @+head: Word(p) -> @+tail: Word(n) -> D) -> D:
  match p word:
    case 0n rest: use(WNil{}, rest)
    case 1n+k WCon{bit, tail}:
      with_head(~D, k, n, tail, +head => +rest => use(WCon{bit, head}, rest))

type Phase is Data:
  Rejected{}
  Between{roles: Gap.Roles, odd: Bool, need_empty: Bool}

def phase_scan(columns: Nat, phase: Phase) -> Prefix.Scan:
  match phase:
    case Rejected{}: Prefix.Dead{}
    case Between{roles, odd, need}: Prefix.Boundary{Prefix.Suffix{columns, roles, odd, need}}

def apply_column(phase: Phase, form: Column.Form) -> Phase:
  match phase:
    case Rejected{}: Rejected{}
    case Between{roles, odd, need}:
      match form:
        case Column.Invalid{}: Rejected{}
        case Column.Ordinary{0n}: Between{Gap.empty_column(roles), odd, False{}}
        case Column.Ordinary{1n+k}: Between{Gap.empty_column(roles), HoleFree.flip(odd, Arithmetic.odd_rows(1n+k)), need}
        case Column.SolidCap{}: Between{Gap.solid_column(roles), odd, need}
        case Column.GappedCap{}: Between{Gap.gap_column(roles), odd, need}

def apply_word_mode(bucket: Bucket, split: Bool, phase: Phase, word: Word(20n)) -> Phase:
  apply_column(phase, classify_mode(bucket, split, word))

def apply_word(bucket: Bucket, phase: Phase, word: Word(20n)) -> Phase:
  apply_word_mode(bucket, False{}, phase, word)

def phase_accepts(phase: Phase) -> Bool:
  match phase:
    case Between{Gap.Complete{}, False{}, False{}}: True{}
    case _: False{}

def start() -> Phase:
  Between{Gap.NeedBoth{}, False{}, True{}}

def parse_mode(+columns: Nat, +bucket: Bucket, +split: Bool, phase: Phase, word: Word(Nat.mul(columns, 20n))) -> Phase:
  match columns:
    case 0n: phase
    case 1n+k:
      with_head(~Phase, 20n, Nat.mul(k, 20n), word,
        +column => +tail => parse_mode(k, bucket, split, apply_word_mode(bucket, split, phase, column), tail))

def parse(columns: Nat, bucket: Bucket, phase: Phase, word: Word(Nat.mul(columns, 20n))) -> Phase:
  parse_mode(columns, bucket, False{}, phase, word)

def board_rule(+columns: Nat, bucket: Bucket, word: Word(Nat.mul(columns, 20n))) -> Bool:
  phase_accepts(parse(columns, bucket, start(), word))

# Guarantees: the full-word reader in either role-bit mode is equivalent to its whole-column parser.
# Why it matters: whole-column arguments carry over from the original scanner to the split-hole scanner.
law codec_cap_board_mode_exact:
  for +columns: Nat
  for +bucket: Bucket
  for +split: Bool
  for +phase: Phase
  for +word: Word(Nat.mul(columns, 20n))
  {Language.read_mode(Nat.mul(columns, 20n), split, 20n, highest(bucket), phase_scan(columns, phase), word) ==
    phase_scan(0n, parse_mode(columns, bucket, split, phase, word)) : Prefix.Scan}

# Guarantees: the running bit scanner and the parser of complete columns leave the same cursor state.
# Why it matters: the accepted whole word can be reasoned about in terms of masks and cap roles.
law codec_cap_board_columns_exact:
  for +columns: Nat
  for +bucket: Bucket
  for +phase: Phase
  for +word: Word(Nat.mul(columns, 20n))
  {Language.read_prefix(Nat.mul(columns, 20n), 20n, highest(bucket), phase_scan(columns, phase), word) ==
    phase_scan(0n, parse(columns, bucket, phase, word)) : Prefix.Scan}

# Guarantees: the grammar accepts exactly the complete words accepted by the actual initialized cursor.
# Why it matters: certification of the grammar transfers to the runtime filter.
law codec_cap_board_acceptance_exact:
  for +columns: Nat
  for +bucket: Bucket
  for +word: Word(Nat.mul(columns, 20n))
  {Prefix.accept(Prefix.Cursor{20n, highest(bucket), Language.read_prefix(Nat.mul(columns, 20n), 20n,
      highest(bucket), Language.initial_scan(20n, highest(bucket), columns), word)}) ==
    board_rule(columns, bucket, word) : Bool}
