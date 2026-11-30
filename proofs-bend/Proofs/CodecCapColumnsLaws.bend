import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/CodecHoleFree.bend as HoleFree
import ./CodecCapLanguageLaws.bend as Language

# 54. Whole-column language of the two-cap cursor

type Form is Data:
  Invalid{}
  Ordinary{height: Nat}
  SolidCap{}
  GappedCap{}

def gapped(form: Form) -> Bool:
  match form:
    case GappedCap{}: True{}
    case _: False{}

def holes(+n: Nat, word: Word(n)) -> Nat:
  match n word:
    case 0n WNil{}: 0n
    case 1n+r WCon{False{}, tail}: 1n+holes(r, tail)
    case 1n+r WCon{True{}, tail}: holes(r, tail)

def if_form(ok: Bool, form: Form) -> Form:
  match ok:
    case False{}: Invalid{}
    case True{}: form

def ordinary(+n: Nat, +y: Nat, word: Word(n)) -> Form:
  match n word:
    case 0n WNil{}: Ordinary{0n}
    case 1n+r WCon{False{}, tail}: ordinary(r, y, tail)
    case 1n+r WCon{True{}, tail}: if_form(Bool.and(Nat.is_le(n, y), Nat.is_eq(holes(r, tail), 0n)), Ordinary{n})

def cap_role(+y: Nat, filled: Bool, lower: Word(y)) -> Form:
  match filled:
    case False{}: if_form(Nat.is_eq(holes(y, lower), 1n), GappedCap{})
    case True{}: if_form(Nat.is_eq(holes(y, lower), 0n), SolidCap{})

# The decision cell at y is followed by y lower cells. Both modes
# require filled cells above y and differ only in how they read y.
def cap_mode(+a: Nat, +y: Nat, +split: Bool, word: Word(1n+Nat.add(a, y))) -> Form:
  match a word:
    case 0n WCon{filled, lower}: cap_role(y, Prefix.split_bit(split, filled), lower)
    case 1n+k WCon{False{}, tail}: Invalid{}
    case 1n+k WCon{True{}, tail}: cap_mode(k, y, split, tail)

def cap(+a: Nat, +y: Nat, word: Word(1n+Nat.add(a, y))) -> Form:
  cap_mode(a, y, False{}, word)

def classify_mode(+a: Nat, +y: Nat, split: Bool, word: Word(2n+Nat.add(a, y))) -> Form:
  match word:
    case WCon{False{}, tail}: ordinary(1n+Nat.add(a, y), y, tail)
    case WCon{True{}, tail}: cap_mode(a, y, split, tail)

def classify(+a: Nat, +y: Nat, word: Word(2n+Nat.add(a, y))) -> Form:
  classify_mode(a, y, False{}, word)

def apply_form(form: Form, suffix: Prefix.Suffix) -> Prefix.Scan:
  match form suffix:
    case Invalid{} _: Prefix.Dead{}
    case Ordinary{0n} s: Prefix.close_empty(s)
    case Ordinary{1n+k} Prefix.Suffix{columns, roles, odd, need}:
      Prefix.Boundary{Prefix.Suffix{columns, Gap.empty_column(roles),
        HoleFree.flip(odd, Arithmetic.odd_rows(1n+k)), need}}
    case SolidCap{} s: Prefix.cap_or_close(Gap.Solid{0n}, s)
    case GappedCap{} s: Prefix.cap_or_close(Gap.Gapped{0n, True{}}, s)

# Guarantees: both role-bit modes of the scanner agree with their whole-column form, including on rejected columns.
# Why it matters: the split-hole grammar can be analyzed using the same column forms and board phase as the original.
law codec_cap_column_mode_exact:
  for +a: Nat
  for +y: Nat
  for +split: Bool
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need: Bool
  for +word: Word(2n+Nat.add(a, y))
  {Language.read_mode(2n+Nat.add(a, y), split, 2n+Nat.add(a, y), y,
      Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need}}, word) ==
    apply_form(classify_mode(a, y, split, word), Prefix.Suffix{columns, roles, odd, need}) : Prefix.Scan}

# Guarantees: reading a complete column from the actual cursor advances by exactly its independently classified form.
# Why it matters: the cap role, ordinary height, and rejection can be read from complete column geometry.
law codec_cap_column_exact:
  for +a: Nat
  for +y: Nat
  for +columns: Nat
  for +roles: Gap.Roles
  for +odd: Bool
  for +need: Bool
  for +word: Word(2n+Nat.add(a, y))
  {Language.read_prefix(2n+Nat.add(a, y), 2n+Nat.add(a, y), y,
      Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need}}, word) ==
    apply_form(classify(a, y, word), Prefix.Suffix{columns, roles, odd, need}) : Prefix.Scan}

# The upper argument includes every cell above the chosen hole.
def gapped_word(+upper: Nat, +y: Nat, lower: Word(y)) -> Word(1n+Nat.add(upper, y)):
  match upper:
    case 0n: WCon{False{}, lower}
    case 1n+a: WCon{True{}, gapped_word(a, y, lower)}

type GapShape<-upper: Nat, -y: Nat, -word: Word(1n+Nat.add(upper, y))> is Data:
  ExactGap{lower: Word(y), shape: {word == gapped_word(upper, y, lower) : Word(1n+Nat.add(upper, y))},
    one_lower: {Nat.is_eq(holes(y, lower), 1n) == True{} : Bool}}

# Guarantees: a classified gapped column has only filled cells above the designated empty cell and exactly one empty cell below it.
# Why it matters: the accepted bit language fixes the physical ceiling and gap coordinates and the number of holes.
law codec_classified_gap_shape:
  for +a: Nat
  for +y: Nat
  for +word: Word(2n+Nat.add(a, y))
  for accepted: {gapped(classify(a, y, word)) == True{} : Bool}
  GapShape<1n+a, y, word>
