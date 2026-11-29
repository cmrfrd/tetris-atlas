import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCounting.bend as Count
import ../Tetris/CodecFactors.bend as P

# 37. Binomial weights for free column cells

type HoleChoice is Data:
  PickHoles{left: Nat}
  PickOverflow{}

def pick_step(remaining: Nat, state: HoleChoice, cell: Bool) -> HoleChoice:
  match state cell:
    case PickOverflow{} _: PickOverflow{}
    case PickHoles{left} True{}: PickHoles{left}
    case PickHoles{0n} False{}: PickOverflow{}
    case PickHoles{1n+k} False{}: PickHoles{k}

def pick_done(state: HoleChoice) -> Bool:
  match state:
    case PickHoles{0n}: True{}
    case _: False{}

def choice_table(+length: Nat, holes: Nat) -> Board.Table<length>:
  Count.expand(~HoleChoice, ~pick_step, ~pick_done, length, PickHoles{holes})

def holes_in(length: Nat, word: Word(length)) -> Nat:
  match length word:
    case 0n WNil{}: 0n
    case 1n+k WCon{False{}, tail}: 1n+holes_in(k, tail)
    case 1n+k WCon{True{}, tail}: holes_in(k, tail)

# Diagonal Pascal coordinates keep picked and unpicked counts natural.
def choices(picked: Nat, spare: Nat) -> Nat:
  match picked spare:
    case 0n _: 1n
    case 1n+k 0n: 1n
    case 1n++k 1n++s: Nat.add(choices(k, 1n+s), choices(1n+k, s))

def suffix_weight(spare: Nat, +picked: Nat) -> Nat:
  match spare:
    case 0n: choices(picked, 0n)
    case 1n++k: Nat.add(choices(picked, 1n+k), suffix_weight(k, 1n+picked))

# Guarantees: the entire Pascal row has weight two raised to the number of free cells.
# Why it matters: summing binomial choices across row groups has a fixed budget.
law codec_binomial_total_exact:
  for +free: Nat
  {suffix_weight(free, 0n) == Nat.pow(2n, free) : Nat}

# Guarantees: any single binomial weight for at most thirteen free cells is at most 1,716.
# Why it matters: each grouped row factor uses only the untouched columns and fits direct wide scaling.
law codec_binomial_catalog_factor_bounded:
  for +picked: Nat
  for +spare: Nat
  for width_ok: {Nat.is_le(Nat.add(picked, spare), 13n) == True{} : Bool}
  {Nat.is_le(choices(picked, spare), 1716n) == True{} : Bool}

# Guarantees: one coefficient at the widest untouched group attains the limit.
# Why it matters: the upper bound is exact across the supported group sizes.
law codec_binomial_catalog_factor_attained:
  {choices(6n, 7n) == 1716n : Nat}

# Guarantees: the reference choice table accepts exactly words with the requested number of holes.
# Why it matters: its counted leaves represent free-cell fillings with their exact hole count.
law codec_binomial_choice_language:
  for +length: Nat
  for +holes: Nat
  for +word: Word(length)
  {Board.accepted(length, choice_table(length, holes), word) == Nat.is_eq(holes_in(length, word), holes) : Bool}

# Guarantees: the Pascal coefficient is the counted number of words with the chosen holes and other cells.
# Why it matters: the coefficient weights distinct fillings rather than bit-processing paths with extra multiplicity.
law codec_binomial_choice_count:
  for +picked: Nat
  for +spare: Nat
  {Board.count(Nat.add(picked, spare), choice_table(Nat.add(picked, spare), picked)) == choices(picked, spare) : Nat}

# Guarantees: the multiplicative step gives exactly the next Pascal coefficient.
# Why it matters: the quotient in the hot generator performs an exact division.
law codec_binomial_step_exact:
  for +picked: Nat
  for +spare: Nat
  {Nat.divmod(Nat.mul(choices(picked, 1n+spare), 1n+spare), 1n+picked) == (choices(1n+picked, spare), 0n) : Nat & Nat}

def weighted_fillings(+left: Nat, +picked: Nat, +spare: Nat, +height: Nat, +modulus: Nat, +holes: Nat,
  prior: +List<P.Term>) -> +List<P.Term>:
  match left spare:
    case 0n s: Con{P.Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choices(picked, s)}, prior}
    case 1n+k 0n: Con{P.Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choices(picked, 0n)}, prior}
    case 1n+k 1n+s:
      weighted_fillings(k, 1n+picked, s, height, modulus, 1n+holes,
        Con{P.Monomial{holes, Nat.mod(Nat.sub(height, holes), modulus), choices(picked, 1n+s)}, prior})

# Guarantees: the binomial generator writes the exact Pascal weights through the requested hole limit.
# Why it matters: it ties the actual monomial list and its order to the free-cell choice count.
law codec_factored_binomial_terms_exact:
  for +left: Nat
  for +picked: Nat
  for +spare: Nat
  for +height: Nat
  for +modulus: Nat
  for +holes: Nat
  for +prior: +List<P.Term>
  for within: {Nat.is_le(left, spare) == True{} : Bool}
  {P.binomial_terms(left, Nat.add(picked, spare), height, modulus, picked, holes, choices(picked, spare), prior) ==
    weighted_fillings(left, picked, spare, height, modulus, holes, prior) : +List<P.Term>}

# Guarantees: the initial writer emits one weighted term for each feasible extra-hole count through the cap.
# Why it matters: the executable column compiler uses this writer after fixing the top cell and forced lower cells.
law codec_factored_written_binomial_terms_exact:
  for +free: Nat
  for +holes: Nat
  for +cap: Nat
  for +height: Nat
  for +modulus: Nat
  for +prior: +List<P.Term>
  {P.write_terms(free, holes, cap, height, modulus, prior) ==
    weighted_fillings(Nat.min(free, Nat.sub(cap, holes)), 0n, free, height, modulus, holes, prior) : +List<P.Term>}
