# Reference spectrum for the height-17, 10x20 roof exclusion. Enumerate only
# the upper bytes. A common lower table supplies their completion counts.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecPacked.bend as Packed
import ./CodecRoof.bend as Roof
import ./CodecRoofBandCount.bend as Band
import ./CodecRoofCount.bend as Count
import ./Game.bend as Game

# Bits arrive column-major, from row 19 downward within each column.
type Masked is Data:
  Masked{fixed: Count.Fixed, rest: +List<Bool>}

def set_bit(filled: Bool, +bit: U32, captured: Masked) -> Masked:
  match filled captured:
    case True{} Masked{Count.Fixed{ones, zeros}, rest}: Masked{Count.Fixed{U32.or(ones, bit), zeros}, rest}
    case False{} Masked{Count.Fixed{ones, zeros}, rest}: Masked{Count.Fixed{ones, U32.or(zeros, bit)}, rest}

def take(rows: Nat, bits: +List<Bool>) -> Masked:
  match rows bits:
    case 0n tail: Masked{Count.Fixed{0, 0}, tail}
    case 1n+k Nil{}: Masked{Count.Fixed{0, 0}, []}
    case 1n++k Con{head, tail}: set_bit(head, U32.shln(1, k), take(k, tail))

def append_mask(taken: Masked, more: +List<Bool> -> +List<Count.Fixed>) -> +List<Count.Fixed>:
  Masked{fixed, rest} = taken
  Con{fixed, more(rest)}

def masks(columns: Nat, bits: +List<Bool>) -> +List<Count.Fixed>:
  match columns:
    case 0n: []
    case 1n+k: append_mask(take(20n, bits), tail => masks(k, tail))

type Byte is Data:
  Byte{bits: U32, holes: Nat, cells: Nat}

def matches(+bits: U32, +required: U32, forbidden: U32) -> Bool:
  Bool.and(U32.is_eq(U32.and(bits, required), required), U32.is_zero(U32.and(bits, forbidden)))

def keep_byte(allowed: Bool, +bits: U32, tail: +List<Byte>) -> +List<Byte>:
  match allowed:
    case False{}: tail
    case True{}:
      +cells = U32.popcount(bits)
      Con{Byte{bits, Nat.sub(Game.height(bits), cells), cells}, tail}

def options(left: Nat, +yes: U32, +no: U32) -> +List<Byte>:
  match left:
    case 0n: []
    case 1n++k:
      # Byte height at least five, corresponding to physical height >=17.
      +bits = U32.from_nat(16n+k)
      keep_byte(matches(bits, yes, no), bits, options(k, yes, no))

def columns(fixed: +List<Count.Fixed>) -> +List<+List<Byte>>:
  match fixed:
    case Nil{}: []
    case Con{Count.Fixed{ones, zeros}, rest}:
      Con{options(240n, U32.shrn(ones, 12n), U32.shrn(zeros, 12n)), columns(rest)}

# Bound the number of full upper assignments using division. Search fuel
# never overflows on a wide-open prefix. A zero-choice column still gives
# an exact empty domain even when another column has many choices.
def nonempty(options: +List<Byte>) -> Bool:
  match options:
    case Nil{}: False{}
    case Con{_, _}: True{}

def within(options: +List<+List<Byte>>, fuel: Nat) -> Bool:
  match options:
    case Nil{}: Nat.is_lt(0n, fuel)
    case Con{head, rest}: within(rest, Nat.div(fuel, List.length(&2, Byte, head)))

# The cursor retains the reverse list of upper bytes and upper row coverage.
# Each counter bucket stores one exact (upper holes, cell parity) frequency.
type Cursor is Data:
  Cursor{bytes: +List<U32>, common: U32, occupied: U32, holes: Nat, cells: Nat}

def join(+cursor: Cursor, byte: Byte) -> Cursor:
  Cursor{bytes, common, occupied, holes, cells} = cursor
  Byte{+bits, more_holes, more_cells} = byte
  Cursor{Con{U32.shln(bits, 12n), bytes}, U32.and(common, bits), U32.or(occupied, bits),
    Nat.add(holes, more_holes), Nat.add(cells, more_cells)}

def upper_board(reversed: +List<U32>) -> Game.Board:
  match reversed:
    case Con{j, Con{i, Con{h, Con{g, Con{f, Con{e, Con{d, Con{c, Con{b, Con{a, Nil{}}}}}}}}}}}:
      Game.Board{a,b,c,d,e,f,g,h,i,j}
    case _: Game.empty()

def bucket(+holes: Nat, cells: Nat) -> Nat:
  Nat.add(Nat.mul(holes, 2n), Nat.mod(cells, 2n))

def revise(+slot: U32, read: Array<Nat> & Nat) -> Array<Nat>:
  (counts, value) = read
  Array.set(Nat, counts, slot, 1n+value)

def add_if(ok: Bool, +slot: U32, counts: Array<Nat>) -> Array<Nat>:
  match ok:
    case False{}: counts
    case True{}: revise(slot, Array.get(Nat, counts, slot))

def complete(cursor: Cursor, cap: Nat, counts: Array<Nat>) -> Array<Nat>:
  Cursor{bytes, common, occupied, +holes, cells} = cursor
  +rows = Bool.and(U32.is_zero(common), U32.is_eq(occupied, 255))
  +accept = Bool.and(rows, Bool.and(Nat.is_le(holes, cap), Roof.excluded(upper_board(bytes))))
  add_if(accept, U32.from_nat(bucket(holes, cells)), counts)

def head_options(schedule: +List<+List<Byte>>) -> +List<Byte>:
  match schedule:
    case Nil{}: []
    case Con{head, _}: head

def count_words(+schedule: +List<+List<Byte>>, options: +List<Byte>, +cursor: Cursor, +cap: Nat, counts: Array<Nat>) -> Array<Nat>:
  match schedule options:
    case Nil{} _: complete(cursor, cap, counts)
    case Con{_, _} Nil{}: counts
    case Con{+all, +tail} Con{head, rest}:
      after = count_words(tail, head_options(tail), join(cursor, head), cap, counts)
      count_words(Con{all, tail}, rest, cursor, cap, after)

def include_term(amount: Nat, +slot: Nat, more: +List<Band.Upper>) -> +List<Band.Upper>:
  match amount:
    case 0n: more
    case 1n+k: Con{Band.Upper{Nat.div(slot, 2n), Nat.mod(slot, 2n), Digits.from_nat(1n+k)}, more}

def terms(left: Nat, +slot: Nat, at: Array<Nat> & Nat, more: +List<Band.Upper>) -> +List<Band.Upper>:
  match left:
    case 0n:
      (_, amount) = at
      include_term(amount, slot, more)
    case 1n+k:
      (counts, amount) = at
      terms(k, 1n+slot, Array.get(Nat, counts, U32.from_nat(1n+slot)), include_term(amount, slot, more))

def spectrum(+schedule: +List<+List<Byte>>, +cap: Nat) -> +List<Band.Upper>:
  +bound = Nat.mul(2n, 1n+Nat.min(70n, cap))
  counts = count_words(schedule, head_options(schedule), Cursor{[], 255, 0, 0n, 0n}, cap, Array.new(Nat, Packed.slot_depth(bound), 0n))
  terms(Nat.sub(bound, 1n), 0n, Array.get(Nat, counts, 0), [])

type Receipt is Data:
  Exact{mass: Digits.Number}
  Deferred{}
  Unsupported{}

def tally(result: Band.Cache & Digits.Number) -> Receipt:
  (_, mass) = result
  Exact{mass}

def count_cached(cache: Maybe<&1, Band.Cache>, cap: Nat, schedule: +List<+List<Byte>>) -> Receipt:
  match cache:
    case None{}: Exact{Digits.NumberZero{}}
    case Some{plan}: tally(Band.sum(spectrum(schedule, cap), plan, Digits.NumberZero{}))

def limited(+key: Catalog.Key, +fixed: +List<Count.Fixed>, cap: Nat, options: +List<+List<Byte>>, legal: Bool, fits: Bool) -> Receipt:
  match legal fits:
    case False{} _: Exact{Digits.NumberZero{}}
    case True{} False{}: Deferred{}
    case True{} True{}: count_cached(Band.build(key, 12n, fixed), cap, options)

def bounded(key: Catalog.Key, fixed: +List<Count.Fixed>, cap: Nat, +options: +List<+List<Byte>>, fuel: Nat) -> Receipt:
  limited(key, fixed, cap, options, List.all(&2, +List<Byte>, nonempty, options), within(options, fuel))

def count_domain(+key: Catalog.Key, +prefix: +List<Bool>, fuel: Nat, +supported: Bool) -> Receipt:
  match key supported:
    case Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, +cap} True{}:
      +fixed = masks(10n, prefix)
      bounded(key, fixed, cap, columns(fixed), fuel)
    case _ _: Unsupported{}

def count(+key: Catalog.Key, +prefix: +List<Bool>, fuel: Nat) -> Receipt:
  count_domain(key, prefix, fuel, Nat.is_le(List.length(&2, Bool, prefix), 200n))
