# Reference spectrum for the height-17, 10x20 roof exclusion. Enumerate only
# the upper bytes. A common lower table supplies their completion counts.
import Base
import ./Cells.bend as Cells
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecPacked.bend as Packed
import ./CodecRoofFrontier.bend as Frontier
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

def codes(word: +List<Byte>) -> +List<U32>:
  match word:
    case Nil{}: []
    case Con{Byte{bits,_,_},rest}: Con{bits,codes(rest)}

# Observations shared by the native option bound and scheduler proofs.
def byte_cost(byte: Byte) -> Nat:
  Byte{_,holes,_} = byte
  holes

def bytes_bounded(choices: +List<Byte>) -> Bool:
  match choices:
    case Nil{}: True{}
    case Con{head,tail}: Bool.and(Nat.is_le(byte_cost(head),7n),bytes_bounded(tail))

def matches(+bits: U32, +required: U32, forbidden: U32) -> Bool:
  Bool.and(U32.is_eq(U32.and(bits, required), required), U32.is_zero(U32.and(bits, forbidden)))

def byte_range(+bits: U32) -> Bool:
  +code = U32.to_nat(bits)
  Bool.and(Nat.is_le(16n,code),Nat.is_lt(code,256n))

def tall_bytes(layout: +List<U32>) -> Bool:
  match layout:
    case Nil{}: True{}
    case Con{bits,rest}: Bool.and(byte_range(bits),tall_bytes(rest))

def fits_masks(+cut: Nat,fixed: +List<Count.Fixed>,upper: +List<U32>) -> Bool:
  match fixed upper:
    case Nil{} Nil{}: True{}
    case Con{Count.Fixed{ones,zeros},rest} Con{bits,tail}:
      Bool.and(matches(bits,U32.shrn(ones,cut),U32.shrn(zeros,cut)),fits_masks(cut,rest,tail))
    case _ _: False{}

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

# After processing a window only its last three columns can appear again.
type Tail is Data:
  Tail{a: U32, b: U32, c: U32}

type Cursor is Data:
  Cursor{tail: Tail, runs: Frontier.RunState, common: U32, occupied: U32, holes: Nat, cells: Nat}

def physical(byte: Byte) -> U32:
  Byte{bits, _, _} = byte
  U32.shln(bits, 12n)

def shifted_layout(+low: Nat,columns: +List<U32>) -> +List<U32>:
  match columns:
    case Nil{}: []
    case Con{head,rest}: Con{U32.shrn(head,low),shifted_layout(low,rest)}

def physical_layout(layout: +List<U32>) -> +List<U32>:
  match layout:
    case Nil{}: []
    case Con{bits,tail}: Con{U32.shln(bits,12n),physical_layout(tail)}

def with_window(cursor: Cursor, column: U32) -> Game.Window4:
  Cursor{Tail{a,b,c}, _, _, _, _, _} = cursor
  Game.Window4{a,b,c,column}

def window(cursor: Cursor, byte: Byte) -> Game.Window4:
  with_window(cursor, physical(byte))

def with_column(cursor: Cursor, representative: U32, byte: Byte) -> Cursor:
  Cursor{Tail{_,b,c}, runs, common, occupied, holes, cells} = cursor
  Byte{+bits, more_holes, more_cells} = byte
  Cursor{Tail{b,c,representative}, Frontier.mark(runs, Cells.cell(U32.shln(bits, 12n), 19n)), U32.and(common, bits), U32.or(occupied, bits),
    Nat.add(holes, more_holes), Nat.mod(Nat.add(cells, more_cells), 2n)}

def join(cursor: Cursor, +byte: Byte) -> Cursor:
  with_column(cursor, physical(byte), byte)

def at_wall(tail: Tail, border: Frontier.Border) -> Bool:
  Tail{a,b,c} = tail
  Frontier.wall(Game.Window4{0,a,b,c}, border)

def bucket(+holes: Nat, cells: Nat) -> Nat:
  Nat.add(Nat.mul(holes, 2n), Nat.mod(cells, 2n))

def revise(+slot: U32, read: Array<Nat> & Nat) -> Array<Nat>:
  (counts, value) = read
  Array.set(Nat, counts, slot, 1n+value)

def add_if(ok: Bool, +slot: U32, counts: Array<Nat>) -> Array<Nat>:
  match ok:
    case False{}: counts
    case True{}: revise(slot, Array.get(Nat, counts, slot))

def terminal(cursor: Cursor, cap: Nat, border: Frontier.Border) -> Bool:
  Cursor{tail, runs, common, occupied, holes, _} = cursor
  +rows = Bool.and(U32.is_zero(common), U32.is_eq(occupied, 255))
  Bool.and(rows, Bool.and(Nat.is_le(holes, cap), Bool.and(Frontier.separated(runs), Bool.not(at_wall(tail, border)))))

def bucket_of(cursor: Cursor) -> U32:
  Cursor{_, _, _, _, holes, cells} = cursor
  U32.from_nat(bucket(holes, cells))

def complete(+cursor: Cursor, cap: Nat, border: Frontier.Border, counts: Array<Nat>) -> Array<Nat>:
  add_if(terminal(cursor, cap, border), bucket_of(cursor), counts)

type Stage is Data:
  Stage{options: +List<Byte>, shapes: +List<Game.Shape>}

def stages(schedule: +List<+List<Byte>>, plans: +List<+List<Game.Shape>>) -> +List<Stage>:
  match schedule plans:
    case Con{options, rest} Con{shapes, later}: Con{Stage{options, shapes}, stages(rest, later)}
    case _ _: []

def head_options(schedule: +List<Stage>) -> +List<Byte>:
  match schedule:
    case Nil{}: []
    case Con{Stage{options, _}, _}: options

def continue_if(blocked: Bool, counts: Array<Nat>, descend: Array<Nat> -> Array<Nat>) -> Array<Nat>:
  match blocked:
    case True{}: counts
    case False{}: descend(counts)

def count_words(+schedule: +List<Stage>, options: +List<Byte>, +cursor: Cursor, +cap: Nat, +border: Frontier.Border, counts: Array<Nat>) -> Array<Nat>:
  match schedule options:
    case Nil{} _: complete(cursor, cap, border, counts)
    case Con{_, _} Nil{}: counts
    case Con{Stage{+all,+shapes}, +tail} Con{+head, rest}:
      after = continue_if(Frontier.possible(window(cursor, head), shapes), counts,
        table => count_words(tail, head_options(tail), join(cursor, head), cap, border, table))
      count_words(Con{Stage{all, shapes}, tail}, rest, cursor, cap, border, after)

def labeled_term(amount: Digits.Number, label: Nat & Nat, more: +List<Band.Upper>) -> +List<Band.Upper>:
  (holes, odd) = label
  Con{Band.Upper{holes, odd, amount}, more}

def include_term(~lift: Nat -> Nat -> Digits.Number, +base: Nat, amount: Nat, +slot: Nat, more: +List<Band.Upper>) -> +List<Band.Upper>:
  match amount:
    case 0n: more
    case 1n+k: labeled_term(lift(base,1n+k), Nat.divmod(slot, 2n), more)

def terms_with(~lift: Nat -> Nat -> Digits.Number, +base: Nat, left: Nat, +slot: Nat, at: Array<Nat> & Nat, more: +List<Band.Upper>) -> +List<Band.Upper>:
  match left:
    case 0n:
      (_, amount) = at
      include_term(~lift,base, amount, slot, more)
    case 1n+k:
      (counts, amount) = at
      terms_with(~lift,base, k, 1n+slot, Array.get(Nat, counts, U32.from_nat(1n+slot)), include_term(~lift,base, amount, slot, more))

def spectrum_slots(cap: Nat) -> Nat:
  Nat.mul(2n, 1n+Nat.min(70n, cap))

def initial() -> Cursor:
  Cursor{Tail{0,0,0}, Frontier.Leading{}, 255, 0, 0n, 0n}

# Keep the radix explicit through readout so histogram proofs can use a symbolic base.
def frontier_spectrum(+base: Nat, schedule: +List<+List<Byte>>, +cap: Nat, plan: Frontier.Plan) -> +List<Band.Upper>:
  Frontier.Plan{layers, border} = plan
  +steps = stages(schedule, layers)
  +bound = spectrum_slots(cap)
  counts = count_words(steps, head_options(steps), initial(), cap, border, Array.new(Nat, Packed.slot_depth(bound), 0n))
  terms_with(~Digits.from_nat_at,base,Nat.sub(bound, 1n), 0n, Array.get(Nat, counts, 0), [])

def spectrum(base: Nat, schedule: +List<+List<Byte>>, cap: Nat) -> +List<Band.Upper>:
  frontier_spectrum(base,schedule, cap, Frontier.compile())

type Receipt is Data:
  Exact{mass: Digits.Number}
  Deferred{}
  Unsupported{}

def tally(result: Band.Cache & Digits.Number) -> Receipt:
  (_, mass) = result
  Exact{mass}

def count_cached(base: Nat, cache: Maybe<&1, Band.Cache>, cap: Nat, schedule: +List<+List<Byte>>) -> Receipt:
  match cache:
    case None{}: Exact{Digits.NumberZero{}}
    case Some{plan}: tally(Band.sum(spectrum(base,schedule, cap), plan, Digits.NumberZero{}))

def limited(+key: Catalog.Key, +fixed: +List<Count.Fixed>, cap: Nat, options: +List<+List<Byte>>, legal: Bool, fits: Bool) -> Receipt:
  match legal fits:
    case False{} _: Exact{Digits.NumberZero{}}
    case True{} False{}: Deferred{}
    case True{} True{}: count_cached(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Band.build(key, 12n, fixed), cap, options)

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
