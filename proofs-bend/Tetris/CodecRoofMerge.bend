# Bounded layered count over the roof cursor. Each slot carries the number
# of distinct prefixes that reached that exact cursor at the current depth.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecPacked.bend as Packed
import ./CodecRoofBandCount.bend as Band
import ./CodecRoofFrontier.bend as Frontier
import ./CodecRoofUpper.bend as Upper
import ./CodecRowSweep.bend as Sweep
import ./Game.bend as Game

def run_code(state: Frontier.RunState) -> U32:
  match state:
    case Frontier.Leading{}: 0
    case Frontier.FirstRun{}: 1
    case Frontier.Gap{}: 2
    case Frontier.Separated{}: 3

def tail_same(left: Upper.Tail, right: Upper.Tail) -> Bool:
  Upper.Tail{a,b,c} = left
  Upper.Tail{p,q,r} = right
  Bool.and(U32.is_eq(a,p), Bool.and(U32.is_eq(b,q), U32.is_eq(c,r)))

def same(left: Upper.Cursor, right: Upper.Cursor) -> Bool:
  Upper.Cursor{a, r, common, occupied, holes, cells} = left
  Upper.Cursor{b, s, other_common, other_occupied, other_holes, other_cells} = right
  Bool.and(tail_same(a,b), Bool.and(U32.is_eq(run_code(r),run_code(s)),
    Bool.and(U32.is_eq(common,other_common), Bool.and(U32.is_eq(occupied,other_occupied),
      Bool.and(Nat.is_eq(holes,other_holes), Nat.is_eq(cells,other_cells))))))

def scramble(+value: U32) -> U32:
  U32.mul(U32.xor(value, U32.shrn(value, 16n)), 2246822519)

def hash(cursor: Upper.Cursor) -> U32:
  Upper.Cursor{Upper.Tail{a,b,c}, runs, common, occupied, holes, cells} = cursor
  +left = U32.or(U32.shrn(a, 12n), U32.or(U32.shrn(b, 4n), U32.shln(c, 4n)))
  +right = U32.or(common, U32.or(U32.shln(occupied, 8n), U32.shln(U32.from_nat(holes), 16n)))
  +meta = U32.or(U32.shln(run_code(runs), 23n), U32.shln(U32.from_nat(cells), 25n))
  +mix = scramble(U32.xor(scramble(left), U32.or(right, meta)))
  U32.xor(mix, U32.shrn(mix, 16n))

type Slot is Data:
  Open{}
  Used{cursor: Upper.Cursor, mass: Digits.Number}

type Layer is Type:
  Layer{slots: Array<Slot>, used: Nat}

type Layout is Data:
  Layout{depth: Nat, slots: Nat, limit: Nat, mask: U32}

def layout(+depth: Nat) -> Layout:
  +slots = U32.to_nat(U32.shln(1, depth))
  Layout{depth, slots, Nat.div(Nat.mul(slots, 3n), 4n), U32.from_nat(Nat.sub(slots, 1n))}

def fresh(layout: Layout) -> Layer:
  Layout{depth, _, _, _} = layout
  Layer{Array.new(Slot, depth, Open{}), 0n}

# Geometry chooses where to probe. Only equality of the complete cursor
# authorizes addition to an existing slot.
def combine_at(base: Nat, equal: Bool, old: Slot, cursor: Upper.Cursor, weight: Digits.Number) -> Slot:
  match equal old:
    case True{} Used{_, prior}: Used{cursor, Digits.add_at(base, prior, weight)}
    case _ _: old

def combine(equal: Bool, old: Slot, cursor: Upper.Cursor, weight: Digits.Number) -> Slot:
  combine_at(Digits.radix(), equal, old, cursor, weight)

def room(fits: Bool, at: U32, slots: Array<Slot>, used: Nat, entry: Slot) -> Maybe<&1, Layer>:
  match fits:
    case False{}: None{}
    case True{}: Some{Layer{Array.set(Slot, slots, at, entry), 1n+used}}

def try_equal(equal: Bool, at: U32, slots: Array<Slot>, used: Nat, old: Slot,
  cursor: Upper.Cursor, weight: Digits.Number, next: Layer -> Maybe<&1, Layer>) -> Maybe<&1, Layer>:
  match equal:
    case True{}: Some{Layer{Array.set(Slot, slots, at, combine(True{}, old, cursor, weight)), used}}
    case False{}: next(Layer{slots, used})

def insert_at(+at: U32, +limit: Nat, +cursor: Upper.Cursor, weight: Digits.Number, +used: Nat,
  prior: Array<Slot> & Slot, next: Layer -> Maybe<&1, Layer>) -> Maybe<&1, Layer>:
  match prior:
    case (slots, Open{}): room(Nat.is_lt(used, limit), at, slots, used, Used{cursor, weight})
    case (slots, Used{+old, mass}): try_equal(same(cursor, old), at, slots, used, Used{old, mass}, cursor, weight, next)

def insert(left: Nat, +at: U32, +plan: Layout, +cursor: Upper.Cursor, +weight: Digits.Number, layer: Layer) -> Maybe<&1, Layer>:
  match left plan layer:
    case 0n _ _: None{}
    case 1n+k Layout{depth, count, limit, +mask} Layer{slots, used}:
      insert_at(at, limit, cursor, weight, used, Array.get(Slot, slots, at),
        next => insert(k, U32.and(U32.add(at, 1), mask), plan, cursor, weight, next))

def offer(+plan: Layout, +cursor: Upper.Cursor, weight: Digits.Number, layer: Layer) -> Maybe<&1, Layer>:
  Layout{_, _, _, mask} = plan
  insert(128n, U32.and(hash(cursor), mask), plan, cursor, weight, layer)

def crop(+raw: U32) -> U32:
  +cut = Nat.sub(Game.height(raw), 5n)
  U32.shln(U32.shrn(raw, cut), cut)

def same_band(+raw: U32, +candidate: U32) -> Bool:
  +height = Game.height(raw)
  +cut = Nat.sub(height, 5n)
  Bool.and(Nat.is_eq(height, Game.height(candidate)), U32.is_eq(U32.shrn(raw, cut), U32.shrn(candidate, cut)))

def select_band(valid: Bool, raw: U32, candidate: U32) -> U32:
  match valid:
    case True{}: candidate
    case False{}: raw

def representative(+raw: U32) -> U32:
  +candidate = crop(raw)
  select_band(same_band(raw, candidate), raw, candidate)

type Choice is Data:
  Choice{column: U32, raw: Upper.Byte}

def choices(raw: +List<Upper.Byte>) -> +List<Choice>:
  match raw:
    case Nil{}: []
    case Con{+byte, tail}: Con{Choice{representative(Upper.physical(byte)), byte}, choices(tail)}

type Target is Type:
  More{layer: Layer}
  Last{histogram: Array<Digits.Number>}

type Metered is Type:
  Running{remaining: Nat, target: Target}
  Full{remaining: Nat, width: Nat}
  FuelOut{width: Nat}

type ScanStep is Data:
  Step{layout: Layout, shapes: +List<Game.Shape>, cap: Nat, border: Frontier.Border}

def placed(remaining: Nat, width: Nat, next: Maybe<&1, Layer>) -> Metered:
  match next:
    case None{}: Full{remaining, width}
    case Some{layer}: Running{remaining, More{layer}}

def add_terminal(accept: Bool, index: U32, weight: Digits.Number, histogram: Array<Digits.Number>) -> Array<Digits.Number>:
  match accept:
    case False{}: histogram
    case True{}: Sweep.add_mass(~Digits.Number, ~Digits.add, index, weight, histogram)

def emit(target: Target, step: ScanStep, +cursor: Upper.Cursor, weight: Digits.Number, remaining: Nat) -> Metered:
  match target step:
    case More{Layer{slots, +used}} Step{plan, _, _, _}: placed(remaining, used, offer(plan, cursor, weight, Layer{slots, used}))
    case Last{histogram} Step{_, _, cap, border}:
      Running{remaining, Last{add_terminal(Upper.terminal(cursor, cap, border), Upper.bucket_of(cursor), weight, histogram)}}

def viable(cursor: Upper.Cursor, cap: Nat) -> Bool:
  Upper.Cursor{_, _, _, _, holes, _} = cursor
  Nat.is_le(holes, cap)

def visit(open: Bool, target: Target, +step: ScanStep, cursor: Upper.Cursor, weight: Digits.Number, remaining: Nat) -> Metered:
  match open:
    case False{}: Running{remaining, target}
    case True{}: emit(target, step, cursor, weight, remaining)

def arrive(+step: ScanStep, +before: Upper.Cursor, choice: Choice, weight: Digits.Number, remaining: Nat, target: Target) -> Metered:
  Step{_, shapes, cap, _} = step
  Choice{+column, byte} = choice
  +next = Upper.with_column(before, column, byte)
  visit(Bool.and(viable(next, cap), Bool.not(Frontier.possible(Upper.with_window(before, column), shapes))), target, step, next, weight, remaining)

def depleted(target: Target) -> Metered:
  match target:
    case More{Layer{_, used}}: FuelOut{used}
    case Last{_}: FuelOut{0n}

def expand(options: +List<Choice>, +step: ScanStep, +cursor: Upper.Cursor, +weight: Digits.Number, state: Metered) -> Metered:
  match options state:
    case Nil{} _: state
    case Con{head, rest} Running{1n+k, target}:
      expand(rest, step, cursor, weight, arrive(step, cursor, head, weight, k, target))
    case _ Running{0n, target}: depleted(target)
    case _ _: state

def from_slot(slot: Slot, options: +List<Choice>, step: ScanStep, state: Metered) -> Metered:
  match slot:
    case Open{}: state
    case Used{cursor, mass}: expand(options, step, cursor, mass, state)

def traverse(left: Nat, +at: U32, +options: +List<Choice>, +step: ScanStep, state: Metered, take: Array<Slot> & Slot) -> Metered:
  match left state:
    case _ Full{_, _}: state
    case _ FuelOut{_}: state
    case 0n _:
      (_, item) = take
      from_slot(item, options, step, state)
    case 1n+k _:
      (slots, item) = take
      +next = U32.add(at, 1)
      traverse(k, next, options, step, from_slot(item, options, step, state), Array.get(Slot, slots, next))

def scan_layer(+plan: Layout, options: +List<Upper.Byte>, shapes: +List<Game.Shape>, cap: Nat, border: Frontier.Border,
  source: Layer, remaining: Nat, target: Target) -> Metered:
  Layout{_, slots, _, _} = plan
  Layer{array, _} = source
  traverse(Nat.sub(slots, 1n), 0, choices(options), Step{plan, shapes, cap, border}, Running{remaining, target}, Array.get(Slot, array, 0))

def include(amount: Digits.Number, +index: Nat, more: +List<Band.Upper>) -> +List<Band.Upper>:
  match amount:
    case Digits.NumberZero{}: more
    case _ : Con{Band.Upper{Nat.div(index, 2n), Nat.mod(index, 2n), amount}, more}

def terms(left: Nat, +index: Nat, at: Array<Digits.Number> & Digits.Number, more: +List<Band.Upper>) -> +List<Band.Upper>:
  match left:
    case 0n:
      (_, amount) = at
      include(amount, index, more)
    case 1n+k:
      (array, amount) = at
      terms(k, 1n+index, Array.get(Digits.Number, array, U32.from_nat(1n+index)), include(amount, index, more))

type Spectrum is Data:
  Closed{terms: +List<Band.Upper>, remaining: Nat, peak: Nat}
  Cutoff{remaining: Nat, peak: Nat}

def finish(state: Metered, cap: Nat, +peak: Nat) -> Spectrum:
  match state:
    case Full{remaining, width}: Cutoff{remaining, Nat.max(width, peak)}
    case FuelOut{width}: Cutoff{0n, Nat.max(width, peak)}
    case Running{remaining, Last{histogram}}:
      Closed{terms(Nat.sub(Upper.spectrum_slots(cap), 1n), 0n, Array.get(Digits.Number, histogram, 0), []), remaining, peak}
    case Running{remaining, _}: Cutoff{remaining, peak}

def continue_step(state: Metered, +peak: Nat, next: Layer -> Nat -> Nat -> Spectrum) -> Spectrum:
  match state:
    case Running{remaining, More{Layer{slots, +used}}}: next(Layer{slots, used}, remaining, Nat.max(peak, used))
    case Full{remaining, width}: Cutoff{remaining, Nat.max(width, peak)}
    case FuelOut{width}: Cutoff{0n, Nat.max(width, peak)}
    case Running{remaining, _}: Cutoff{remaining, peak}

def layers(schedule: +List<Upper.Stage>, +plan: Layout, +cap: Nat, +border: Frontier.Border, layer: Layer, remaining: Nat, +peak: Nat) -> Spectrum:
  match schedule:
    case Nil{}: Cutoff{remaining, peak}
    case Con{Upper.Stage{options, shapes}, Nil{}}:
      finish(scan_layer(plan, options, shapes, cap, border, layer, remaining,
        Last{Array.new(Digits.Number, Packed.slot_depth(Upper.spectrum_slots(cap)), Digits.NumberZero{})}), cap, peak)
    case Con{Upper.Stage{options, shapes}, Con{+next, +rest}}:
      continue_step(scan_layer(plan, options, shapes, cap, border, layer, remaining, More{fresh(plan)}), peak,
        another => fuel => width => layers(Con{next, rest}, plan, cap, border, another, fuel, width))

def plan_depth(plan: Layout) -> Nat:
  Layout{depth, _, _, _} = plan
  depth

def seed_slot(plan: Layout, cursor: Upper.Cursor) -> U32:
  Layout{_, _, _, mask} = plan
  U32.and(hash(cursor), mask)

def begin(+schedule: +List<+List<Upper.Byte>>, +plan: Layout, cap: Nat, fuel: Nat, compiled: Frontier.Plan) -> Spectrum:
  Frontier.Plan{checks, border} = compiled
  +cursor = Upper.initial()
  seeded = Array.set(Slot, Array.new(Slot, plan_depth(plan), Open{}), seed_slot(plan, cursor), Used{cursor, Digits.single(1n)})
  layers(Upper.stages(schedule, checks), plan, cap, border, Layer{seeded, 1n}, fuel, 1n)

type Report is Data:
  Report{result: Upper.Receipt, transitions: Nat, peak_states: Nat}

def finish_count(result: Band.Cache & Digits.Number, transitions: Nat, peak: Nat) -> Report:
  (_, mass) = result
  Report{Upper.Exact{mass}, transitions, peak}

def join_count(spectrum: Spectrum, cache: Band.Cache, +fuel: Nat) -> Report:
  match spectrum:
    case Closed{upper, remaining, peak}: finish_count(Band.sum(upper, cache, Digits.NumberZero{}), Nat.sub(fuel, remaining), peak)
    case Cutoff{remaining, peak}: Report{Upper.Deferred{}, Nat.sub(fuel, remaining), peak}

def query(cache: Maybe<&1, Band.Cache>, schedule: +List<+List<Upper.Byte>>, depth: Nat, cap: Nat, +fuel: Nat) -> Report:
  match cache:
    case None{}: Report{Upper.Exact{Digits.NumberZero{}}, 0n, 0n}
    case Some{table}: join_count(begin(schedule, layout(depth), cap, fuel, Frontier.compile()), table, fuel)

def supported(+key: Catalog.Key, +prefix: +List<Bool>, depth: Nat, fuel: Nat, ready: Bool) -> Report:
  match key ready:
    case Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, +cap} True{}:
      +fixed = Upper.masks(10n, prefix)
      query(Band.build(key, 12n, fixed), Upper.columns(fixed), depth, cap, fuel)
    case _ _: Report{Upper.Unsupported{}, 0n, 0n}

# Two resident tables at most. Cap the public index depth independently of
# the caller's transition budget. Exhaustion always produces Deferred.
def count(key: Catalog.Key, +prefix: +List<Bool>, +depth: Nat, fuel: Nat) -> Report:
  supported(key, prefix, depth, fuel, Bool.and(Nat.is_le(List.length(&2, Bool, prefix), 200n),
    Bool.and(Nat.is_le(1n, depth), Nat.is_le(depth, 20n))))
