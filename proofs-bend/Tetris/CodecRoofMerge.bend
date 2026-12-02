# Bounded layered count over roof geometry and row observations. Each slot
# carries exact counts by holes and occupied-cell parity.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecPacked.bend as Packed
import ./CodecRoofBandCount.bend as Band
import ./CodecRoofGroups.bend as Groups
import ./CodecRoofFrontier.bend as Frontier
import ./CodecRoofUpper.bend as Upper
import ./CodecRoofWeights.bend as Weights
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

type Key is Data:
  Geometry{tail: Upper.Tail, runs: Frontier.RunState, common: U32, occupied: U32}

def key(cursor: Upper.Cursor) -> Key:
  Upper.Cursor{tail, runs, common, occupied, _, _} = cursor
  Geometry{tail, runs, common, occupied}

def relaxed_key(cursor: Upper.Cursor) -> Key:
  Upper.Cursor{tail, runs, _, _, _, _} = cursor
  Geometry{tail, runs, 0, 255}

def relaxed_step(before: Upper.Cursor,column: U32,ceiling: Bool) -> Key:
  Upper.Cursor{Upper.Tail{_,b,c},runs,_,_,_,_} = before
  Geometry{Upper.Tail{b,c,column},Frontier.mark(runs,ceiling),0,255}

def cursor(key: Key) -> Upper.Cursor:
  Geometry{tail, runs, common, occupied} = key
  Upper.Cursor{tail, runs, common, occupied, 0n, 0n}

def same(left: Key, right: Key) -> Bool:
  Geometry{a, r, common, occupied} = left
  Geometry{b, s, other_common, other_occupied} = right
  Bool.and(tail_same(a,b), Bool.and(U32.is_eq(run_code(r),run_code(s)),
    Bool.and(U32.is_eq(common,other_common), U32.is_eq(occupied,other_occupied))))

def scramble(+value: U32) -> U32:
  U32.mul(U32.xor(value, U32.shrn(value, 16n)), 2246822519)

def hash(key: Key) -> U32:
  Geometry{Upper.Tail{a,b,c}, runs, common, occupied} = key
  +left = U32.or(U32.shrn(a, 12n), U32.or(U32.shrn(b, 4n), U32.shln(c, 4n)))
  +right = U32.or(common, U32.or(U32.shln(occupied, 8n), U32.shln(run_code(runs), 16n)))
  +mix = scramble(U32.xor(scramble(left), right))
  U32.xor(mix, U32.shrn(mix, 16n))

type Slot is Data:
  Open{}
  Used{key: Key, bins: +List<Weights.Bin>, size: Nat}

type Sizes is Data:
  Size{keys: Nat, bins: Nat}

def max_sizes(a: Sizes, b: Sizes) -> Sizes:
  Size{keys, bins} = a
  Size{other_keys, other_bins} = b
  Size{Nat.max(keys, other_keys), Nat.max(bins, other_bins)}

# A layer only adds occupied addresses. Replacing coefficients keeps the address.
type Span is Data:
  NoneUsed{}
  Covered{first: Nat, last: Nat}

def include_slot(+index: Nat, span: Span) -> Span:
  match span:
    case NoneUsed{}: Covered{index, index}
    case Covered{first, last}: Covered{Nat.min(index, first), Nat.max(index, last)}

type Layer is Type:
  Layer{slots: Array<Slot>, sizes: Sizes, span: Span}

type Layout is Data:
  Layout{depth: Nat, slots: Nat, limit: Nat, bin_limit: Nat, mask: U32}

def layout_limited(+depth: Nat, bin_limit: Nat) -> Layout:
  +slots = U32.to_nat(U32.shln(1, depth))
  Layout{depth, slots, Nat.div(Nat.mul(slots, 3n), 4n), bin_limit, U32.from_nat(Nat.sub(slots, 1n))}

def layout(+depth: Nat) -> Layout:
  layout_limited(depth, U32.to_nat(U32.shln(2, depth)))

def fresh(layout: Layout) -> Layer:
  Layout{depth, _, _, _, _} = layout
  Layer{Array.new(Slot, depth, Open{}), Size{0n, 0n}, NoneUsed{}}

def save(fits: Bool, at: U32, slots: Array<Slot>, sizes: Sizes, span: Span, entry: Slot) -> Maybe<&1, Layer>:
  match fits:
    case False{}: None{}
    case True{}: Some{Layer{Array.set(Slot, slots, at, entry), sizes, span}}

def place(slots: Array<Slot>, +at: U32, +used: Nat, +bins: Nat, limit: Nat, bin_limit: Nat, key: Key, +weights: +List<Weights.Bin>, span: Span) -> Maybe<&1, Layer>:
  +size = List.length(&2, Weights.Bin, weights)
  +total = Nat.add(bins, size)
  save(Bool.and(Nat.is_lt(used, limit), Nat.is_le(total, bin_limit)), at, slots, Size{1n+used, total}, include_slot(U32.to_nat(at), span), Used{key, weights, size})

def replace_weights(at: U32, slots: Array<Slot>, used: Nat, bins_elsewhere: Nat, bin_limit: Nat, key: Key, +merged: +List<Weights.Bin>, span: Span) -> Maybe<&1, Layer>:
  +size = List.length(&2, Weights.Bin, merged)
  +total = Nat.add(bins_elsewhere, size)
  save(Nat.is_le(total, bin_limit), at, slots, Size{used, total}, span, Used{key, merged, size})

def CoefficientJoin() -> Type:
  +List<Weights.Bin> -> +List<Weights.Bin> -> +List<Weights.Bin>

# Only equality of the complete geometry key authorizes a coefficient merge.
def try_equal(~join: CoefficientJoin(), equal: Bool, at: U32, slots: Array<Slot>, sizes: Sizes, bin_limit: Nat,
  +previous: +List<Weights.Bin>, former_size: Nat, key: Key, weights: +List<Weights.Bin>, span: Span, next: Layer -> Maybe<&1, Layer>) -> Maybe<&1, Layer>:
  match equal sizes:
    case True{} Size{used, bins}:
      replace_weights(at, slots, used, Nat.sub(bins, former_size), bin_limit, key, join(previous, weights), span)
    case False{} _: next(Layer{slots, sizes, span})

def insert_at(~join: CoefficientJoin(), +at: U32, limit: Nat, bin_limit: Nat, +key: Key, weights: +List<Weights.Bin>, sizes: Sizes,
  prior: Array<Slot> & Slot, span: Span, next: Layer -> Maybe<&1, Layer>) -> Maybe<&1, Layer>:
  match sizes prior:
    case Size{used, bins} Tuple{slots, Open{}}: place(slots, at, used, bins, limit, bin_limit, key, weights, span)
    case _ Tuple{slots, Used{old, previous, old_size}}:
      try_equal(~join, same(key, old), at, slots, sizes, bin_limit, previous, old_size, key, weights, span, next)

def seed_slot(plan: Layout, cursor: Key) -> U32:
  Layout{_, _, _, _, mask} = plan
  U32.and(hash(cursor), mask)

def next_slot(plan: Layout, at: U32) -> U32:
  Layout{_, _, _, _, mask} = plan
  U32.and(U32.add(at, 1), mask)

def insert_with(~join: CoefficientJoin(), left: Nat, +at: U32, +plan: Layout, +key: Key, +weights: +List<Weights.Bin>, layer: Layer) -> Maybe<&1, Layer>:
  match left plan layer:
    case 0n _ _: None{}
    case 1n+k Layout{_, _, limit, bin_limit, _} Layer{slots, sizes, span}:
      insert_at(~join, at, limit, bin_limit, key, weights, sizes, Array.get(Slot, slots, at), span,
        next => insert_with(~join, k, next_slot(plan, at), plan, key, weights, next))

def insert(left: Nat, +at: U32, +plan: Layout, +key: Key, weights: +List<Weights.Bin>, layer: Layer) -> Maybe<&1, Layer>:
  insert_with(~Weights.add,left,at,plan,key,weights,layer)

def offer_with(~join: CoefficientJoin(),
  +plan: Layout, +key: Key, weights: +List<Weights.Bin>, layer: Layer) -> Maybe<&1, Layer>:
  insert_with(~join,128n,seed_slot(plan,key),plan,key,weights,layer)

def offer(+plan: Layout, +key: Key, weights: +List<Weights.Bin>, layer: Layer) -> Maybe<&1, Layer>:
  offer_with(~Weights.add,plan,key,weights,layer)

type Target is Type:
  More{layer: Layer}
  Last{histogram: Array<Digits.Number>}

type Metered is Type:
  Running{remaining: Nat, target: Target}
  Full{remaining: Nat, width: Sizes}
  FuelOut{width: Sizes}

type ScanStep is Data:
  Step{layout: Layout, shapes: +List<Game.Shape>, cap: Nat, border: Frontier.Border}

def placed(remaining: Nat, width: Sizes, next: Maybe<&1, Layer>) -> Metered:
  match next:
    case None{}: Full{remaining, width}
    case Some{layer}: Running{remaining, More{layer}}

def terminal(~add: Digits.Number -> Digits.Number -> Digits.Number, accept: Bool, bins: +List<Weights.Bin>, holes: Nat, odd: Bool, cap: Nat, histogram: Array<Digits.Number>) -> Array<Digits.Number>:
  match accept:
    case False{}: histogram
    case True{}: Weights.emit_with(~add,Weights.shift(bins, holes, odd, cap), histogram)

def offer_shifted(~join: CoefficientJoin(),
  bins: +List<Weights.Bin>, remaining: Nat, plan: Layout, key: Key, layer: Layer) -> Metered:
  match bins:
    case Nil{}: Running{remaining, More{layer}}
    case Con{_, _}:
      Layer{slots, +sizes, span} = layer
      placed(remaining, sizes, offer_with(~join,plan, key, bins, Layer{slots, sizes, span}))

def emit(~join: CoefficientJoin(),
  target: Target, step: ScanStep, key: Key, bins: +List<Weights.Bin>, holes: Nat, odd: Bool, remaining: Nat) -> Metered:
  match target step:
    case More{layer} Step{plan, _, cap, _}:
      offer_shifted(~join,Weights.shift(bins, holes, odd, cap), remaining, plan, key, layer)
    case Last{histogram} Step{_, _, +cap, border}:
      Running{remaining, Last{terminal(~Digits.add,Upper.terminal(cursor(key), cap, border), bins, holes, odd, cap, histogram)}}

def advance(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, step: ScanStep, before: Upper.Cursor, column: U32, +byte: Upper.Byte, bins: +List<Weights.Bin>, remaining: Nat, target: Target) -> Metered:
  Upper.Byte{_, holes, cells} = byte
  emit(~join,target, step, project(Upper.with_column(before, column, byte)), bins, holes, Nat.is_eq(Nat.mod(cells, 2n), 1n), remaining)

def depleted(target: Target) -> Metered:
  match target:
    case More{Layer{_, used, _}}: FuelOut{used}
    case Last{_}: FuelOut{Size{0n, 0n}}

def expand_bytes(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, raws: +List<Upper.Byte>, +step: ScanStep, +before: Upper.Cursor, +column: U32,
  +bins: +List<Weights.Bin>, state: Metered) -> Metered:
  match raws state:
    case Nil{} _: state
    case Con{byte,rest} Running{1n+k,target}:
      expand_bytes(~join,~project, rest,step,before,column,bins,advance(~join,~project, step,before,column,byte,bins,k,target))
    case _ Running{0n,target}: depleted(target)
    case _ _: state

def skip(fits: Bool, remaining: Nat, charge: Nat, target: Target) -> Metered:
  match fits:
    case False{}: depleted(target)
    case True{}: Running{Nat.sub(remaining,charge),target}

def check_choice(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, blocked: Bool, +choice: Groups.Choice, step: ScanStep, before: Upper.Cursor, bins: +List<Weights.Bin>,
  +remaining: Nat, target: Target) -> Metered:
  match blocked choice:
    case False{} Groups.Choice{column,_,raws}: expand_bytes(~join,~project, raws,step,before,column,bins,Running{remaining,target})
    case True{} Groups.Choice{_,+count,_}: skip(Nat.is_le(count,remaining),remaining,count,target)

def expand(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, options: +List<Groups.Choice>, +step: ScanStep, +cursor: Upper.Cursor, +bins: +List<Weights.Bin>, state: Metered) -> Metered:
  match options step state:
    case Con{Groups.Choice{+column, count, raws}, rest} Step{_,shapes,_,_} Running{remaining,target}:
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      expand(~join,~project, rest,step,cursor,bins,check_choice(~join,~project, blocked,Groups.Choice{column,count,raws},step,cursor,bins,remaining,target))
    case _ _ _: state

def from_slot(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, slot: Slot, options: +List<Groups.Choice>, step: ScanStep, state: Metered) -> Metered:
  match slot:
    case Open{}: state
    case Used{stored, bins, _}: expand(~join,~project, options, step, cursor(stored), bins, state)

def traverse_by(~Options: Data,~apply: Slot -> Options -> ScanStep -> Metered -> Metered,
  left: Nat,+at: U32,+options: Options,+step: ScanStep,state: Metered,take: Array<Slot> & Slot) -> Metered:
  match left state:
    case _ Full{_, _}: state
    case _ FuelOut{_}: state
    case 0n _:
      (_,item) = take
      apply(item,options,step,state)
    case 1n+k _:
      (slots,item) = take
      +next = U32.add(at,1)
      traverse_by(~Options,~apply,k,next,options,step,apply(item,options,step,state),Array.get(Slot,slots,next))

def traverse(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key,left: Nat,+at: U32,+options: +List<Groups.Choice>,+step: ScanStep,state: Metered,take: Array<Slot> & Slot) -> Metered:
  traverse_by(~+List<Groups.Choice>,~from_slot(~join,~project),left,at,options,step,state,take)

def scan_span(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, span: Span, options: +List<Groups.Choice>, step: ScanStep, array: Array<Slot>, state: Metered) -> Metered:
  match span:
    case NoneUsed{}: state
    case Covered{+first, last}:
      +at = U32.from_nat(first)
      traverse(~join,~project, Nat.sub(last, first), at, options, step, state, Array.get(Slot, array, at))

def scan_layer(~join: CoefficientJoin(),
  ~project: Upper.Cursor -> Key, plan: Layout, options: +List<Upper.Byte>, shapes: +List<Game.Shape>, cap: Nat, border: Frontier.Border,
  source: Layer, remaining: Nat, target: Target) -> Metered:
  Layer{array, _, span} = source
  scan_span(~join,~project, span, Groups.choices(~Groups.representative, options),
    Step{plan, shapes, cap, border}, array, Running{remaining, target})

def terminal_scaled(accept: Bool,ways: Nat,bins: +List<Weights.Bin>,holes: Nat,odd: Bool,cap: Nat,
  histogram: Array<Digits.Number>) -> Array<Digits.Number>:
  match accept:
    case False{}: histogram
    case True{}: Weights.emit_with(~Digits.add,Weights.shift_scaled(ways,bins,holes,odd,cap),histogram)

def emit_scaled(ways: Nat,target: Target,step: ScanStep,key: Key,bins: +List<Weights.Bin>,holes: Nat,odd: Bool,remaining: Nat) -> Metered:
  match ways target step:
    case 1n _ _: emit(~Weights.add,target,step,key,bins,holes,odd,remaining)
    case _ More{layer} Step{plan,_,cap,_}:
      offer_shifted(~Weights.add,Weights.shift_scaled(ways,bins,holes,odd,cap),remaining,plan,key,layer)
    case _ Last{histogram} Step{_,_,+cap,border}:
      Running{remaining,Last{terminal_scaled(Upper.terminal(cursor(key),cap,border),ways,bins,holes,odd,cap,histogram)}}

def emit_charge(fits: Bool,+ways: Nat,charge: Groups.Charge,step: ScanStep,before: Upper.Cursor,
  column: U32,bins: +List<Weights.Bin>,remaining: Nat,target: Target) -> Metered:
  match fits charge:
    case False{} _: depleted(target)
    case True{} Groups.Charge{ceiling,cost,odd}:
      +key = relaxed_step(before,column,ceiling)
      +next = Nat.sub(remaining,ways)
      emit_scaled(ways,target,step,key,bins,cost,odd,next)

def expand_charges(charges: +List<Groups.Counted>,+step: ScanStep,+before: Upper.Cursor,+column: U32,
  +bins: +List<Weights.Bin>,state: Metered) -> Metered:
  match charges state:
    case Con{Groups.Counted{charge,+ways},rest} Running{+remaining,target}:
      expand_charges(rest,step,before,column,bins,
        emit_charge(Nat.is_le(ways,remaining),ways,charge,step,before,column,bins,remaining,target))
    case _ _: state

def charged_choice(blocked: Bool,choice: Groups.ChargedChoice,step: ScanStep,source: Upper.Cursor,
  bins: +List<Weights.Bin>,+remaining: Nat,target: Target) -> Metered:
  match blocked choice:
    case False{} Groups.ChargedChoice{column,_,charges}:
      expand_charges(charges,step,source,column,bins,Running{remaining,target})
    case True{} Groups.ChargedChoice{_,+total,_}: skip(Nat.is_le(total,remaining),remaining,total,target)

def expand_charged(options: +List<Groups.ChargedChoice>,+step: ScanStep,+source: Upper.Cursor,+bins: +List<Weights.Bin>,state: Metered) -> Metered:
  match options step state:
    case Con{Groups.ChargedChoice{+column,total,charges},rest} Step{_,shapes,_,_} Running{remaining,target}:
      +blocked = Frontier.possible(Upper.with_window(source,column),shapes)
      expand_charged(rest,step,source,bins,charged_choice(blocked,Groups.ChargedChoice{column,total,charges},step,source,bins,remaining,target))
    case _ _ _: state

def charged_slot(slot: Slot,options: +List<Groups.ChargedChoice>,step: ScanStep,state: Metered) -> Metered:
  match slot:
    case Open{}: state
    case Used{stored,bins,_}: expand_charged(options,step,cursor(stored),bins,state)

def scan_charged(plan: Layout,options: +List<Upper.Byte>,shapes: +List<Game.Shape>,cap: Nat,border: Frontier.Border,
  source: Layer,remaining: Nat,target: Target) -> Metered:
  match source:
    case Layer{_,_,NoneUsed{}}: Running{remaining,target}
    case Layer{array,_,Covered{+first,last}}:
      +at = U32.from_nat(first)
      +prepared = Groups.charged_choices(Groups.choices(~Groups.representative,options))
      traverse_by(~+List<Groups.ChargedChoice>,~charged_slot,Nat.sub(last,first),at,prepared,Step{plan,shapes,cap,border},
        Running{remaining,target},Array.get(Slot,array,at))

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
  Closed{terms: +List<Band.Upper>, remaining: Nat, peak: Sizes}
  Cutoff{remaining: Nat, peak: Sizes}

def finish(state: Metered, cap: Nat, +peak: Sizes) -> Spectrum:
  match state:
    case Full{remaining, width}: Cutoff{remaining, max_sizes(peak, width)}
    case FuelOut{width}: Cutoff{0n, max_sizes(peak, width)}
    case Running{remaining, Last{histogram}}:
      Closed{terms(Nat.sub(Upper.spectrum_slots(cap), 1n), 0n, Array.get(Digits.Number, histogram, 0), []), remaining, peak}
    case Running{remaining, _}: Cutoff{remaining, peak}

def continue_step(state: Metered, +peak: Sizes, next: Layer -> Nat -> Sizes -> Spectrum) -> Spectrum:
  match state:
    case Running{remaining, More{Layer{slots, +sizes, span}}}: next(Layer{slots, sizes, span}, remaining, max_sizes(peak, sizes))
    case Full{remaining, width}: Cutoff{remaining, max_sizes(peak, width)}
    case FuelOut{width}: Cutoff{0n, max_sizes(peak, width)}
    case Running{remaining, _}: Cutoff{remaining, peak}

def StageScan() -> Type:
  Layout -> +List<Upper.Byte> -> +List<Game.Shape> -> Nat -> Frontier.Border -> Layer -> Nat -> Target -> Metered

def layers(~scan: StageScan(), schedule: +List<Upper.Stage>, +plan: Layout, +cap: Nat, +border: Frontier.Border, layer: Layer, remaining: Nat, +peak: Sizes) -> Spectrum:
  match schedule:
    case Nil{}: Cutoff{remaining, peak}
    case Con{Upper.Stage{options, shapes}, Nil{}}:
      finish(scan(plan, options, shapes, cap, border, layer, remaining,
        Last{Array.new(Digits.Number, Packed.slot_depth(Upper.spectrum_slots(cap)), Digits.NumberZero{})}), cap, peak)
    case Con{Upper.Stage{options, shapes}, Con{+next, +rest}}:
      continue_step(scan(plan, options, shapes, cap, border, layer, remaining, More{fresh(plan)}), peak,
        another => fuel => width => layers(~scan, Con{next, rest}, plan, cap, border, another, fuel, width))

def plan_depth(plan: Layout) -> Nat:
  Layout{depth, _, _, _, _} = plan
  depth

def seeded_layer(+plan: Layout, +key: Key) -> Layer:
  +first = seed_slot(plan, key)
  +start = U32.to_nat(first)
  table = Array.set(Slot, Array.new(Slot, plan_depth(plan), Open{}), first, Used{key, Weights.seed(), 1n})
  Layer{table, Size{1n, 1n}, Covered{start, start}}

def begin(~scan: StageScan(),~project: Upper.Cursor -> Key, +schedule: +List<+List<Upper.Byte>>, +plan: Layout, cap: Nat, fuel: Nat, compiled: Frontier.Plan) -> Spectrum:
  Frontier.Plan{checks, border} = compiled
  +cursor = project(Upper.initial())
  layers(~scan, Upper.stages(schedule, checks), plan, cap, border, seeded_layer(plan, cursor), fuel, Size{1n, 1n})

type Report is Data:
  Report{result: Upper.Receipt, transitions: Nat, peak: Sizes}

def finish_count(result: Band.Cache & Digits.Number, transitions: Nat, peak: Sizes) -> Report:
  (_, mass) = result
  Report{Upper.Exact{mass}, transitions, peak}

def join_count(spectrum: Spectrum, cache: Band.Cache, +fuel: Nat) -> Report:
  match spectrum:
    case Closed{upper, remaining, peak}: finish_count(Band.sum(upper, cache, Digits.NumberZero{}), Nat.sub(fuel, remaining), peak)
    case Cutoff{remaining, peak}: Report{Upper.Deferred{}, Nat.sub(fuel, remaining), peak}

def query_with(~scan: StageScan(),~project: Upper.Cursor -> Key, cache: Maybe<&1, Band.Cache>, schedule: +List<+List<Upper.Byte>>, plan: Layout, cap: Nat, +fuel: Nat) -> Report:
  match cache:
    case None{}: Report{Upper.Exact{Digits.NumberZero{}}, 0n, Size{0n, 0n}}
    case Some{table}: join_count(begin(~scan,~project, schedule, plan, cap, fuel, Frontier.compile()), table, fuel)

def query(~project: Upper.Cursor -> Key, cache: Maybe<&1, Band.Cache>, schedule: +List<+List<Upper.Byte>>, plan: Layout, cap: Nat, fuel: Nat) -> Report:
  query_with(~scan_layer(~Weights.add,~project),~project,cache,schedule,plan,cap,fuel)

def supported(+catalog_key: Catalog.Key, +prefix: +List<Bool>, +depth: Nat, bins_per_slot: Nat, fuel: Nat, ready: Bool) -> Report:
  match catalog_key ready:
    case Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, +cap} True{}:
      +fixed = Upper.masks(10n, prefix)
      limit = U32.to_nat(U32.shln(U32.from_nat(bins_per_slot), depth))
      plan = layout_limited(depth, limit)
      query(~key, Band.build(catalog_key, 12n, fixed), Upper.columns(fixed), plan, cap, fuel)
    case _ _: Report{Upper.Unsupported{}, 0n, Size{0n, 0n}}

# Two resident tables at most. Bound index depth, coefficient allocation and
# transition work separately. An exhausted allowance returns Deferred.
def count_limited(key: Catalog.Key, +prefix: +List<Bool>, +depth: Nat, +bins_per_slot: Nat, fuel: Nat) -> Report:
  +depth_ok = Bool.and(Nat.is_le(1n, depth), Nat.is_le(depth, 20n))
  +bins_ok = Bool.and(Nat.is_le(1n, bins_per_slot), Nat.is_le(bins_per_slot, 8n))
  supported(key, prefix, depth, bins_per_slot, fuel,
    Bool.and(Nat.is_le(List.length(&2, Bool, prefix), 200n), Bool.and(depth_ok, bins_ok)))

def count(key: Catalog.Key, prefix: +List<Bool>, depth: Nat, fuel: Nat) -> Report:
  count_limited(key, prefix, depth, 2n, fuel)
