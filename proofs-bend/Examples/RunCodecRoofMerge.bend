import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRowSweepWide.bend as Wide
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofProfile.bend as Profile
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofUpper.bend as Fixture

def check(name: String, want: String, report: Merge.Report) -> IO(Unit):
  Merge.Report{result, _, _} = report
  Check.check(name, Fixture.show(result), want)

def describe(report: Merge.Report) -> IO(Unit):
  Merge.Report{result, transitions, Merge.Size{keys, bins}} = report
  IO.print(String.concat([Fixture.show(result), ",", Nat.show(transitions), ",", Nat.show(keys), ",", Nat.show(bins)]))

def weight(+holes: Nat, amount: Nat) -> +List<Weights.Bin>:
  [Weights.Bin{holes, Digits.single(amount), Digits.NumberZero{}}]

def read_slot(slot: Array<Merge.Slot> & Merge.Slot) -> String:
  (_, at) = slot
  match at:
    case Merge.Used{_, [Weights.Bin{0n, even, odd}, Weights.Bin{1n, more_even, more_odd}], 2n}:
      String.concat([Digits.show(even), ",", Digits.show(odd), ",", Digits.show(more_even), ",", Digits.show(more_odd)])
    case _: "unexpected slot"

def span_text(span: Merge.Span) -> String:
  match span:
    case Merge.NoneUsed{}: "empty"
    case Merge.Covered{first, last}: String.concat([Nat.show(first), ",", Nat.show(last)])

def repeated(+slot: U32, table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.die(Unit, 1, "Repeated geometry exhausted the table")
    case Some{Merge.Layer{slots, Merge.Size{keys, bins}, span}}:
      do IO<Unit>:
        Check.check("merged_weights", read_slot(Array.get(Merge.Slot, slots, slot)), "7,0,0,4")
        Check.check("merged_slots", Nat.show(keys), "1")
        Check.check("merged_bins", Nat.show(bins), "2")
        +address : String = Nat.show(U32.to_nat(slot))
        Check.check("merged_span", span_text(span), String.concat([address, ",", address]))

def occupy(+plan: Merge.Layout, +key: Merge.Key, prior: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match prior:
    case None{}: IO.die(Unit, 1, "Initial geometry exhausted the table")
    case Some{layer}:
      repeated(Merge.seed_slot(plan, key), Merge.offer(plan, key,
        Con{Weights.Bin{0n, Digits.single(4n), Digits.NumberZero{}}, Weights.shift(weight(0n, 4n), 1n, True{}, 1n)}, layer))

def merge_fixture() -> IO(Unit):
  +plan = Merge.layout(2n)
  +key = Merge.key(Upper.initial())
  occupy(plan, key, Merge.offer(plan, key, weight(0n, 3n), Merge.fresh(plan)))

def cutoff(table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.print("bin_budget: deferred")
    case Some{_}: IO.die(Unit, 1, "Coefficient budget was exceeded")

def test_bin_budget(+plan: Merge.Layout, +key: Merge.Key, table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.die(Unit, 1, "Initial bin exhausted the coefficient allowance")
    case Some{layer}: cutoff(Merge.offer(plan, key, weight(1n, 1n), layer))

def bin_fixture() -> IO(Unit):
  +plan = Merge.layout_limited(2n, 1n)
  +key = Merge.key(Upper.initial())
  test_bin_budget(plan, key, Merge.offer(plan, key, weight(0n, 3n), Merge.fresh(plan)))

def collision_observe(table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.die(Unit, 1, "Collision fixture failed to probe")
    case Some{Merge.Layer{_, Merge.Size{keys, _}, span}}:
      do IO<Unit>:
        Check.check("collision_slots", Nat.show(keys), "2")
        Check.check("wrapped_span", span_text(span), "0,3")

def collision_next(second: Merge.Key, prior: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match prior:
    case None{}: IO.die(Unit, 1, "Collision fixture failed to seed")
    case Some{layer}:
      collision_observe(Merge.insert(4n, 3, Merge.layout(2n), second, weight(0n, 4n), layer))

def collision_fixture() -> IO(Unit):
  +plan = Merge.layout(2n)
  +first = Upper.initial()
  second = Merge.key(Upper.with_column(first, 0, Upper.Byte{1, 0n, 1n}))
  collision_next(second, Merge.insert(4n, 3, plan, Merge.key(first), weight(0n, 3n), Merge.fresh(plan)))

def truth(flag: Bool) -> String:
  match flag:
    case True{}: "same"
    case False{}: "different"

def canonical_fixture() -> IO(Unit):
  +before : Upper.Cursor = Upper.Cursor{Upper.Tail{0,0,0}, Frontier.Separated{}, 0, 255, 0n, 0n}
  +a : Upper.Byte = Upper.Byte{129, 6n, 2n}
  +b : Upper.Byte = Upper.Byte{130, 6n, 2n}
  Check.check("distinct_bytes_merge", truth(Merge.same(Merge.key(Upper.with_column(before, Class.representative(Upper.physical(a)), a)),
    Merge.key(Upper.with_column(before, Class.representative(Upper.physical(b)), b)))), "same")

def allowed_bytes(+left: Nat) -> Nat:
  match left:
    case 0n: 0n
    case 1n+k:
      +raw = U32.shln(U32.from_nat(16n+k), 12n)
      +candidate = Profile.filled(Profile.read(raw))
      Check.add_if(Class.agrees(raw, candidate), allowed_bytes(k))

def six_child(bit: Bool) -> Merge.Report:
  +prefix = List.append(&2, Bool, Fixture.front(6n, 89983), [bit])
  Merge.count(Fixture.key(), prefix, 20n, 60000000n)

def when_fit(needs_more: Bool, used: Nat, next: Unit -> Nat) -> Nat:
  match needs_more:
    case False{}: used
    case True{}: next(Unit{})

def width_scan(fuel: Nat, +power: Digits.Number, +capacity: Digits.Number, +used: Nat) -> Nat:
  match fuel:
    case 0n: used
    case 1n+k:
      when_fit(Digits.lt(power,capacity),used,unit => width_scan(k,Digits.add(power,power),capacity,1n+used))

def fixed_width(board_bits: Nat, capacity: Digits.Number) -> Nat:
  width_scan(board_bits,Digits.single(1n),capacity,0n)

def compare_sizes(in_range: Bool, +board_bits: Nat, +structural: Digits.Number, +removed: Digits.Number) -> IO(Unit):
  match in_range:
    case False{}: IO.die(Unit,1,"Exclusion exceeds the structural capacity")
    case True{}:
      +retained = Digits.subtract(structural,removed,0n)
      IO.print(String.concat(["structural=",Digits.show(structural),",excluded=",Digits.show(removed),",retained=",Digits.show(retained),
        ",old_bits=",Nat.show(fixed_width(board_bits,structural)),",new_bits=",Nat.show(fixed_width(board_bits,retained))]))

def record_capacity(+key: Catalog.Key, plan: Maybe<&2, Wide.Codec<key>>, result: Upper.Receipt) -> IO(Unit):
  match plan result:
    case Some{codec} Upper.Exact{+removed}:
      +structural = Wide.capacity(key,codec)
      compare_sizes(Bool.not(Digits.lt(structural,removed)),Catalog.width(key),structural,removed)
    case Some{_} _: IO.pure(Unit,Unit{})
    case None{} _: IO.die(Unit,1,"Invalid structural key")

def record_full(+key: Catalog.Key, +report: Merge.Report) -> IO(Unit):
  Merge.Report{result,_,_} = report
  do IO<Unit>:
    describe(report)
    record_capacity(key,Wide.compile(key),result)

def full() -> IO(Unit):
  +key = Fixture.key()
  record_full(key,Merge.count_limited(key, [], 20n, 8n, 2000000000n))

def measured(name: String, report: Merge.Report) -> IO(Digits.Number):
  match report:
    case Merge.Report{Upper.Exact{+value},transitions,Merge.Size{keys,bins}}:
      do IO<Digits.Number>:
        IO.print(String.concat([name,",",Digits.show(value),",",Nat.show(transitions),",",Nat.show(keys),",",Nat.show(bins)]))
        IO.pure(Digits.Number,value)
    case Merge.Report{result,_,_}: IO.die(Digits.Number,1,String.concat([name,",",Fixture.show(result)]))

def penalties(rows: Nat, +key: Catalog.Key, accumulated: Digits.Number) -> IO(Digits.Number):
  match rows:
    case 0n: IO.pure(Digits.Number,accumulated)
    case 1n++row:
      do IO<Digits.Number>:
        zero : Digits.Number <- measured(String.concat(["empty-",Nat.show(row)]),Bound.count(key,[],Bound.EmptyRow{row},18n,1000000000n))
        full : Digits.Number <- measured(String.concat(["full-",Nat.show(row)]),Bound.count(key,[],Bound.FullRow{row},18n,1000000000n))
        penalties(row,key,Digits.add(accumulated,Digits.add(zero,full)))

def capacity_interval(ok: Bool, +width: Nat, +structural: Digits.Number, +high: Digits.Number, +low: Digits.Number) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit,1,"Exclusion lower bound exceeds the structural capacity")
    case True{}:
      +retained_min = Bound.lower(structural,high)
      +retained_max = Bound.lower(structural,low)
      IO.print(String.concat(["structural=",Digits.show(structural),",excluded_min=",Digits.show(low),",excluded_max=",Digits.show(high),
        ",retained_min=",Digits.show(retained_min),",retained_max=",Digits.show(retained_max),
        ",old_bits=",Nat.show(fixed_width(width,structural)),
        ",new_bits_min=",Nat.show(fixed_width(width,retained_min)),",new_bits_max=",Nat.show(fixed_width(width,retained_max))]))

def report_bounds(+key: Catalog.Key, plan: Maybe<&2,Wide.Codec<key>>, +high: Digits.Number, +low: Digits.Number) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit,1,"Invalid structural key")
    case Some{codec}:
      +capacity = Wide.capacity(key,codec)
      capacity_interval(Bool.not(Digits.lt(capacity,low)),Catalog.width(key),capacity,high,low)

def roof_bound() -> IO(Unit):
  +key = Fixture.key()
  do IO<Unit>:
    +whole : Digits.Number <- measured("whole",Bound.count(key,[],Bound.Any{},18n,1000000000n))
    deductions : Digits.Number <- penalties(8n,key,Digits.NumberZero{})
    report_bounds(key,Wide.compile(key),whole,Bound.lower(whole,deductions))

def exact_report(+key: Catalog.Key, +receipt: Upper.Receipt) -> IO(Unit):
  do IO<Unit>:
    IO.print(String.concat(["exact=",Fixture.show(receipt)]))
    record_capacity(key,Wide.compile(key),receipt)

def roof_exact() -> IO(Unit):
  +key = Fixture.key()
  exact_report(key,Bound.exact(key,[],1000000000n))

def roof_charged() -> IO(Unit):
  +key = Fixture.key()
  exact_report(key,Bound.corrected_charged(key,[],1000000000n))

def compare_charged() -> IO(Unit):
  +key = Fixture.key()
  +nine = Fixture.front(9n,89983)
  +eight = Fixture.front(8n,89983)
  +full = Fixture.front(10n,89983)
  +past_end = List.append(&2,Bool,full,[False{}])
  +missing_last = List.append(&2,Bool,nine,[False{},False{},False{},False{}])
  do IO<Unit>:
    Check.check("charged_fixed",Fixture.show(Bound.corrected_charged(key,full,10n)),"1")
    Check.check("charged_nine",Fixture.show(Bound.corrected_charged(key,nine,1000n)),"323602")
    Check.check("charged_eight",Fixture.show(Bound.corrected_charged(key,eight,60000n)),"45325991820")
    Check.check("charged_zero",Fixture.show(Bound.corrected_charged(key,missing_last,0n)),"0")
    Check.check("charged_short_fuel",Fixture.show(Bound.corrected_charged(key,nine,1n)),"deferred")
    Check.check("charged_long_prefix",Fixture.show(Bound.corrected_charged(key,past_end,0n)),"unsupported")
    Check.check("adaptive_charged_direct",Fixture.show(Bound.exact_charged(key,nine,1000n)),"323602")
    Check.check("adaptive_charged_merge",Fixture.show(Bound.exact_charged(key,eight,60000n)),"45325991820")
    Check.check("adaptive_charged_correction",Fixture.show(Bound.exact_charged(key,Fixture.front(6n,89983),1000000000n)),"12908185896768686282195")
    Check.check("adaptive_charged_zero",Fixture.show(Bound.exact_charged(key,missing_last,0n)),"0")
    Check.check("adaptive_charged_long_prefix",Fixture.show(Bound.exact_charged(key,past_end,0n)),"unsupported")

def compare_adaptive_child(+prefix: +List<Bool>, +bit: Bool) -> IO(Unit):
  +child = List.append(&2,Bool,prefix,[bit])
  Check.check("adaptive_exact_child",Fixture.show(Bound.exact(Fixture.key(),child,60000n)),
    Fixture.show(Upper.count(Fixture.key(),child,60000n)))

def defaults() -> IO(Unit):
  +nine = Fixture.front(9n, 89983)
  +eight = Fixture.front(8n, 89983)
  +missing_last = List.append(&2,Bool,nine,[False{},False{},False{},False{}])
  +past_end = List.append(&2,Bool,Fixture.front(10n,0),[False{}])
  +zero = List.take(&2, Bool, Fixture.flatten(Cells.columns(Fixture.sample(89983))), 181n)
  +one = List.take(&2, Bool, Fixture.flatten(Cells.columns(Fixture.sample(614271))), 181n)
  do IO<Unit>:
    merge_fixture()
    collision_fixture()
    bin_fixture()
    canonical_fixture()
    Check.check("approved_upper_bytes", Nat.show(allowed_bytes(240n)), "240")
    Check.check("capacity_width", Nat.show(fixed_width(3n,Digits.single(4n))), "2")
    Check.check("capacity_round_up", Nat.show(fixed_width(3n,Digits.single(5n))), "3")
    check("bin_limit_guard", "unsupported", Merge.count_limited(Fixture.key(), nine, 4n, 9n, 1000n))
    check("nine", "323602", Merge.count(Fixture.key(), nine, 4n, 1000n))
    check("zero", "155289", Merge.count(Fixture.key(), zero, 4n, 1000n))
    check("one", "168313", Merge.count(Fixture.key(), one, 4n, 1000n))
    check("eight", "45325991820", Merge.count(Fixture.key(), eight, 10n, 60000n))
    check("table_budget", "deferred", Merge.count(Fixture.key(), eight, 3n, 60000n))
    check("transition_budget", "deferred", Merge.count(Fixture.key(), nine, 4n, 200n))
    check("fully_fixed", "1", Merge.count(Fixture.key(), Fixture.front(10n, 89983), 2n, 10n))
    check("relaxed_fixed", "1", Bound.count(Fixture.key(), Fixture.front(10n, 89983), Bound.Any{}, 2n, 10n))
    check("relaxed_empty_top", "0", Bound.count(Fixture.key(), Fixture.front(10n, 89983), Bound.EmptyRow{7n}, 2n, 10n))
    check("relaxed_full_top", "0", Bound.count(Fixture.key(), Fixture.front(10n, 89983), Bound.FullRow{7n}, 2n, 10n))
    check("row_range_guard", "unsupported", Bound.count(Fixture.key(), nine, Bound.FullRow{8n}, 2n, 10n))
    Check.check("overlap_saturates", Digits.show(Bound.lower(Digits.single(10n),Digits.single(12n))), "0")
    Check.check("row_exact_nine", Fixture.show(Bound.corrected(Fixture.key(),nine,1000n)), "323602")
    Check.check("row_exact_eight", Fixture.show(Bound.corrected(Fixture.key(),eight,60000n)), "45325991820")
    Check.check("adaptive_missing_last_options", Fixture.show(Bound.exact(Fixture.key(),missing_last,0n)), "0")
    Check.check("adaptive_oversized_prefix", Fixture.show(Bound.exact(Fixture.key(),past_end,0n)), "unsupported")
    Check.check("adaptive_exact_nine", Fixture.show(Bound.exact(Fixture.key(),nine,240n)), "323602")
    Check.check("adaptive_exact_eight", Fixture.show(Bound.exact(Fixture.key(),eight,60000n)), "45325991820")
    compare_adaptive_child(eight,False{})
    compare_adaptive_child(eight,True{})

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_, Con{"roof-bound", Nil{}}}: roof_bound()
    case Con{_, Con{"roof-exact", Nil{}}}: roof_exact()
    case Con{_, Con{"roof-charged", Nil{}}}: roof_charged()
    case Con{_, Con{"charged-check", Nil{}}}: compare_charged()
    case Con{_, Con{"root-full", Nil{}}}: full()
    case Con{_, Con{"root", Nil{}}}: describe(Merge.count(Fixture.key(), [], 17n, 1000000n))
    case Con{_, Con{"seven", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(7n, 89983), 17n, 15000000n))
    case Con{_, Con{"six", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(6n, 89983), 20n, 85000000n))
    case Con{_, Con{"six-zero", Nil{}}}: describe(six_child(False{}))
    case Con{_, Con{"six-one", Nil{}}}: describe(six_child(True{}))
    case Con{_, Con{"five", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(5n, 89983), 17n, 90000000n))
    case Con{_, Con{"four", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(4n, 89983), 17n, 90000000n))
    case Con{_, Con{"three", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(3n, 89983), 18n, 90000000n))
    case _: defaults()

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => dispatch(args))
