import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofClass.bend as Class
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

def repeated(slot: U32, table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.die(Unit, 1, "Repeated geometry exhausted the table")
    case Some{Merge.Layer{slots, Merge.Size{keys, bins}}}:
      do IO<Unit>:
        Check.check("merged_weights", read_slot(Array.get(Merge.Slot, slots, slot)), "7,0,0,4")
        Check.check("merged_slots", Nat.show(keys), "1")
        Check.check("merged_bins", Nat.show(bins), "2")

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
    case Some{Merge.Layer{_, Merge.Size{keys, _}}}: Check.check("collision_slots", Nat.show(keys), "2")

def collision_next(second: Merge.Key, prior: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match prior:
    case None{}: IO.die(Unit, 1, "Collision fixture failed to seed")
    case Some{layer}:
      collision_observe(Merge.insert(4n, 0, Merge.layout(2n), second, weight(0n, 4n), layer))

def collision_fixture() -> IO(Unit):
  +plan = Merge.layout(2n)
  +first = Upper.initial()
  second = Merge.key(Upper.with_column(first, 0, Upper.Byte{1, 0n, 1n}))
  collision_next(second, Merge.insert(4n, 0, plan, Merge.key(first), weight(0n, 3n), Merge.fresh(plan)))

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

def defaults() -> IO(Unit):
  +nine = Fixture.front(9n, 89983)
  +eight = Fixture.front(8n, 89983)
  +zero = List.take(&2, Bool, Fixture.flatten(Cells.columns(Fixture.sample(89983))), 181n)
  +one = List.take(&2, Bool, Fixture.flatten(Cells.columns(Fixture.sample(614271))), 181n)
  do IO<Unit>:
    merge_fixture()
    collision_fixture()
    bin_fixture()
    canonical_fixture()
    Check.check("approved_upper_bytes", Nat.show(allowed_bytes(240n)), "240")
    check("nine", "323602", Merge.count(Fixture.key(), nine, 4n, 1000n))
    check("zero", "155289", Merge.count(Fixture.key(), zero, 4n, 1000n))
    check("one", "168313", Merge.count(Fixture.key(), one, 4n, 1000n))
    check("eight", "45325991820", Merge.count(Fixture.key(), eight, 10n, 60000n))
    check("table_budget", "deferred", Merge.count(Fixture.key(), eight, 3n, 60000n))
    check("transition_budget", "deferred", Merge.count(Fixture.key(), nine, 4n, 200n))
    check("fully_fixed", "1", Merge.count(Fixture.key(), Fixture.front(10n, 89983), 2n, 10n))

def six_child(bit: Bool) -> Merge.Report:
  +prefix = List.append(&2, Bool, Fixture.front(6n, 89983), [bit])
  Merge.count(Fixture.key(), prefix, 20n, 60000000n)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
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
