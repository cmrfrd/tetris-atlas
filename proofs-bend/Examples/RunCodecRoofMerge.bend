import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofUpper.bend as Fixture

def check(name: String, want: String, report: Merge.Report) -> IO(Unit):
  Merge.Report{result, _, _} = report
  Check.check(name, Fixture.show(result), want)

def describe(report: Merge.Report) -> IO(Unit):
  Merge.Report{result, transitions, peak} = report
  IO.print(String.concat([Fixture.show(result), ",", Nat.show(transitions), ",", Nat.show(peak)]))

def read_slot(slot: Array<Merge.Slot> & Merge.Slot) -> String:
  (_, at) = slot
  match at:
    case Merge.Used{_, mass}: Digits.show(mass)
    case Merge.Open{}: "empty"

def repeated(slot: U32, table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.die(Unit, 1, "Repeated cursor exhausted the table")
    case Some{Merge.Layer{slots, used}}:
      do IO<Unit>:
        Check.check("merged_mass", read_slot(Array.get(Merge.Slot, slots, slot)), "7")
        Check.check("merged_slots", Nat.show(used), "1")

def occupy(+plan: Merge.Layout, +cursor: Upper.Cursor, prior: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match prior:
    case None{}: IO.die(Unit, 1, "Initial cursor exhausted the table")
    case Some{layer}:
      repeated(Merge.seed_slot(plan, cursor), Merge.offer(plan, cursor, Digits.single(4n), layer))

def merge_fixture() -> IO(Unit):
  +plan = Merge.layout(2n)
  +cursor = Upper.initial()
  occupy(plan, cursor, Merge.offer(plan, cursor, Digits.single(3n), Merge.fresh(plan)))

def collision_observe(table: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match table:
    case None{}: IO.die(Unit, 1, "Collision fixture failed to probe")
    case Some{Merge.Layer{_, used}}: Check.check("collision_slots", Nat.show(used), "2")

def collision_next(second: Upper.Cursor, prior: Maybe<&1, Merge.Layer>) -> IO(Unit):
  match prior:
    case None{}: IO.die(Unit, 1, "Collision fixture failed to seed")
    case Some{layer}:
      collision_observe(Merge.insert(4n, 0, Merge.layout(2n), second, Digits.single(4n), layer))

def collision_fixture() -> IO(Unit):
  +plan = Merge.layout(2n)
  +first = Upper.initial()
  second = Upper.with_column(first, 0, Upper.Byte{1, 0n, 1n})
  collision_next(second, Merge.insert(4n, 0, plan, first, Digits.single(3n), Merge.fresh(plan)))

def truth(flag: Bool) -> String:
  match flag:
    case True{}: "same"
    case False{}: "different"

def canonical_fixture() -> IO(Unit):
  +before : Upper.Cursor = Upper.Cursor{Upper.Tail{0,0,0}, Frontier.Separated{}, 0, 255, 0n, 0n}
  +a : Upper.Byte = Upper.Byte{129, 6n, 2n}
  +b : Upper.Byte = Upper.Byte{130, 6n, 2n}
  Check.check("distinct_bytes_merge", truth(Merge.same(Upper.with_column(before, Merge.representative(Upper.physical(a)), a),
    Upper.with_column(before, Merge.representative(Upper.physical(b)), b))), "same")

def defaults() -> IO(Unit):
  +nine = Fixture.front(9n, 89983)
  +eight = Fixture.front(8n, 89983)
  +zero = List.take(&2, Bool, Fixture.flatten(Cells.columns(Fixture.sample(89983))), 181n)
  +one = List.take(&2, Bool, Fixture.flatten(Cells.columns(Fixture.sample(614271))), 181n)
  do IO<Unit>:
    merge_fixture()
    collision_fixture()
    canonical_fixture()
    check("nine", "323602", Merge.count(Fixture.key(), nine, 4n, 1000n))
    check("zero", "155289", Merge.count(Fixture.key(), zero, 4n, 1000n))
    check("one", "168313", Merge.count(Fixture.key(), one, 4n, 1000n))
    check("eight", "45325991820", Merge.count(Fixture.key(), eight, 10n, 60000n))
    check("table_budget", "deferred", Merge.count(Fixture.key(), eight, 3n, 60000n))
    check("transition_budget", "deferred", Merge.count(Fixture.key(), nine, 4n, 200n))
    check("fully_fixed", "1", Merge.count(Fixture.key(), Fixture.front(10n, 89983), 2n, 10n))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_, Con{"root", Nil{}}}: describe(Merge.count(Fixture.key(), [], 17n, 1000000n))
    case Con{_, Con{"seven", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(7n, 89983), 17n, 15000000n))
    case Con{_, Con{"six", Nil{}}}: describe(Merge.count(Fixture.key(), Fixture.front(6n, 89983), 20n, 30000000n))
    case _ : defaults()

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => dispatch(args))
