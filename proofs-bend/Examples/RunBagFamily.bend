import Base
import ../Tetris/BagFamily.bend as Family
import ../Tetris/Game.bend as G
import ../Training/BoardEnvelope.bend as E

def limits() -> E.Limits:
  E.Bounded{6n,2n}

def verdict(verified: Bool) -> IO(Unit):
  match verified:
    case True{}: IO.print("verified shared plan")
    case False{}: IO.die(Unit, 1, "shared plan failed independent replay")

def report(goal: Family.Goal, bags: Nat, boards: +List<G.Board>, result: Maybe<&2,Family.Plan>) -> IO(Unit):
  match result:
    case None{}: IO.print("no shared plan")
    case Some{tree}: verdict(Family.verify(goal, limits(), bags, boards, tree))

def probe(clearing: Family.Clearing, +goal: Family.Goal, +bags: Nat, +boards: +List<G.Board>) -> IO(Unit):
  report(goal, bags, boards, Family.solve(clearing, goal, limits(), bags, boards))

def gap_col(+column: Nat, +gap: Nat, +width: Nat, fill: U32) -> U32:
  Bool.pick(U32, Bool.and(Nat.is_le(gap, column), Nat.is_lt(column, Nat.add(gap, width))), 0, fill)

def choose_column(+column: Nat, +left: Nat, right: Nat, u: U32, v: U32, fill: U32) -> U32:
  Bool.pick(U32, Nat.is_eq(column, left), u, Bool.pick(U32, Nat.is_eq(column, right), v, fill))

def col(+column: Nat, +gap: Nat, +width: Nat, +fill: U32, left: Nat, right: Nat, u: U32, v: U32) -> U32:
  choose_column(column, left, right, u, v, gap_col(column, gap, width, fill))

def sample(+gap: Nat, +width: Nat, +fill: U32, +left: Nat, +right: Nat, +u: U32, +v: U32) -> G.Board:
  G.Board{col(0n,gap,width,fill,left,right,u,v), col(1n,gap,width,fill,left,right,u,v),
    col(2n,gap,width,fill,left,right,u,v), col(3n,gap,width,fill,left,right,u,v),
    col(4n,gap,width,fill,left,right,u,v), col(5n,gap,width,fill,left,right,u,v),
    col(6n,gap,width,fill,left,right,u,v), col(7n,gap,width,fill,left,right,u,v),
    col(8n,gap,width,fill,left,right,u,v), col(9n,gap,width,fill,left,right,u,v)}

def sampled(+gap: Nat, +width: Nat, +fill: U32, +left: Nat, +right: Nat) -> +List<G.Board>:
  [sample(gap,width,fill,left,right,5,5), sample(gap,width,fill,left,right,5,6),
   sample(gap,width,fill,left,right,6,5), sample(gap,width,fill,left,right,6,6)]

def report_separate(boards: +List<G.Board>) -> IO(Unit):
  match boards:
    case Nil{}: IO.pure(Unit, Unit{})
    case Con{board, rest}:
      do IO<Unit>:
        Unit <- probe(Family.Independent{}, Family.Survive{}, 2n, [board])
        report_separate(rest)

def in_gap(+gap: Nat, width: Nat, +column: Nat) -> Bool:
  Bool.and(Nat.is_le(gap, column), Nat.is_lt(column, Nat.add(gap, width)))

def valid_family(+gap: Nat, +width: Nat, +fill: U32, +left: Nat, +right: Nat) -> Bool:
  Bool.and(Bool.and(Nat.is_lt(0n,width), Nat.is_le(Nat.add(gap,width),10n)),
    Bool.and(Bool.and(Nat.is_lt(left,right), Nat.is_lt(right,10n)),
      Bool.and(U32.is_zero(U32.shrn(fill, 6n)), Bool.not(Bool.or(in_gap(gap,width,left),in_gap(gap,width,right))))))

def run_family(separate: Bool, clearing: Family.Clearing, goal: Family.Goal, bags: Nat, gap: Nat, width: Nat,
  fill: U32, left: Nat, right: Nat, valid: Bool) -> IO(Unit):
  match separate valid:
    case True{} True{}: report_separate(sampled(gap,width,fill,left,right))
    case False{} True{}: probe(clearing, goal, bags, sampled(gap,width,fill,left,right))
    case _ False{}: IO.die(Unit, 2, "expected distinct ordered hole columns outside an in-bounds gap and a six-bit fill")

def parameters(separate: Bool, clearing: Family.Clearing, goal: Family.Goal, bags: Nat, gap: Maybe<&2,Nat>, width: Maybe<&2,Nat>,
  fill: Maybe<&2,U32>, left: Maybe<&2,Nat>, right: Maybe<&2,Nat>) -> IO(Unit):
  match gap width fill left right:
    case Some{+g} Some{+w} Some{+f} Some{+l} Some{+r}:
      run_family(separate, clearing, goal, bags, g, w, f, l, r, valid_family(g,w,f,l,r))
    case _ _ _ _ _: IO.die(Unit, 2, "expected numeric family parameters")

def mode(mode: String, gap: String, width: String, fill: String, left: String, right: String) -> IO(Unit):
  match mode:
    case "one": parameters(False{}, Family.Synchronized{}, Family.Survive{}, 1n, Nat.read(gap), Nat.read(width), U32.read(fill), Nat.read(left), Nat.read(right))
    case "merge": parameters(False{}, Family.Synchronized{}, Family.Coalesce{}, 1n, Nat.read(gap), Nat.read(width), U32.read(fill), Nat.read(left), Nat.read(right))
    case "two": parameters(False{}, Family.Synchronized{}, Family.Survive{}, 2n, Nat.read(gap), Nat.read(width), U32.read(fill), Nat.read(left), Nat.read(right))
    case "independent": parameters(False{}, Family.Independent{}, Family.Survive{}, 2n, Nat.read(gap), Nat.read(width), U32.read(fill), Nat.read(left), Nat.read(right))
    case "separate": parameters(True{}, Family.Independent{}, Family.Survive{}, 2n, Nat.read(gap), Nat.read(width), U32.read(fill), Nat.read(left), Nat.read(right))
    case _: IO.die(Unit, 2, "expected one, merge, two, independent or separate")

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"empty", Nil{}}}: probe(Family.Synchronized{}, Family.Survive{}, 1n, [G.empty()])
    case Con{exe, Con{m, Con{g, Con{w, Con{f, Con{l, Con{r, Nil{}}}}}}}}: mode(m,g,w,f,l,r)
    case _: IO.die(Unit, 2, "usage: bag-family empty | (one|merge|two|independent|separate) GAP WIDTH FILL FIRST SECOND")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(args)
