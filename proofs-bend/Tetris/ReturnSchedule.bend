# Opening placements are independent until the ordered join. A later
# placement starts with the fuel it would have after all earlier misses.
import Base
import ./Game.bend as G
import ./ReturnSearch.bend as S
import ./ReturnDiagnostics.bend as D

type Job is Data:
  Job{fuel: Nat, placement: S.Placement}

type Plan is Data:
  Immediate{answer: S.Answer}
  Ranked{position: D.Position, jobs: +List<Job>}

def jobs(fuel: Nat, choices: +List<S.Placement>) -> +List<Job>:
  match fuel choices:
    case 2n+ +after Con{placement, tail}: Con{Job{2n+after, placement}, jobs(after, tail)}
    case _ _: []

def plan_turn(+fuel: Nat, beam: Nat, piece: G.Piece, turn: G.Turn) -> Plan:
  G.Turn{board, +bag, actual} = turn
  Ranked{D.Pos{S.placement_cap(), bag}, jobs(fuel, S.draw_choices(fuel, beam, G.Turn{board, bag, actual}, piece, S.placement_cap()))}

def draw_plan(fuel: Nat, beam: Nat, piece: G.Piece, draw: Maybe<&2, G.Turn>) -> Plan:
  match draw:
    case None{}: Immediate{S.Edge{S.dummy()}}
    case Some{turn}: plan_turn(fuel, beam, piece, turn)

def plan(fuel: Nat, beam: Nat, +piece: G.Piece, state: G.State) -> Plan:
  match fuel:
    case 2n+budget: draw_plan(budget, beam, piece, G.draw(state, piece))
    case _: Immediate{S.Missing{}}

def seed(position: D.Position, job: Job) -> D.Machine:
  Job{fuel, placement} = job
  D.Eval{fuel, S.Moves{[placement], S.placement_cap()}, position, False{}, []}

def ordered(reports: +List<Maybe<&2, S.Answer>>) -> Maybe<&2, S.Answer>:
  match reports:
    case Nil{}: Some{S.Missing{}}
    case Con{None{}, rest}: None{}
    case Con{Some{S.Edge{edge}}, rest}: Some{S.Edge{edge}}
    case Con{Some{answer}, rest}: ordered(rest)

def open_tasks(reports: +List<Maybe<&2, S.Answer>>) -> Nat:
  match reports:
    case Nil{}: 0n
    case Con{None{}, rest}: 1n+open_tasks(rest)
    case Con{Some{answer}, rest}: open_tasks(rest)

def primary(active: Nat) -> Nat:
  match active:
    case 0n: 0n
    case 1n: 32768n
    case 2n+more: 16384n

def secondary(active: Nat) -> Nat:
  match active:
    case 0n: 0n
    case 1n: 0n
    case 2n+more: Nat.div(16384n, 1n+more)

def first_answer(first: S.Answer, rest: S.Answer) -> S.Answer:
  match first:
    case S.Edge{edge}: S.Edge{edge}
    case _: rest

def reference(beam: Nat, job: Job) -> S.Answer:
  Job{fuel, placement} = job
  S.solve(fuel, beam, S.Moves{[placement], S.placement_cap()})

def reference_list(+beam: Nat, work: +List<Job>) -> +List<S.Answer>:
  match work:
    case Nil{}: []
    case Con{job, rest}: Con{reference(beam, job), reference_list(beam, rest)}

def resolve(answers: +List<S.Answer>) -> S.Answer:
  match answers:
    case Nil{}: S.Missing{}
    case Con{head, rest}: first_answer(head, resolve(rest))

def reference_plan(beam: Nat, opening: Plan) -> S.Answer:
  match opening:
    case Immediate{answer}: answer
    case Ranked{position, tasks}: resolve(reference_list(beam, tasks))
