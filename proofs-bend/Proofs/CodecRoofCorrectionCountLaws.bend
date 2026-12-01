import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 275. Corrected roof counts through the upper option schedule

# Sum canonical terminal weights along the raw histogram's same branches.
def weighted_leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor) -> Nat:
  Bool.pick(Nat,Upper.terminal(cursor,cap,border),Relaxed.weight(Relaxed.Query{model,cap,border},cursor),0n)

def weighted(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,
  options: +List<Upper.Byte>,+cursor: Upper.Cursor) -> Nat:
  match stages options:
    case Nil{} _: weighted_leaf(model,cap,border,cursor)
    case Con{_,_} Nil{}: 0n
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+head,rest}:
      Nat.add(Raw.branch(Frontier.possible(Upper.window(cursor,head),shapes),
        _ => weighted(model,cap,border,tail,Upper.head_options(tail),Upper.join(cursor,head))),
        weighted(model,cap,border,Con{Upper.Stage{all,shapes},tail},rest,cursor))

def weighted_schedule(+model: Polynomial.Polynomial,+cap: Nat,plan: Frontier.Plan,+fixed: +List<Count.Fixed>) -> Nat:
  match plan:
    case Frontier.Plan{plans,+border}:
      +stages = Upper.stages(Upper.columns(fixed),plans)
      weighted(model,cap,border,stages,Upper.head_options(stages),Upper.initial())

def scheduled_population(+model: Polynomial.Polynomial,+cap: Nat,plan: Frontier.Plan,+fixed: +List<Count.Fixed>) -> +List<Row.Entry>:
  match plan:
    case Frontier.Plan{plans,border}:
      Relaxed.from_stages(Relaxed.Query{model,cap,border},Upper.stages(Upper.columns(fixed),plans))

# Guarantees: the seven-mixed-row population equals the weighted canonical traversal for every compiled column-mask schedule and lower coefficient model.
# Why it matters: both folds count all choices and siblings, with the same geometry gate, rather than only agreeing on an isolated completed word.
law codec_roof_corrected_schedule_exact:
  for +model: Polynomial.Polynomial
  for +cap: Nat
  for +plan: Frontier.Plan
  for +fixed: +List<Count.Fixed>
  {Row.count(7n,0,0,scheduled_population(model,cap,plan,fixed)) ==
    weighted_schedule(model,cap,plan,fixed) : Nat}
