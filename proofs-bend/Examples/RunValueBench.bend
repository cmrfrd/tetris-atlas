# Fixed forward workload. Partitions and the checksum reduction are shared across backends.
import Base
import ../Training/Actor.bend as Actor
import ../Training/Model.bend as Model
import ../Training/Train.bend as Train
import ./ValueFixtures.bend as Fixtures

def digest(forward: Model.Forward, sum: F32, next: Model.Model -> Array<F32> -> F32 -> F32) -> F32:
  Model.Forward{model,buffer,logit,active} = forward
  next(model,buffer,F32.add(sum,Model.sigmoid(logit)))

def sweep(turns: +List<Train.Sample>, model: Model.Model, scratch: Array<F32>, sum: F32,
  next: Model.Model -> Array<F32> -> F32 -> F32) -> F32:
  match turns:
    case Nil{}: next(model,scratch,sum)
    case Con{Train.Sample{turn,target},rest}:
      digest(Model.forward(model,turn,scratch),sum,weights => buffer => total => sweep(rest,weights,buffer,total,next))

def repeat(n: Nat, model: Model.Model, scratch: Array<F32>, sum: F32) -> F32:
  match n:
    case 0n: sum
    case 1n+p:
      sweep(Fixtures.samples(),model,scratch,sum,weights => buffer => total => repeat(p,weights,buffer,total))

def run_pair(models: Model.Model & Model.Model, left: Model.Model -> F32, right: Model.Model -> F32) -> F32:
  (first,second) = models
  a b = left(first) right(second)
  F32.add(a,b)

def bench(depth: Nat, +count: Nat, model: Model.Model) -> F32:
  match depth:
    case 0n: repeat(count,model,Model.scratch(),0.0)
    case 1n++p: run_pair(Actor.clone_model(model),left => bench(p,count,left),right => bench(p,count,right))

def run(depth: Maybe<&2,Nat>, count: Maybe<&2,Nat>) -> IO(Unit):
  match depth count:
    case Some{p} Some{n}:
      IO.print(F32.show(bench!(p,n,Model.init(19))))
    case _ _: IO.die(Unit,2,"usage: value-bench PARTITION_BITS REPEATS_PER_PARTITION")

def launch(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe,Con{depth,Con{count,Nil{}}}}: run(Nat.read(depth),Nat.read(count))
    case _: IO.die(Unit,2,"usage: value-bench PARTITION_BITS REPEATS_PER_PARTITION")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    launch(args)
