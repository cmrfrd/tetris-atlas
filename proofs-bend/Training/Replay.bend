# Consume one episode at a time, keeping a single accumulation across the round.
import Base
import ./Actor.bend as Actor
import ./Model.bend as Model
import ./Train.bend as Train

def consume(fuel: Nat, +width: Nat, +samples: +List<Train.Sample>, pending: Train.Accumulator) -> Train.Accumulator:
  match fuel samples:
    case 0n _: pending
    case _ Nil{}: pending
    case 1n+p Con{+head,+rest}:
      +remaining : +List<Train.Sample> = Con{head,rest}
      consume(p,width,List.drop(&2,Train.Sample,remaining,width),
        Train.accumulate_microbatch(List.take(&2,Train.Sample,remaining,width),pending))

def accumulate(episodes: +List<Actor.Episode>, +width: Nat, pending: Train.Accumulator) -> Maybe<&1,Train.Accumulator>:
  match episodes:
    case Nil{}: Some{pending}
    case Con{Actor.Episode{seed,Actor.Unknown{},pieces,sims,samples,quality,lines},rest}: None{}
    case Con{Actor.Episode{seed,end,pieces,sims,+samples,quality,lines},rest}:
      accumulate(rest,width,consume(List.length(&2,Train.Sample,samples),Nat.max(1n,width),samples,pending))

# Evaluation streams the exact same sample targets with only forward scratch.
type Measure is Type:
  Measure{model: Model.Model, scratch: Array<F32>, total: F32, count: Nat}

def loss_sample(target: F32, total: F32, count: Nat, forward: Model.Forward) -> Measure:
  Model.Forward{model,scratch,logit,active} = forward
  Measure{model,scratch,F32.add(total,Train.loss(logit,target)),1n+count}

def measure_sample(sample: Train.Sample, measure: Measure) -> Measure:
  Train.Sample{turn,target} = sample
  Measure{model,scratch,total,count} = measure
  loss_sample(target,total,count,Model.forward(model,turn,scratch))

def measure_samples(samples: +List<Train.Sample>, measure: Measure) -> Measure:
  match samples:
    case Nil{}: measure
    case Con{sample,rest}: measure_samples(rest,measure_sample(sample,measure))

def measure_episodes(episodes: +List<Actor.Episode>, measure: Measure) -> Maybe<&1,Measure>:
  match episodes:
    case Nil{}: Some{measure}
    case Con{Actor.Episode{seed,Actor.Unknown{},pieces,sims,samples,quality,lines},rest}: None{}
    case Con{Actor.Episode{seed,end,pieces,sims,samples,quality,lines},rest}:
      measure_episodes(rest,measure_samples(samples,measure))

def measure(episodes: +List<Actor.Episode>, model: Model.Model) -> Maybe<&1,Measure>:
  measure_episodes(episodes,Measure{model,Model.scratch(),0.0,0n})
