# Add verified repair samples to the current Adam batch and retest the same draw order.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ./Actor.bend as Actor
import ./Checkpoint.bend as Checkpoint
import ./Counterexample.bend as Cases
import ./Model.bend as Model
import ./Metrics.bend as Metrics
import ./Replay.bend as Replay
import ./Reward.bend as Reward
import ./Search.bend as Search
import ./Train.bend as Train

type Mining is Data:
  Exhaustive{}
  Mixed{}

def mixed_width(slot: Nat) -> Nat:
  match slot:
    case 0n: 0n
    case 1n: 2n
    case _: 3n

def screen_width(mining: Mining, index: Nat) -> Nat:
  match mining:
    case Exhaustive{}: 0n
    case Mixed{}: mixed_width(Nat.mod(index,4n))

type Report is Data:
  Report{finding: Cases.Finding, samples: Nat, replay: String}

type Probe is Data:
  Probe{seed: U32, finding: Cases.Finding, duplicate: Bool}

type Probes is Type:
  Probes{eval: Search.Evaluation, results: +List<Probe>}

def piece_name(piece: Game.Piece) -> String:
  match piece:
    case Game.O{}: "O"
    case Game.I{}: "I"
    case Game.S{}: "S"
    case Game.Z{}: "Z"
    case Game.T{}: "T"
    case Game.L{}: "L"
    case Game.J{}: "J"

def path_names(pieces: +List<Game.Piece>) -> +List<String>:
  match pieces:
    case Nil{}: []
    case Con{piece,rest}: Con{piece_name(piece),path_names(rest)}

def witness(step: Nat, seed: U32, +pieces: +List<Game.Piece>, repair: Cases.Repair) -> IO(Unit):
  match repair:
    case Cases.Repaired{distance,Policy.AtlasMove{rotation,column},examples}:
      IO.print(String.join(["counterexample",Nat.show(step),U32.show(seed),String.join(path_names(pieces),""),
        Nat.show(distance),Nat.show(Cases.rotation(rotation)),Nat.show(column)],","))
    case Cases.Unrepaired{}:
      IO.print(String.join(["counterexample",Nat.show(step),U32.show(seed),String.join(path_names(pieces),""),"0","-","-"],","))

def emit_repair(step: Nat, status: String, length: Nat, repair: Cases.Repair, samples: Nat, replay: String) -> IO(Unit):
  match repair:
    case Cases.Repaired{distance,move,examples}:
      IO.print_err(String.join(["metrics","counterexample",Nat.show(step),status,Nat.show(length),
        Nat.show(distance),Nat.show(List.length(&2,Train.Sample,examples)),Nat.show(samples),replay],","))
    case Cases.Unrepaired{}:
      IO.print_err(String.join(["metrics","counterexample",Nat.show(step),status,Nat.show(length),"0","0",
        Nat.show(samples),replay],","))

def emit(step: Nat, result: Report) -> IO(Unit):
  match result:
    case Report{Cases.Finding{Cases.TopOut{pieces},repair,True{}},samples,replay}:
      emit_repair(step,"top-out",List.length(&2,Game.Piece,pieces),repair,samples,replay)
    case Report{Cases.Finding{Cases.TopOut{pieces},repair,False{}},samples,replay}:
      emit_repair(step,"replay-mismatch",List.length(&2,Game.Piece,pieces),repair,samples,replay)
    case Report{Cases.Finding{Cases.Capped{pieces},repair,replayed},samples,replay}:
      emit_repair(step,"capped",List.length(&2,Game.Piece,pieces),repair,samples,replay)
    case Report{Cases.Finding{Cases.Incomplete{},repair,replayed},samples,replay}:
      emit_repair(step,"incomplete",0n,repair,samples,replay)

# At most one tenth of the combined batch, with at most 32 copies of a case.
def repeat(copies: Nat, +examples: +List<Train.Sample>) -> +List<Train.Sample>:
  match copies:
    case 0n: []
    case 1n+p: List.append(&2,Train.Sample,examples,repeat(p,examples))

def unique_samples(probe: Probe) -> +List<Train.Sample>:
  match probe:
    case Probe{seed,Cases.Finding{attack,Cases.Repaired{distance,move,samples},replayed},False{}}: samples
    case _: []

def examples(probes: +List<Probe>) -> +List<Train.Sample>:
  match probes:
    case Nil{}: []
    case Con{probe,rest}: List.append(&2,Train.Sample,unique_samples(probe),examples(rest))

def has_path(+path: String, known: +List<String>) -> Bool:
  match known:
    case Nil{}: False{}
    case Con{trace,rest}: Bool.or(String.eq(path,trace),has_path(path,rest))

type RawProbe is Data:
  RawProbe{seed: U32, finding: Cases.Finding}

type RawProbes is Type:
  RawProbes{eval: Search.Evaluation, results: +List<RawProbe>}

def next_seed(count: Nat, seed: U32) -> U32:
  match count:
    case 0n: seed
    case 1n+p: next_seed(p,Model.next_random(seed))

def fork_evaluations(models: Model.Model & Model.Model, scratch: Array<F32>, +objective: Reward.Objective)
  -> Search.Evaluation & Search.Evaluation:
  (first,second) = models
  (Search.Evaluation{first,scratch,objective},Search.Evaluation{second,Model.scratch(),objective})

def split_eval(eval: Search.Evaluation) -> Search.Evaluation & Search.Evaluation:
  Search.Evaluation{model,scratch,objective} = eval
  fork_evaluations(Actor.clone_model(model),scratch,objective)

def merge_probes(left: RawProbes, right: RawProbes) -> RawProbes:
  RawProbes{eval,a} = left
  RawProbes{unused,b} = right
  RawProbes{eval,List.append(&2,RawProbe,a,b)}

def parallel_probes(evals: Search.Evaluation & Search.Evaluation,
  left: Search.Evaluation -> RawProbes, right: Search.Evaluation -> RawProbes) -> RawProbes:
  (first,second) = evals
  a b = left(first) right(second)
  merge_probes(a,b)

def record_raw(challenge: Cases.Challenge, seed: U32) -> RawProbes:
  Cases.Challenge{eval,finding} = challenge
  RawProbes{eval,[RawProbe{seed,finding}]}

def prepend_probe(probe: RawProbe, tail: RawProbes) -> RawProbes:
  RawProbes{eval,results} = tail
  RawProbes{eval,Con{probe,results}}

def descend_probes(head: Cases.Challenge, seed: U32, next: Search.Evaluation -> RawProbes) -> RawProbes:
  Cases.Challenge{eval,finding} = head
  prepend_probe(RawProbe{seed,finding},next(eval))

def serial_probes(attempts: Nat, +limit: Nat, +mining: Mining, +index: Nat, +mode: Actor.PolicyMode, +seed: U32, eval: Search.Evaluation) -> RawProbes:
  match attempts:
    case 0n: RawProbes{eval,[]}
    case 1n+p:
      descend_probes(Cases.search(limit,screen_width(mining,index),mode,seed,eval),seed,
        scorer => serial_probes(p,limit,mining,1n+index,mode,Model.next_random(seed),scorer))

def parallel_range(fuel: Nat, attempts: Nat, +limit: Nat, +mining: Mining, +index: Nat, +mode: Actor.PolicyMode, +seed: U32,
  eval: Search.Evaluation) -> RawProbes:
  match fuel attempts:
    case 0n count: serial_probes(count,limit,mining,index,mode,seed,eval)
    case _ 0n: RawProbes{eval,[]}
    case _ 1n: record_raw(Cases.search(limit,screen_width(mining,index),mode,seed,eval),seed)
    case 1n++p 2n++n:
      +count : Nat = 2n+n
      +left = Nat.div(count,2n)
      right = Nat.sub(count,left)
      right_seed = next_seed(left,seed)
      parallel_probes(split_eval(eval),
        scorer => parallel_range(p,left,limit,mining,index,mode,seed,scorer),
        scorer => parallel_range(p,right,limit,mining,Nat.add(index,left),mode,right_seed,scorer))

def marked_probe(raw: RawProbe, +known: +List<String>, next: +List<String> -> +List<Probe>) -> +List<Probe>:
  match raw:
    case RawProbe{seed,Cases.Finding{Cases.TopOut{+pieces},repair,True{}}}:
      +path = String.join(path_names(pieces),"")
      finding : Cases.Finding = Cases.Finding{Cases.TopOut{pieces},repair,True{}}
      Con{Probe{seed,finding,has_path(path,known)},next(Con{path,known})}
    case RawProbe{seed,finding}: Con{Probe{seed,finding,False{}},next(known)}

def mark_probes(results: +List<RawProbe>, known: +List<String>) -> +List<Probe>:
  match results:
    case Nil{}: []
    case Con{probe,rest}: marked_probe(probe,known,paths => mark_probes(rest,paths))

def deduplicate(batch: RawProbes) -> Probes:
  RawProbes{eval,results} = batch
  Probes{eval,mark_probes(results,[])}

def replay_status(result: Cases.ReplayEnd) -> String:
  match result:
    case Cases.Survived{state,seed}: "survived"
    case Cases.Failed{turn}: "top-out"
    case Cases.Invalid{}: "incomplete"

def retest_result(result: Cases.Replay, +step: Nat, first: Array<F32>, second: Array<F32>, beta1: F32, beta2: F32,
  loss: F32, finding: Cases.Finding, samples: Nat) -> IO(Train.Step):
  Cases.Replay{Search.Evaluation{model,scratch,objective},result_end,frames} = result
  do IO<Train.Step>:
    Unit <- emit(step,Report{finding,samples,replay_status(result_end)})
    IO.pure(Train.Step,Train.Step{Train.Learner{model,first,second,step,beta1,beta2},loss})

def retest(finding: Cases.Finding, result: Train.Step, mode: Actor.PolicyMode, seed: U32, samples: Nat) -> IO(Train.Step):
  match finding result:
    case Cases.Finding{Cases.TopOut{+path},repair,True{}} Train.Step{Train.Learner{model,first,second,step,beta1,beta2},loss}:
      eval : Search.Evaluation = Search.Evaluation{model,Model.scratch(),Reward.Quality{}}
      retest_result(Cases.replay(path,mode,Game.init(),seed,eval,[]),step,first,second,beta1,beta2,loss,
        Cases.Finding{Cases.TopOut{path},repair,True{}},samples)
    case report Train.Step{Train.Learner{model,first,second,+step,beta1,beta2},loss}:
      do IO<Train.Step>:
        Unit <- emit(step,Report{report,samples,"none"})
        IO.pure(Train.Step,Train.Step{Train.Learner{model,first,second,step,beta1,beta2},loss})

def print_witness(finding: Cases.Finding, step: Nat, seed: U32) -> IO(Unit):
  match finding:
    case Cases.Finding{Cases.TopOut{pieces},repair,True{}}: witness(step,seed,pieces,repair)
    case _: IO.pure(Unit,Unit{})

def print_witnesses(+step: Nat, probes: +List<Probe>) -> IO(Unit):
  match probes:
    case Nil{}: IO.pure(Unit,Unit{})
    case Con{Probe{seed,finding,False{}},rest}:
      do IO<Unit>:
        Unit <- print_witness(finding,step,seed)
        print_witnesses(step,rest)
    case Con{Probe{seed,finding,True{}},rest}: print_witnesses(step,rest)

def retest_probe(probe: Probe, result: Train.Step, mode: Actor.PolicyMode, copies: Nat) -> IO(Train.Step):
  match probe result:
    case Probe{seed,finding,True{}} Train.Step{Train.Learner{model,first,second,+step,beta1,beta2},loss}:
      do IO<Train.Step>:
        Unit <- emit_repair(step,"duplicate",0n,Cases.Unrepaired{},0n,"none")
        IO.pure(Train.Step,Train.Step{Train.Learner{model,first,second,step,beta1,beta2},loss})
    case Probe{+seed,+finding,False{}} other:
      count = Nat.mul(copies,List.length(&2,Train.Sample,unique_samples(Probe{seed,finding,False{}})))
      retest(finding,other,mode,seed,count)

def retest_all(probes: +List<Probe>, +mode: Actor.PolicyMode, +copies: Nat, result: Train.Step) -> IO(Train.Step):
  match probes:
    case Nil{}: IO.pure(Train.Step,result)
    case Con{probe,rest}:
      do IO<Train.Step>:
        updated : Train.Step <- retest_probe(probe,result,mode,copies)
        retest_all(rest,mode,copies,updated)

def augment(mined: Probes, mode: Actor.PolicyMode, width: Nat, scratch: Array<F32>,
  gradient: Array<F32>, loss: F32, +ordinary: Nat, metrics: Maybe<&2,Metrics.Totals>,
  first: Array<F32>, second: Array<F32>, +step: Nat, beta1: F32, beta2: F32,
  before_adam: Train.Accumulator -> IO(Train.Accumulator)) -> IO(Train.Step):
  Probes{Search.Evaluation{model,probe_scratch,objective},+probes} = mined
  +cases = examples(probes)
  +size = List.length(&2,Train.Sample,cases)
  # Apply the existing one-tenth limit across the whole set of distinct cases.
  +copies = Nat.min(32n,Nat.div(Nat.div(ordinary,9n),Nat.max(1n,size)))
  samples = repeat(copies,cases)
  count = Nat.mul(copies,size)
  pending : Train.Accumulator = Train.Accumulator{Train.Batch{model,scratch,gradient,loss,ordinary,metrics},
    first,second,step,beta1,beta2}
  do IO<Train.Step>:
    Unit <- print_witnesses(1n+step,probes)
    combined : Train.Accumulator <- before_adam(Replay.consume(count,width,samples,pending))
    retest_all(probes,mode,copies,Train.finish(0.001,combined))

def timed_probes(mined: Probes, start: Nat, next: Probes -> IO(Train.Step)) -> IO(Train.Step):
  Probes{eval,results} = mined
  do IO<Train.Step>:
    now : Nat <- IO.now()
    Unit <- IO.print_err(String.join(["metrics","counterexample-time",Nat.show(Nat.sub(now,start))],","))
    next(Probes{eval,results})

def train(attempts: Nat, limit: Nat, mining: Mining, +mode: Actor.PolicyMode, seed: U32, width: Nat, pending: Train.Accumulator,
  before_adam: Train.Accumulator -> IO(Train.Accumulator)) -> IO(Train.Step):
  Train.Accumulator{Train.Batch{model,scratch,gradient,loss,count,metrics},first,second,+step,beta1,beta2} = pending
  rng = Model.next_random(U32.xor(seed,U32.from_nat(step)))
  eval : Search.Evaluation = Search.Evaluation{model,Model.scratch(),Reward.Quality{}}
  do IO<Train.Step>:
    start : Nat <- IO.now()
    timed_probes(deduplicate(parallel_range(4n,attempts,limit,mining,0n,mode,rng,eval)),start,
      mined => augment(mined,mode,width,scratch,gradient,loss,count,metrics,first,second,
        step,beta1,beta2,before_adam))

def piece_code(letter: Char) -> Maybe<&2,Game.Piece>:
  match letter:
    case 'O': Some{Game.O{}}
    case 'I': Some{Game.I{}}
    case 'S': Some{Game.S{}}
    case 'Z': Some{Game.Z{}}
    case 'T': Some{Game.T{}}
    case 'L': Some{Game.L{}}
    case 'J': Some{Game.J{}}
    case _: None{}

def prepend_piece(piece: Game.Piece, rest: Maybe<&2,+List<Game.Piece>>) -> Maybe<&2,+List<Game.Piece>>:
  match rest:
    case None{}: None{}
    case Some{tail}: Some{Con{piece,tail}}

def checked_piece(drawn: Maybe<&2,Game.Turn>, next: U32 -> Maybe<&2,+List<Game.Piece>>) -> Maybe<&2,+List<Game.Piece>>:
  match drawn:
    case None{}: None{}
    case Some{Game.Turn{board,remaining,piece}}: prepend_piece(piece,next(remaining))

def read_piece(piece: Maybe<&2,Game.Piece>, bag: U32, next: U32 -> Maybe<&2,+List<Game.Piece>>) -> Maybe<&2,+List<Game.Piece>>:
  match piece:
    case None{}: None{}
    case Some{draw}: checked_piece(Game.draw(Game.State{Game.empty(),bag},draw),next)

def parse_trace(chars: +List<Char>, bag: U32) -> Maybe<&2,+List<Game.Piece>>:
  match chars:
    case Nil{}: Some{[]}
    case Con{letter,rest}: read_piece(piece_code(letter),bag,remaining => parse_trace(rest,remaining))

def print_replay(result: Cases.Replay, length: Nat) -> IO(Unit):
  Cases.Replay{eval,ended,frames} = result
  IO.print(String.join(["counterexample-replay",replay_status(ended),
    Nat.show(List.length(&2,Cases.Frame,frames)),Nat.show(length)],","))

def replay_saved(+pieces: +List<Game.Piece>, mode: Actor.PolicyMode, seed: U32, saved: Checkpoint.Saved) -> IO(Unit):
  Checkpoint.Saved{Train.Learner{model,first,second,step,beta1,beta2},next_seed} = saved
  print_replay(Cases.replay(pieces,mode,Game.init(),seed,Search.Evaluation{model,Model.scratch(),Reward.Quality{}},[]),
    List.length(&2,Game.Piece,pieces))

def replay_pieces(pieces: Maybe<&2,+List<Game.Piece>>, input: String, mode: Actor.PolicyMode, seed: U32) -> IO(Unit):
  match pieces:
    case Some{Con{piece,rest}}:
      do IO<Unit>:
        saved : Checkpoint.Saved <- Checkpoint.read(input)
        replay_saved(Con{piece,rest},mode,seed,saved)
    case _: IO.die(Unit,2,"expected a nonempty legal 7-bag trace in OISZTLJ notation")

def replay_witness(input: String, sequence: String, mode: Actor.PolicyMode, seed: U32) -> IO(Unit):
  replay_pieces(parse_trace(String.to_list(sequence),0),input,mode,seed)

def print_probe(+seed: U32, attack: Cases.Attack) -> IO(Unit):
  match attack:
    case Cases.TopOut{+pieces}:
      IO.print(String.join(["probe",U32.show(seed),"top-out",Nat.show(List.length(&2,Game.Piece,pieces)),
        String.join(path_names(pieces),"")],","))
    case Cases.Capped{pieces}: IO.print(String.join(["probe",U32.show(seed),"capped",
      Nat.show(List.length(&2,Game.Piece,pieces))],","))
    case Cases.Incomplete{}: IO.print(String.join(["probe",U32.show(seed),"incomplete","0"],","))

def report_probe(trial: Cases.Mine, seed: U32, next: Search.Evaluation -> IO(Unit)) -> IO(Unit):
  Cases.Mine{eval,attack} = trial
  do IO<Unit>:
    Unit <- print_probe(seed,attack)
    next(eval)

def run_probes(count: Nat, +limit: Nat, +mining: Mining, +index: Nat, +mode: Actor.PolicyMode, +seed: U32, eval: Search.Evaluation) -> IO(Unit):
  match count:
    case 0n: IO.pure(Unit,Unit{})
    case 1n+p:
      report_probe(Cases.mine(limit,screen_width(mining,index),mode,seed,eval),seed,
        scorer => run_probes(p,limit,mining,1n+index,mode,Model.next_random(seed),scorer))

def probe_saved(count: Nat, limit: Nat, mining: Mining, mode: Actor.PolicyMode, seed: U32, saved: Checkpoint.Saved) -> IO(Unit):
  Checkpoint.Saved{Train.Learner{model,first,second,step,beta1,beta2},next_seed} = saved
  run_probes(count,limit,mining,0n,mode,seed,Search.Evaluation{model,Model.scratch(),Reward.Quality{}})
