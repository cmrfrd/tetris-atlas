# Bounded native actor/learner, with an independent evaluation mode.
import Base
import ../Tetris/Game.bend as Game
import ../Training/Actor.bend as Actor
import ../Training/BoardEnvelope.bend as Envelope
import ../Training/Checkpoint.bend as Checkpoint
import ../Training/CounterexampleReplay.bend as Counterexamples
import ../Training/Model.bend as Model
import ../Training/Metrics.bend as Metrics
import ../Training/Replay.bend as Replay
import ../Training/Search.bend as Search
import ../Training/Train.bend as Train

type Config is Data:
  Config{levels: Nat, horizon: Nat, simulations: Nat, depth: Nat, seed: U32, microbatch: Nat, telemetry: Bool, probes: Nat, mining: Counterexamples.Mining, limits: Envelope.Limits}

type Policy is Data:
  Heuristic{}
  Teacher{}
  Uniform{}
  Guided{}
  Quality{}
  Dellacherie{}
  Challenge{}
  WorstCase{}

type EvaluationMode is Data:
  Play{policy: Policy, parallel: Bool}
  Loss{guide: Policy}

def end_name(end: Actor.End) -> String:
  match end:
    case Actor.Horizon{}: "horizon"
    case Actor.TopOut{}: "top-out"
    case Actor.Unknown{}: "unknown"

def digest_column(seed: U32, column: U32) -> U32:
  U32.mul(U32.xor(seed,column),16777619)

def digest_board(seed: U32, board: Game.Board) -> U32:
  Game.Board{a,b,c,d,e,f,g,h,i,j} = board
  digest_column(digest_column(digest_column(digest_column(digest_column(digest_column(
    digest_column(digest_column(digest_column(digest_column(seed,a),b),c),d),e),f),g),h),i),j)

def digest_samples(samples: +List<Train.Sample>, seed: U32) -> U32:
  match samples:
    case Nil{}: seed
    case Con{Train.Sample{Game.Turn{board,remaining,current},target},rest}:
      digest_samples(rest,digest_column(digest_column(digest_column(digest_board(seed,board),remaining),
        Game.piece_mask(current)),F32.bits(target)))

def quality_column(sum: Maybe<&2,F32>, pieces: Nat) -> +List<String>:
  match sum:
    case None{}: []
    case Some{total}: [F32.show(F32.div(total,F32.from_nat(Nat.max(1n,pieces))))]

def report_lines(enabled: Bool, pieces: Nat, lines: Nat) -> IO(Unit):
  match enabled:
    case False{}: IO.pure(Unit,Unit{})
    case True{}: IO.print_err(String.join(["metrics","lines",Nat.show(pieces),Nat.show(lines)],","))

def summarize(+telemetry: Bool, episodes: +List<Actor.Episode>) -> IO(Unit):
  match episodes:
    case Nil{}: IO.pure(Unit,Unit{})
    case Con{Actor.Episode{seed,end,+pieces,simulations,+samples,quality,lines},rest}:
      do IO<Unit>:
        Unit <- IO.print(String.join(List.append(&2,String,
          ["episode",U32.show(seed),end_name(end),Nat.show(pieces),Nat.show(simulations),
            Nat.show(List.length(&2,Train.Sample,samples)),U32.show(digest_samples(samples,2166136261))],
          quality_column(quality,pieces)),","))
        Unit <- report_lines(telemetry,pieces,lines)
        summarize(telemetry,rest)

def print_loss(result: Maybe<&1,Replay.Measure>) -> IO(Unit):
  match result:
    case Some{Replay.Measure{model,scratch,total,1n++n}}:
      +count : Nat = 1n+n
      IO.print(String.join(["loss",Nat.show(count),F32.show(F32.div(total,F32.from_nat(count)))],","))
    case _: IO.die(Unit,1,"no complete loss evaluation")

def policy_mode(policy: Policy, simulations: Nat, depth: Nat, limits: Envelope.Limits) -> Actor.PolicyMode:
  match policy:
    case Heuristic{}: Actor.Heuristic{}
    case Teacher{}: Actor.Warmup{}
    case Uniform{}: Actor.Puct{simulations,depth}
    case Guided{}: Actor.Guided{simulations,depth}
    case Quality{}: Actor.Quality{simulations,depth,Search.HeightAndHoles{},limits}
    case Dellacherie{}: Actor.Quality{simulations,depth,Search.Dellacherie{},limits}
    case Challenge{}: Actor.Quality{simulations,depth,Search.Dellacherie{},limits}
    case WorstCase{}: Actor.WorstCase{simulations,depth,limits}

def configured_policy(policy: Policy, config: Config) -> Actor.PolicyMode:
  Config{levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits} = config
  policy_mode(policy,simulations,depth,limits)

def evaluate_loss(policy: Actor.PolicyMode, config: Config, models: Model.Model & Model.Model) -> IO(Unit):
  Config{levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits} = config
  (actor,model) = models
  +episodes = Actor.group(levels,True{},policy,horizon,seed,actor)
  do IO<Unit>:
    Unit <- summarize(False{},episodes)
    print_loss(Replay.measure(episodes,model))

def play_eval(configured: Actor.PolicyMode, config: Config, parallel: Bool, model: Model.Model) -> IO(Unit):
  Config{levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits} = config
  summarize(False{},Actor.group(levels,parallel,configured,horizon,seed,model))

def evaluate(mode: EvaluationMode, +config: Config, model: Model.Model) -> IO(Unit):
  match mode:
    case Loss{guide}: evaluate_loss(Actor.Warmup{},config,Actor.clone_model(model))
    case Play{policy,parallel}: play_eval(configured_policy(policy,config),config,parallel,model)

def config_advance(config: Config, waves: Nat) -> Config:
  Config{+levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits} = config
  stride = U32.mul(U32.shln(1,levels),U32.from_nat(waves))
  Config{levels,horizon,simulations,depth,U32.add(seed,stride),microbatch,telemetry,probes,mining,limits}

def checked_batch(result: Maybe<&1,Train.Accumulator>) -> IO(Train.Accumulator):
  match result:
    case Some{pending}: IO.pure(Train.Accumulator,pending)
    case None{}: IO.die(Train.Accumulator,1,"actor search exhausted its work budget")

def phase(enabled: Bool, name: String) -> IO(Unit):
  match enabled:
    case False{}: IO.pure(Unit,Unit{})
    case True{}: IO.print_err(String.join(["metrics","phase",name],","))

def report_batch(pending: Train.Accumulator) -> IO(Train.Accumulator):
  match pending:
    case Train.Accumulator{Train.Batch{model,scratch,gradient,+loss,+count,Some{+totals}},first,second,+step,beta1,beta2}:
      Metrics.Totals{value,entropy,target,heights,peak,holes,bumpiness} = totals
      do IO<Train.Accumulator>:
        Unit <- IO.print_err(String.join(["metrics","batch",Nat.show(1n+step),Nat.show(count),F32.show(loss),
          F32.show(value),F32.show(entropy),F32.show(target),Nat.show(heights),Nat.show(peak),
          Nat.show(holes),Nat.show(bumpiness)],","))
        IO.pure(Train.Accumulator,Train.Accumulator{
          Train.Batch{model,scratch,gradient,loss,count,Some{totals}},first,second,step,beta1,beta2})
    case pass: IO.pure(Train.Accumulator,pass)

def accumulate_wave(width: Nat, +episodes: +List<Actor.Episode>, +telemetry: Bool,
  pending: Train.Accumulator) -> IO(Train.Accumulator):
  do IO<Train.Accumulator>:
    Unit <- summarize(telemetry,episodes)
    Unit <- phase(telemetry,"replay")
    batch : Train.Accumulator <- checked_batch(Replay.accumulate(episodes,width,pending))
    report_batch(batch)

def play_wave(teacher: Actor.PolicyMode, config: Config, model: Model.Model, pending: Train.Accumulator) -> IO(Train.Accumulator):
  Config{levels,horizon,simulations,depth,seed,microbatch,+telemetry,probes,mining,limits} = config
  do IO<Train.Accumulator>:
    Unit <- phase(telemetry,"rollout")
    accumulate_wave(microbatch,Actor.group(levels,True{},teacher,horizon,seed,model),telemetry,pending)

def continue_waves(teacher: Actor.PolicyMode, config: Config, models: Model.Model & Model.Model,
  pending: Train.Accumulator, next: Model.Model -> Train.Accumulator -> IO(Train.Accumulator)) -> IO(Train.Accumulator):
  (actor,snapshot) = models
  do IO<Train.Accumulator>:
    batch : Train.Accumulator <- play_wave(teacher,config,actor,pending)
    next(snapshot,batch)

def accumulate_waves(n: Nat, +teacher: Actor.PolicyMode, +config: Config, snapshot: Model.Model,
  pending: Train.Accumulator) -> IO(Train.Accumulator):
  match n:
    case 0n: IO.pure(Train.Accumulator,pending)
    case 1n: play_wave(teacher,config,snapshot,pending)
    case 2n+p:
      continue_waves(teacher,config,Actor.clone_model(snapshot),pending,
        model => batch => accumulate_waves(1n+p,teacher,config_advance(config,1n),model,batch))

def adam_batch(telemetry: Bool, pending: Train.Accumulator) -> IO(Train.Accumulator):
  do IO<Train.Accumulator>:
    Unit <- phase(telemetry,"adam")
    IO.pure(Train.Accumulator,pending)

def finish_round(policy: Policy, mode: Actor.PolicyMode, config: Config, pending: Train.Accumulator) -> IO(Train.Step):
  match policy config:
    case Challenge{} Config{levels,horizon,simulations,depth,seed,width,+telemetry,probes,mining,limits}:
      do IO<Train.Step>:
        Unit <- phase(telemetry,"counterexample")
        Counterexamples.train(probes,256n,mining,mode,seed,width,pending,
          batch => IO.bind(Train.Accumulator,Train.Accumulator,report_batch(batch),adam_batch(telemetry)))
    case _ Config{levels,horizon,simulations,depth,seed,width,telemetry,probes,mining,limits}:
      do IO<Train.Step>:
        Unit <- phase(telemetry,"adam")
        IO.pure(Train.Step,Train.finish(0.001,pending))

def train_round_models(waves: Nat, policy: Policy, +teacher: Actor.PolicyMode, +config: Config, models: Model.Model & Model.Model,
  first: Array<F32>, second: Array<F32>, step: Nat, beta1: F32, beta2: F32) -> IO(Train.Step):
  Config{levels,horizon,simulations,depth,seed,microbatch,+telemetry,probes,mining,limits} = config
  (snapshot,model) = models
  +settings : Config = Config{levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits}
  do IO<Train.Step>:
    pending : Train.Accumulator <- accumulate_waves(waves,teacher,settings,snapshot,
      Train.begin_with_metrics(Train.Learner{model,first,second,step,beta1,beta2},Metrics.start(telemetry)))
    finish_round(policy,teacher,settings,pending)

def train_round(waves: Nat, +policy: Policy, +config: Config, state: Train.Learner) -> IO(Train.Step):
  Train.Learner{model,first,second,step,beta1,beta2} = state
  train_round_models(waves,policy,configured_policy(policy,config),config,Actor.clone_model(model),first,second,step,beta1,beta2)

def print_update(step: Nat, loss: F32) -> IO(Unit):
  IO.print(String.join(["update",Nat.show(step),F32.show(loss)],","))

def report(result: Train.Step, next: Train.Learner -> IO(Unit)) -> IO(Unit):
  Train.Step{state,loss} = result
  Train.Learner{model,first,second,+step,beta1,beta2} = state
  do IO<Unit>:
    Unit <- print_update(step,loss)
    next(Train.Learner{model,first,second,step,beta1,beta2})

def config_seed(config: Config, seed: U32) -> Config:
  Config{levels,horizon,simulations,depth,old,microbatch,telemetry,probes,mining,limits} = config
  Config{levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits}

def save(path: Maybe<&2,String>, config: Config, state: Train.Learner) -> IO(Unit):
  match path config:
    case None{} _: IO.pure(Unit,Unit{})
    case Some{file} Config{levels,horizon,simulations,depth,seed,microbatch,telemetry,probes,mining,limits}:
      do IO<Unit>:
        Unit <- phase(telemetry,"checkpoint")
        Checkpoint.encode(file,seed,state)

def rounds(remaining: Nat, +waves: Nat, +policy: Policy, +config: Config, learner: Train.Learner,
  output: Maybe<&2,String>) -> IO(Unit):
  match remaining:
    case 0n: save(output,config,learner)
    case 1n+p:
      do IO<Unit>:
        result : Train.Step <- train_round(waves,policy,config,learner)
        report(result,next => rounds(p,waves,policy,config_advance(config,waves),next,output))

def usage() -> IO(Unit):
  IO.die(Unit,2,"usage: value-training MODE WORKER_BITS PIECES SIMULATIONS DEPTH SEED MICROBATCH [EXTRA]
play: heuristic | puct [INPUT] | parallel [INPUT] | guided [INPUT] | quality [INPUT] | quality-dellacherie [INPUT] | worst-case [INPUT]
loss: loss [INPUT [TEACHER]] | loss-quality INPUT TEACHER | loss-quality-dellacherie INPUT TEACHER | loss-worst-case INPUT TEACHER
start: train | warmup | train-guided | train-quality | train-quality-dellacherie | train-counterexamples | train-worst-case [ROUNDS OUTPUT [WAVES]]
trace: replay-counterexample INPUT PIECES (SEED is the recorded search seed)
probe: probe-counterexamples INPUT COUNT
resume: resume | resume-warmup | resume-guided | resume-quality | resume-quality-dellacherie | resume-counterexamples | resume-worst-case ROUNDS INPUT OUTPUT [WAVES]")

def resume_rounds(count: Nat, waves: Nat, policy: Policy, config: Config, saved: Checkpoint.Saved, output: String) -> IO(Unit):
  Checkpoint.Saved{learner,seed} = saved
  rounds(count,waves,policy,config_seed(config,seed),learner,Some{output})

def wave_count(args: List<String>) -> Maybe<&2,Nat>:
  match args:
    case Nil{}: Some{1n}
    case Con{count,Nil{}}: Nat.read(count)
    case _: None{}

def start_train(count: Maybe<&2,Nat>, waves: Maybe<&2,Nat>, policy: Policy, config: Config, output: String) -> IO(Unit):
  match count waves:
    case Some{1n+p} Some{1n+w}: rounds(1n+p,1n+w,policy,config,Train.init(19),Some{output})
    case _ _: usage()

def start_resume(count: Maybe<&2,Nat>, waves: Maybe<&2,Nat>, policy: Policy, config: Config, input: String, output: String) -> IO(Unit):
  match count waves:
    case Some{1n+p} Some{1n+w}:
      do IO<Unit>:
        saved : Checkpoint.Saved <- Checkpoint.read(input)
        resume_rounds(1n+p,1n+w,policy,config,saved,output)
    case _ _: usage()

def train_cli(policy: Policy, resume: Bool, config: Config, args: List<String>) -> IO(Unit):
  match resume args:
    case False{} Nil{}: rounds(1n,1n,policy,config,Train.init(19),None{})
    case False{} Con{count,Con{output,tail}}: start_train(Nat.read(count),wave_count(tail),policy,config,output)
    case True{} Con{count,Con{input,Con{output,tail}}}: start_resume(Nat.read(count),wave_count(tail),policy,config,input,output)
    case _ _: usage()

def evaluate_saved(mode: EvaluationMode, config: Config, saved: Checkpoint.Saved) -> IO(Unit):
  Checkpoint.Saved{state,seed} = saved
  Train.Learner{model,first,second,step,beta1,beta2} = state
  evaluate(mode,config,model)

def loss_with_teacher(+config: Config, policy: Policy, student: Checkpoint.Saved, teacher: Checkpoint.Saved) -> IO(Unit):
  match student teacher:
    case Checkpoint.Saved{Train.Learner{model,s1,s2,st,sb1,sb2},ss} Checkpoint.Saved{Train.Learner{guide,t1,t2,tt,tb1,tb2},ts}:
      evaluate_loss(configured_policy(policy,config),config,(guide,model))

def setup_eval(mode: EvaluationMode, config: Config, args: List<String>) -> IO(Unit):
  match mode args:
    case Loss{policy} Con{input,Con{teacher,Nil{}}}:
      do IO<Unit>:
        student : Checkpoint.Saved <- Checkpoint.read(input)
        guide : Checkpoint.Saved <- Checkpoint.read(teacher)
        loss_with_teacher(config,policy,student,guide)
    case Loss{Quality{}} _: usage()
    case Loss{Dellacherie{}} _: usage()
    case Loss{WorstCase{}} _: usage()
    case setting Nil{}: evaluate(setting,config,Model.init(19))
    case setting Con{input,Nil{}}:
      do IO<Unit>:
        saved : Checkpoint.Saved <- Checkpoint.read(input)
        evaluate_saved(setting,config,saved)
    case _ _: usage()

type Command is Data:
  Evaluate{mode: EvaluationMode}
  Learn{policy: Policy, resume: Bool}
  ReplayCounterexample{}
  ProbeCounterexamples{}

type NamedCommand is Data:
  NamedCommand{name: String, command: Command}

def commands() -> +List<NamedCommand>:
  [NamedCommand{"heuristic",Evaluate{Play{Heuristic{},False{}}}},
   NamedCommand{"puct",Evaluate{Play{Uniform{},False{}}}},
   NamedCommand{"parallel",Evaluate{Play{Uniform{},True{}}}},
   NamedCommand{"guided",Evaluate{Play{Guided{},True{}}}},
   NamedCommand{"quality",Evaluate{Play{Quality{},True{}}}},
   NamedCommand{"quality-dellacherie",Evaluate{Play{Dellacherie{},True{}}}},
   NamedCommand{"worst-case",Evaluate{Play{WorstCase{},True{}}}},
   NamedCommand{"loss",Evaluate{Loss{Guided{}}}},
   NamedCommand{"loss-quality",Evaluate{Loss{Quality{}}}},
   NamedCommand{"loss-quality-dellacherie",Evaluate{Loss{Dellacherie{}}}},
   NamedCommand{"loss-worst-case",Evaluate{Loss{WorstCase{}}}},
   NamedCommand{"replay-counterexample",ReplayCounterexample{}},
   NamedCommand{"probe-counterexamples",ProbeCounterexamples{}},
   NamedCommand{"train",Learn{Uniform{},False{}}},
   NamedCommand{"warmup",Learn{Teacher{},False{}}},
   NamedCommand{"train-guided",Learn{Guided{},False{}}},
   NamedCommand{"train-quality",Learn{Quality{},False{}}},
   NamedCommand{"train-quality-dellacherie",Learn{Dellacherie{},False{}}},
   NamedCommand{"train-worst-case",Learn{WorstCase{},False{}}},
   NamedCommand{"train-counterexamples",Learn{Challenge{},False{}}},
   NamedCommand{"resume",Learn{Uniform{},True{}}},
   NamedCommand{"resume-warmup",Learn{Teacher{},True{}}},
   NamedCommand{"resume-guided",Learn{Guided{},True{}}},
   NamedCommand{"resume-quality",Learn{Quality{},True{}}},
   NamedCommand{"resume-quality-dellacherie",Learn{Dellacherie{},True{}}},
   NamedCommand{"resume-worst-case",Learn{WorstCase{},True{}}},
   NamedCommand{"resume-counterexamples",Learn{Challenge{},True{}}}]

def command_matches(name: String, entry: NamedCommand) -> Bool:
  NamedCommand{label,mode} = entry
  String.eq(name,label)

def lookup_command(+name: String, entries: +List<NamedCommand>) -> Maybe<&2,NamedCommand>:
  match entries:
    case Nil{}: None{}
    case Con{+entry,rest}:
      List.find.if(NamedCommand,entry,unit => lookup_command(name,rest),command_matches(name,entry))

def replay_cli(config: Config, args: List<String>) -> IO(Unit):
  Config{levels,horizon,simulations,depth,seed,width,telemetry,probes,mining,limits} = config
  match args:
    case Con{input,Con{sequence,Nil{}}}:
      Counterexamples.replay_witness(input,sequence,Actor.Quality{simulations,depth,Search.Dellacherie{},limits},seed)
    case _: usage()

def probe_count(count: Maybe<&2,Nat>, config: Config, input: String) -> IO(Unit):
  match count config:
    case Some{1n+p} Config{levels,horizon,simulations,depth,seed,width,telemetry,probes,mining,limits}:
      do IO<Unit>:
        saved : Checkpoint.Saved <- Checkpoint.read(input)
        Counterexamples.probe_saved(1n+p,horizon,mining,Actor.Quality{simulations,depth,Search.Dellacherie{},limits},seed,saved)
    case _ _: usage()

def probe_cli(config: Config, args: List<String>) -> IO(Unit):
  match args:
    case Con{input,Con{count,Nil{}}}: probe_count(Nat.read(count),config,input)
    case _: usage()

def dispatch(entry: Maybe<&2,NamedCommand>, config: Config, extras: List<String>) -> IO(Unit):
  match entry:
    case Some{NamedCommand{label,Evaluate{mode}}}: setup_eval(mode,config,extras)
    case Some{NamedCommand{label,Learn{policy,resume}}}: train_cli(policy,resume,config,extras)
    case Some{NamedCommand{label,ReplayCounterexample{}}}: replay_cli(config,extras)
    case Some{NamedCommand{label,ProbeCounterexamples{}}}: probe_cli(config,extras)
    case None{}: usage()

def policy_supports_limits(policy: Policy) -> Bool:
  match policy:
    case Quality{}: True{}
    case Dellacherie{}: True{}
    case Challenge{}: True{}
    case WorstCase{}: True{}
    case _: False{}

def command_supports_limits(entry: Maybe<&2,NamedCommand>) -> Bool:
  match entry:
    case Some{NamedCommand{label,Evaluate{Play{policy,parallel}}}}: policy_supports_limits(policy)
    case Some{NamedCommand{label,Evaluate{Loss{policy}}}}: policy_supports_limits(policy)
    case Some{NamedCommand{label,Learn{policy,resume}}}: policy_supports_limits(policy)
    case Some{NamedCommand{label,ReplayCounterexample{}}}: True{}
    case Some{NamedCommand{label,ProbeCounterexamples{}}}: True{}
    case None{}: True{}

def check_limits(config: Config, +entry: Maybe<&2,NamedCommand>, extras: List<String>, allowed: Bool) -> IO(Unit):
  match allowed:
    case True{}: dispatch(entry,config,extras)
    case False{}: IO.die(Unit,2,"board limits require a quality, worst-case, or counterexample mode")

def bounded_dispatch(+entry: Maybe<&2,NamedCommand>, config: Config, extras: List<String>, limits: Envelope.Limits) -> IO(Unit):
  match limits:
    case Envelope.Unbounded{}: dispatch(entry,config,extras)
    case Envelope.Bounded{height,holes}: check_limits(config,entry,extras,command_supports_limits(entry))

def command(name: String, config: Config, extras: List<String>, limits: Envelope.Limits, valid: Bool) -> IO(Unit):
  match valid:
    case False{}: usage()
    case True{}: bounded_dispatch(lookup_command(name,commands()),config,extras,limits)

def parse(name: String, levels: Maybe<&2,Nat>, horizon: Maybe<&2,Nat>, simulations: Maybe<&2,Nat>,
  depth: Maybe<&2,Nat>, seed: Maybe<&2,U32>, microbatch: Maybe<&2,Nat>, extras: List<String>, telemetry: Bool, probes: Nat, mining: Counterexamples.Mining, +limits: Envelope.Limits) -> IO(Unit):
  match levels horizon simulations depth seed microbatch:
    case Some{+p} Some{+h} Some{+s} Some{+d} Some{r} Some{+b}:
      command(name,Config{p,h,s,d,r,b,telemetry,probes,mining,limits},extras,limits,Bool.and(Nat.is_le(p,3n),
        Bool.and(Nat.is_lt(0n,h),Bool.and(Nat.is_lt(0n,s),Bool.and(Nat.is_lt(0n,d),Nat.is_lt(0n,b))))))
    case _ _ _ _ _ _: usage()

def launch(args: List<String>, telemetry: Bool, probes: Nat, mining: Counterexamples.Mining, limits: Envelope.Limits) -> IO(Unit):
  match args:
    case Con{exe,Con{name,Con{p,Con{h,Con{s,Con{d,Con{r,Con{b,rest}}}}}}}}:
      parse(name,Nat.read(p),Nat.read(h),Nat.read(s),Nat.read(d),U32.read(r),Nat.read(b),rest,telemetry,probes,mining,limits)
    case _: usage()

def enabled(value: Result<&1,&1,U32 & String,String>) -> Bool:
  match value:
    case Done{setting}: String.eq(setting,"1")
    case Fail{error}: False{}

def probe_request(value: Result<&1,&1,U32 & String,String>) -> Maybe<&2,Nat>:
  match value:
    case Done{setting}: Nat.read(setting)
    case Fail{error}: Some{1n}

def launch_with_probes(args: List<String>, telemetry: Bool, requested: Maybe<&2,Nat>, mining: Counterexamples.Mining, limits: Envelope.Limits) -> IO(Unit):
  match requested:
    case Some{1n+p}: launch(args,telemetry,1n+p,mining,limits)
    case _: IO.die(Unit,2,"TETRIS_COUNTEREXAMPLE_PROBES must be an integer from 1 to 16")

def bounded_probes(requested: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match requested:
    case Some{+count}: Bool.pick(Maybe<&2,Nat>,Nat.is_le(count,16n),Some{count},None{})
    case None{}: None{}

def mining_name(mixed: Bool, exhaustive: Bool) -> Maybe<&2,Counterexamples.Mining>:
  match mixed exhaustive:
    case True{} _: Some{Counterexamples.Mixed{}}
    case False{} True{}: Some{Counterexamples.Exhaustive{}}
    case False{} False{}: None{}

def mining_request(value: Result<&1,&1,U32 & String,String>) -> Maybe<&2,Counterexamples.Mining>:
  match value:
    case Done{+setting}: mining_name(String.eq(setting,"mixed"),String.eq(setting,"exhaustive"))
    case Fail{error}: Some{Counterexamples.Exhaustive{}}

def launch_with_mining(args: List<String>, telemetry: Bool, probes: Maybe<&2,Nat>,
  mining: Maybe<&2,Counterexamples.Mining>, limits: Maybe<&2,Envelope.Limits>) -> IO(Unit):
  match mining limits:
    case Some{selected} Some{bounds}: launch_with_probes(args,telemetry,probes,selected,bounds)
    case None{} _: IO.die(Unit,2,"TETRIS_COUNTEREXAMPLE_MINER must be exhaustive or mixed")
    case _ None{}: IO.die(Unit,2,"TETRIS_MAX_HEIGHT and TETRIS_MAX_HOLES must be nonnegative integers within board capacity")

def bounded_request(max_height: Maybe<&2,Nat>, max_holes: Maybe<&2,Nat>) -> Maybe<&2,Envelope.Limits>:
  match max_height max_holes:
    case Some{+height} Some{+holes}:
      +capacity = Nat.mul(Game.cols(),Nat.sub(Game.rows(),1n))
      Bool.pick(Maybe<&2,Envelope.Limits>,Bool.and(Nat.is_le(height,Game.rows()),Nat.is_le(holes,capacity)),
        Some{Envelope.Bounded{height,holes}},None{})
    case _ _: None{}

def limits_request(height: Result<&1,&1,U32 & String,String>,
  holes: Result<&1,&1,U32 & String,String>) -> Maybe<&2,Envelope.Limits>:
  match height holes:
    case Fail{error} Fail{error}: Some{Envelope.Unbounded{}}
    case Done{value} Fail{error}: bounded_request(Nat.read(value),Some{Nat.mul(Game.cols(),Nat.sub(Game.rows(),1n))})
    case Fail{error} Done{value}: bounded_request(Some{Game.rows()},Nat.read(value))
    case Done{top} Done{count}: bounded_request(Nat.read(top),Nat.read(count))

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    setting : Result<&1,&1,U32 & String,String> <- IO.get_env("TETRIS_TRAINING_METRICS")
    probes : Result<&1,&1,U32 & String,String> <- IO.get_env("TETRIS_COUNTEREXAMPLE_PROBES")
    miner : Result<&1,&1,U32 & String,String> <- IO.get_env("TETRIS_COUNTEREXAMPLE_MINER")
    height : Result<&1,&1,U32 & String,String> <- IO.get_env("TETRIS_MAX_HEIGHT")
    holes : Result<&1,&1,U32 & String,String> <- IO.get_env("TETRIS_MAX_HOLES")
    launch_with_mining(args,enabled(setting),bounded_probes(probe_request(probes)),mining_request(miner),limits_request(height,holes))
