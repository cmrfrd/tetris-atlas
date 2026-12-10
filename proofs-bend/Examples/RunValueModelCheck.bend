# Emit native numerical results for the independent reference.
import Base
import ../Training/Model.bend as Model
import ../Training/Train.bend as Train
import ./ValueFixtures.bend as Fixtures

def emit_number(value: F32) -> IO(Unit):
  IO.print(F32.show(value))

def emit_vector(n: Nat, +index: U32, cells: Array<F32>, finish: Array<F32> -> IO(Unit)) -> IO(Unit):
  match n:
    case 0n: finish(cells)
    case 1n+p:
      Train.read(IO(Unit),index,cells,buffer => value =>
        do IO<Unit>:
          Unit <- emit_number(value)
          emit_vector(p,U32.add(index,1),buffer,finish))

def input_fixture(indices: +List<U32>, cells: Array<F32>) -> Array<F32>:
  match indices:
    case Nil{}: cells
    case Con{index,rest}: input_fixture(rest,Array.set(F32,cells,index,1.0))

def emit_forward(result: Model.Forward, next: Model.Model -> Array<F32> -> IO(Unit)) -> IO(Unit):
  Model.Forward{model,activations,logit,active} = result
  do IO<Unit>:
    Unit <- IO.print("forward")
    Unit <- emit_number(logit)
    emit_vector(214n,0,input_fixture(active,Array.new(F32,8n,0.0)),unused =>
      emit_vector(192n,214,activations,buffer =>
        emit_vector(64n,407,buffer,rest => emit_vector(64n,0,rest,last => next(model,last)))))

def forward_samples(samples: +List<Train.Sample>, model: Model.Model, scratch: Array<F32>,
  finish: Model.Model -> IO(Unit)) -> IO(Unit):
  match samples:
    case Nil{}: finish(model)
    case Con{Train.Sample{turn,target},rest}:
      emit_forward(Model.forward(model,turn,scratch),
        parameters => buffer => forward_samples(rest,parameters,buffer,finish))

def emit_adam(step: Train.Step, tag: String, finish: Train.Learner -> IO(Unit)) -> IO(Unit):
  Train.Step{state,loss} = step
  Train.Learner{model,first,second,count,beta1,beta2} = state
  Model.Model{weights} = model
  do IO<Unit>:
    Unit <- IO.print(tag)
    Unit <- emit_number(loss)
    emit_vector(Model.parameter_count(),0,weights,parameters =>
      emit_vector(Model.parameter_count(),0,first,means =>
        emit_vector(Model.parameter_count(),0,second,variances =>
          finish(Train.Learner{Model.Model{parameters},means,variances,count,beta1,beta2}))))

def emit_gradients(result: Train.Batch, finish: Model.Model -> IO(Unit)) -> IO(Unit):
  Train.Batch{model,scratch,gradient,total_loss,count,metrics} = result
  do IO<Unit>:
    Unit <- IO.print("gradient")
    emit_vector(Model.parameter_count(),0,gradient,buffer => finish(model))

def split_step(samples: +List<Train.Sample>, pending: Train.Accumulator) -> Train.Step:
  match samples:
    case Nil{}: Train.finish(0.001,pending)
    case Con{head,tail}:
      first = Train.accumulate_microbatch([head],pending)
      empty = Train.accumulate_microbatch([],first)
      Train.finish(0.001,Train.accumulate_microbatch(tail,empty))

def check_split() -> IO(Unit):
  emit_adam(split_step(Fixtures.samples(),Train.begin(Train.init(19))),"split1",done => IO.pure(Unit,Unit{}))

def parity() -> IO(Unit):
  forward_samples(Fixtures.samples(),Model.init(19),Model.scratch(),parameters =>
    emit_gradients(Train.batch(Fixtures.samples(),Train.begin_batch(parameters)),model =>
      emit_adam(Train.train_step(0.001,Fixtures.samples(),Train.Learner{model,Train.gradients(),Train.gradients(),0n,1.0,1.0}),"adam1",state =>
        emit_adam(Train.train_step(0.001,Fixtures.samples(),state),"adam2",done => check_split()))))

def overfit_step(result: Train.Step, next: Train.Learner -> IO(Unit)) -> IO(Unit):
  Train.Step{learner,loss} = result
  do IO<Unit>:
    Unit <- emit_number(loss)
    next(learner)

def overfit(n: Nat, state: Train.Learner) -> IO(Unit):
  match n:
    case 0n: IO.pure(Unit,Unit{})
    case 1n+p: overfit_step(Train.train_step(0.005,Fixtures.samples(),state),next => overfit(p,next))

def run(mode: Bool) -> IO(Unit):
  match mode:
    case False{}: parity()
    case True{}: overfit(60n,Train.init(19))

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(Nat.is_lt(1n,List.length(&1,String,args)))
