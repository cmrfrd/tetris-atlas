# Backpropagation and Adam for the fixed residual value model.
import Base
import ../Tetris/Game.bend as Game
import ./Model.bend as Model
import ./Metrics.bend as Metrics

type Sample is Data:
  Sample{turn: Game.Turn, target: F32}

type Learner is Type:
  Learner{model: Model.Model, first: Array<F32>, second: Array<F32>, step: Nat, beta1_power: F32, beta2_power: F32}

type Backward is Type:
  Backward{weights: Array<F32>, activations: Array<F32>, deltas: Array<F32>, gradient: Array<F32>}

type Batch is Type:
  Batch{model: Model.Model, scratch: Array<F32>, gradient: Array<F32>, loss: F32, count: Nat, metrics: Maybe<&2,Metrics.Totals>}

# Owns one in-progress batch and the unchanged Adam state until it is applied.
type Accumulator is Type:
  Accumulator{batch: Batch, first: Array<F32>, second: Array<F32>, step: Nat, beta1_power: F32, beta2_power: F32}

type Step is Type:
  Step{learner: Learner, loss: F32}

def read_result(-R: Type, item: Array<F32> & F32, then: Array<F32> -> F32 -> R) -> R:
  (cells,value) = item
  then(cells,value)

def read(-R: Type, index: U32, cells: Array<F32>, then: Array<F32> -> F32 -> R) -> R:
  read_result(R,Array.get(F32,cells,index),then)

def gradients() -> Array<F32>:
  Array.new(F32,15n,0.0)

def init(seed: U32) -> Learner:
  Learner{Model.init(seed),gradients(),gradients(),0n,1.0,1.0}

def softplus_tail(logit: F32) -> F32:
  F32.log(F32.add(1.0,F32.exp(F32.neg(F32.abs(logit)))))

# Soft-target binary cross-entropy from the logit.
def loss(+logit: F32, target: F32) -> F32:
  F32.add(F32.sub(Model.relu(logit),F32.mul(logit,target)),softplus_tail(logit))

def add_cell(index: U32, update: F32, read: Array<F32> & F32) -> Array<F32>:
  (cells,old) = read
  Array.set(F32,cells,index,F32.add(old,update))

def add_at(+index: U32, update: F32, cells: Array<F32>) -> Array<F32>:
  add_cell(index,update,Array.get(F32,cells,index))

# Carry the coefficient and source reads into the next iteration.
def backward_cells(n: Nat, +w: U32, +x: U32, +delta: F32, weight: Array<F32> & F32,
  activation: Array<F32> & F32, deltas: Array<F32>, gradient: Array<F32>) -> Backward:
  match n weight activation:
    case 0n Tuple{weights,bias} Tuple{activations,unused}:
      Backward{weights,activations,deltas,add_at(w,delta,gradient)}
    case 1n+p Tuple{weights,coefficient} Tuple{activations,input}:
      +next_w = U32.add(w,1)
      +next_x = U32.add(x,1)
      backward_cells(p,next_w,next_x,delta,Array.get(F32,weights,next_w),Array.get(F32,activations,next_x),
        add_at(x,F32.mul(delta,coefficient),deltas),add_at(w,F32.mul(delta,input),gradient))

def backward_inputs(n: Nat, +w: U32, +x: U32, delta: F32, buffers: Backward) -> Backward:
  Backward{weights,activations,deltas,gradient} = buffers
  backward_cells(n,w,x,delta,Array.get(F32,weights,w),Array.get(F32,activations,x),deltas,gradient)

def backward_row_if(zero: Bool, width: Nat, w: U32, x: U32, delta: F32, buffers: Backward) -> Backward:
  match zero:
    case True{}: buffers
    case False{}: backward_inputs(width,w,x,delta,buffers)

def backward_row(width: Nat, w: U32, x: U32, +delta: F32, buffers: Backward) -> Backward:
  backward_row_if(F32.is_eq(delta,0.0),width,w,x,delta,buffers)

def backward_rows(n: Nat, +width: Nat, +w: U32, +x: U32, +y: U32, buffers: Backward) -> Backward:
  match n buffers:
    case 0n pass: pass
    case 1n+p Backward{weights,activations,deltas,gradient}:
      read(Backward,y,deltas,adjoints => delta =>
        backward_rows(p,width,U32.add(w,U32.from_nat(1n+width)),x,U32.add(y,1),
          backward_row(width,w,x,delta,Backward{weights,activations,adjoints,gradient})))

def backward_layer(+input: Nat, +output: Nat, layer: Model.Layer<input,output>, buffers: Backward) -> Backward:
  Model.Layer{w,x,y} = layer
  backward_rows(output,input,w,x,y,buffers)

# Input features are constants. Only occupied features and bias need a
# weight gradient, and the input itself does not need an adjoint.
def input_gradient(indices: +List<U32>, +w: U32, +width: U32, +delta: F32, gradient: Array<F32>) -> Array<F32>:
  match indices:
    case Nil{}: add_at(U32.add(w,width),delta,gradient)
    case Con{index,rest}: input_gradient(rest,w,width,delta,add_at(U32.add(w,index),delta,gradient))

# ReLU masks the adjoints of inactive units. Skip their entire weight row.
def input_gradient_if(zero: Bool, indices: +List<U32>, w: U32, width: U32, delta: F32,
  gradient: Array<F32>) -> Array<F32>:
  match zero:
    case True{}: gradient
    case False{}: input_gradient(indices,w,width,delta,gradient)

def input_gradient_rows(n: Nat, +width: U32, +indices: +List<U32>, +w: U32, +y: U32,
  buffers: Backward) -> Backward:
  match n buffers:
    case 0n pass: pass
    case 1n+p Backward{weights,activations,deltas,gradient}:
      read(Backward,y,deltas,adjoints => +delta =>
        input_gradient_rows(p,width,indices,U32.add(w,U32.add(1,width)),U32.add(y,1),
          Backward{weights,activations,adjoints,
            input_gradient_if(F32.is_eq(delta,0.0),indices,w,width,delta,gradient)}))

def backward_input_layer(+input: Nat, output: Nat, layer: Model.Layer<input,output>, indices: +List<U32>,
  buffers: Backward) -> Backward:
  Model.Layer{w,x,y} = layer
  input_gradient_rows(output,U32.from_nat(input),indices,w,y,buffers)

def relu_gradient(active: Bool, delta: F32) -> F32:
  match active:
    case False{}: 0.0
    case True{}: delta

def relu_backward(n: Nat, +index: U32, buffers: Backward) -> Backward:
  match n buffers:
    case 0n pass: pass
    case 1n+p Backward{weights,activations,deltas,gradient}:
      read(Backward,index,activations,scratch => activation =>
        read(Backward,index,deltas,adjoints => delta =>
          relu_backward(p,U32.add(index,1),Backward{weights,scratch,
            Array.set(F32,adjoints,index,relu_gradient(F32.is_gt(activation,0.0),delta)),gradient})))

def gate_adjoints(+index: U32, value: F32, +gate: F32, +upstream: F32, deltas: Array<F32>) -> Array<F32>:
  +p = Model.sigmoid(gate)
  +swish = F32.mul(gate,p)
  slope = F32.add(p,F32.mul(swish,F32.sub(1.0,p)))
  for_value = Array.set(F32,deltas,U32.add(278,index),F32.mul(upstream,swish))
  Array.set(F32,for_value,U32.add(407,index),F32.mul(F32.mul(upstream,value),slope))

def gate_backward(n: Nat, +index: U32, buffers: Backward) -> Backward:
  match n buffers:
    case 0n pass: pass
    case 1n+p Backward{weights,activations,deltas,gradient}:
      read(Backward,U32.add(278,index),activations,values => value =>
        read(Backward,U32.add(407,index),values,scratch => gate =>
          read(Backward,index,deltas,adjoints => delta =>
            gate_backward(p,U32.add(index,1),
              Backward{weights,scratch,gate_adjoints(index,value,gate,delta,adjoints),gradient}))))

def skip_backward(buffers: Backward) -> Backward:
  Backward{weights,activations,deltas,gradient} = buffers
  Backward{weights,activations,Model.skip_add(64n,342,214,deltas),gradient}

def recover(buffers: Backward, total_loss: F32, count: Nat, metrics: Maybe<&2,Metrics.Totals>) -> Batch:
  Backward{weights,activations,deltas,gradient} = buffers
  Batch{Model.Model{weights},activations,gradient,total_loss,count,metrics}

def accumulate(turn: Game.Turn, +target: F32, values: Model.Forward, gradient: Array<F32>, total_loss: F32,
  count: Nat, metrics: Maybe<&2,Metrics.Totals>) -> Batch:
  Model.Forward{model,activations,+logit,features} = values
  Model.Model{weights} = model
  +prediction = Model.sigmoid(logit)
  delta = F32.sub(prediction,target)
  deltas = Array.set(F32,Model.scratch(),Model.output_index(),delta)
  output = backward_layer(64n,1n,Model.output_layer(),Backward{weights,activations,deltas,gradient})
  residual = backward_layer(64n,64n,Model.residual_layer(),skip_backward(output))
  gate = backward_layer(64n,64n,Model.gate_layer(),gate_backward(64n,0,residual))
  value = backward_layer(64n,64n,Model.value_layer(),gate)
  input = backward_input_layer(214n,64n,Model.input_layer(),features,relu_backward(64n,214,value))
  +positive = Model.relu(logit)
  +tail = softplus_tail(logit)
  sample_loss = F32.add(F32.sub(positive,F32.mul(logit,target)),tail)
  recover(input,F32.add(total_loss,sample_loss),1n+count,Metrics.record(metrics,turn,prediction,logit,positive,tail,target))

def add_sample(sample: Sample, state: Batch) -> Batch:
  Sample{+turn,target} = sample
  Batch{model,scratch,gradient,total_loss,count,metrics} = state
  accumulate(turn,target,Model.forward(model,turn,scratch),gradient,total_loss,count,metrics)

def batch(samples: +List<Sample>, state: Batch) -> Batch:
  match samples:
    case Nil{}: state
    case Con{sample,rest}: batch(rest,add_sample(sample,state))

type AdamBuffers is Type:
  AdamBuffers{weights: Array<F32>, first: Array<F32>, second: Array<F32>, gradient: Array<F32>}

type AdamRates is Data:
  AdamRates{learning_rate: F32, scale: F32, first_correction: F32, second_correction: F32}

def moment(weight: F32, beta: F32, incoming: F32, complement: F32) -> F32:
  F32.add(F32.mul(beta,weight),F32.mul(complement,incoming))

def weight_update(weight: F32, first: F32, second: F32, rates: AdamRates) -> F32:
  AdamRates{lr,scale,bc1,bc2} = rates
  corrected_mean = F32.div(first,bc1)
  corrected_variance = F32.div(second,bc2)
  F32.sub(weight,F32.div(F32.mul(lr,corrected_mean),F32.add(F32.sqrt(corrected_variance),0.00000001)))

def adam_cell(+index: U32, +rates: AdamRates, +gradient: F32, +weight: F32, old_first: F32,
  old_second: F32, buffers: AdamBuffers) -> AdamBuffers:
  AdamRates{lr,scale,bc1,bc2} = rates
  AdamBuffers{weights,first,second,gradients} = buffers
  +g = F32.mul(gradient,scale)
  +m = moment(old_first,0.9,g,0.1)
  +v = moment(old_second,0.999,F32.mul(g,g),0.001)
  AdamBuffers{Array.set(F32,weights,index,weight_update(weight,m,v,rates)),
    Array.set(F32,first,index,m),Array.set(F32,second,index,v),gradients}

def adam(n: Nat, +index: U32, +rates: AdamRates, buffers: AdamBuffers) -> AdamBuffers:
  match n buffers:
    case 0n done: done
    case 1n+p AdamBuffers{weights,first,second,gradient}:
      read(AdamBuffers,index,gradient,grads => g =>
        read(AdamBuffers,index,weights,params => w =>
          read(AdamBuffers,index,first,means => m =>
            read(AdamBuffers,index,second,variances => v =>
              adam(p,U32.add(index,1),rates,
                adam_cell(index,rates,g,w,m,v,AdamBuffers{params,means,variances,grads}))))))

def complete_step(step: Nat, beta1: F32, beta2: F32, average_loss: F32, buffers: AdamBuffers) -> Step:
  AdamBuffers{weights,first,second,unused} = buffers
  Step{Learner{Model.Model{weights},first,second,step,beta1,beta2},average_loss}

def update(step: Nat, +beta1: F32, +beta2: F32, lr: F32, +scale: F32, first: Array<F32>, second: Array<F32>, result: Batch) -> Step:
  Batch{model,scratch,gradient,total_loss,count,metrics} = result
  Model.Model{weights} = model
  rates : AdamRates = AdamRates{lr,scale,F32.sub(1.0,beta1),F32.sub(1.0,beta2)}
  complete_step(step,beta1,beta2,F32.mul(scale,total_loss),adam(Model.parameter_count(),0,rates,AdamBuffers{weights,first,second,gradient}))

def begin_batch_with_metrics(model: Model.Model, metrics: Maybe<&2,Metrics.Totals>) -> Batch:
  Batch{model,Model.scratch(),gradients(),0.0,0n,metrics}

def begin_batch(model: Model.Model) -> Batch:
  begin_batch_with_metrics(model,None{})

def begin_with_metrics(state: Learner, metrics: Maybe<&2,Metrics.Totals>) -> Accumulator:
  Learner{model,first,second,step,beta1,beta2} = state
  Accumulator{begin_batch_with_metrics(model,metrics),first,second,step,beta1,beta2}

def begin(state: Learner) -> Accumulator:
  begin_with_metrics(state,None{})

def accumulate_microbatch(samples: +List<Sample>, pending: Accumulator) -> Accumulator:
  Accumulator{input,first,second,step,beta1,beta2} = pending
  Accumulator{batch(samples,input),first,second,step,beta1,beta2}

def finish(lr: F32, pending: Accumulator) -> Step:
  match pending:
    case Accumulator{Batch{model,scratch,gradient,loss,0n,metrics},first,second,step,beta1,beta2}:
      Step{Learner{model,first,second,step,beta1,beta2},0.0}
    case Accumulator{Batch{model,scratch,gradient,loss,1n+p,metrics},first,second,step,beta1,beta2}:
      +count : Nat = 1n+p
      scale = F32.div(1.0,F32.from_nat(count))
      update(1n+step,F32.mul(beta1,0.9),F32.mul(beta2,0.999),lr,scale,first,second,
        Batch{model,scratch,gradient,loss,count,metrics})

def train_step(lr: F32, samples: +List<Sample>, state: Learner) -> Step:
  finish(lr,accumulate_microbatch(samples,begin(state)))
