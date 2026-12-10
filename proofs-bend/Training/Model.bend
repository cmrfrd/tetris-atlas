# Fixed residual value MLP. Each weight row stores its bias after the coefficients.
import Base
import ../Tetris/Game.bend as Game
import ./Features.bend as Features

type Layer<-input: Nat, -output: Nat> is Data:
  Layer{weights: U32, source: U32, destination: U32}

type Model is Type:
  Model{weights: Array<F32>}

type Dot is Type:
  Dot{weights: Array<F32>, activations: Array<F32>, value: F32}

type Forward is Type:
  Forward{model: Model, activations: Array<F32>, logit: F32, active: +List<U32>}

def input_layer() -> Layer<214n,64n>:
  Layer{0,0,214}

def value_layer() -> Layer<64n,64n>:
  Layer{13760,214,278}

def gate_layer() -> Layer<64n,64n>:
  Layer{22145,214,407}

def residual_layer() -> Layer<64n,64n>:
  Layer{17920,0,342}

def output_layer() -> Layer<64n,1n>:
  Layer{22080,342,406}

def parameter_count() -> Nat:
  26305n

def output_index() -> U32:
  406

def next_random(seed: U32) -> U32:
  U32.add(U32.mul(seed,1664525),1013904223)

def uniform(seed: U32) -> F32:
  F32.mul(U32.to_f32(U32.shrn(seed,8n)),0.000000059604644775390625)

def init_value(random: F32, bias: Bool) -> F32:
  match bias:
    case True{}: 0.0
    case False{}: F32.mul(F32.sub(random,0.5),0.1)

def initialize(n: Nat, +index: U32, seed: U32, weights: Array<F32>) -> Model:
  match n:
    case 0n: Model{weights}
    case 1n+p:
      +next = next_random(seed)
      +first = U32.is_lt(index,13760)
      +stride = U32.add(65,U32.mul(150,Bool.to_u32(first)))
      +offset = U32.sub(index,U32.mul(13760,Bool.to_u32(Bool.not(first))))
      bias = U32.is_eq(U32.mod(offset,stride),U32.sub(stride,1))
      initialize(p,U32.add(index,1),next,Array.set(F32,weights,index,init_value(uniform(next),bias)))

def init(seed: U32) -> Model:
  initialize(parameter_count(),0,seed,Array.new(F32,15n,0.0))

def dot_bias(activations: Array<F32>, total: F32, weight: Array<F32> & F32) -> Dot:
  (parameters,bias) = weight
  Dot{parameters,activations,F32.add(total,bias)}

# Carry the reads into the next iteration so each multiply-add stays in a
# direct tail call. On the final iteration the next weight is the bias.
def dot_cells(n: Nat, +w: U32, +x: U32, total: F32, weight: Array<F32> & F32,
  activation: Array<F32> & F32) -> Dot:
  match n weight activation:
    case 0n Tuple{weights,bias} Tuple{activations,unused}:
      Dot{weights,activations,F32.add(total,bias)}
    case 1n+p Tuple{weights,coefficient} Tuple{activations,input}:
      +next_w = U32.add(w,1)
      +next_x = U32.add(x,1)
      dot_cells(p,next_w,next_x,F32.add(total,F32.mul(coefficient,input)),
        Array.get(F32,weights,next_w),Array.get(F32,activations,next_x))

def dot(n: Nat, +w: U32, +x: U32, total: F32, weights: Array<F32>, activations: Array<F32>) -> Dot:
  dot_cells(n,w,x,total,Array.get(F32,weights,w),Array.get(F32,activations,x))

def relu(value: F32) -> F32:
  F32.max(0.0,value)

def write_projection(index: U32, row: Dot, next: Array<F32> -> Array<F32> -> Dot) -> Dot:
  Dot{parameters,scratch,value} = row
  next(parameters,Array.set(F32,scratch,index,relu(value)))

# The first layer's features are binary. Use the set indices in their
# original order, so zero cells require no weight read or multiply.
def projection_cells(indices: +List<U32>, +w: U32, total: F32, weight: Array<F32> & F32,
  activations: Array<F32>) -> Dot:
  match indices weight:
    case Nil{} Tuple{weights,value}:
      dot_bias(activations,F32.add(total,value),Array.get(F32,weights,U32.add(w,214)))
    case Con{index,rest} Tuple{weights,value}:
      projection_cells(rest,w,F32.add(total,value),Array.get(F32,weights,U32.add(w,index)),activations)

def projection_dot(indices: +List<U32>, +w: U32, total: F32, weights: Array<F32>, activations: Array<F32>) -> Dot:
  match indices:
    case Nil{}: dot_bias(activations,total,Array.get(F32,weights,U32.add(w,214)))
    case Con{index,rest}:
      projection_cells(rest,w,total,Array.get(F32,weights,U32.add(w,index)),activations)

def projection_rows(n: Nat, +indices: +List<U32>, +w: U32, +y: U32,
  weights: Array<F32>, activations: Array<F32>) -> Dot:
  match n:
    case 0n: Dot{weights,activations,0.0}
    case 1n+p:
      write_projection(y,projection_dot(indices,w,0.0,weights,activations),
        parameters => scratch => projection_rows(p,indices,U32.add(w,215),U32.add(y,1),parameters,scratch))

def project(layer: Layer<214n,64n>, indices: +List<U32>, weights: Array<F32>, scratch: Array<F32>) -> Dot:
  Layer{w,x,y} = layer
  projection_rows(64n,indices,w,y,weights,scratch)

type Coefficients is Type:
  Coefficients{weights: Array<F32>, value: F32, gate: F32}

type GateDot is Type:
  GateDot{weights: Array<F32>, activations: Array<F32>, value: F32, gate: F32}

def paired_coefficients(value: F32, gate: Array<F32> & F32) -> Coefficients:
  (weights,coefficient) = gate
  Coefficients{weights,value,coefficient}

def read_gate(index: U32, value: Array<F32> & F32) -> Coefficients:
  (weights,coefficient) = value
  paired_coefficients(coefficient,Array.get(F32,weights,index))

def read_coefficients(value: U32, gate: U32, weights: Array<F32>) -> Coefficients:
  read_gate(gate,Array.get(F32,weights,value))

# The two dense projections share an activation read per coefficient.
# Each sum visits its own weights in the original order.
def paired_dot(n: Nat, +w: U32, +g: U32, +x: U32, value: F32, gate: F32,
  coefficients: Coefficients, activation: Array<F32> & F32) -> GateDot:
  match n coefficients activation:
    case 0n Coefficients{weights,v_bias,g_bias} Tuple{scratch,unused}:
      GateDot{weights,scratch,F32.add(value,v_bias),F32.add(gate,g_bias)}
    case 1n+p Coefficients{weights,v_weight,g_weight} Tuple{scratch,+input}:
      +next_w = U32.add(w,1)
      +next_g = U32.add(g,1)
      +next_x = U32.add(x,1)
      paired_dot(p,next_w,next_g,next_x,F32.add(value,F32.mul(v_weight,input)),
        F32.add(gate,F32.mul(g_weight,input)),read_coefficients(next_w,next_g,weights),
        Array.get(F32,scratch,next_x))

def write_pair(+index: U32, row: GateDot, next: Array<F32> -> Array<F32> -> Dot) -> Dot:
  GateDot{weights,scratch,value,gate} = row
  with_value = Array.set(F32,scratch,U32.add(278,index),value)
  next(weights,Array.set(F32,with_value,U32.add(407,index),gate))

def paired_rows(n: Nat, +value: U32, +gate: U32, +source: U32, +index: U32,
  weights: Array<F32>, scratch: Array<F32>) -> Dot:
  match n:
    case 0n: Dot{weights,scratch,0.0}
    case 1n+p:
      row = paired_dot(64n,value,gate,source,0.0,0.0,read_coefficients(value,gate,weights),
        Array.get(F32,scratch,source))
      write_pair(index,row,params => buffer =>
        paired_rows(p,U32.add(value,65),U32.add(gate,65),source,U32.add(index,1),params,buffer))

def gate_projections(value: Layer<64n,64n>, gate: Layer<64n,64n>, input: Dot) -> Dot:
  Layer{v_first,source,v_out} = value
  Layer{g_first,g_source,g_out} = gate
  Dot{weights,scratch,unused} = input
  paired_rows(64n,v_first,g_first,source,0,weights,scratch)

def skip_write(index: U32, x: F32, read: Array<F32> & F32) -> Array<F32>:
  (buffer,y) = read
  Array.set(F32,buffer,index,F32.add(x,y))

def skip_read(+right: U32, read: Array<F32> & F32) -> Array<F32>:
  (buffer,x) = read
  skip_write(right,x,Array.get(F32,buffer,right))

def skip_add(n: Nat, +left: U32, +right: U32, activations: Array<F32>) -> Array<F32>:
  match n:
    case 0n: activations
    case 1n+p:
      skip_add(p,U32.add(left,1),U32.add(right,1),skip_read(right,Array.get(F32,activations,left)))

def scratch() -> Array<F32>:
  Array.new(F32,9n,0.0)

def write_residual(index: U32, projected: F32, activation: Array<F32> & F32) -> Array<F32>:
  (scratch,skip) = activation
  Array.set(F32,scratch,index,F32.add(skip,projected))

# Add the skip before writing a residual row to scratch.
def residual_rows(n: Nat, +w: U32, +x: U32, +skip: U32, +y: U32, row: Dot) -> Dot:
  match n row:
    case 0n done: done
    case 1n+0n Dot{weights,activations,value}:
      Dot{weights,write_residual(y,value,Array.get(F32,activations,skip)),0.0}
    case 2n+p Dot{weights,activations,value}:
      +next_w = U32.add(w,65)
      +next_skip = U32.add(skip,1)
      +next_y = U32.add(y,1)
      residual_rows(1n+p,next_w,x,next_skip,next_y,
        dot(64n,next_w,x,0.0,weights,write_residual(y,value,Array.get(F32,activations,skip))))

def residual_projection(layer: Layer<64n,64n>, +skip: U32, input: Dot) -> Dot:
  Layer{+w,+x,y} = layer
  Dot{weights,activations,unused} = input
  residual_rows(64n,w,x,skip,y,dot(64n,w,x,0.0,weights,activations))

def readout(active: +List<U32>, result: Dot) -> Forward:
  Dot{weights,activations,logit} = result
  Forward{Model{weights},activations,logit,active}

def output_projection(layer: Layer<64n,1n>, active: +List<U32>, result: Dot) -> Forward:
  Layer{w,x,y} = layer
  Dot{weights,activations,unused} = result
  readout(active,dot(64n,w,x,0.0,weights,activations))

def sigmoid_side(negative: Bool, fraction: F32) -> F32:
  match negative:
    case True{}: fraction
    case False{}: F32.sub(1.0,fraction)

def sigmoid(+logit: F32) -> F32:
  +e = F32.exp(F32.neg(F32.abs(logit)))
  fraction = F32.div(e,F32.add(1.0,e))
  sigmoid_side(F32.is_lt(logit,0.0),fraction)

# The two residual projections share the first activation as input.
# Their product occupies the spare first 64 scratch slots.
def gate_cell(index: U32, value: F32, gate: Array<F32> & F32) -> Array<F32>:
  (scratch,+g) = gate
  Array.set(F32,scratch,index,F32.mul(value,F32.mul(g,sigmoid(g))))

def gate_read(+index: U32, value: Array<F32> & F32) -> Array<F32>:
  (scratch,x) = value
  gate_cell(index,x,Array.get(F32,scratch,U32.add(407,index)))

def gate_rows(n: Nat, +index: U32, scratch: Array<F32>) -> Array<F32>:
  match n:
    case 0n: scratch
    case 1n+p:
      gate_rows(p,U32.add(index,1),gate_read(index,Array.get(F32,scratch,U32.add(278,index))))

def swiglu(values: Dot) -> Dot:
  Dot{weights,activations,unused} = values
  Dot{weights,gate_rows(64n,0,activations),0.0}

def forward_features(model: Model, +indices: +List<U32>, buffer: Array<F32>) -> Forward:
  Model{weights} = model
  projection = project(input_layer(),indices,weights,buffer)
  gate = gate_projections(value_layer(),gate_layer(),projection)
  residual = residual_projection(residual_layer(),214,swiglu(gate))
  output_projection(output_layer(),indices,residual)

def forward(model: Model, turn: Game.Turn, buffer: Array<F32>) -> Forward:
  forward_features(model,Features.indices(turn),buffer)
