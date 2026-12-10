# Versioned, fixed-size little-endian learner state. The host publishes closed files atomically.
import Base
import ./Model.bend as Model
import ./Train.bend as Train

type Saved is Type:
  Saved{learner: Train.Learner, seed: U32}

type ReadVector is Type:
  ReadVector{array: Array<F32>, rest: +List<U32>}

type Metadata is Data:
  Metadata{step: Nat, seed: U32, beta1: F32, beta2: F32}

# TKSG in little-endian byte order.
def magic() -> U32:
  1196641108

def byte_count() -> U32:
  U32.mul(4,U32.add(6,U32.mul(3,U32.from_nat(Model.parameter_count()))))

def word_bytes(+word: U32, rest: +List<U32>) -> +List<U32>:
  Con{U32.and(word,255),Con{U32.and(U32.shrn(word,8n),255),
    Con{U32.and(U32.shrn(word,16n),255),Con{U32.shrn(word,24n),rest}}}}

def word_at(a: U32,b: U32,c: U32,d: U32) -> U32:
  U32.or(U32.or(a,U32.shln(b,8n)),U32.or(U32.shln(c,16n),U32.shln(d,24n)))

def as_float(word: U32) -> F32:
  U32{bits} = word
  F32{bits}

def finite(word: U32) -> Bool:
  U32.is_ne(U32.and(word,2139095040),2139095040)

def append_vector(remaining: Nat, array: Array<F32>, bytes: +List<U32>, next: +List<U32> -> IO(Unit)) -> IO(Unit):
  match remaining:
    case 0n: next(bytes)
    case 1n++p:
      Train.read(IO(Unit),U32.from_nat(p),array,buffer => value =>
        append_vector(p,buffer,word_bytes(F32.bits(value),bytes),next))

def close_written(result: File & Result<&1,&1,U32 & String,Unit>) -> IO(Unit):
  (file,outcome) = result
  do IO<Unit>:
    Unit <- File.close(file)
    IO.pass(Unit,outcome)

def write_bytes(path: String, bytes: +List<U32>) -> IO(Unit):
  do IO<Unit>:
    file : File <- IO.try(File,File.open(path,"x"))
    result : File & Result<&1,&1,U32 & String,Unit> <- File.write_bytes(file,bytes)
    close_written(result)

def header(step: Nat, seed: U32, beta1: F32, beta2: F32, weights: +List<U32>) -> +List<U32>:
  moments = word_bytes(F32.bits(beta1),word_bytes(F32.bits(beta2),weights))
  word_bytes(magic(),word_bytes(U32.from_nat(Model.parameter_count()),
    word_bytes(U32.from_nat(step),word_bytes(seed,moments))))

def encode(path: String, seed: U32, learner: Train.Learner) -> IO(Unit):
  Train.Learner{model,first,second,step,beta1,beta2} = learner
  Model.Model{weights} = model
  +length = Model.parameter_count()
  append_vector(length,second,[],v_bytes =>
    append_vector(length,first,v_bytes,m_bytes =>
      append_vector(length,weights,m_bytes,w_bytes =>
        write_bytes(path,header(step,seed,beta1,beta2,w_bytes)))))

def invalid(-A: Type) -> IO(A):
  IO.die(A,2,"invalid or truncated value-model checkpoint")

def read_cell(good: Bool, index: U32, value: U32, rest: +List<U32>, array: Array<F32>,
  next: +List<U32> -> Array<F32> -> Maybe<&1,ReadVector>) -> Maybe<&1,ReadVector>:
  match good:
    case False{}: None{}
    case True{}: next(rest,Array.set(F32,array,index,as_float(value)))

def decode_vector(n: Nat, +index: U32, bytes: +List<U32>, array: Array<F32>) -> Maybe<&1,ReadVector>:
  match n bytes:
    case 0n rest: Some{ReadVector{array,rest}}
    case 1n+p Con{a,Con{b,Con{c,Con{d,rest}}}}:
      +value = word_at(a,b,c,d)
      read_cell(finite(value),index,value,rest,array,
        tail => buffer => decode_vector(p,U32.add(index,1),tail,buffer))
    case 1n+p _: None{}

def decoded_second(meta: Metadata, weights: Array<F32>, first: Array<F32>, result: Maybe<&1,ReadVector>) -> IO(Saved):
  Metadata{step,seed,beta1,beta2} = meta
  match result:
    case Some{ReadVector{second,Nil{}}}:
      IO.pure(Saved,Saved{Train.Learner{Model.Model{weights},first,second,step,beta1,beta2},seed})
    case _: invalid(Saved)

def decoded_first(+meta: Metadata, weights: Array<F32>, result: Maybe<&1,ReadVector>) -> IO(Saved):
  match result:
    case None{}: invalid(Saved)
    case Some{ReadVector{first,rest}}:
      decoded_second(meta,weights,first,decode_vector(Model.parameter_count(),0,rest,Train.gradients()))

def decoded_weights(+meta: Metadata, result: Maybe<&1,ReadVector>) -> IO(Saved):
  match result:
    case None{}: invalid(Saved)
    case Some{ReadVector{weights,rest}}:
      decoded_first(meta,weights,decode_vector(Model.parameter_count(),0,rest,Train.gradients()))

def valid_power(+bits: U32) -> Bool:
  +value = as_float(bits)
  Bool.and(finite(bits),Bool.and(F32.is_ge(value,0.0),F32.is_le(value,1.0)))

def header_valid(accepted: Bool, +meta: Metadata, payload: +List<U32>) -> IO(Saved):
  match accepted:
    case False{}: invalid(Saved)
    case True{}: decoded_weights(meta,decode_vector(Model.parameter_count(),0,payload,Train.gradients()))

def decode_header(tag: U32, count: U32, step: U32, seed: U32, +beta1: U32, +beta2: U32,
  payload: +List<U32>) -> IO(Saved):
  accepted = Bool.and(U32.is_eq(tag,magic()),Bool.and(U32.is_eq(count,U32.from_nat(Model.parameter_count())),
    Bool.and(valid_power(beta1),valid_power(beta2))))
  header_valid(accepted,Metadata{U32.to_nat(step),seed,as_float(beta1),as_float(beta2)},payload)

def decode(payload: +List<U32>) -> IO(Saved):
  match payload:
    case Con{a0,Con{a1,Con{a2,Con{a3,Con{b0,Con{b1,Con{b2,Con{b3,Con{c0,Con{c1,Con{c2,Con{c3,Con{d0,Con{d1,Con{d2,Con{d3,Con{e0,Con{e1,Con{e2,Con{e3,Con{f0,Con{f1,Con{f2,Con{f3,rest}}}}}}}}}}}}}}}}}}}}}}}}:
      decode_header(word_at(a0,a1,a2,a3),word_at(b0,b1,b2,b3),word_at(c0,c1,c2,c3),
        word_at(d0,d1,d2,d3),word_at(e0,e1,e2,e3),word_at(f0,f1,f2,f3),rest)
    case _: invalid(Saved)

def close_read(result: File & Result<&1,&1,U32 & String,+List<U32>>) -> IO(Saved):
  (file,outcome) = result
  do IO<Saved>:
    Unit <- File.close(file)
    bytes : +List<U32> <- IO.pass(+List<U32>,outcome)
    decode(bytes)

def read(path: String) -> IO(Saved):
  do IO<Saved>:
    file : File <- IO.try(File,File.open(path,"r"))
    result : File & Result<&1,&1,U32 & String,+List<U32>> <- File.read_bytes(file,U32.add(byte_count(),1))
    close_read(result)
