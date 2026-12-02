import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepAdvance.bend as AdvanceProof
import ./CodecRowSweepAdvanceLaws.bend as Advance
import ./CodecRowSweepFinishLaws.bend as Laws

def next_total(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),+env: E,
  +left: Nat,+stride: Nat,+index: Nat,+source: View.Tree<D>,+prior: D,
  result: {mass(env,Sweep.total(~D,~add,left,stride,Nat.add(index,stride),
      Array.get(D,View.build(D,source),U32.from_nat(Nat.add(index,stride))),add(prior,Advance.coefficient(~D,source,index)))) ==
    Nat.add(mass(env,add(prior,Advance.coefficient(~D,source,index))),
      Laws.lane_sum(~D,~E,~mass,env,left,stride,Nat.add(index,stride),source)) : Nat}) ->
  {mass(env,Sweep.total(~D,~add,1n+left,stride,index,Array.get(D,View.build(D,source),U32.from_nat(index)),prior)) ==
    Nat.add(mass(env,prior),Laws.lane_sum(~D,~E,~mass,env,1n+left,stride,index,source)) : Nat}:
  -table = View.build(D,source)
  +value = Advance.coefficient(~D,source,index)
  +entry = U32.from_nat(index)
  +next = Nat.add(index,stride)
  +tail = Laws.lane_sum(~D,~E,~mass,env,left,stride,next,source)
  -remainder = Sweep.total(~D,~add,left,stride,next,Array.get(D,table,U32.from_nat(next)),add(prior,value))
  %Equal.sym(Array<D> & D,Array.get(D,table,entry),(table,value),AdvanceProof.source_read(~D,index,source)) :
    {mass(env,Sweep.total(~D,~add,1n+left,stride,index,_,prior)) == Nat.add(mass(env,prior),Nat.add(mass(env,value),tail)) : Nat}
  Equal.trans(Nat,mass(env,remainder),Nat.add(mass(env,add(prior,value)),tail),Nat.add(mass(env,prior),Nat.add(mass(env,value),tail)),result,
    Equal.trans(Nat,Nat.add(mass(env,add(prior,value)),tail),Nat.add(Nat.add(mass(env,prior),mass(env,value)),tail),
      Nat.add(mass(env,prior),Nat.add(mass(env,value),tail)),
      Equal.cong(Nat,Nat,n => Nat.add(n,tail),mass(env,add(prior,value)),Nat.add(mass(env,prior),mass(env,value)),sum(env,prior,value)),
      A.add_assoc(mass(env,prior),mass(env,value),tail)))

def Laws.codec_row_sweep_total_exact(D,add,E,mass,sum,env,left,stride,index,source,prior):
  match left:
    case 0n:
      -table = View.build(D,source)
      +value = Advance.coefficient(~D,source,index)
      %Equal.sym(Array<D> & D,Array.get(D,table,U32.from_nat(index)),(table,value),AdvanceProof.source_read(~D,index,source)) :
        {mass(env,Sweep.total(~D,~add,0n,stride,index,_,prior)) == Nat.add(mass(env,prior),mass(env,value)) : Nat}
      sum(env,prior,value)
    case 1n++k:
      next_total(~D,~add,~E,~mass,~sum,env,k,stride,index,source,prior,
        Laws.codec_row_sweep_total_exact(~D,~add,~E,~mass,~sum,env,k,stride,Nat.add(index,stride),source,add(prior,Advance.coefficient(~D,source,index))))

def Laws.codec_row_sweep_finish_exact(D,add,E,mass,sum,env,suffix,cap,modulus_tail,need,source,zero_value,zero):
  +left = Bounds.finish_last(suffix,cap)
  +stride = {1n+modulus_tail : Nat}
  +count = Laws.lane_sum(~D,~E,~mass,env,left,stride,need,source)
  -result = Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,stride},need,View.build(D,source),zero_value)
  Equal.trans(Nat,mass(env,result),Nat.add(mass(env,zero_value),count),count,
    Laws.codec_row_sweep_total_exact(~D,~add,~E,~mass,~sum,env,left,stride,need,source,zero_value),
    Equal.cong(Nat,Nat,n => Nat.add(n,count),mass(env,zero_value),0n,zero))
