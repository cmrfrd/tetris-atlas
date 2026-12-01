import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepAdvance.bend as AdvanceProof
import ./CodecRowSweepAdvanceLaws.bend as Advance
import ./CodecRowSweepFinishLaws.bend as Laws

def next_total(~D: Data,~add: D -> D -> D,~mass: D -> Nat,~sum: Transfer.Additive(~D,~add,~mass),
  +left: Nat,+stride: Nat,+index: Nat,+source: View.Tree<D>,+prior: D,
  result: {mass(Sweep.total(~D,~add,left,stride,Nat.add(index,stride),
      Array.get(D,View.build(D,source),U32.from_nat(Nat.add(index,stride))),add(prior,Advance.coefficient(~D,source,index)))) ==
    Nat.add(mass(add(prior,Advance.coefficient(~D,source,index))),
      Laws.lane_sum(~D,~mass,left,stride,Nat.add(index,stride),source)) : Nat}) ->
  {mass(Sweep.total(~D,~add,1n+left,stride,index,Array.get(D,View.build(D,source),U32.from_nat(index)),prior)) ==
    Nat.add(mass(prior),Laws.lane_sum(~D,~mass,1n+left,stride,index,source)) : Nat}:
  -table = View.build(D,source)
  +value = Advance.coefficient(~D,source,index)
  +entry = U32.from_nat(index)
  +next = Nat.add(index,stride)
  +tail = Laws.lane_sum(~D,~mass,left,stride,next,source)
  -remainder = Sweep.total(~D,~add,left,stride,next,Array.get(D,table,U32.from_nat(next)),add(prior,value))
  %Equal.sym(Array<D> & D,Array.get(D,table,entry),(table,value),AdvanceProof.source_read(~D,index,source)) :
    {mass(Sweep.total(~D,~add,1n+left,stride,index,_,prior)) == Nat.add(mass(prior),Nat.add(mass(value),tail)) : Nat}
  Equal.trans(Nat,mass(remainder),Nat.add(mass(add(prior,value)),tail),Nat.add(mass(prior),Nat.add(mass(value),tail)),result,
    Equal.trans(Nat,Nat.add(mass(add(prior,value)),tail),Nat.add(Nat.add(mass(prior),mass(value)),tail),
      Nat.add(mass(prior),Nat.add(mass(value),tail)),
      Equal.cong(Nat,Nat,n => Nat.add(n,tail),mass(add(prior,value)),Nat.add(mass(prior),mass(value)),sum(prior,value)),
      A.add_assoc(mass(prior),mass(value),tail)))

def Laws.codec_row_sweep_total_exact(D,add,mass,sum,left,stride,index,source,prior):
  match left:
    case 0n:
      -table = View.build(D,source)
      +value = Advance.coefficient(~D,source,index)
      %Equal.sym(Array<D> & D,Array.get(D,table,U32.from_nat(index)),(table,value),AdvanceProof.source_read(~D,index,source)) :
        {mass(Sweep.total(~D,~add,0n,stride,index,_,prior)) == Nat.add(mass(prior),mass(value)) : Nat}
      sum(prior,value)
    case 1n++k:
      next_total(~D,~add,~mass,~sum,k,stride,index,source,prior,
        Laws.codec_row_sweep_total_exact(~D,~add,~mass,~sum,k,stride,Nat.add(index,stride),source,add(prior,Advance.coefficient(~D,source,index))))

def Laws.codec_row_sweep_finish_exact(D,add,mass,sum,suffix,cap,modulus_tail,need,source,zero_value,zero):
  +left = Bounds.finish_last(suffix,cap)
  +stride = {1n+modulus_tail : Nat}
  +count = Laws.lane_sum(~D,~mass,left,stride,need,source)
  -result = Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,stride},need,View.build(D,source),zero_value)
  Equal.trans(Nat,mass(result),Nat.add(mass(zero_value),count),count,
    Laws.codec_row_sweep_total_exact(~D,~add,~mass,~sum,left,stride,need,source,zero_value),
    Equal.cong(Nat,Nat,n => Nat.add(n,count),mass(zero_value),0n,zero))
