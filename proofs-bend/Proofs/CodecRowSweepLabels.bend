import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecWide.bend as Math
import ./CodecConvolution.bend as Conv
import ./CodecQuery.bend as Sum
import ./Equality.bend as E
import ./CodecHistogramIndex.bend as Index
import ./CodecBinomial.bend as Choice
import ./CodecBinomialLaws.bend as Binomial
import ./CodecResidual.bend as Reference
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLabelsLaws.bend as Laws

def Laws.codec_row_sweep_labelled_fills_exact(n,mask,row,drop,open):
  match n mask row drop open:
    case 0n WNil{} WNil{} _ _: {==}
    case 1n+k WCon{True{},rest} WCon{False{},tail} 0n _:
      Reference.reject_language(k,tail)
    case 1n+k WCon{True{},rest} WCon{False{},tail} 1n+old new:
      Laws.codec_row_sweep_labelled_fills_exact(k,rest,tail,old,new)
    case 1n+k WCon{True{},rest} WCon{True{},tail} 0n new:
      Laws.codec_row_sweep_labelled_fills_exact(k,rest,tail,0n,new)
    case 1n+k WCon{True{},rest} WCon{True{},tail} 1n+old new:
      Laws.codec_row_sweep_labelled_fills_exact(k,rest,tail,1n+old,new)
    case 1n++k WCon{False{},+rest} WCon{True{},+tail} old 0n:
      %Equal.sym(Bool,Board.accepted(k,Residual.rejected(k),tail),False{},Reference.reject_language(k,tail)) :
        {_ == Bool.and(Nat.is_eq(old,Laws.dropped(k,rest,tail)),False{}) : Bool}
      A.and_false(Nat.is_eq(old,Laws.dropped(k,rest,tail)))
    case 1n+k WCon{False{},rest} WCon{True{},tail} old 1n+new:
      Laws.codec_row_sweep_labelled_fills_exact(k,rest,tail,old,new)
    case 1n+k WCon{False{},rest} WCon{False{},tail} old 0n:
      Laws.codec_row_sweep_labelled_fills_exact(k,rest,tail,old,0n)
    case 1n+k WCon{False{},rest} WCon{False{},tail} old 1n+new:
      Laws.codec_row_sweep_labelled_fills_exact(k,rest,tail,old,1n+new)

def with_payment(+n: Nat,quota: Nat) -> Nat:
  match quota:
    case 0n: 0n
    case 1n+p: Choice.choice_mass(n,p)

def pick_step(+n: Nat,+quota: Nat) ->
  {Nat.add(with_payment(n,quota),Choice.choice_mass(n,quota)) == Choice.choice_mass(1n+n,quota) : Nat}:
  match quota:
    case 0n:
      Equal.cong(Nat,Nat,value => Nat.add(value,Choice.choice_mass(n,0n)),0n,Board.count(n,Choice.overflow_table(n)),
        Equal.sym(Nat,Board.count(n,Choice.overflow_table(n)),0n,Choice.overflow_count(n)))
    case 1n+p: {==}

def started_sum(+n: Nat,+quota: Nat,+other: Nat,+no: Nat,+yes: Nat,
  dropped: {no == Nat.mul(with_payment(n,quota),other) : Nat},
  kept: {yes == Nat.mul(Choice.choice_mass(n,quota),other) : Nat}) ->
  {Nat.add(no,yes) == Nat.mul(Choice.choice_mass(1n+n,quota),other) : Nat}:
  %pick_step(n,quota) : {Nat.add(no,yes) == Nat.mul(_,other) : Nat}
  +zero = with_payment(n,quota)
  +one = Choice.choice_mass(n,quota)
  +separate = Nat.add(Nat.mul(zero,other),Nat.mul(one,other))
  Equal.trans(Nat,Nat.add(no,yes),separate,Nat.mul(Nat.add(zero,one),other),
    Sum.sum_exact(no,yes,Nat.mul(zero,other),Nat.mul(one,other),dropped,kept),
    Equal.sym(Nat,Nat.mul(Nat.add(zero,one),other),separate,Math.mul_left_sum(zero,one,other)))

def unopened_sum(+n: Nat,+quota: Nat,+other: Nat,+no: Nat,+yes: Nat,
  unchanged: {no == Nat.mul(other,Choice.choice_mass(n,quota)) : Nat},
  opened: {yes == Nat.mul(other,with_payment(n,quota)) : Nat}) ->
  {Nat.add(no,yes) == Nat.mul(other,Choice.choice_mass(1n+n,quota)) : Nat}:
  %pick_step(n,quota) : {Nat.add(no,yes) == Nat.mul(other,_) : Nat}
  +zero = with_payment(n,quota)
  +one = Choice.choice_mass(n,quota)
  +copied = Nat.mul(other,one)
  +first = Nat.mul(other,zero)
  Equal.trans(Nat,Nat.add(no,yes),Nat.add(copied,first),Nat.mul(other,Nat.add(zero,one)),
    Sum.sum_exact(no,yes,copied,first,unchanged,opened),
    Equal.trans(Nat,Nat.add(copied,first),Nat.add(first,copied),Nat.mul(other,Nat.add(zero,one)),
      A.add_comm(copied,first),Equal.sym(Nat,Nat.mul(other,Nat.add(zero,one)),Nat.add(first,copied),Math.mul_right_sum(other,zero,one))))

def no_open_mass(+n: Nat,+other: Nat) -> {Board.count(n,Residual.rejected(n)) == Nat.mul(other,0n) : Nat}:
  Equal.trans(Nat,Board.count(n,Residual.rejected(n)),0n,Nat.mul(other,0n),SweepProof.rejected_mass(n),
    Equal.sym(Nat,Nat.mul(other,0n),0n,Conv.mul_zero(other)))

def Laws.codec_row_sweep_labelled_product(n,mask,drop,open):
  match n mask drop open:
    case 0n WNil{} 0n 0n: {==}
    case 0n WNil{} 0n 1n+_: {==}
    case 0n WNil{} 1n+_ 0n: {==}
    case 0n WNil{} 1n+_ 1n+_: {==}
    case 1n++k WCon{True{},+rest} 0n +new:
      started_sum(Cells.count(k,rest),0n,Choice.choice_mass(Binomial.holes_in(k,rest),new),
        Board.count(k,Residual.rejected(k)),Board.count(k,Laws.fills(k,rest,0n,new)),SweepProof.rejected_mass(k),
        Laws.codec_row_sweep_labelled_product(k,rest,0n,new))
    case 1n++k WCon{True{},+rest} 1n++old +new:
      started_sum(Cells.count(k,rest),1n+old,Choice.choice_mass(Binomial.holes_in(k,rest),new),
        Board.count(k,Laws.fills(k,rest,old,new)),Board.count(k,Laws.fills(k,rest,1n+old,new)),
        Laws.codec_row_sweep_labelled_product(k,rest,old,new),Laws.codec_row_sweep_labelled_product(k,rest,1n+old,new))
    case 1n++k WCon{False{},+rest} +old 0n:
      +other = Choice.choice_mass(Cells.count(k,rest),old)
      unopened_sum(Binomial.holes_in(k,rest),0n,other,
        Board.count(k,Laws.fills(k,rest,old,0n)),Board.count(k,Residual.rejected(k)),
        Laws.codec_row_sweep_labelled_product(k,rest,old,0n),no_open_mass(k,other))
    case 1n++k WCon{False{},+rest} +old 1n++new:
      unopened_sum(Binomial.holes_in(k,rest),1n+new,Choice.choice_mass(Cells.count(k,rest),old),
        Board.count(k,Laws.fills(k,rest,old,1n+new)),Board.count(k,Laws.fills(k,rest,old,new)),
        Laws.codec_row_sweep_labelled_product(k,rest,old,1n+new),Laws.codec_row_sweep_labelled_product(k,rest,old,new))

def Laws.codec_row_sweep_labelled_weight(n,mask,drop,kept,open,unopened,started,unstarted):
  +active = Cells.count(n,mask)
  +inactive = Binomial.holes_in(n,mask)
  +left = Choice.choice_mass(active,drop)
  +right = Choice.choice_mass(inactive,open)
  +left_count = Binomial.choices(drop,kept)
  +right_count = Binomial.choices(open,unopened)
  +root = Board.count(n,Laws.fills(n,mask,drop,open))
  +old = Equal.trans(Nat,left,Choice.choice_mass(Nat.add(drop,kept),drop),left_count,
    Equal.cong(Nat,Nat,n => Choice.choice_mass(n,drop),active,Nat.add(drop,kept),started),
    Binomial.codec_binomial_choice_count(drop,kept))
  +new = Equal.trans(Nat,right,Choice.choice_mass(Nat.add(open,unopened),open),right_count,
    Equal.cong(Nat,Nat,n => Choice.choice_mass(n,open),inactive,Nat.add(open,unopened),unstarted),
    Binomial.codec_binomial_choice_count(open,unopened))
  Equal.trans(Nat,root,Nat.mul(left,right),Nat.mul(left_count,right_count),
    Laws.codec_row_sweep_labelled_product(n,mask,drop,open),
    Equal.trans(Nat,Nat.mul(left,right),Nat.mul(left_count,right),Nat.mul(left_count,right_count),
      Equal.cong(Nat,Nat,n => Nat.mul(n,right),left,left_count,old),
      Equal.cong(Nat,Nat,n => Nat.mul(left_count,n),right,right_count,new)))

def Laws.codec_row_sweep_labelled_counted(n,mask,drop,open):
  match n mask drop open:
    case 0n WNil{} _ _: {==}
    case 1n++k WCon{True{},rest} 0n new:
      ({==},Reference.reject_counted(k),Laws.codec_row_sweep_labelled_counted(k,rest,0n,new))
    case 1n++k WCon{True{},+rest} 1n++old +new:
      ({==},Laws.codec_row_sweep_labelled_counted(k,rest,old,new),Laws.codec_row_sweep_labelled_counted(k,rest,1n+old,new))
    case 1n++k WCon{False{},rest} old 0n:
      ({==},Laws.codec_row_sweep_labelled_counted(k,rest,old,0n),Reference.reject_counted(k))
    case 1n++k WCon{False{},+rest} +old 1n++new:
      ({==},Laws.codec_row_sweep_labelled_counted(k,rest,old,1n+new),Laws.codec_row_sweep_labelled_counted(k,rest,old,new))

def Laws.codec_row_sweep_labelled_own_group(n,mask,row):
  +drop = Laws.dropped(n,mask,row)
  +open = Laws.opened(n,mask,row)
  +actual = Board.accepted(n,Laws.fills(n,mask,drop,open),row)
  +d = Nat.is_eq(drop,drop)
  +o = Nat.is_eq(open,open)
  Equal.trans(Bool,actual,Bool.and(d,o),True{},Laws.codec_row_sweep_labelled_fills_exact(n,mask,row,drop,open),
    Equal.trans(Bool,Bool.and(d,o),o,True{},
      Equal.cong(Bool,Bool,yes => Bool.and(yes,o),d,True{},SweepProof.eq_refl(drop)),SweepProof.eq_refl(open)))

def Laws.codec_row_sweep_labelled_unique_group(n,mask,row,drop,open,admitted):
  +old = Laws.dropped(n,mask,row)
  +new = Laws.opened(n,mask,row)
  +d = Nat.is_eq(drop,old)
  +o = Nat.is_eq(open,new)
  +actual = Board.accepted(n,Laws.fills(n,mask,drop,open),row)
  +profile = Equal.trans(Bool,Bool.and(d,o),actual,True{},
    Equal.sym(Bool,actual,Bool.and(d,o),Laws.codec_row_sweep_labelled_fills_exact(n,mask,row,drop,open)),admitted)
  (Index.exact_nat(drop,old,E.and_left(d,o,profile)),Index.exact_nat(open,new,E.and_right(d,o,profile)))
