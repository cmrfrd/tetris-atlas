import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Math
import ./CodecQuery.bend as Sum
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweepGroups.bend as GroupProof
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepLabelStats.bend as StatsProof
import ./CodecRowSweepLabelStatsLaws.bend as Stats
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepMatrix.bend as MatrixProof
import ./CodecRowSweepPhysical.bend as PhysicalProof
import ./CodecRowSweepPhysicalLaws.bend as Physical
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepLabelMatrixLaws.bend as Laws

def group_count(+n: Nat,+mask: Word(n),+source: Sweep.State,+dropped: Nat,+opened: Nat,+left: Nat,
  active: {Groups.active(source) == Cells.count(n,mask) : Nat},
  fits: {Nat.is_le(dropped,Groups.active(source)) == True{} : Bool},
  width: {Binomial.holes_in(n,mask) == Nat.add(opened,left) : Nat}) ->
  {Nat.mul(Binomial.choices(opened,left),Nat.mul(Groups.drop_weight(dropped,source),1n)) ==
    Board.count(n,Labels.fills(n,mask,dropped,opened)) : Nat}:
  +kept = Groups.keep(dropped,source)
  +current = Groups.active(source)
  +old = Groups.drop_weight(dropped,source)
  +new = Binomial.choices(opened,left)
  +count = Board.count(n,Labels.fills(n,mask,dropped,opened))
  +total = Nat.add(dropped,kept)
  +partition = Equal.trans(Nat,Cells.count(n,mask),current,total,Equal.sym(Nat,current,Cells.count(n,mask),active),
    Equal.sym(Nat,total,current,A.sub_partition(current,dropped,fits)))
  Equal.trans(Nat,Nat.mul(new,Nat.mul(old,1n)),Nat.mul(new,old),count,
    Equal.cong(Nat,Nat,n => Nat.mul(new,n),Nat.mul(old,1n),old,Math.mul_one(old)),
    Equal.trans(Nat,Nat.mul(new,old),Nat.mul(old,new),count,Math.mul_comm(new,old),
      Equal.sym(Nat,count,Nat.mul(old,new),Labels.codec_row_sweep_labelled_weight(n,mask,dropped,kept,opened,left,partition,width))))

def open_head(+n: Nat,+left: Nat,+opened: Nat,+dropped: Nat,+mask: Word(n),+source: Sweep.State,
  +cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  active: {Groups.active(source) == Cells.count(n,mask) : Nat},
  fits: {Nat.is_le(dropped,Groups.active(source)) == True{} : Bool},
  width: {Binomial.holes_in(n,mask) == Nat.add(opened,left) : Nat}) ->
  {Groups.open_contribution(left,opened,Groups.keep(dropped,source),dropped,Nat.mul(Groups.drop_weight(dropped,source),1n),
    n,cap,modulus_tail,row,source,at) == Laws.concrete_group(n,dropped,opened,Laws.Fiber{mask,source,cap,modulus_tail,row,at}) : Nat}:
  +group = Board.count(n,Labels.fills(n,mask,dropped,opened))
  +weight = Nat.mul(Binomial.choices(opened,left),Nat.mul(Groups.drop_weight(dropped,source),1n))
  Equal.cong(Nat,Nat,amount => Transfer.choices(n,cap,modulus_tail,row,source,
    Groups.opened_group(~Nat,opened,Groups.keep(dropped,source),dropped,amount,source),at),
    weight,group,group_count(n,mask,source,dropped,opened,left,active,fits,width))

def open_sum(+n: Nat,+left: Nat,+opened: Nat,+dropped: Nat,+mask: Word(n),+source: Sweep.State,
  +cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  +active: {Groups.active(source) == Cells.count(n,mask) : Nat},
  +fits: {Nat.is_le(dropped,Groups.active(source)) == True{} : Bool},
  +width: {Binomial.holes_in(n,mask) == Nat.add(opened,left) : Nat}) ->
  {Groups.open_count(left,opened,Groups.keep(dropped,source),dropped,Nat.mul(Groups.drop_weight(dropped,source),1n),
    n,cap,modulus_tail,row,source,at) == Laws.open_groups(n,left,opened,dropped,Laws.Fiber{mask,source,cap,modulus_tail,row,at}) : Nat}:
  match left:
    case 0n:
      open_head(n,0n,opened,dropped,mask,source,cap,modulus_tail,row,at,active,fits,width)
    case 1n++k:
      +fiber : Laws.Fiber<n> = Laws.Fiber{mask,source,cap,modulus_tail,row,at}
      +kept = Groups.keep(dropped,source)
      +weight = Nat.mul(Groups.drop_weight(dropped,source),1n)
      +original_head = Groups.open_contribution(1n+k,opened,kept,dropped,weight,n,cap,modulus_tail,row,source,at)
      +original_tail = Groups.open_count(k,1n+opened,kept,dropped,weight,n,cap,modulus_tail,row,source,at)
      +new_width = Equal.trans(Nat,Binomial.holes_in(n,mask),Nat.add(opened,1n+k),Nat.add(1n+opened,k),width,A.add_succ(opened,k))
      Sum.sum_exact(original_head,original_tail,Laws.concrete_group(n,dropped,opened,fiber),Laws.open_groups(n,k,1n+opened,dropped,fiber),
        open_head(n,1n+k,opened,dropped,mask,source,cap,modulus_tail,row,at,active,fits,width),
        open_sum(n,k,1n+opened,dropped,mask,source,cap,modulus_tail,row,at,active,fits,new_width))

def drop_head(+n: Nat,+dropped: Nat,+mask: Word(n),+source: Sweep.State,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  +active: {Groups.active(source) == Cells.count(n,mask) : Nat},
  fits: {Nat.is_le(dropped,Groups.active(source)) == True{} : Bool}) ->
  {Groups.drop_contribution(dropped,1n,n,cap,modulus_tail,row,source,at) ==
    Laws.open_groups(n,Nat.sub(n,Groups.active(source)),0n,dropped,Laws.Fiber{mask,source,cap,modulus_tail,row,at}) : Nat}:
  +open_left = Nat.sub(n,Groups.active(source))
  +actual_left = Nat.sub(n,Cells.count(n,mask))
  +inactive = Binomial.holes_in(n,mask)
  +matches = Equal.trans(Nat,open_left,actual_left,inactive,
    Equal.cong(Nat,Nat,n_active => Nat.sub(n,n_active),Groups.active(source),Cells.count(n,mask),active),
    Stats.codec_row_sweep_labelled_inactive(n,mask))
  open_sum(n,open_left,0n,dropped,mask,source,cap,modulus_tail,row,at,active,fits,Equal.sym(Nat,open_left,inactive,matches))

def drop_sum(+n: Nat,+left: Nat,+dropped: Nat,+mask: Word(n),+source: Sweep.State,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  +active: {Groups.active(source) == Cells.count(n,mask) : Nat},
  +within: {Nat.is_le(Nat.add(dropped,left),Groups.active(source)) == True{} : Bool}) ->
  {Groups.drop_count(left,dropped,1n,n,cap,modulus_tail,row,source,at) ==
    Laws.drop_groups(n,left,dropped,Laws.Fiber{mask,source,cap,modulus_tail,row,at}) : Nat}:
  match left:
    case 0n:
      drop_head(n,dropped,mask,source,cap,modulus_tail,row,at,active,
        GroupProof.opening_fits(0n,dropped,0n,Groups.active(source),within))
    case 1n++k:
      +started = Groups.active(source)
      +fiber : Laws.Fiber<n> = Laws.Fiber{mask,source,cap,modulus_tail,row,at}
      Sum.sum_exact(Groups.drop_contribution(dropped,1n,n,cap,modulus_tail,row,source,at),
        Groups.drop_count(k,1n+dropped,1n,n,cap,modulus_tail,row,source,at),
        Laws.open_groups(n,Laws.unopened(n,fiber),0n,dropped,fiber),Laws.drop_groups(n,k,1n+dropped,fiber),
        drop_head(n,dropped,mask,source,cap,modulus_tail,row,at,active,
          GroupProof.opening_fits(1n+k,dropped,0n,started,within)),
        drop_sum(n,k,1n+dropped,mask,source,cap,modulus_tail,row,at,active,
          GroupProof.next_opening_fits(k,dropped,0n,started,within)))

def Laws.codec_row_sweep_labelled_matrix_exact(n,mask,index,cap,modulus_tail,row,at,active):
  +source = Groups.source_state(cap,modulus_tail,index)
  drop_sum(n,Sweep.room(cap,source),0n,mask,source,cap,modulus_tail,row,at,active,GroupProof.drop_fits_active(cap,source))

def Laws.codec_row_sweep_labelled_group_contribution(n,mask,cells,dropped,opened,cap,modulus_tail,row,first,holes,residue,at,admitted):
  +active = Cells.count(n,mask)
  +source : Sweep.State = Sweep.State{active,first,holes,residue}
  +fiber : Laws.Fiber<n> = Laws.Fiber{mask,source,cap,modulus_tail,row,at}
  +count = Board.count(n,Labels.fills(n,mask,dropped,opened))
  +next = Nat.add(active,opened)
  +occupied = Nat.add(Nat.sub(active,dropped),opened)
  +one = Transfer.choices(n,cap,modulus_tail,row,source,Sweep.Change{next,occupied,dropped,1n},at)
  +concrete = Physical.physical_choices(n,cap,modulus_tail,row,mask,cells,first,holes,residue,1n,at)
  Equal.trans(Nat,Laws.concrete_group(n,dropped,opened,fiber),Nat.mul(one,count),Nat.mul(concrete,count),
    (%A.add_zero(count) : {Transfer.choices(n,cap,modulus_tail,row,source,Sweep.Change{next,occupied,dropped,_},at) ==
      Nat.mul(one,count) : Nat}
     MatrixProof.choices_scales(n,cap,modulus_tail,row,source,next,occupied,dropped,1n,count,at)),
    Equal.cong(Nat,Nat,w => Nat.mul(w,count),one,concrete,
      Equal.sym(Nat,concrete,one,Physical.codec_row_sweep_physical_group_exact(n,cap,modulus_tail,row,mask,cells,first,holes,residue,
        dropped,opened,1n,at,admitted))))
