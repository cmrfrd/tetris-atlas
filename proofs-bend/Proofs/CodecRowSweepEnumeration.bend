import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Math
import ./CodecConvolution.bend as Conv
import ./CodecRowSweepLabelMatrix.bend as MatrixProof
import ./CodecRowSweepMatrix.bend as Matrix
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepPhysicalLaws.bend as Physical
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecRowWordList.bend as WordProof
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepEnumerationLaws.bend as Laws

def scalar_indicator(+value: Nat,admitted: Bool) -> {Nat.mul(value,Board.size(admitted)) == Bool.pick(Nat,admitted,value,0n) : Nat}:
  match admitted:
    case False{}: Conv.mul_zero(value)
    case True{}: Math.mul_one(value)

def row_of(group: Laws.Group) -> Laws.Row:
  Laws.Group{row,_,_} = group
  row

def projected_score(+group: Laws.Group,+bits: Words.Bits(),+passes: Bool,
  known: {Laws.accept(group,bits) == passes : Bool}) ->
  {Bool.pick(Nat,passes,Laws.word_score(row_of(group),bits),0n) == Bool.pick(Nat,passes,Laws.one(group),0n) : Nat}:
  match group passes:
    case _ False{}: {==}
    case Laws.Group{Laws.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+constraints,+target},+dropped,+opened} True{}:
      Physical.codec_row_sweep_physical_group_exact(n,cap,modulus_tail,constraints,mask,Words.read(n,bits),first,holes,residue,dropped,opened,1n,target,known)

def score_agrees(+group: Laws.Group,+bits: Words.Bits()) ->
  {Laws.restrict(group,bits) == Nat.mul(Laws.one(group),Laws.indicator(group,bits)) : Nat}:
  Laws.Group{+row,+dropped,+opened} = group
  +one = Laws.one(group)
  +pass = Laws.accept(group,bits)
  +weighted = Nat.mul(one,Laws.indicator(group,bits))
  +picked = Bool.pick(Nat,pass,one,0n)
  +actual = Laws.restrict(group,bits)
  Equal.trans(Nat,actual,picked,weighted,projected_score(group,bits,pass,{==}),
    Equal.sym(Nat,weighted,picked,scalar_indicator(one,pass)))

def filter_width(filter: Words.Filter) -> Nat:
  Words.Filter{width,_} = filter
  width

def table_of(+filter: Words.Filter) -> Board.Table<filter_width(filter)>:
  Words.Filter{_,tree} = filter
  tree

def group_is_product(+group: Laws.Group) ->
  {Laws.group_count(group) == Nat.mul(Laws.one(group),Board.count(filter_width(Laws.filter(group)),table_of(Laws.filter(group)))) : Nat}:
  Laws.Group{Laws.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+row,+at},+dropped,+opened} = group
  +active = Cells.count(n,mask)
  +source : Sweep.State = Sweep.State{active,first,holes,residue}
  +count = Board.count(n,Labels.fills(n,mask,dropped,opened))
  +next = Nat.add(active,opened)
  +pop = Nat.add(Nat.sub(active,dropped),opened)
  +one = Transfer.choices(n,cap,modulus_tail,row,source,Sweep.Change{next,pop,dropped,1n},at)
  %A.add_zero(count) :
    {Transfer.choices(n,cap,modulus_tail,row,source,Sweep.Change{next,pop,dropped,_},at) == Nat.mul(one,count) : Nat}
  Matrix.choices_scales(n,cap,modulus_tail,row,source,next,pop,dropped,1n,count,at)

def Laws.codec_row_sweep_group_enumerated_exact(row,dropped,opened):
  Laws.Row{+n,+mask,+first,+holes,+residue,+cap,+modulus_tail,+constraints,+target} = row
  +group : Laws.Group = Laws.Group{row,dropped,opened}
  +list = Words.words(n)
  +table = Labels.fills(n,mask,dropped,opened)
  +count = Board.count(n,table)
  +one = Laws.one(group)
  +weighted = Finite.sum(~Words.Bits(),~Laws.Group,~c => word => Nat.mul(Laws.one(c),Laws.indicator(c,word)),list,group)
  +members = Finite.sum(~Words.Bits(),~Laws.Group,~Laws.indicator,list,group)
  +listed = Finite.sum(~Words.Bits(),~Words.Filter,~Words.score,list,Words.Filter{n,table})
  +observed = Finite.sum(~Words.Bits(),~Laws.Group,~g => bits => Laws.restrict(g,bits),list,group)
  +total = Laws.group_count(group)
  +matches = Equal.trans(Nat,members,listed,count,
    Finite.codec_finite_sum_context(~Words.Bits(),~Laws.Group,~Words.Filter,~Laws.filter,~Words.score,list,group),
    Words.codec_row_words_counted_sum(n,table,Labels.codec_row_sweep_labelled_counted(n,mask,dropped,opened)))
  Equal.trans(Nat,observed,weighted,total,
    Finite.codec_finite_sum_cong(~Words.Bits(),~Laws.Group,~g => bits => Laws.restrict(g,bits),~c => word => Nat.mul(Laws.one(c),Laws.indicator(c,word)),~score_agrees,list,group),
    Equal.trans(Nat,weighted,Nat.mul(one,members),total,
      Finite.codec_finite_sum_factor(~Words.Bits(),~Laws.Group,~Laws.indicator,~Laws.one,list,group),
      Equal.trans(Nat,Nat.mul(one,members),Nat.mul(one,count),total,
        Equal.cong(Nat,Nat,n => Nat.mul(one,n),members,count,matches),
        Equal.sym(Nat,total,Nat.mul(one,count),group_is_product(group)))))
