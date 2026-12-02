import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecWide.bend as Math
import ./CodecConvolution.bend as Conv
import ./CodecQuery.bend as Sum
import ./CodecArrayUpdate.bend as View
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRowSweepDepositLaws.bend as Write
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepAdvanceLaws.bend as Advance
import ./CodecRowSweepAdvance.bend as AdvanceProof
import ./CodecRowSweepMatrixLaws.bend as Laws

def sum_scales(+a: Nat,+b: Nat,+left: Nat,+right: Nat,+factor: Nat,
  first: {a == Nat.mul(left,factor) : Nat},second: {b == Nat.mul(right,factor) : Nat}) ->
  {Nat.add(a,b) == Nat.mul(Nat.add(left,right),factor) : Nat}:
  +separate = Nat.add(Nat.mul(left,factor),Nat.mul(right,factor))
  +joined = Nat.mul(Nat.add(left,right),factor)
  Equal.trans(Nat,Nat.add(a,b),separate,joined,Sum.sum_exact(a,b,Nat.mul(left,factor),Nat.mul(right,factor),first,second),
    Equal.sym(Nat,joined,separate,Math.mul_left_sum(left,right,factor)))

def pick_scales(hit: Bool,+amount: Nat,+factor: Nat) ->
  {Bool.pick(Nat,hit,Nat.mul(amount,factor),0n) == Nat.mul(Bool.pick(Nat,hit,amount,0n),factor) : Nat}:
  match hit:
    case False{}: {==}
    case True{}: {==}

def credit_scales(passes: Bool,+bounds: Sweep.Bounds,+state: Sweep.State,+at: U32,+amount: Nat,+factor: Nat) ->
  {Transfer.credit(passes,bounds,state,at,Nat.mul(amount,factor)) ==
    Nat.mul(Transfer.credit(passes,bounds,state,at,amount),factor) : Nat}:
  match passes:
    case False{}: {==}
    case True{}: pick_scales(Nat.is_eq(Sweep.slot(bounds,state),U32.to_nat(at)),amount,factor)

def contribution_scales(+allowed: Bool,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,
  +next: Nat,+cells: Nat,+debit: Nat,+amount: Nat,+factor: Nat,+fill: Bool,+at: U32) ->
  {Transfer.contribution(allowed,suffix,cap,modulus_tail,row,source,Sweep.Change{next,cells,debit,Nat.mul(amount,factor)},fill,at) ==
    Nat.mul(Transfer.contribution(allowed,suffix,cap,modulus_tail,row,source,Sweep.Change{next,cells,debit,amount},fill,at),factor) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}:
      Free.Row{_,_,full,seen,above} = row
      Sweep.State{active,+first,holes,residue} = source
      +occupied = Nat.add(cells,Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,debit),Free.flag(Bool.and(first,Bool.not(fill))))
      +seen_above = Bool.or(above,Bool.or(first,Nat.is_lt(0n,active)))
      passes = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+suffix,occupied,full,seen,seen_above))
      credit_scales(passes,Sweep.Limits{suffix,cap,1n+modulus_tail},Write.destination(modulus_tail,next,first,fill,spent,occupied,residue),at,amount,factor)

def choices_scales(+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+next: Nat,+cells: Nat,+debit: Nat,
  +amount: Nat,+factor: Nat,+at: U32) ->
  {Transfer.choices(suffix,cap,modulus_tail,row,source,Sweep.Change{next,cells,debit,Nat.mul(amount,factor)},at) ==
    Nat.mul(Transfer.choices(suffix,cap,modulus_tail,row,source,Sweep.Change{next,cells,debit,amount},at),factor) : Nat}:
  Free.Row{+zero,+one,_,_,_} = row
  +plain : Sweep.Change<Nat> = Sweep.Change{next,cells,debit,amount}
  +scaled : Sweep.Change<Nat> = Sweep.Change{next,cells,debit,Nat.mul(amount,factor)}
  sum_scales(Transfer.contribution(zero,suffix,cap,modulus_tail,row,source,scaled,False{},at),
    Transfer.contribution(one,suffix,cap,modulus_tail,row,source,scaled,True{},at),
    Transfer.contribution(zero,suffix,cap,modulus_tail,row,source,plain,False{},at),
    Transfer.contribution(one,suffix,cap,modulus_tail,row,source,plain,True{},at),factor,
    contribution_scales(zero,suffix,cap,modulus_tail,row,source,next,cells,debit,amount,factor,False{},at),
    contribution_scales(one,suffix,cap,modulus_tail,row,source,next,cells,debit,amount,factor,True{},at))

def open_term_scales(+left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+amount: Nat,+factor: Nat,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+at: U32) ->
  {Groups.open_contribution(left,opened,kept,dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at) ==
    Nat.mul(Groups.open_contribution(left,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at),factor) : Nat}:
  +weight = Binomial.choices(opened,left)
  %Math.mul_assoc(weight,amount,factor) :
    {Transfer.choices(suffix,cap,modulus_tail,row,source,Groups.opened_group(~Nat,opened,kept,dropped,_,source),at) ==
      Nat.mul(Groups.open_contribution(left,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at),factor) : Nat}
  choices_scales(suffix,cap,modulus_tail,row,source,Nat.add(Groups.active(source),opened),Nat.add(kept,opened),dropped,Nat.mul(weight,amount),factor,at)

def open_scales(+left: Nat,+opened: Nat,+kept: Nat,+dropped: Nat,+amount: Nat,+factor: Nat,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+at: U32) ->
  {Groups.open_count(left,opened,kept,dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at) ==
    Nat.mul(Groups.open_count(left,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at),factor) : Nat}:
  match left:
    case 0n: open_term_scales(0n,opened,kept,dropped,amount,factor,suffix,cap,modulus_tail,row,source,at)
    case 1n++k:
      sum_scales(Groups.open_contribution(1n+k,opened,kept,dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at),
        Groups.open_count(k,1n+opened,kept,dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at),
        Groups.open_contribution(1n+k,opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at),
        Groups.open_count(k,1n+opened,kept,dropped,amount,suffix,cap,modulus_tail,row,source,at),factor,
        open_term_scales(1n+k,opened,kept,dropped,amount,factor,suffix,cap,modulus_tail,row,source,at),
        open_scales(k,1n+opened,kept,dropped,amount,factor,suffix,cap,modulus_tail,row,source,at))

def drop_term_scales(+dropped: Nat,+amount: Nat,+factor: Nat,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+at: U32) ->
  {Groups.drop_contribution(dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at) ==
    Nat.mul(Groups.drop_contribution(dropped,amount,suffix,cap,modulus_tail,row,source,at),factor) : Nat}:
  +left = Nat.sub(suffix,Groups.active(source))
  +kept = Groups.keep(dropped,source)
  +weight = Groups.drop_weight(dropped,source)
  %Math.mul_assoc(weight,amount,factor) :
    {Groups.open_count(left,0n,kept,dropped,_,suffix,cap,modulus_tail,row,source,at) ==
      Nat.mul(Groups.drop_contribution(dropped,amount,suffix,cap,modulus_tail,row,source,at),factor) : Nat}
  open_scales(left,0n,kept,dropped,Nat.mul(weight,amount),factor,suffix,cap,modulus_tail,row,source,at)

def drop_scales(+left: Nat,+dropped: Nat,+amount: Nat,+factor: Nat,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: Sweep.State,+at: U32) ->
  {Groups.drop_count(left,dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at) ==
    Nat.mul(Groups.drop_count(left,dropped,amount,suffix,cap,modulus_tail,row,source,at),factor) : Nat}:
  match left:
    case 0n: drop_term_scales(dropped,amount,factor,suffix,cap,modulus_tail,row,source,at)
    case 1n++k:
      sum_scales(Groups.drop_contribution(dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at),
        Groups.drop_count(k,1n+dropped,Nat.mul(amount,factor),suffix,cap,modulus_tail,row,source,at),
        Groups.drop_contribution(dropped,amount,suffix,cap,modulus_tail,row,source,at),
        Groups.drop_count(k,1n+dropped,amount,suffix,cap,modulus_tail,row,source,at),factor,
        drop_term_scales(dropped,amount,factor,suffix,cap,modulus_tail,row,source,at),
        drop_scales(k,1n+dropped,amount,factor,suffix,cap,modulus_tail,row,source,at))

def Laws.codec_row_sweep_source_linear(empty,amount,index,suffix,cap,modulus_tail,row,at,sound):
  match empty:
    case True{}:
      +weight = Laws.weight(index,suffix,cap,modulus_tail,row,at)
      %Equal.sym(Nat,amount,0n,sound({==})) : {0n == Nat.mul(weight,_) : Nat}
      Equal.sym(Nat,Nat.mul(weight,0n),0n,Conv.mul_zero(weight))
    case False{}:
      +source = Groups.source_state(cap,modulus_tail,index)
      +left = Sweep.room(cap,source)
      %A.add_zero(amount) :
        {Groups.source_count(False{},_,index,suffix,cap,modulus_tail,row,at) ==
          Nat.mul(Laws.weight(index,suffix,cap,modulus_tail,row,at),amount) : Nat}
      drop_scales(left,0n,1n,amount,suffix,cap,modulus_tail,row,source,at)

def Laws.codec_row_sweep_scan_matrix(D,is_zero,E,mass,sound,env,left,index,suffix,cap,modulus_tail,row,source,at):
  match left:
    case 0n: {==}
    case 1n++k:
      +value = Advance.coefficient(~D,source,index)
      +head = Advance.source_term(~D,~is_zero,~E,~mass,env,index,suffix,cap,modulus_tail,row,source,at)
      +tail = Advance.scan_count(~D,~is_zero,~E,~mass,env,k,1n+index,suffix,cap,modulus_tail,row,source,at)
      +first = Nat.mul(Laws.weight(index,suffix,cap,modulus_tail,row,at),mass(env,value))
      +rest = Laws.dot(~Laws.Source<E,D>,~Laws.numeric_coefficient(~D,~E,~mass),k,1n+index,suffix,cap,modulus_tail,row,Laws.Observed{env,source},at)
      Sum.sum_exact(head,tail,first,rest,Laws.codec_row_sweep_source_linear(is_zero(value),mass(env,value),index,suffix,cap,modulus_tail,row,at,
        yes => sound(env,value,yes)),Laws.codec_row_sweep_scan_matrix(~D,~is_zero,~E,~mass,~sound,env,k,1n+index,suffix,cap,modulus_tail,row,source,at))
