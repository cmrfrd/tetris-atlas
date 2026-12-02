import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeConvolutionLaws.bend as Conv
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepTraceLaws.bend as Trace

# 381. Explicit board histories of the unrestricted sweep

def Layout(n: Nat) -> Data:
  +List<Word(1n+n)>

def Histories(n: Nat) -> Data:
  +List<Layout(n)>

type Population<-n: Nat> is Data:
  Population{leading: Bool, bins: Free.Bins<Histories(n)>}

def zero_rows(+n: Nat,depth: Nat) -> Layout(n):
  match depth:
    case 0n: []
    case 1n+k: Con{Word.zero(1n+n),zero_rows(n,k)}

def effective(+n: Nat,depth: Nat,leading: Bool,bins: Free.Bins<Histories(n)>) -> Free.Bins<Histories(n)>:
  match leading bins:
    case False{} saved: saved
    case True{} Free.Bins{a,b,c,d}: Free.Bins{Con{zero_rows(n,depth),a},b,c,d}

def attach(+n: Nat,+row: Word(1n+n),layouts: Histories(n),tail: Histories(n)) -> Histories(n):
  match layouts:
    case Nil{}: tail
    case Con{head,rest}: Con{Con{row,head},attach(n,row,rest,tail)}

def record(+n: Nat,allowed: Bool,row: Word(1n+n),layouts: Histories(n),tail: Histories(n)) -> Histories(n):
  match allowed:
    case False{}: tail
    case True{}: attach(n,row,layouts,tail)

def expand(+n: Nat,+modulus: Nat,+need: Nat,+row: Free.Row,+layouts: Histories(n),
  words: +List<Words.Bits()>,+tail: Histories(n)) -> Histories(n):
  match row words:
    case _ Nil{}: tail
    case Free.Row{+zero,+one,+full,+occupied,above} Con{bits,rest}:
      +cells = Words.read(n,bits)
      +filled = Cells.count(n,cells)
      record(n,Physical.allowed_row(1n+n,modulus,need,zero,full,occupied,filled),WCon{False{},cells},layouts,
        record(n,Physical.allowed_row(1n+n,modulus,need,one,full,occupied,1n+filled),WCon{True{},cells},layouts,
          expand(n,modulus,need,Free.Row{zero,one,full,occupied,above},layouts,rest,tail)))

def history_bin(-n: Nat,need: Nat,bins: Free.Bins<Histories(n)>) -> Histories(n):
  match need bins:
    case 0n Free.Bins{a,_,_,_}: a
    case 1n Free.Bins{_,b,_,_}: b
    case 2n Free.Bins{_,_,c,_}: c
    case 3n+k Free.Bins{_,_,_,d}: d

def outputs(+n: Nat,+modulus: Nat,+target: Nat,+row: Free.Row,+bins: Free.Bins<Histories(n)>,lanes: +List<Nat>) -> Histories(n):
  match lanes:
    case Nil{}: []
    case Con{+prior,rest}:
      expand(n,modulus,Conv.row_residue(modulus,target,prior),row,history_bin(n,prior,bins),
        Words.words(n),outputs(n,modulus,target,row,bins,rest))

def extend_bins(+n: Nat,radix: Residue.Radix,+row: Free.Row,+bins: Free.Bins<Histories(n)>) -> Free.Bins<Histories(n)>:
  match radix:
    case Residue.Mod1{}:
      Free.Bins{outputs(n,1n,0n,row,bins,Conv.lanes(Residue.Mod1{})),[],[],[]}
    case Residue.Mod2{}:
      +lanes = Conv.lanes(Residue.Mod2{})
      Free.Bins{outputs(n,2n,0n,row,bins,lanes),outputs(n,2n,1n,row,bins,lanes),[],[]}
    case Residue.Mod4{}:
      +lanes = Conv.lanes(Residue.Mod4{})
      Free.Bins{outputs(n,4n,0n,row,bins,lanes),outputs(n,4n,1n,row,bins,lanes),
        outputs(n,4n,2n,row,bins,lanes),outputs(n,4n,3n,row,bins,lanes)}

def advance(+n: Nat,depth: Nat,radix: Residue.Radix,+row: Free.Row,population: Population<n>) -> Population<n>:
  Population{+leading,bins} = population
  Population{Bool.and(leading,Free.may_be_empty(row)),extend_bins(n,radix,row,effective(n,depth,leading,bins))}

def run(+n: Nat,left: Nat,+depth: Nat,+radix: Residue.Radix,+context: Trace.Context,population: Population<n>) -> Population<n>:
  match left:
    case 0n: population
    case 1n++k: run(n,k,1n+depth,radix,context,advance(n,depth,radix,Trace.row(context,k),population))

def readout(+n: Nat,depth: Nat,need: Nat,population: Population<n>) -> Histories(n):
  Population{leading,bins} = population
  history_bin(n,need,effective(n,depth,leading,bins))

def size(+n: Nat,layouts: Histories(n)) -> Nat:
  List.length(&2,Layout(n),layouts)

def sizes(+n: Nat,bins: Free.Bins<Histories(n)>) -> Free.Bins<Nat>:
  Free.Bins{a,b,c,d} = bins
  Free.Bins{size(n,a),size(n,b),size(n,c),size(n,d)}

def counts(+n: Nat,population: Population<n>) -> Free.Totals<Nat>:
  Population{leading,bins} = population
  Free.Totals{leading,sizes(n,bins)}

def scalar_scan(+n: Nat,rows: Nat,radix: Residue.Radix,context: Trace.Context,initial: Free.Totals<Nat>) -> Free.Totals<Nat>:
  Trace.Context{_,_,ones,zeros,common,occupied} = context
  Free.scan(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,rows,n,1n+Residue.quota(radix),ones,zeros,common,occupied,initial,0n,1n)

# Guarantees: each supported native update gives the lengths of explicitly extended row histories, keeping its separate leading possibility.
# Why it matters: the invariant preserves exact multiplicity, the empty history, and all supported remainder lanes.
law codec_free_history_advance:
  for +n: Nat
  for +depth: Nat
  for +radix: Residue.Radix
  for +row: Free.Row
  for +population: Population<n>
  {Free.advance(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,n,1n+Residue.quota(radix),row,counts(n,population),0n,1n) ==
    counts(n,advance(n,depth,radix,row,population)) : Free.Totals<Nat>}

# Guarantees: from the empty seed, the initialized scalar scan gives the length of the explicit history list at the desired residue.
# Why it matters: a full catalog bridge can now reason about actual rows while comparing to the production tally.
law codec_free_history_count:
  for +n: Nat
  for +rows: Nat
  for +radix: Residue.Radix
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  -context : Trace.Context = Trace.Context{0n,Residue.quota(radix),ones,zeros,common,occupied}
  -seed : Population<n> = Population{True{},Free.Bins{[],[],[],[]}}
  {Free.count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,n,1n+Residue.quota(radix),need,ones,zeros,common,occupied) ==
    size(n,readout(n,rows,need,run(n,rows,0n,radix,context,seed))) : Nat}
