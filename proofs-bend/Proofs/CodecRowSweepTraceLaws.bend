import Base
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepAcceptanceLaws.bend as Accept
import ./CodecRowSweepProjectionLaws.bend as Projection

# 339. Physical row traces of the tracked sweep

type Context is Data:
  Context{cap: Nat,modulus_tail: Nat,ones: U32,zeros: U32,common: U32,occupied: U32}

type Trace<-n: Nat> is Data:
  Trace{reverse_rows: +List<Word(1n+n)>,state: History.Partial<n>}

def factor_context(quota: Nat,prefix: Factored.Prefix) -> Context:
  Factored.TailFactors{_,_,cap,_,ones,zeros,common,occupied,_} = prefix
  Context{cap,quota,ones,zeros,common,occupied}

def row(context: Context,at: Nat) -> Free.Row:
  Context{_,_,ones,zeros,common,occupied} = context
  Free.row_masks(at,ones,zeros,common,occupied)

def state(-n: Nat,trace: Trace<n>) -> History.Partial<n>:
  Trace{_,partial} = trace
  partial

def strip(-n: Nat,traces: +List<Trace<n>>) -> +List<History.Partial<n>>:
  match traces:
    case Nil{}: []
    case Con{head,tail}: Con{state(n,head),strip(n,tail)}

def include(-n: Nat,picked: Word(1n+n),prior: +List<Word(1n+n)>,next: Maybe<&2,History.Partial<n>>,
  tail: +List<Trace<n>>) -> +List<Trace<n>>:
  match next:
    case None{}: tail
    case Some{partial}: Con{Trace{Con{picked,prior},partial},tail}

def extend(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,+zero: Bool,+one: Bool,
  +prior: +List<Word(1n+n)>,+partial: History.Partial<n>,words: +List<Words.Bits()>) -> +List<Trace<n>>:
  match words:
    case Nil{}: []
    case Con{head,tail}:
      +cells = Words.read(n,head)
      include(n,WCon{False{},cells},prior,History.place(n,cap,modulus_tail,partial,cells,False{},constraints,zero),
        include(n,WCon{True{},cells},prior,History.place(n,cap,modulus_tail,partial,cells,True{},constraints,one),
          extend(n,cap,modulus_tail,constraints,zero,one,prior,partial,tail)))

def successors(+n: Nat,cap: Nat,modulus_tail: Nat,+constraints: Free.Row,trace: Trace<n>) -> +List<Trace<n>>:
  match constraints trace:
    case Free.Row{zero,one,_,_,_} Trace{prior,partial}:
      extend(n,cap,modulus_tail,constraints,zero,one,prior,partial,Words.words(n))

def advance(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,traces: +List<Trace<n>>) -> +List<Trace<n>>:
  match traces:
    case Nil{}: []
    case Con{head,tail}:
      List.append(&2,Trace<n>,successors(n,cap,modulus_tail,constraints,head),advance(n,cap,modulus_tail,constraints,tail))

def advance_at(+n: Nat,+context: Context,at: Nat,traces: +List<Trace<n>>) -> +List<Trace<n>>:
  Context{cap,modulus_tail,_,_,_,_} = context
  advance(n,cap,modulus_tail,row(context,at),traces)

def run(+left: Nat,+n: Nat,+context: Context,traces: +List<Trace<n>>) -> +List<Trace<n>>:
  match left:
    case 0n: traces
    case 1n++k: run(k,n,context,advance_at(n,context,k,traces))

def initial(+n: Nat) -> +List<Trace<n>>:
  [Trace{[],History.Partial{Word.zero(n),False{},0n,0n}}]

def bare(left: Nat,n: Nat,context: Context,items: +List<History.Partial<n>>) -> +List<History.Partial<n>>:
  Context{cap,modulus_tail,ones,zeros,common,occupied} = context
  History.run(left,n,cap,modulus_tail,ones,zeros,common,occupied,items)

# Guarantees: preserving the selected row at every branch gives exactly the original sweep after erasing the rows.
# Why it matters: the concrete population can be interpreted as explicit physical boards while retaining multiplicity and order.
law codec_row_sweep_trace_projection:
  for +left: Nat
  for +n: Nat
  for +context: Context
  for +traces: +List<Trace<n>>
  {strip(n,run(left,n,context,traces)) == bare(left,n,context,strip(n,traces)) : +List<History.Partial<n>>}

def accepted(-n: Nat,+need: Nat,traces: +List<Trace<n>>) -> Nat:
  match traces:
    case Nil{}: 0n
    case Con{Trace{_,partial},tail}:
      Nat.add(Free.flag(Nat.is_eq(Accept.residue(n,partial),need)),accepted(n,need,tail))

# Guarantees: under the valid residue bound, the tracked physical tally equals direct acceptance over explicitly recorded row words.
# Why it matters: subsequent proofs can inspect or replay each history's full row sequence.
law codec_row_sweep_trace_tally:
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  {Projection.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied) ==
    accepted(n,need,run(rows,n,Context{cap,modulus_tail,ones,zeros,common,occupied},initial(n))) : Nat}
