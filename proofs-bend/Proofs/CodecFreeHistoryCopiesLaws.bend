import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeConvolutionLaws.bend as Conv
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowWordListLaws.bend as Words

# 383. Exact occurrences under an unrestricted row extension

def copies(+n: Nat,+wanted: History.Layout(n),layouts: History.Histories(n)) -> Nat:
  match layouts:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Free.flag(Match.same_rows(n,wanted,head)),copies(n,wanted,tail))

def permitted(+n: Nat,+modulus: Nat,+need: Nat,options: Free.Row,fill: Bool,cells: Word(n)) -> Bool:
  match options fill:
    case Free.Row{zero,_,full,occupied,_} False{}:
      Physical.allowed_row(1n+n,modulus,need,zero,full,occupied,Cells.count(n,cells))
    case Free.Row{_,one,full,occupied,_} True{}:
      Physical.allowed_row(1n+n,modulus,need,one,full,occupied,1n+Cells.count(n,cells))

# Guarantees: extending a single source bin contributes exactly the prior layout multiplicity if the wanted row passes.
# Why it matters: each suffix is enumerated exactly once, so the row loop neither drops nor duplicates matching completions.
law codec_free_history_extension_copies:
  for +n: Nat
  for +modulus: Nat
  for +need: Nat
  for +options: Free.Row
  for +fill: Bool
  for +row: Word(n)
  for +prior: History.Layout(n)
  for +layouts: History.Histories(n)
  for +tail: History.Histories(n)
  -wanted : History.Layout(n) = Con{WCon{fill,row},prior}
  {copies(n,wanted,History.expand(n,modulus,need,options,layouts,Words.words(n),tail)) ==
    Nat.add(Bool.pick(Nat,permitted(n,modulus,need,options,fill,row),copies(n,prior,layouts),0n),copies(n,wanted,tail)) : Nat}

def contributions(+n: Nat,+modulus: Nat,+target: Nat,+options: Free.Row,+fill: Bool,+row: Word(n),
  +prior: History.Layout(n),+bins: Free.Bins<History.Histories(n)>,sources: +List<Nat>) -> Nat:
  match sources:
    case Nil{}: 0n
    case Con{+source,tail}:
      Nat.add(Bool.pick(Nat,permitted(n,modulus,Conv.row_residue(modulus,target,source),options,fill,row),
        copies(n,prior,History.history_bin(n,source,bins)),0n),
        contributions(n,modulus,target,options,fill,row,prior,bins,tail))

# Guarantees: each source contributes the wanted predecessor multiplicity exactly when the wanted word goes to the chosen destination.
# Why it matters: this is the recurrence needed to prove exact occurrences throughout the unrestricted scan.
law codec_free_history_output_copies:
  for +n: Nat
  for +modulus: Nat
  for +target: Nat
  for +options: Free.Row
  for +fill: Bool
  for +row: Word(n)
  for +prior: History.Layout(n)
  for +bins: Free.Bins<History.Histories(n)>
  for +sources: +List<Nat>
  {copies(n,Con{WCon{fill,row},prior},History.outputs(n,modulus,target,options,bins,sources)) ==
    contributions(n,modulus,target,options,fill,row,prior,bins,sources) : Nat}

def started_test(+n: Nat,options: Free.Row,fill: Bool,cells: Word(n)) -> Bool:
  match options fill:
    case Free.Row{zero,_,full,occupied,_} False{}: Bool.and(zero,Free.allows_row(1n+n,Cells.count(n,cells),full,occupied,True{}))
    case Free.Row{_,one,full,occupied,_} True{}: Bool.and(one,Free.allows_row(1n+n,1n+Cells.count(n,cells),full,occupied,True{}))

# Guarantees: a wanted physical row passes the bin test exactly when it passes the started-row geometry and reaches the target residue.
# Why it matters: the occurrence recurrence can now reason about the actual extension independently of the rotated bin index.
law codec_free_history_output_gate:
  for +n: Nat
  for +quota: Nat
  for +target: Nat
  for +source: Nat
  for +options: Free.Row
  for +fill: Bool
  for +row: Word(n)
  for fits: {Nat.is_le(quota,3n) == True{} : Bool}
  for destination: {Nat.is_le(target,quota) == True{} : Bool}
  for origin: {Nat.is_le(source,quota) == True{} : Bool}
  -modulus : Nat = 1n+quota
  -cells = Cells.count(1n+n,WCon{fill,row})
  {permitted(n,modulus,Conv.row_residue(modulus,target,source),options,fill,row) ==
    Bool.and(started_test(n,options,fill,row),Nat.is_eq(target,Nat.mod(Nat.add(source,cells),modulus))) : Bool}

def at_source(+n: Nat,+prior: History.Layout(n),+bins: Free.Bins<History.Histories(n)>,
  +wanted: Nat,+mass: Nat,+seen: Nat) -> Data:
  {copies(n,prior,History.history_bin(n,seen,bins)) == Bool.pick(Nat,Physical.same_lane(seen,wanted),mass,0n) : Nat}

def OneSource(+n: Nat,+prior: History.Layout(n),+bins: Free.Bins<History.Histories(n)>,+wanted: Nat,+mass: Nat) -> Data:
  Sigma<&2,&2,at_source(n,prior,bins,wanted,mass,0n),_ =>
    Sigma<&2,&2,at_source(n,prior,bins,wanted,mass,1n),_ =>
      Sigma<&2,&2,at_source(n,prior,bins,wanted,mass,2n),_ => at_source(n,prior,bins,wanted,mass,3n)>>>

# Guarantees: a history located in a single valid source lane can contribute only there and only through its next physical row.
# Why it matters: this removes the residue grouping from the occurrence induction for a specific layout.
law codec_free_history_single_source_copies:
  for +n: Nat
  for +radix: Residue.Radix
  for +source: Nat
  for +target: Nat
  for +options: Free.Row
  for +fill: Bool
  for +row: Word(n)
  for +prior: History.Layout(n)
  for +bins: Free.Bins<History.Histories(n)>
  for +mass: Nat
  for valid: {Nat.is_le(source,Residue.quota(radix)) == True{} : Bool}
  for located: OneSource(n,prior,bins,source,mass)
  -modulus : Nat = 1n+Residue.quota(radix)
  -gate = permitted(n,modulus,Conv.row_residue(modulus,target,source),options,fill,row)
  {copies(n,Con{WCon{fill,row},prior},History.outputs(n,modulus,target,options,bins,Conv.lanes(radix))) ==
    Bool.pick(Nat,gate,mass,0n) : Nat}

def leading_match(+n: Nat,depth: Nat,leading: Bool,need: Nat,wanted: History.Layout(n)) -> Bool:
  match leading need:
    case True{} 0n: Match.same_rows(n,wanted,History.zero_rows(n,depth))
    case _ _: False{}

# Guarantees: putting the separate empty history back adds one copy exactly for the all-zero layout in residue zero.
# Why it matters: exact layout multiplicity must include the deferred empty history without mixing it into nonempty bins.
law codec_free_history_effective_copies:
  for +n: Nat
  for +depth: Nat
  for +leading: Bool
  for +need: Nat
  for +wanted: History.Layout(n)
  for +bins: Free.Bins<History.Histories(n)>
  {copies(n,wanted,History.history_bin(n,need,History.effective(n,depth,leading,bins))) ==
    Nat.add(Free.flag(leading_match(n,depth,leading,need,wanted)),copies(n,wanted,History.history_bin(n,need,bins))) : Nat}
