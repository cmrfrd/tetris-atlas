import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepMatrixLaws.bend as Matrix

# 335. Concrete histories for the tracked row sweep

type Partial<-n: Nat> is Data:
  Partial{started: Word(n),first: Bool,holes: Nat,residue: Nat}

def project(+n: Nat,partial: Partial<n>) -> Sweep.State:
  Partial{started,first,holes,residue} = partial
  Sweep.State{Cells.count(n,started),first,holes,residue}

def admit(-n: Nat,passes: Bool,next: Partial<n>) -> Maybe<&2,Partial<n>>:
  match passes:
    case False{}: None{}
    case True{}: Some{next}

def debit(+n: Nat,+started: Word(n),first: Bool,holes: Nat,cells: Word(n),fill: Bool) -> Nat:
  Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill))))

def place_next(+n: Nat,cap: Nat,modulus_tail: Nat,+started: Word(n),+first: Bool,holes: Nat,residue: Nat,
  +cells: Word(n),+fill: Bool,geometry: Bool) -> Maybe<&2,Partial<n>>:
  +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
  +spent = debit(n,started,first,holes,cells,fill)
  admit(n,Bool.and(Nat.is_le(spent,cap),geometry),
    Partial{Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,occupied),1n+modulus_tail)})

def place(+n: Nat,+cap: Nat,+modulus_tail: Nat,+partial: Partial<n>,+cells: Word(n),
  +fill: Bool,constraints: Free.Row,allowed: Bool) -> Maybe<&2,Partial<n>>:
  match partial constraints allowed:
    case _ _ False{}: None{}
    case Partial{+started,+first,holes,residue} Free.Row{_,_,full,here,above} True{}:
      occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))
      place_next(n,cap,modulus_tail,started,first,holes,residue,cells,fill,Free.allows_row(1n+n,occupied,full,here,previous))

def push(-n: Nat,next: Maybe<&2,Partial<n>>,rest: +List<Partial<n>>) -> +List<Partial<n>>:
  match next:
    case None{}: rest
    case Some{head}: Con{head,rest}

def extend(+n: Nat,+cap: Nat,+modulus_tail: Nat,+constraints: Free.Row,
  +partial: Partial<n>,+zero: Bool,+one: Bool,words: +List<Words.Bits()>) -> +List<Partial<n>>:
  match words:
    case Nil{}: []
    case Con{bits,tail}:
      +cells = Words.read(n,bits)
      push(n,place(n,cap,modulus_tail,partial,cells,False{},constraints,zero),
        push(n,place(n,cap,modulus_tail,partial,cells,True{},constraints,one),
          extend(n,cap,modulus_tail,constraints,partial,zero,one,tail)))

def successors(+n: Nat,cap: Nat,modulus_tail: Nat,+constraints: Free.Row,partial: Partial<n>) -> +List<Partial<n>>:
  Free.Row{zero,one,_,_,_} = constraints
  extend(n,cap,modulus_tail,constraints,partial,zero,one,Words.words(n))

def at_slot(+n: Nat,cap: Nat,modulus_tail: Nat,at: U32,partial: Partial<n>) -> Bool:
  Nat.is_eq(Sweep.slot(Sweep.Limits{n,cap,1n+modulus_tail},project(n,partial)),U32.to_nat(at))

def histogram(+n: Nat,+cap: Nat,+modulus_tail: Nat,+at: U32,items: +List<Partial<n>>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}:
      Nat.add(Free.flag(at_slot(n,cap,modulus_tail,at,head)),histogram(n,cap,modulus_tail,at,tail))

def from_source(-n: Nat,started: Word(n),source: Sweep.State) -> Partial<n>:
  Sweep.State{_,first,holes,residue} = source
  Partial{started,first,holes,residue}

# Guarantees: the concrete successor list of any compatible partial board has the exact matrix population at every destination slot.
# Why it matters: repeated expansions can retain actual started columns and count every distinct row choice through the shared recurrence.
law codec_row_sweep_successor_histogram:
  for +n: Nat
  for +partial: Partial<n>
  for +index: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +at: U32
  for +same: {Groups.source_state(cap,modulus_tail,index) == project(n,partial) : Sweep.State}
  {Matrix.weight(index,n,cap,modulus_tail,row,at) ==
    histogram(n,cap,modulus_tail,at,successors(n,cap,modulus_tail,row,partial)) : Nat}

def index(+n: Nat,+cap: Nat,+modulus_tail: Nat,partial: Partial<n>) -> Nat:
  Sweep.slot(Sweep.Limits{n,cap,1n+modulus_tail},project(n,partial))

def Fits(+n: Nat,+cap: Nat,+modulus_tail: Nat,+partial: Partial<n>) -> Data:
  Sigma<&2,&2,{Groups.source_state(cap,modulus_tail,index(n,cap,modulus_tail,partial)) == project(n,partial) : Sweep.State},
    _ => {Nat.is_le(1n+index(n,cap,modulus_tail,partial),Sweep.size(Sweep.Limits{n,cap,1n+modulus_tail})) == True{} : Bool}>

def Accepted(+n: Nat,+cap: Nat,+modulus_tail: Nat,next: Maybe<&2,Partial<n>>) -> Type:
  match next:
    case None{}: Unit
    case Some{state}: Fits(n,cap,modulus_tail,state)

# Guarantees: every accepted physical row is assigned an in-range logical slot that decodes to the exact projected state.
# Why it matters: repeated physical expansions never leave the domain of the matrix or lose a coordinate when packed.
law codec_row_sweep_successor_fits:
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +state: Partial<n>
  for +cells: Word(n)
  for +fill: Bool
  for +constraints: Free.Row
  for +allowed: Bool
  Accepted(n,cap,modulus_tail,place(n,cap,modulus_tail,state,cells,fill,constraints,allowed))

def AllFit(+n: Nat,+cap: Nat,+modulus_tail: Nat,items: +List<Partial<n>>) -> Data:
  match items:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,Fits(n,cap,modulus_tail,head),_ => AllFit(n,cap,modulus_tail,tail)>

def advance(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,items: +List<Partial<n>>) -> +List<Partial<n>>:
  match items:
    case Nil{}: []
    case Con{head,tail}:
      List.append(&2,Partial<n>,successors(n,cap,modulus_tail,row,head),advance(n,cap,modulus_tail,row,tail))

def run(rows: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  items: +List<Partial<n>>) -> +List<Partial<n>>:
  match rows:
    case 0n: items
    case 1n++k:
      run(k,n,cap,modulus_tail,ones,zeros,common,occupied,
        advance(n,cap,modulus_tail,Free.row_masks(k,ones,zeros,common,occupied),items))

def seed(+n: Nat) -> +List<Partial<n>>:
  [Partial{Word.zero(n),False{},0n,0n}]

# Guarantees: every partial board in every reached layer of the concrete sweep fits and round-trips through the grouped slot layout.
# Why it matters: the full physical population has a well-defined projection at every layer, including the empty starting board.
law codec_row_sweep_history_run_fits:
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  AllFit(n,cap,modulus_tail,run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,seed(n)))

def weighted(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,items: +List<Partial<n>>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}:
      Nat.add(Matrix.weight(index(n,cap,modulus_tail,head),n,cap,modulus_tail,row,at),
        weighted(n,cap,modulus_tail,row,at,tail))

# Guarantees: a full physical layer counts exactly the matrix contribution of every source occurrence.
# Why it matters: it separates expanding concrete histories from coalescing sources with the same projected slot.
law codec_row_sweep_history_layer_exact:
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +row: Free.Row
  for +at: U32
  for +items: +List<Partial<n>>
  for fit: AllFit(n,cap,modulus_tail,items)
  {weighted(n,cap,modulus_tail,row,at,items) ==
    histogram(n,cap,modulus_tail,at,advance(n,cap,modulus_tail,row,items)) : Nat}
