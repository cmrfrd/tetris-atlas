import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecBinomialLaws.bend as Binomial
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPopulationLaws.bend as Population

# 194. Physical completions of a lower row

type Cell is Data:
  Free{}
  Vacant{}
  Filled{}
  Conflict{}

def mask(required: Bool,forbidden: Bool) -> Cell:
  match required forbidden:
    case False{} False{}: Free{}
    case False{} True{}: Vacant{}
    case True{} False{}: Filled{}
    case True{} True{}: Conflict{}

def constraints(+row: Nat,columns: +List<Count.Fixed>) -> +List<Cell>:
  match columns:
    case Nil{}: []
    case Con{Count.Fixed{ones,zeros},rest}:
      +bit = U32.shln(1,row)
      Con{mask(U32.is_ne(U32.and(ones,bit),0),U32.is_ne(U32.and(zeros,bit),0)),constraints(row,rest)}

def width(cells: +List<Cell>) -> Nat:
  List.length(&2,Cell,cells)

def forced_count(cells: +List<Cell>) -> Nat:
  match cells:
    case Nil{}: 0n
    case Con{Filled{},rest}: 1n+forced_count(rest)
    case Con{Conflict{},rest}: 1n+forced_count(rest)
    case Con{_,rest}: forced_count(rest)

def free_count(cells: +List<Cell>) -> Nat:
  match cells:
    case Nil{}: 0n
    case Con{Free{},rest}: 1n+free_count(rest)
    case Con{_,rest}: free_count(rest)

def shape(+cells: +List<Cell>) -> Count.Row:
  Count.Row{forced_count(cells),free_count(cells)}

def consistent(cells: +List<Cell>) -> Data:
  match cells:
    case Nil{}: Unit
    case Con{Conflict{},_}: Empty
    case Con{Free{},rest}: consistent(rest)
    case Con{Vacant{},rest}: consistent(rest)
    case Con{Filled{},rest}: consistent(rest)

def deny(n: Nat) -> Board.Table<n>:
  match n:
    case 0n: Board.leaf(False{})
    case 1n+k:
      +none = deny(k)
      Board.fork(k,none,none)

def table(+cells: +List<Cell>,+picked: Nat) -> Board.Table<width(cells)>:
  match cells picked:
    case Nil{} 0n: Board.leaf(True{})
    case Nil{} 1n+k: Board.leaf(False{})
    case Con{Vacant{},+rest} k: Board.fork(width(rest),table(rest,k),deny(width(rest)))
    case Con{Filled{},+rest} k: Board.fork(width(rest),deny(width(rest)),table(rest,k))
    case Con{Conflict{},+rest} _: deny(1n+width(rest))
    case Con{Free{},+rest} 0n: Board.fork(width(rest),table(rest,0n),deny(width(rest)))
    case Con{Free{},+rest} 1n+k: Board.fork(width(rest),table(rest,1n+k),table(rest,k))

def completions(+cells: +List<Cell>,picked: Nat) -> Nat:
  Board.count(width(cells),table(cells,picked))

def follows(+cells: +List<Cell>,+picked: Nat,word: Word(width(cells))) -> Bool:
  match cells picked word:
    case Nil{} 0n WNil{}: True{}
    case Nil{} 1n+k WNil{}: False{}
    case Con{Vacant{},rest} k WCon{False{},tail}: follows(rest,k,tail)
    case Con{Filled{},rest} k WCon{True{},tail}: follows(rest,k,tail)
    case Con{Free{},rest} k WCon{False{},tail}: follows(rest,k,tail)
    case Con{Free{},rest} 1n+k WCon{True{},tail}: follows(rest,k,tail)
    case _ _ _: False{}

# Guarantees: projecting the physical masks produces the same forced and free populations as the native row extractor.
# Why it matters: the count is based on the actual column masks at this row of the prefix.
law codec_roof_physical_row_shape:
  for +row: Nat
  for +columns: +List<Count.Fixed>
  {shape(constraints(row,columns)) == Count.row_at(columns,row) : Count.Row}

# Guarantees: the physical table accepts exactly the row words obeying the masks and filling the requested number of free cells.
# Why it matters: forced placements never enter the free-cell budget, and a contradictory cell rejects the entire row.
law codec_roof_physical_row_language:
  for +cells: +List<Cell>
  for +picked: Nat
  for +word: Word(width(cells))
  {Board.accepted(width(cells),table(cells,picked),word) == follows(cells,picked,word) : Bool}

# Guarantees: for a consistent row, the number of distinct positioned row words agrees with the corresponding binomial coefficient.
# Why it matters: regrouping the free cells by population preserves the exact count despite their physical positions.
law codec_roof_physical_row_count:
  for +cells: +List<Cell>
  for +picked: Nat
  for +spare: Nat
  for +free: {free_count(cells) == Nat.add(picked,spare) : Nat}
  for valid: consistent(cells)
  {completions(cells,picked) == Binomial.choices(picked,spare) : Nat}

# Guarantees: an accepted physical row has exactly the forced occupied cells plus the requested extra occupied cells.
# Why it matters: a row word contributes to the occupied-cell coefficient used by the polynomial.
law codec_roof_physical_row_occupancy:
  for +cells: +List<Cell>
  for +picked: Nat
  for +word: Word(width(cells))
  for accepted: {follows(cells,picked,word) == True{} : Bool}
  {Cells.count(width(cells),word) == Nat.add(forced_count(cells),picked) : Nat}

def physical_term(+limit: Nat,+cells: +List<Cell>,+picked: Nat) -> Count.Term:
  +population = Nat.add(forced_count(cells),picked)
  Count.Term{population,Count.keep_weight(Bool.and(Nat.is_lt(0n,population),Nat.is_lt(population,limit)),completions(cells,picked))}

def enumerate(+limit: Nat,+cells: +List<Cell>,spare: Nat,+picked: Nat,+prior: +List<Count.Term>) -> +List<Count.Term>:
  match spare:
    case 0n: Con{physical_term(limit,cells,picked),prior}
    case 1n+k: enumerate(limit,cells,k,1n+picked,Con{physical_term(limit,cells,picked),prior})

def factor(limit: Nat,+cells: +List<Cell>) -> +List<Count.Term>:
  enumerate(limit,cells,free_count(cells),0n,[])

# Guarantees: for a consistent physical row, the polynomial factor is exactly the histogram of row words by occupied-cell count, with full and empty rows assigned zero weight.
# Why it matters: this connects the coefficients to positioned row words with the original prefix constraints.
law codec_roof_physical_row_factor:
  for +limit: Nat
  for +cells: +List<Cell>
  for valid: consistent(cells)
  {Population.population_factor(limit,shape(cells)) == factor(limit,cells) : +List<Count.Term>}

def ValidRows(rows: Nat,+fixed: +List<Count.Fixed>) -> Data:
  match rows:
    case 0n: Unit
    case 1n+k: Sigma<&2,&2,consistent(constraints(k,fixed)),_ => ValidRows(k,fixed)>

def product(rows: Nat,+limit: Nat,+slots: Nat,+fixed: +List<Count.Fixed>,before: Polynomial.Polynomial) -> Polynomial.Polynomial:
  match rows:
    case 0n: before
    case 1n++k:
      product(k,limit,slots,fixed,Polynomial.append_row(slots,before,factor(limit,constraints(k,fixed))))

# Guarantees: the lower product is unchanged when every factor is built by enumerating its physical row words, provided the masks are consistent.
# Why it matters: the same replacement holds at every coefficient of the lower band.
law codec_roof_physical_row_product:
  for +rows: Nat
  for +limit: Nat
  for +slots: Nat
  for +fixed: +List<Count.Fixed>
  for +before: Polynomial.Polynomial
  for valid: ValidRows(rows,fixed)
  {Polynomial.product(~Population.population_factor,rows,limit,slots,fixed,before) ==
    product(rows,limit,slots,fixed,before) : Polynomial.Polynomial}
