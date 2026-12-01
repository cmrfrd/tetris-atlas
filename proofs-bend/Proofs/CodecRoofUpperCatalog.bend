import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofUpperCatalogLaws.bend as Laws
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperTrace.bend as TraceProof
import ./CodecRoofUpperTraceLaws.bend as Trace

def sum_order(+initial: Nat,+here: Nat,+remaining: Nat) ->
  {Nat.add(Nat.add(initial,here),remaining) == Nat.add(initial,Nat.add(remaining,here)) : Nat}:
  +first = Nat.add(Nat.add(initial,here),remaining)
  +second = Nat.add(initial,Nat.add(here,remaining))
  +third = Nat.add(initial,Nat.add(remaining,here))
  Equal.trans(Nat,first,second,third,A.add_assoc(initial,here,remaining),
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),Nat.add(here,remaining),Nat.add(remaining,here),A.add_comm(here,remaining)))

def step(+column: U32,rest: Catalog.BoardStats,prior: Options.Metrics) ->
  {Laws.accumulate(rest,Options.measure_byte(Upper.Byte{column,0n,0n},prior)) ==
    Laws.accumulate(Catalog.add_column(column,Cells.column_count(column),rest),prior) : Options.Metrics}:
  Catalog.Stats{_,_,+cells,+holes} = rest
  Options.Metrics{+charged,+occupied} = prior
  +size = Cells.column_count(column)
  +charge = Nat.sub(Game.height(column),size)
  +first_holes = Nat.add(Nat.add(charged,charge),holes)
  +final_holes = Nat.add(charged,Nat.add(holes,charge))
  +first_cells = Nat.add(Nat.add(occupied,size),cells)
  +final_cells = Nat.add(occupied,Nat.add(cells,size))
  Equal.trans(Options.Metrics,Options.Metrics{first_holes,first_cells},Options.Metrics{final_holes,first_cells},Options.Metrics{final_holes,final_cells},
    Equal.cong(Nat,Options.Metrics,n => Options.Metrics{n,first_cells},first_holes,final_holes,sum_order(charged,charge,holes)),
    Equal.cong(Nat,Options.Metrics,n => Options.Metrics{final_holes,n},first_cells,final_cells,sum_order(occupied,size,cells)))

def empty(prior: Options.Metrics) -> {prior == Laws.accumulate(Catalog.measure([]),prior) : Options.Metrics}:
  Options.Metrics{+charged,+occupied} = prior
  Equal.trans(Options.Metrics,Options.Metrics{charged,occupied},Options.Metrics{Nat.add(charged,0n),occupied},
    Options.Metrics{Nat.add(charged,0n),Nat.add(occupied,0n)},
    Equal.cong(Nat,Options.Metrics,n => Options.Metrics{n,occupied},charged,Nat.add(charged,0n),Equal.sym(Nat,Nat.add(charged,0n),charged,A.add_zero(charged))),
    Equal.cong(Nat,Options.Metrics,n => Options.Metrics{Nat.add(charged,0n),n},occupied,Nat.add(occupied,0n),Equal.sym(Nat,Nat.add(occupied,0n),occupied,A.add_zero(occupied))))

def Laws.codec_roof_upper_catalog_totals(upper,prior):
  match upper:
    case Nil{}: empty(prior)
    case Con{+column,+tail}:
      +next = Options.measure_byte(Upper.Byte{column,0n,0n},prior)
      +stats = Catalog.measure(tail)
      Equal.trans(Options.Metrics,Trace.measure(tail,next),Laws.accumulate(stats,next),
        Laws.accumulate(Catalog.add_column(column,Cells.column_count(column),stats),prior),
        Laws.codec_roof_upper_catalog_totals(tail,next),step(column,stats,prior))
