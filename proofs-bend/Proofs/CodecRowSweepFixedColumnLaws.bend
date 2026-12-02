import Base
import ../Tetris/Cells.bend as Cells
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace

# 360. Fixed-cell admission in the first physical column

def first(-n: Nat,-height: Nat,columns: Grid.Grid(1n+n,height)) -> Word(height):
  Grid.Line{head,_} = columns
  head

def mask_allows(+ones: U32,+zeros: U32,+at: Nat,fill: Bool) -> Bool:
  match fill:
    case False{}: Bool.not(Cells.cell(ones,at))
    case True{}: Bool.not(Cells.cell(zeros,at))

def matches(height: Nat,word: Word(height),+ones: U32,+zeros: U32,+at: Nat) -> Bool:
  match height word:
    case 0n WNil{}: True{}
    case 1n+k WCon{head,rest}:
      Bool.and(mask_allows(ones,zeros,at,head),matches(k,rest,ones,zeros,1n+at))

# Guarantees: the replay's fixed-cell condition is exactly the direct bit test on the physical first column.
# Why it matters: changing any other pending column cannot change the fixed-mask decision.
law codec_row_sweep_fixed_column:
  for +height: Nat
  for +n: Nat
  for +rows: Grid.Grid(height,1n+n)
  for +cap: Nat
  for +quota: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +at: Nat
  for fits: {Nat.is_le(Nat.add(at,height),32n) == True{} : Bool}
  -column = first(n,height,Grid.transpose(height,1n+n,rows))
  -ctx = {Trace.Context{cap,quota,ones,zeros,common,occupied} : Trace.Context}
  {Replay.fixed_cells(height,n,rows,ctx,at) == matches(height,column,ones,zeros,at) : Bool}
