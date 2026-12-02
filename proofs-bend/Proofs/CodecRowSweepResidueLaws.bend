import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofCountLaws.bend as Count
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepAcceptanceLaws.bend as Accept
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecRowSweepWordPopulationLaws.bend as Population

# 344. Occupied-cell residue of the restored suffix rectangle

def cells(+width: Nat,reverse: +List<Word(width)>) -> Nat:
  match reverse:
    case Nil{}: 0n
    case Con{row,prior}: Nat.add(cells(width,prior),Cells.count(width,row))

def modulus(context: Trace.Context) -> Nat:
  Trace.Context{_,tail,_,_,_,_} = context
  1n+tail

def Records(-n: Nat,+want: Nat,result: Maybe<&2,History.Partial<n>>) -> Data:
  match result:
    case None{}: Unit
    case Some{partial}: {Accept.residue(n,partial) == want : Nat}

# Guarantees: successful replay records the remainder of the actual occupied-cell total of its supplied row words.
# Why it matters: replay's residue is the residue of the physical rectangle regardless of its row constraints.
law codec_row_sweep_replay_cell_residue:
  for +n: Nat
  for +context: Trace.Context
  for +reverse: +List<Word(1n+n)>
  for +at: Nat
  Records(n,Nat.mod(cells(1n+n,reverse),modulus(context)),Replay.replay(n,context,reverse,at))

def catalog_cells(+rows: Nat,+width: Nat,word: Word(Nat.mul(width,rows))) -> Nat:
  Count.cells(Catalog.measure(Catalog.columns(width,rows,Board.collect(Nat.mul(width,rows),[],word))))

# Guarantees: every bounded catalog-order word has the same occupied-cell total when decoded into the physical sweep rows.
# Why it matters: the row and catalog occupancy tests refer to the same suffix rectangle.
law codec_row_sweep_catalog_cell_count:
  for +rows: Nat
  for +width: Nat
  for +word: Word(Nat.mul(width,rows))
  for inside: {Nat.is_le(rows,32n) == True{} : Bool}
  {catalog_cells(rows,width,word) == cells(width,Layout.decode(rows,width,word)) : Nat}

def succeeded(-n: Nat,result: Maybe<&2,History.Partial<n>>) -> Bool:
  match result:
    case Some{_}: True{}
    case None{}: False{}

# Guarantees: the residue-filtered replay decision is successful row replay conjoined with the requested catalog population remainder.
# Why it matters: structural language correspondence can now treat the final residue as an ordinary catalog observation.
law codec_row_sweep_catalog_residue_gate:
  for +rows: Nat
  for +n: Nat
  for +context: Trace.Context
  for +need: Nat
  for +word: Word(Nat.mul(1n+n,rows))
  for inside: {Nat.is_le(rows,32n) == True{} : Bool}
  {Population.accepted(rows,n,context,need,word) == Bool.and(
    succeeded(n,Replay.replay(n,context,Layout.decode(rows,1n+n,word),0n)),
    Nat.is_eq(Nat.mod(catalog_cells(rows,1n+n,word),modulus(context)),need)) : Bool}
