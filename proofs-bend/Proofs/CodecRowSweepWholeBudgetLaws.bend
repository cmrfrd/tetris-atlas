import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveBudgetLaws.bend as Budget
import ./CodecRowSweepLiveColumnsLaws.bend as Live

# 365. Whole-board hole admission at a live cursor

def word_holes(+rows: Nat,+columns: Nat,word: Word(Nat.mul(columns,rows))) -> Nat:
  Bound.board_holes(columns,rows,Codec.collect(Nat.mul(columns,rows),[],word))

# Guarantees: the catalog adds exactly the completed-column charges to the continuation's hole count.
# Why it matters: the pending rectangle and the assembled board use the same original column charges.
law codec_row_sweep_catalog_hole_split:
  for +rows: Nat
  for +suffix: Nat
  for +done: +List<Word(rows)>
  for +word: Word(Nat.mul(1n+suffix,rows))
  for +fits: {Nat.is_le(rows,32n) == True{} : Bool}
  {word_holes(rows,Live.columns(rows,suffix,done),Live.prepend_columns(rows,suffix,done,word)) ==
    Nat.add(Budget.closed_holes(rows,done),word_holes(rows,1n+suffix,word)) : Nat}

def SameGate(+rows: Nat,+open: Nat,+suffix: Nat,+modulus: Nat,+pending: Nat,+whole: Nat,+cap: Nat,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      {Nat.is_le(pending,Budget.remaining_cap(rows,open,suffix,modulus,common,occupied,current,left,residue)) ==
        Nat.is_le(whole,cap) : Bool}

# Guarantees: the pending hole check from the actual live prefix factors equals the original catalog hole-cap check on the assembled word.
# Why it matters: remaining fuel for holes, partial-column restoration and the clipped native seed give one exact whole-board budget.
law codec_row_sweep_live_whole_hole_gate:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +modulus: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +word: Word(Nat.mul(1n+suffix,Nat.add(seen,1n+bottom)))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  -whole = Live.prepend_columns(rows,suffix,done,word)
  SameGate(rows,1n+bottom,suffix,modulus,word_holes(rows,1n+suffix,word),
    word_holes(rows,Live.columns(rows,suffix,done),whole),cap,state)
