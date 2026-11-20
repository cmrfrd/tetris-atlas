import Base
import ../Tetris/Game.bend as G
import ./History.bend as H
import ./Cells.bend as C

def presence(mask: U32, piece: G.Piece) -> Bool:
  U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0)

def same_piece(left: G.Piece, right: G.Piece) -> Bool:
  U32.is_eq(G.piece_mask(left), G.piece_mask(right))

def occurrences(records: +List<H.BagDraw>, +query: G.Piece) -> Nat:
  match records:
    case Nil{}: 0n
    case Con{H.BagDraw{piece, remaining}, tail}: Nat.add(C.weight(same_piece(piece, query)), occurrences(tail, query))

def BitStep(hit: Bool, +before: Bool, +after: Bool) -> Data:
  match hit:
    case False{}: {after == before : Bool}
    case True{}: Sigma<&2, &2, {before == True{} : Bool}, _ => {after == False{} : Bool}>

def BagSummary(+records: +List<H.BagDraw>, +query: G.Piece) -> Type:
  {H.length(records) == 7n : Nat} & {occurrences(records, query) == 1n : Nat}

# A sequence of complete actual non-refilling epochs. At each boundary,
# Game.draw on exhausted zero equals drawing on full 127 (Laws.draw_refills).
# Neither length seven nor per-piece counts are premises here.
def Batches(batches: +List<+List<H.BagDraw>>) -> Type:
  match batches:
    case Nil{}: Unit
    case Con{head, tail}: H.Epoch(127, head, 0) & Batches(tail)

def AllOnce(batches: +List<+List<H.BagDraw>>, +query: G.Piece) -> Type:
  match batches:
    case Nil{}: Unit
    case Con{head, tail}: BagSummary(head, query) & AllOnce(tail, query)
