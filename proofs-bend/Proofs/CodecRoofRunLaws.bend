import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./CodecRoofBandLaws.bend as Band

# 95. Contiguous landed lanes and the first gap in a roof column

def PackedRows(+raw: U32, +row: Nat) -> Type:
  {Nat.is_le(28n+Game.bottom(raw), row) == True{} : Bool} ->
  {Nat.is_lt(row, Game.height(Game.packed_cells(raw))) == True{} : Bool} ->
  {Cells.cell(Game.packed_cells(raw), row) == True{} : Bool}

def PackedRun(+raw: U32) -> Type:
  {Nat.is_le(28n+Game.bottom(raw), U32.ctz(Game.packed_cells(raw))) == True{} : Bool}
    & (@+row: Nat -> PackedRows(raw, row))

def ShapeRuns(shape: Game.Shape) -> Type:
  Game.Shape{a,b,c,d,_} = shape
  PackedRun(a) & PackedRun(b) & PackedRun(c) & PackedRun(d)

# Guarantees: every canonical packed lane occupies all rows from its encoded bottom up to its top.
# Why it matters: a single missing cell in the middle of this interval disproves a proposed last drop.
law codec_roof_canonical_lane_runs:
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  ShapeRuns(Game.shape(piece, rotation))

# Guarantees: every physical row between the contact height and the landed top is occupied in the shifted lane.
# Why it matters: the packed shape's run stays contiguous after lowering it to the floor or a supporting cell.
law codec_roof_landed_run_cell:
  for +raw: U32
  for +shift: Nat
  for +row: Nat
  for run: PackedRun(raw)
  for floor: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool}
  for low: {Nat.is_le(Band.contact(raw, shift), row) == True{} : Bool}
  for high: {Nat.is_lt(row, Game.height(Band.landed(raw, shift))) == True{} : Bool}
  {Cells.cell(Band.landed(raw, shift), row) == True{} : Bool}

# Guarantees: a missing cell in the occupied interval of a landed canonical lane makes the actual lane-fit test fail.
# Why it matters: the first gap can reject a candidate independently of all deeper cells in two columns with the same top run.
law codec_roof_gap_rejects_landed_lane:
  for +child: U32
  for +raw: U32
  for +shift: Nat
  for +gap: Nat
  for run: PackedRun(raw)
  for floor: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool}
  for low: {Nat.is_le(Band.contact(raw, shift), gap) == True{} : Bool}
  for high: {Nat.is_lt(gap, Game.height(Band.landed(raw, shift))) == True{} : Bool}
  for missing: {Cells.cell(child, gap) == False{} : Bool}
  {Roof.lane_ok(child, Band.landed(raw, shift)) == False{} : Bool}

# Guarantees: equal-height columns with the same upper slice starting at a gap agree on fit and, when fit succeeds, on the landing-distance comparison.
# Why it matters: the row immediately below the common top run is the last observation needed for an active lane shorter than the five-cell band.
law codec_roof_first_gap_lane_agreement:
  for +left: U32
  for +right: U32
  for +raw: U32
  for +shift: Nat
  for +gap: Nat
  for run: PackedRun(raw)
  for +floor: {Nat.is_le(shift, 28n+Game.bottom(raw)) == True{} : Bool}
  for +active: {U32.is_zero(raw) == False{} : Bool}
  for +positive: {Nat.is_lt(0n, shift) == True{} : Bool}
  for height: {Game.height(left) == Game.height(right) : Nat}
  for upper: {U32.shrn(left, gap) == U32.shrn(right, gap) : U32}
  for +inside: {Nat.is_lt(gap, Game.height(Band.landed(raw, shift))) == True{} : Bool}
  for left_gap: {Cells.cell(left, gap) == False{} : Bool}
  for right_gap: {Cells.cell(right, gap) == False{} : Bool}
  {Roof.lane_ok(left, Band.landed(raw, shift)) == Roof.lane_ok(right, Band.landed(raw, shift)) : Bool}
    & ({Roof.lane_ok(left, Band.landed(raw, shift)) == True{} : Bool} ->
      {Nat.cmp(Game.distance(raw, U32.and(left, U32.not(Band.landed(raw, shift)))), shift) ==
       Nat.cmp(Game.distance(raw, U32.and(right, U32.not(Band.landed(raw, shift)))), shift) : Cmp})
