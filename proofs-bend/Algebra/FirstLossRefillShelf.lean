import FirstLossReverseBag

/-!
# A ten-cell refill target that admits all seven last pieces

The six columns have heights 1,2,2,2,2,1. For each visible piece remove
an exposed copy from the target, then hard-drop it back. Each witness
starts with six cells and restores the same ten-cell board without a clear.
The two central bottom cells support both orders of the final S and Z.
Stacking two rows with an O slot below a row with an I slot handles
all 24 orders of O, I, S and Z. Earlier draws and repeatable online entry remain separate obligations.
-/

namespace Tetris.FirstLossRefillShelf

open Finset FirstLossRefillPreimage FirstLossReverseBag
private abbrev cfg := GameConfig.standard

/-- Six consecutive cells in the bottom row and four centered above them. -/
def shelf : Board := ((range 6) ×ˢ {0}) ∪ ((Icc 1 4) ×ˢ {1})

/-- Rotation and column of the final placement for each possible last piece. -/
def finish (p : Piece) : Placement :=
  match p with
  | .O => ⟨p,0,1⟩
  | .I => ⟨p,0,1⟩
  | .S => ⟨p,0,0⟩
  | .Z => ⟨p,0,3⟩
  | .T => ⟨p,0,1⟩
  | .L => ⟨p,2,1⟩
  | .J => ⟨p,2,1⟩

private def height (p : Piece) : ℕ := if p = .I then 1 else 0
/-- The board with the exposed final tetromino removed. -/
def before (p : Piece) : Board := shelf \ (finish p).cellsAt (height p)

/-- The smallest positive multiple of ten admits a live settled board and
legal predecessors for S, Z, and all five other last pieces. -/
theorem all_seven : Ready cfg shelf ∧ shelf.card = 10 ∧ ∀ p : Piece,
    Ready cfg (before p) ∧ (before p).card = 6 ∧
    (finish p).piece = p ∧ (finish p).Valid cfg ∧
    (finish p).dropOffset (before p) = height p ∧
    Board.fullRows cfg ((finish p).place (before p)) = ∅ ∧
    (finish p).applyStep cfg (before p) = shelf := by
  refine ⟨by decide, by decide, ?_⟩
  intro p
  cases p <;> decide

attribute [local irreducible] onPiece layer

/-- All seven one-reveal preimages of this same target are inhabited. -/
theorem all_one_piece_preimages (p : Piece) : (onPiece p {shelf}).Nonempty := by
  obtain ⟨ready,_,same,valid,_,_,hit⟩ := all_seven.2.2 p
  exact ⟨before p, (mem_onPiece (before p) p {shelf}).mpr
    ⟨ready,finish p,(Placement.mem_allValidFor ..).mpr ⟨same,valid⟩, Finset.mem_singleton.mpr hit⟩⟩

/-- Two bottom cells support either skew piece first. -/
def base : Board := {(2,0),(3,0)}

private theorem skew_fork :
    Ready cfg base ∧ (finish .S).applyStep cfg base = before .Z ∧
      (finish .Z).applyStep cfg base = before .S := by decide

private theorem last (p : Piece) : before p ∈ layer {shelf} 1 {p} := by
  rw [layer, dif_pos (singleton_nonempty p), mem_inf']
  intro q hq
  have samePiece : q = p := mem_singleton.mp hq
  subst q
  rw [Bag.draw_singleton_eq_full, layer, if_pos rfl]
  obtain ⟨r,_,same,valid,_,_,hit⟩ := all_seven.2.2 p
  exact (mem_onPiece (before p) p _).mpr ⟨r,finish p,(Placement.mem_allValidFor ..).mpr
    ⟨same,valid⟩, mem_filter.mpr ⟨mem_singleton.mpr hit, hit ▸ all_seven.1⟩⟩

/-- From one common board, both legal orders of the two remaining skew pieces
force the same live ten-cell refill. The available placements use no preview. -/
theorem both_skews : base ∈ layer {shelf} 2 {Piece.S,Piece.Z} := by
  have ne : ({Piece.S,Piece.Z} : Bag).Nonempty := ⟨.S,by decide⟩
  rw [layer, dif_pos ne, mem_inf']
  intro p hp
  simp only [mem_insert, mem_singleton] at hp
  rcases hp with rfl | rfl
  · have drawn : Bag.draw {Piece.S,Piece.Z} .S = {Piece.Z} := by decide
    rw [drawn]
    obtain ⟨_,_,same,valid,_,_,_⟩ := all_seven.2.2 .S
    exact (mem_onPiece base .S _).mpr ⟨skew_fork.1,finish .S,(Placement.mem_allValidFor ..).mpr
      ⟨same,valid⟩, skew_fork.2.1 ▸ last .Z⟩
  · have drawn : Bag.draw {Piece.S,Piece.Z} .Z = {Piece.S} := by decide
    rw [drawn]
    obtain ⟨_,_,same,valid,_,_,_⟩ := all_seven.2.2 .Z
    exact (mem_onPiece base .Z _).mpr ⟨skew_fork.1,finish .Z,(Placement.mem_allValidFor ..).mpr
      ⟨same,valid⟩, skew_fork.2.2 ▸ last .S⟩

/-- A row missing only its rightmost four cells supports the S/Z board one
row higher. Horizontal I fills the gap and releases the shelf at any time. -/
private def lift (b : Board) : Board :=
  ((range 6) ×ˢ {0}) ∪ b.image (fun c => (c.1,c.2+1))

/-- The three pieces whose six suffix orders share the eight-cell source. -/
def trio : Bag := {.I,.S,.Z}

/-- Six bottom cells support two cells above the center of the shelf. -/
def source : Board := lift base

private def play (p : Piece) : Placement := if p = .I then ⟨.I,0,6⟩ else finish p

/-- Indexed by the pieces still hidden or about to be drawn. After I has
cleared the supporting row the S/Z subgame runs directly on its lower board. -/
private def trioPosition (remaining : Bag) : Board :=
  let b := if Piece.S ∈ remaining then
      (if Piece.Z ∈ remaining then base else before .S)
    else if Piece.Z ∈ remaining then before .Z else shelf
  if Piece.I ∈ remaining then lift b else b

/-- Eight filled columns in each of two rows leave a square O slot on the
right. Above them, the I gap occupies columns 6 through 9. -/
private def liftSquare (b : Board) : Board :=
  ((range 8) ×ˢ (range 2)) ∪ b.image (fun c => (c.1,c.2+2))

/-- Four remaining draws handled from the shared source. -/
def quartet : Bag := insert .O trio

/-- Starting board for the four-piece policy. -/
def fourSource : Board := liftSquare source

private def position (remaining : Bag) : Board :=
  let b := trioPosition remaining
  if Piece.O ∈ remaining then liftSquare b else b

private def reply (p : Piece) : Placement := if p = .O then ⟨.O,0,8⟩ else play p

set_option maxRecDepth 16384 in
/-- Local diagram covering all sixteen subsets, including the terminal shelf.
The same move works each time a given piece is revealed. -/
private theorem cube : ∀ r ∈ quartet.powerset, Ready cfg (position r) ∧
    ∀ p ∈ r, (reply p).piece = p ∧ (reply p).Valid cfg ∧
      (reply p).applyStep cfg (position r) = position (r.erase p) := by
  decide

private theorem works (n : ℕ) (r : Bag) (sub : r ⊆ quartet) (size : r.card = n+1) :
    position r ∈ layer {shelf} (n+1) r := by
  induction n generalizing r with
  | zero =>
    obtain ⟨p,rfl⟩ := card_eq_one.mp size
    rw [layer,dif_pos (singleton_nonempty p),mem_inf']
    intro q hq
    have same : q = p := mem_singleton.mp hq
    subst q
    rw [Bag.draw_singleton_eq_full,layer,if_pos rfl]
    obtain ⟨ready, choices⟩ := cube _ (mem_powerset.mpr sub)
    obtain ⟨piece,valid,eq⟩ := choices p (mem_singleton_self _)
    rw [erase_singleton] at eq
    have hit : (reply p).applyStep cfg (position {p}) = shelf := eq
    exact (mem_onPiece _ p _).mpr ⟨ready,reply p,(Placement.mem_allValidFor ..).mpr
      ⟨piece,valid⟩,mem_filter.mpr ⟨mem_singleton.mpr hit, hit ▸ all_seven.1⟩⟩
  | succ n ih =>
    have more : 1 < r.card := by omega
    rw [layer,dif_pos (card_pos.mp (by omega : 0 < r.card)),mem_inf']
    intro p hp
    rw [Bag.draw_eq_erase_of_card_ge_two hp more]
    obtain ⟨ready,choices⟩ := cube _ (mem_powerset.mpr sub)
    obtain ⟨piece,valid,eq⟩ := choices p hp
    have next := ih (r.erase p) ((erase_subset ..).trans sub) (by simp [card_erase_of_mem hp,size])
    exact (mem_onPiece _ p _).mpr ⟨ready,reply p,(Placement.mem_allValidFor ..).mpr
      ⟨piece,valid⟩,eq ▸ next⟩

/-- Every ordering of I, S and Z from one eight-cell board reaches the same
ten-cell refill. Row clearing may occur on the first, second, or third draw. -/
theorem three_piece_suffix : source.card = 8 ∧ source ∈ layer {shelf} 3 trio :=
  ⟨by decide, works 2 trio (by decide) (by decide)⟩

/-- A single 24-cell board handles all 24 possible orderings of four remaining
pieces. I clears one row and O clears two at whichever turns they arrive. -/
theorem four_piece_suffix : fourSource.card = 24 ∧ fourSource ∈ layer {shelf} 4 quartet :=
  ⟨by decide, works 3 quartet Subset.rfl (by decide)⟩

/-- Entry from a new game, if possible, can occur only four draws before
a five-bag boundary. The first compatible depth is 31. -/
theorem entry_phase {n : ℕ} (h : Experiments.FiveBagReset.ReachableAt cfg n ⟨fourSource,quartet⟩) :
    n % 35 = 31 := by
  obtain ⟨k,balance⟩ := h.exists_count_eq
  change fourSource.card + 10 * k = 4 * n at balance
  rw [four_piece_suffix.1] at balance
  have cadence := h.bag_card_eq
  change quartet.card = 7 - n % 7 at cadence
  rw [show quartet.card = 4 by decide] at cadence
  omega

end Tetris.FirstLossRefillShelf
