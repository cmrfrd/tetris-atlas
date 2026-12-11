import Proofs.Combinatorics.BoardCount
import Proofs.Invariants.StepInvariants
import Proofs.Model.PieceGeometry

/-!
# Reverse a canonical hard drop from a prescribed refill target

Fix the rotation and column. The landing offset and the subset of touched rows
that clear determine the entire predecessor. Scan only these witnesses and
replay the actual move to discard inconsistent guesses. All boards here use
the same bottom-up row convention as the forward game.
-/

namespace Tetris.FirstLossRefillPreimage

open Finset

/-- Physical boards at a live decision point have no pending full row. -/
def Ready (cfg : GameConfig) (b : Board) : Prop :=
  Board.WF cfg b ∧ ¬ Board.isLost cfg b ∧ Board.fullRows cfg b = ∅

instance (cfg : GameConfig) (b : Board) : Decidable (Ready cfg b) := by
  unfold Ready Board.WF
  infer_instance

/-- Reinsert the cleared rows, then remove the tetromino at its proposed height. -/
def reconstruct (cfg : GameConfig) (target : Board) (pl : Placement)
    (d : ℕ) (clears : Finset ℕ) : Board :=
  (((range cfg.cols) ×ˢ (range (cfg.rows + 4))).filter fun p =>
    p.2 ∈ clears ∨ (p.1, p.2 - (clears.filter (· < p.2)).card) ∈ target) \ pl.cellsAt d

private theorem restore (cfg : GameConfig) (z : Board) (wf : Board.WF cfg z)
    (height : ∀ p ∈ z, p.2 < cfg.rows + 4) :
    (((range cfg.cols) ×ˢ (range (cfg.rows + 4))).filter fun p =>
      p.2 ∈ Board.fullRows cfg z ∨
      (p.1, p.2 - Board.clearedBelow cfg z p.2) ∈ Board.clearLines cfg z) = z := by
  ext ⟨j,r⟩
  simp only [mem_filter, mem_product, mem_range]
  constructor
  · rintro ⟨⟨col,_⟩, h⟩
    by_cases full : Board.isFull cfg z r
    · exact full j (mem_range.mpr col)
    · rcases h with row | cell
      · exact (full ((Board.mem_fullRows_iff cfg z r).mp row).2).elim
      · obtain ⟨⟨j',r'⟩, mem, keep, eq⟩ := (Board.mem_clearLines_iff ..).mp cell
        obtain ⟨rfl, same⟩ := Prod.mk.inj eq
        obtain rfl := Board.row_map_eq_of_not_full keep full same
        exact mem
  · intro mem
    refine ⟨⟨wf _ mem, height _ mem⟩, ?_⟩
    by_cases full : Board.isFull cfg z r
    · exact Or.inl ((Board.mem_fullRows_iff ..).mpr ⟨mem_image_of_mem Prod.snd mem, full⟩)
    · exact Or.inr ((Board.mem_clearLines_iff ..).mpr ⟨_, mem, full, rfl⟩)

private theorem offset_le {cfg : GameConfig} {b : Board} (alive : ¬ Board.isLost cfg b)
    (pl : Placement) : pl.dropOffset b ≤ cfg.rows := by
  apply Finset.sup_le
  intro cell _
  exact (Nat.sub_le ..).trans (Board.colHeight_le_rows_of_in_field
    ((Board.not_isLost_iff_forall_row_lt ..).mp alive) _)

/-- Every live physical predecessor is uniquely recovered given its two witnesses. -/
theorem reconstruct_step {cfg : GameConfig} {b : Board} {pl : Placement}
    (ready : Ready cfg b) (valid : pl.Valid cfg) :
    reconstruct cfg (pl.applyStep cfg b) pl (pl.dropOffset b) (Board.fullRows cfg (pl.place b)) = b := by
  have height (p) (h : p ∈ pl.place b) : p.2 < cfg.rows + 4 := by
    rcases mem_union.mp h with old | new
    · have := (Board.not_isLost_iff_forall_row_lt ..).mp ready.2.1 p old
      omega
    · obtain ⟨cell, hc, rfl⟩ := mem_image.mp new
      have := Piece.shapeUp_row_lt_four pl.piece pl.rot cell hc
      have := offset_le ready.2.1 pl
      change pl.dropOffset b + cell.2 < cfg.rows + 4
      omega
  unfold reconstruct
  change _ \ pl.dropped b = b
  refine (congrArg (fun z : Board => z \ pl.dropped b)
    (restore cfg _ (Board.WF_place ready.1 valid) height)).trans ?_
  ext p
  change p ∈ (b ∪ pl.dropped b) \ pl.dropped b ↔ _
  simp only [mem_sdiff, mem_union]
  exact ⟨fun h => h.1.resolve_right h.2, fun h =>
    ⟨Or.inl h, fun hp => (disjoint_left.mp (pl.dropped_disjoint b)) hp h⟩⟩

private theorem touched {cfg : GameConfig} {b : Board} (ready : Ready cfg b) (pl : Placement) :
    Board.fullRows cfg (pl.place b) ⊆ (pl.dropped b).image Prod.snd := by
  intro r hr
  have full := ((Board.mem_fullRows_iff ..).mp hr).2
  by_contra missing
  have old : Board.isFull cfg b r := by
    intro j hj
    apply (mem_union.mp (full j hj)).resolve_right
    intro cell
    exact missing (mem_image_of_mem Prod.snd cell)
  have present := old 0 (mem_range.mpr cfg.cols_pos)
  have row := (Board.mem_fullRows_iff cfg b r).mpr ⟨mem_image_of_mem Prod.snd present, old⟩
  simp [ready.2.2] at row

/-- Candidate boards before the move, filtered by an exact forward replay. -/
def predecessors (cfg : GameConfig) (target : Board) (pl : Placement) : Finset Board :=
  ((range (cfg.rows + 1)).biUnion fun d =>
    (((pl.cellsAt d).image Prod.snd).powerset).image (reconstruct cfg target pl d)).filter
    fun b => Ready cfg b ∧ pl.applyStep cfg b = target

/-- The inverse includes every physical predecessor, and every entry replays to the target. -/
theorem mem_predecessors {cfg : GameConfig} {target b : Board} {pl : Placement}
    (valid : pl.Valid cfg) :
    b ∈ predecessors cfg target pl ↔ Ready cfg b ∧ pl.applyStep cfg b = target := by
  unfold predecessors
  rw [mem_filter]
  refine ⟨And.right, fun h => ⟨?_, h⟩⟩
  obtain ⟨ready, rfl⟩ := h
  apply mem_biUnion.mpr
  refine ⟨pl.dropOffset b, mem_range.mpr (Nat.lt_succ_of_le (offset_le ready.2.1 pl)), ?_⟩
  exact mem_image.mpr ⟨_, mem_powerset.mpr (touched ready pl), reconstruct_step ready valid⟩

/-- At most 16 row masks per height, independent of the number of possible boards. -/
theorem card_predecessors_le (cfg : GameConfig) (target : Board) (pl : Placement) :
    (predecessors cfg target pl).card ≤ (cfg.rows + 1) * 16 := by
  apply (card_filter_le ..).trans
  apply card_biUnion_le.trans
  calc
    _ ≤ ∑ _d ∈ range (cfg.rows + 1), 16 := by
      apply sum_le_sum
      intro d _
      apply card_image_le.trans
      rw [card_powerset]
      have bound : ((pl.cellsAt d).image Prod.snd).card ≤ 4 := card_image_le.trans_eq (pl.card_cellsAt d)
      exact Nat.pow_le_pow_right (by decide) bound
    _ = _ := by simp

end Tetris.FirstLossRefillPreimage
