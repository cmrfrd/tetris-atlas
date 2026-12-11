import FirstLossStrips
import Proofs.Invariants.SurfaceCalculus

/-!
# A parity obstruction makes the four-strip policy lose on draw 36

Each piece has a top cell above a bottom cell of every possible next
piece in its strip. Its next hard drop lands at the strip height and raises it
by the entire piece height. All anchor heights are even. Only T can fill
column 2, at an odd row. Column 7 receives cells only from J and L, at
even rows. No horizontal row can ever be full. The per-strip height
budget is therefore attained after every draw, for every order.
-/

namespace Tetris.FirstLossStripParity

open FirstLossStrips (place rise start cost owner budget board policy)
open Finset

/-- The piece at the current top supports every possible next piece in
the same strip. The supporting column may depend on both pieces. -/
private theorem support : ∀ p q : Piece, start p = start q →
    ∃ hi ∈ (place p).shapeUp, ∃ lo ∈ (place q).shapeUp,
      (place p).col+hi.1 = (place q).col+lo.1 ∧ hi.2+1 = rise p ∧ lo.2 = 0 := by decide

private theorem local_shape : ∀ p : Piece, ∀ c ∈ (place p).shapeUp,
    owner ((place p).col+c.1) = start p ∧ c.2 < rise p ∧
    ((place p).col+c.1 = 2 → c.2 = 1) ∧ ((place p).col+c.1 = 7 → c.2 = 0) := by decide

private def Layer (b : Board) (H : ℕ → ℕ) : Prop :=
  (∀ j, b.colHeight j ≤ H (owner j)) ∧
  (∀ q : Piece, ∃ c ∈ (place q).shapeUp, c.2 = 0 ∧ b.colHeight ((place q).col+c.1) = H (start q)) ∧
  (∀ j, H (owner j) % 2 = 0) ∧
  (∀ r, (2,r) ∈ b → r % 2 = 1) ∧ (∀ r, (7,r) ∈ b → r % 2 = 0)

private theorem advance {b : Board} {H : ℕ → ℕ} (inv : Layer b H) (p : Piece) :
    Layer ((place p).applyStep GameConfig.standard b) (fun s => H s + cost s p) ∧
    Board.fullRows GameConfig.standard ((place p).place b) = ∅ := by
  let a := place p
  let merged := a.place b
  obtain ⟨bound,height,even,left,right⟩ := inv
  obtain ⟨lo,hlo,rLo,atAnchor⟩ := height p
  have off : a.dropOffset b = H (start p) := by
    apply le_antisymm
    · exact Finset.sup_le fun c hc => (Nat.sub_le _ _).trans ((bound _).trans_eq
        (congrArg H (local_shape p c hc).1))
    · have := Placement.le_sup_sub a.shapeUp b.colHeight a.col hlo
      simpa only [a,rLo,Nat.sub_zero,atAnchor] using this
  have baseEven : H (start p) % 2 = 0 := by simpa only [(local_shape p lo hlo).1] using even ((place p).col+lo.1)
  have parity (j r : ℕ) (target : j = 2 ∨ j = 7) (mem : (j,r) ∈ merged) :
      r%2 = if j = 2 then 1 else 0 := by
    rcases mem_union.mp mem with old | fresh
    · rcases target with rfl | rfl
      · simpa using left _ old
      · simpa using right _ old
    · obtain ⟨c,hc,eq⟩ := mem_image.mp fresh
      have col : a.col+c.1 = j := congrArg Prod.fst eq
      have row : a.dropOffset b + c.2 = r := congrArg Prod.snd eq
      rw [off] at row
      have shape := local_shape p c hc
      rcases target with rfl | rfl
      · have := shape.2.2.1 col
        simp only [if_true]; omega
      · have := shape.2.2.2 col
        simp only [show ¬(7 = 2) by decide,if_false]; omega
  have noRows : Board.fullRows GameConfig.standard merged = ∅ := by
    apply eq_empty_iff_forall_notMem.mpr
    intro r hr
    have full := (mem_filter.mp hr).2
    have l := parity 2 r (Or.inl rfl) (full 2 (by decide))
    have r' := parity 7 r (Or.inr rfl) (full 7 (by decide))
    simp at l r'
    omega
  refine ⟨?_,noRows⟩
  change Layer (Board.clearLines GameConfig.standard merged) _
  rw [Board.clearLines_eq_self_of_no_fullRows _ noRows]
  have upper (j : ℕ) : merged.colHeight j ≤ H (owner j) + cost (owner j) p := by
    rw [show merged.colHeight j = _ from SurfaceCalculus.colHeight_place_eq b a j]
    apply max_le ((bound j).trans (Nat.le_add_right _ _))
    apply Finset.sup_le
    intro c hc
    obtain ⟨cell,atCol⟩ := mem_filter.mp hc
    change a.col+c.1 = j at atCol
    have shp := local_shape p c cell
    have same : owner j = start p := atCol ▸ shp.1
    rw [off,same]
    simp only [cost,ite_true,eq_self]
    have := shp.2.1
    omega
  refine ⟨upper,?_,?_,fun r h => by simpa using parity 2 r (Or.inl rfl) h,
    fun r h => by simpa using parity 7 r (Or.inr rfl) h⟩
  · intro q
    by_cases same : start p = start q
    · obtain ⟨hi,hhi,lo,hlo,col,rHi,rLo⟩ := support p q same
      let c := (place q).col+lo.1
      have own : owner c = start q := (local_shape q lo hlo).1
      refine ⟨lo,hlo,rLo,le_antisymm (by simpa only [own] using upper c) ?_⟩
      rw [show merged.colHeight c = _ from SurfaceCalculus.colHeight_place_eq b a c]
      have tip : hi ∈ SurfaceCalculus.cellsInCol a c := mem_filter.mpr ⟨hhi,col⟩
      have top := Finset.le_sup (f := fun x : Coord => a.dropOffset b+x.2+1) tip
      change a.dropOffset b+hi.2+1 ≤ _ at top
      rw [off,Nat.add_assoc,rHi,same] at top
      simpa only [cost,if_pos same,off,same] using top.trans (le_max_right (b.colHeight c) _)
    · obtain ⟨lo,hlo,rLo,old⟩ := height q
      let c := (place q).col+lo.1
      have own : owner c = start q := (local_shape q lo hlo).1
      refine ⟨lo,hlo,rLo,le_antisymm (by simpa only [own] using upper c) ?_⟩
      rw [show merged.colHeight c = _ from SurfaceCalculus.colHeight_place_eq b a c]
      simp only [cost,if_neg same,Nat.add_zero]
      exact old.ge.trans (le_max_left _ _)
  · intro j
    have all : ∀ q : Piece, rise q % 2 = 0 := by decide
    have := even j
    have := all p
    change (H (owner j) + cost (owner j) p) % 2 = 0
    unfold cost
    split_ifs <;> omega

private theorem invariant (w : List Piece) : Layer (board w) (fun s => budget s w) := by
  induction w using List.reverseRecOn with
  | nil =>
    refine ⟨by simp [board,budget],?_,by simp [budget],by simp [board],by simp [board]⟩
    intro q
    obtain ⟨_,_,lo,hlo,_,_,rLo⟩ := support q q rfl
    exact ⟨lo,hlo,rLo,by simp [board,budget]⟩
  | append_singleton w p ih => simpa [board,budget] using (advance ih p).1

theorem no_clear (w : List Piece) (p : Piece) :
    Board.fullRows GameConfig.standard ((place p).place (board w)) = ∅ :=
  (advance (invariant w) p).2

theorem loss_on_draw_36 (s : ℕ → Piece) (legal : LegalSequence s) :
    (adversarialTrace GameConfig.standard policy s GameState.init 36).lost GameConfig.standard := by
  let bags := (List.range 5).map (bagBlock s)
  have perms : ∀ b ∈ bags, BagBurst.IsBagOrder b := by
    intro b hb
    obtain ⟨k,_,rfl⟩ := List.mem_map.mp hb
    exact isBagOrder_of_legal_block legal k
  let p := s 35
  obtain ⟨lo,hlo,_,next⟩ := (invariant ((List.range 36).map s)).2.1 p
  let c := (place p).col+lo.1
  have own : owner c = start p := (local_shape p lo hlo).1
  have full := FirstLossStrips.many_bags bags perms c
  have flatten : bags.flatten = (List.range 35).map s := by rfl
  rw [own,flatten] at full
  have fixed : bags.length = 5 := by simp [bags]
  rw [fixed] at full
  have last : (List.range 36).map s = (List.range 35).map s ++ [p] := by
    rw [show 36 = 35+1 by decide,List.range_succ,List.map_append]; rfl
  have total : budget (start p) ((List.range 36).map s) = 20 + rise p := by
    rw [last]
    simpa [budget,cost] using congrArg (· + rise p) full
  change (board ((List.range 36).map s)).colHeight c = budget (start p) ((List.range 36).map s) at next
  rw [total] at next
  by_contra live
  rw [GameState.not_lost_iff_not_board_isLost,FirstLossStrips.trace_board] at live
  have safe := Board.colHeight_le_rows_of_in_field ((Board.not_isLost_iff_forall_row_lt _ _).mp live) c
  have pos : 0 < rise p := (by decide : ∀ q : Piece, 0 < rise q) p
  change (board ((List.range 36).map s)).colHeight c ≤ 20 at safe
  change (board ((List.range 36).map s)).colHeight c = 20 + rise p at next
  omega

theorem first_loss (s : ℕ → Piece) (hs : LegalSequence s) :
    FirstLossStrips.firstLoss s hs = 36 := by
  have lower := (FirstLossStrips.firstLoss_window s hs).1
  apply le_antisymm _ lower
  by_contra! late
  exact (FirstLossStrips.firstLoss_spec s hs).2 36 late (loss_on_draw_36 s hs)

/-- The rational finite-bag count and the stream measure both put unit
mass on the same single draw. No enumeration of 5,040^7 samples is needed. -/
theorem probability (n : ℕ) : FirstLossStrips.probability n = if n = 36 then 1 else 0 := by
  classical
  have every (w : FirstLossStrips.SevenBags) : FirstLossStrips.lossTime w = 36 :=
    first_loss _ (FirstLossStrips.stream_legal w)
  by_cases h : n = 36
  · subst n
    simp [FirstLossStrips.probability,every]
  · simp [FirstLossStrips.probability,every,h,Ne.symm h]

end Tetris.FirstLossStripParity
