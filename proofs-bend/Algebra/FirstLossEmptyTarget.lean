import FirstLossSingleRefill
import Proofs.Experiments.FiveBagReset

/-!
# An empty-only target loses at least two sevenths of the final bag

The last piece of a uniform full bag is uniform. Either skew piece leaves
a cell after any valid canonical hard drop, even if lines clear. Thus an
empty board at a prescribed refill has mass at most 5/7 under every valid
stationary solver. An empty-only five-bag checkpoint converts this into
a geometric upper bound on survival.
-/

namespace Tetris.FirstLossEmptyTarget

open FirstLossBoundaryCutoff FirstLossBoundaryOrder FirstLossPhaseCutoff FirstLossSingleRefill
open FirstLossTransfer (transfer step)
open Finset
open scoped Classical

private def ordinary (p : Piece) := p ≠ .S ∧ p ≠ .Z
private instance (p : Piece) : Decidable (ordinary p) := inferInstanceAs (Decidable (p ≠ .S ∧ p ≠ .Z))
private noncomputable def ratio (b : Bag) : ℚ := ((b.filter ordinary).card : ℚ) / b.card
/-- Indicator rewarding a live empty terminal board. The transfer kills losing paths. -/
noncomputable def emptyReward (g : GameState) : ℚ := if g.board = ∅ then 1 else 0

private theorem ratio_nonneg (b : Bag) : 0 ≤ ratio b := by unfold ratio; positivity

private theorem ratio_erase (b : Bag) (more : 1 < b.card) :
    (∑ p : ↥b, ratio (b.erase p)) / b.card = ratio b := by
  let m := (b.filter ordinary).card
  let den : ℚ := (b.card : ℚ)-1
  have denPos : 0 < den := by apply sub_pos.mpr; exact_mod_cast more
  have each (p : ↥b) : ratio (b.erase p) =
      ((m : ℚ) - (if ordinary p.val then 1 else 0)) / den := by
    unfold ratio
    rw [Finset.filter_erase,Finset.card_erase_of_mem p.property]
    have cast : ((b.card-1 : ℕ) : ℚ) = den := Nat.cast_sub (by omega)
    rw [cast]
    congr 1
    by_cases yes : ordinary p.val
    · have mem := mem_filter.mpr ⟨p.property,yes⟩
      rw [card_erase_of_mem mem,if_pos yes,Nat.cast_sub (card_pos.mpr ⟨_,mem⟩)]
      rfl
    · rw [erase_eq_of_notMem (fun h => yes (mem_filter.mp h).2),if_neg yes,sub_zero]
  have units : (∑ p : ↥b, (if ordinary p.val then (1 : ℚ) else 0)) = m := by
    change (∑ p ∈ b.attach, (if ordinary p.val then (1 : ℚ) else 0)) = _
    rw [sum_attach b (fun p => if ordinary p then (1 : ℚ) else 0)]
    simp [m,Finset.sum_boole]
  rw [show ratio b = (m : ℚ) / b.card from rfl]
  congr 1
  simp_rw [each]
  rw [← Finset.sum_div,Finset.sum_sub_distrib,units,Finset.sum_const,Finset.card_univ,Fintype.card_coe,nsmul_eq_mul]
  apply (div_eq_iff denPos.ne').mpr
  dsimp [den]
  ring

/-- With n remaining pieces the reward for a live empty afterboard is
bounded by the fraction of non-skew pieces still eligible to be last. -/
private theorem empty_at_refill_le {σ : Solver standard} (v : ValidSolver standard σ) (n : ℕ) (g : GameState)
    (size : g.bag.card = n+1) :
    ((transfer σ)^[n+1] emptyReward) g ≤ ratio g.bag := by
  induction n generalizing g with
  | zero =>
    change transfer σ emptyReward g ≤ ratio g.bag
    unfold transfer ratio
    apply div_le_div_of_nonneg_right _ (by positivity)
    have bound (p : ↥g.bag) :
        (if (step σ g p).lost standard then 0 else emptyReward (step σ g p)) ≤
          (if ordinary p.val then (1 : ℚ) else 0) := by
      obtain ⟨same,valid⟩ := v g p p.property
      have positive : ¬ ordinary p.val → (step σ g p).board ≠ ∅ := by
        intro skew
        rw [adversarialStep_board,Placement.eta_of_piece_eq same]
        rcases (not_and_or.mp skew) with s|z
        · exact Experiments.FiveBagReset.applyStep_S_ne_empty valid (same.trans (not_not.mp s))
        · exact Experiments.FiveBagReset.applyStep_Z_ne_empty valid (same.trans (not_not.mp z))
      by_cases ok : ordinary p.val
      · simp only [if_pos ok,emptyReward]
        split_ifs <;> norm_num
      · simp only [if_neg ok,emptyReward,if_neg (positive ok),ite_self,le_refl]
    apply (sum_le_sum fun p _ => bound p).trans_eq
    change (∑ p ∈ g.bag.attach, (if ordinary p.val then (1 : ℚ) else 0)) = _
    rw [sum_attach g.bag (fun p => if ordinary p then (1 : ℚ) else 0)]
    simp [Finset.sum_boole]
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    unfold transfer
    have more : 1 < g.bag.card := by omega
    rw [← ratio_erase g.bag more]
    apply div_le_div_of_nonneg_right _ (by positivity)
    apply sum_le_sum
    intro p _
    split_ifs
    · exact ratio_nonneg _
    · have bag : (step σ g p).bag = g.bag.erase p := by
        rw [adversarialStep_bag,Bag.draw_eq_erase_of_card_ge_two p.property more]
      rw [← bag]
      apply ih
      rw [bag,card_erase_of_mem p.property,size]
      omega

private theorem one_bag {σ : Solver standard} (v : ValidSolver standard σ) (b : Boundary σ) :
    (bagTransfer σ (fun y => emptyReward (state y))) b ≤ 5/7 := by
  have one := bag_reward v b 1 emptyReward
  rw [pow_one] at one
  rw [one]
  have q := empty_at_refill_le v 6 (state b) Bag.full_card
  have full : ratio Bag.full = 5/7 := by
    unfold ratio
    rw [Bag.full_card,show (Bag.full.filter ordinary).card = 5 by decide]
    norm_num
  exact q.trans_eq full

/-- At every positive refill, from any live reachable refill board, the
unconditional mass of surviving and ending empty is at most 5/7. -/
theorem empty_mass_le {σ : Solver standard} (v : ValidSolver standard σ) (b : Boundary σ) (k : ℕ) :
    ((bagTransfer σ)^(k+1)) (fun y => emptyReward (state y)) b ≤ 5/7 := by
  rw [pow_succ,Module.End.mul_apply]
  exact bag_bound v _ _ (by norm_num) (one_bag v) b

/-- A solver whose surviving five-bag endpoints are all empty has a
survival factor no greater than 5/7, so its survival mass after n blocks
is at most (5/7)^n. The intervening boards may be arbitrary. -/
theorem empty_only_decay {σ : Solver standard} (v : ValidSolver standard σ) {b : Boundary σ}
    (empty : state b = GameState.init) (reset : Restarts b) (n : ℕ) :
    ((bagTransfer σ)^(5*n)) (fun _ => (1 : ℚ)) b ≤ (5/7 : ℚ)^n := by
  have eq := transfer_pow_congr v (at_empty empty) 5 (fun _ => (1 : ℚ)) (fun y => emptyReward (state y))
    (fun y hy => by obtain rfl := reset y hy; change 1 = emptyReward (state y); rw [empty]; simp only [emptyReward,GameState.init_board_eq_emptyset,if_true])
  have bound := eq.trans_le (empty_mass_le v b 4)
  obtain ⟨m,_,h,_⟩ := geometric v empty reset
  have block := h 1
  rw [mul_one,pow_one] at block
  rw [h]
  exact pow_le_pow_left₀ (by positivity) (block.symm.trans_le bound) n

/-- Under an indefinitely surviving policy, some legal five-bag word
must reach a nonempty live board. The home phase of a winning policy
therefore contains at least two distinct boards, including empty. -/
theorem winning_escapes_empty {σ : Solver standard} (v : ValidSolver standard σ)
    (sol : SolvesTetrisValid standard σ) {b : Boundary σ} (empty : state b = GameState.init) :
    ∃ y, Arrives 5 y ∧ y ≠ b := by
  by_contra! allEmpty
  have decay := empty_only_decay v empty allEmpty 1
  rw [mul_one,pow_one,(solves_iff_full v empty allEmpty).mp sol] at decay
  norm_num at decay

/-- Any winning policy has at least two distinct boards in the phase
containing the initial state. They are empty and an actual live nonempty
successor on a five-bag word. -/
theorem home_card_ge_two {σ : Solver standard} (sol : SolvesTetrisValid standard σ) :
    2 ≤ Fintype.card (Slice σ 0) := by
  classical
  obtain ⟨b,empty,_⟩ := future_init sol.1
  obtain ⟨y,hy,ne⟩ := winning_escapes_empty sol.1 sol empty
  let x₀ : Slice σ 0 := ⟨b,0,at_empty empty⟩
  let x₁ : Slice σ 0 := ⟨y,1,hy⟩
  have diff : x₀ ≠ x₁ := fun h => ne (congrArg Subtype.val h).symm
  have cap := card_le_univ ({x₀,x₁} : Finset (Slice σ 0))
  simpa [diff] using cap

private def skewLast : ℕ → Piece
  | 0 => .O | 1 => .I | 2 => .J | 3 => .Z | 4 => .T | 5 => .L | _ => .S

private theorem skew_step {s : ℕ → Piece} (legal : LegalSequence s) {σ : Solver standard}
    (v : ValidSolver standard σ) (j : ℕ) (last : s j = Piece.S) :
    (FirstLossBoundaryCutoff.trace σ s (j+1)).board ≠ ∅ := by
  have draw : s j ∈ (FirstLossBoundaryCutoff.trace σ s j).bag := by
    rw [FirstLossBoundaryCutoff.trace,adversarialTrace_bag]; exact legal j
  obtain ⟨same,ok⟩ := v _ _ draw
  have ne := Experiments.FiveBagReset.applyStep_S_ne_empty (b := (FirstLossBoundaryCutoff.trace σ s j).board)
    ok (same.trans last)
  rw [FirstLossBoundaryCutoff.trace,
    adversarialTrace_succ,adversarialStep_board,Placement.eta_of_piece_eq same]
  exact ne

/-- A fixed legal stream prevents an empty refill forever against every
valid solver. It repeats O,I,J,Z,T,L,S, so the final hard drop of every
bag must leave a cell. No decision depends on the solver or its board. -/
theorem stream_avoids_empty :
    ∃ s, LegalSequence s ∧ ∀ σ : Solver standard, ValidSolver standard σ → ∀ k : ℕ,
      (FirstLossBoundaryCutoff.trace σ s (7*(k+1))).board ≠ ∅ := by
  let s (n : ℕ) := skewLast (n%7)
  have legal : LegalSequence s := BagCadence.periodic_stream_legal skewLast (by decide)
  refine ⟨s,legal,fun σ v k => ?_⟩
  let j := 7*k+6
  have last : s j = Piece.S := by
    rw [show s j = skewLast (j%7) from rfl,show j%7 = 6 by dsimp [j]; omega]
    rfl
  rw [show 7*(k+1) = j+1 by dsimp [j]; omega]
  exact skew_step legal v j last

/-- Every winning policy needs at least six live refill boards in the
actual game. The initial board and its first five refills on the explicit
skew-last input are pairwise distinct. -/
theorem six_boards {σ : Solver standard} (sol : SolvesTetrisValid standard σ) :
    6 ≤ Fintype.card (Boundary σ) := by
  obtain ⟨s,hs,avoid⟩ := stream_avoids_empty
  let board (i : Fin 6) : Boundary σ := ⟨⟨_,inField sol.1 hs (sol.2 s hs (7*i.val))⟩,
    s,i.val,hs,(fun n _ => sol.2 s hs n),rfl⟩
  have arrives (i : Fin 6) : Arrives i.val (board i) := by
    refine ⟨s,hs,(fun n _ => sol.2 s hs n),?_⟩
    have bag : (FirstLossBoundaryCutoff.trace σ s (7*i.val)).bag = Bag.full := by
      rw [FirstLossBoundaryCutoff.trace,adversarialTrace_bag,bagAt_full_block hs]
    exact (show ∀ x : GameState, x.bag = Bag.full → x = ⟨x.board,Bag.full⟩ by
      rintro ⟨_,_⟩ rfl; rfl) _ bag
  have unequal : board 0 ≠ board 5 := by
    intro eq
    apply avoid σ sol.1 4
    exact (congrArg (fun b : Boundary σ => b.val.val) eq).symm
  have inj : Function.Injective board := by
    intro i j same
    have u := FirstLossExcursion.occupancy sol.1 (arrives i)
    have v := FirstLossExcursion.occupancy sol.1 (arrives j)
    rw [same] at u
    have h : i.val = j.val ∨ (i.val = 0 ∧ j.val = 5) ∨ (i.val = 5 ∧ j.val = 0) := by
      have := i.isLt; have := j.isLt; omega
    rcases h with h|⟨a,b⟩|⟨a,b⟩
    · exact Fin.ext h
    · exact False.elim (unequal (by simpa [show i = 0 from Fin.ext a,show j = 5 from Fin.ext b] using same))
    · exact False.elim (unequal (by simpa [show i = 5 from Fin.ext a,show j = 0 from Fin.ext b] using same.symm))
  simpa using Fintype.card_le_of_injective board inj

end Tetris.FirstLossEmptyTarget
