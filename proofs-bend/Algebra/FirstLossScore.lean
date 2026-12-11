import Proofs.Safety.SafeSet
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Rat.Cast.Order

/-!
# A scalar certificate for the standard Tetris game

For each possible reveal take the least successor score over its legal
hard drops. A lost successor costs one. Sum over the remaining bag.
A strict upper bound on this sum controls every reveal individually.
The score may depend on the settled board and the remaining pieces.
-/

namespace Tetris.FirstLossScore

abbrev standard := GameConfig.standard

noncomputable def cost (score : GameState → ℚ) (g : GameState) (p : Piece) (move : Placement) : ℚ :=
  let next := adversarialStep standard g p move
  if next.lost standard then 1 else score next

noncomputable def best (score : GameState → ℚ) (g : GameState) (p : Piece) : ℚ :=
  (Placement.allValidFor standard p).inf' (Placement.standard_allValidFor_nonempty p) (cost score g p)

noncomputable def total (score : GameState → ℚ) (g : GameState) : ℚ := ∑ p ∈ g.bag, best score g p

/-- The initial state meets the low-score threshold. At every live low-score
state, the best costs of all legal draws together lie strictly below high.
Any score outside the low region costs at least high. -/
structure Certificate (score : GameState → ℚ) (low high : ℚ) : Prop where
  nonnegative : ∀ g, 0 ≤ score g
  separated : low < high
  positive : 0 < high
  bounded : high ≤ 1
  initial : score GameState.init ≤ low
  gap : ∀ g, low < score g → high ≤ score g
  bound : ∀ g, ¬ g.lost standard → score g ≤ low → total score g < high

theorem best_nonnegative {score : GameState → ℚ} (pos : ∀ g, 0 ≤ score g)
    (g : GameState) (p : Piece) : 0 ≤ best score g p := by
  apply Finset.le_inf'
  intro move _
  dsimp only [cost]
  split
  · norm_num
  · exact pos _

/-- A certified scalar gives a solver with the project's legal-action,
real bag-transition, no-lookahead and universal survival specifications. -/
theorem solves {score : GameState → ℚ} {low high : ℚ} (cert : Certificate score low high) :
    TetrisSolvableValid := by
  let K := {g : GameState | ¬ g.lost standard ∧ score g ≤ low}
  apply tetrisSolvableValid_of_invariant K ⟨GameState.init_not_lost _, cert.initial⟩ (fun _ h => h.1)
  intro g hg p hp
  have cheap : best score g p < high := lt_of_le_of_lt
    (Finset.single_le_sum (fun q _ => best_nonnegative cert.nonnegative g q) hp)
    (cert.bound g hg.1 hg.2)
  obtain ⟨move, valid, minimum⟩ := Finset.exists_mem_eq_inf'
    (Placement.standard_allValidFor_nonempty p) (cost score g p)
  change (Placement.allValidFor standard p).inf' _ _ < high at cheap
  rw [minimum] at cheap
  obtain ⟨piece, fits⟩ := (Placement.mem_allValidFor _ _ _).mp valid
  refine ⟨move,piece,fits,?_⟩
  dsimp only [cost] at cheap
  split at cheap
  · exact False.elim ((not_lt_of_ge cert.bounded) cheap)
  · rename_i live
    exact ⟨live, le_of_not_gt (fun h => (not_le_of_gt cheap) (cert.gap _ h))⟩

/-- Completeness for the unrestricted score language. If a universal legal
solver exists, its winning region supplies a binary certificate. This
direction gives no bound on a formula computing the score. -/
theorem solvable_iff_certificate : TetrisSolvableValid ↔
    ∃ score : GameState → ℚ, (∀ g, score g = 0 ∨ score g = 1) ∧ Certificate score 0 1 := by
  classical
  constructor
  · intro existsSolver
    let score (g : GameState) : ℚ := if g ∈ safe standard then 0 else 1
    have binary (g : GameState) : score g = 0 ∨ score g = 1 := by unfold score; split <;> simp
    have pos (g : GameState) : 0 ≤ score g := by rcases binary g with h | h <;> simp [h]
    refine ⟨score,binary,⟨pos, by decide, by decide, le_rfl, ?_, ?_, ?_⟩⟩
    · simp [score,tetrisSolvableValid_iff_init_safe.mp existsSolver]
    · intro g h
      rcases binary g with zero | one
      · rw [zero] at h
        exact False.elim ((lt_irrefl (0 : ℚ)) h)
      · exact one.ge
    · intro g _ low
      have safe_g : g ∈ safe standard := by
        by_contra outside
        norm_num [score,outside] at low
      have zero (p : Piece) (hp : p ∈ g.bag) : best score g p = 0 := by
        obtain ⟨pl,hpl,hs⟩ := (mem_safe_iff_allValidFor.mp safe_g).2 p hp
        apply le_antisymm _ (best_nonnegative pos _ _)
        apply (Finset.inf'_le _ hpl).trans
        simp [cost,safe_not_lost hs,score,hs]
      unfold total
      rw [Finset.sum_eq_zero zero]
      norm_num
  · rintro ⟨_,_,cert⟩
    exact solves cert

/-- In normalized units, a strict mean cost below high divided by the
current bag cardinality certifies all its reveals. An empty bag in the
ambient state type contributes zero. Legal traces use the engine's refill. -/
theorem bound_of_mean {score : GameState → ℚ} {low high : ℚ} (pos : 0 < high)
    (mean : ∀ g, ¬ g.lost standard → score g ≤ low → g.bag.Nonempty →
      total score g / g.bag.card < high / g.bag.card)
    (g : GameState) (live : ¬ g.lost standard) (inside : score g ≤ low) : total score g < high := by
  by_cases h : g.bag.Nonempty
  · have den : (0 : ℚ) < g.bag.card := by exact_mod_cast Finset.card_pos.mpr h
    exact (div_lt_div_iff_of_pos_right den).mp (mean g live inside h)
  · simpa [total, Finset.not_nonempty_iff_eq_empty.mp h] using pos

/-- Reflection and other symmetries may restrict the proof to one
representative per class. Only low-score live states need a representative,
and its summed cost may overestimate the actual state's. No invariance
assumption about individual chosen placements is required. -/
theorem bound_of_representatives {score : GameState → ℚ} {low high : ℚ}
    (representative : Set GameState) (canon : GameState → GameState)
    (image : ∀ g, ¬ g.lost standard → score g ≤ low → canon g ∈ representative)
    (dominates : ∀ g, ¬ g.lost standard → score g ≤ low →
      total score g ≤ total score (canon g))
    (checked : ∀ r ∈ representative, total score r < high)
    (g : GameState) (live : ¬ g.lost standard) (inside : score g ≤ low) :
    total score g < high :=
  lt_of_le_of_lt (dominates g live inside) (checked _ (image g live inside))

end Tetris.FirstLossScore
