import FirstLossBoundaryOrder
import Mathlib.RingTheory.PowerSeries.Inverse

/-!
# First loss before returning to the empty board

Observe the fixed solver at fresh-bag boundaries. Split a trajectory at
its first positive-time live return to the starting board. A first loss in
bag n+1 either occurs on the initial excursion or follows a return after
i+1 bags and a fresh copy of the original process. Loss inside a bag is
charged before checking for a return at its end. The identities are
coefficientwise, so trajectories which never return need no extra assumption.
-/

namespace Tetris.FirstLossExcursion

open Finset FirstLossBoundaryCutoff FirstLossBoundaryOrder FirstLossPolicySeries
open scoped Classical

section Split

variable {X : Type*} (T : Module.End ℚ (X → ℚ)) (base : X)

/-- Delete the contribution of a successor equal to the restart state. -/
private noncomputable def avoid : Module.End ℚ (X → ℚ) := T.comp ({
  toFun := fun f y => if y = base then 0 else f y
  map_add' := fun f g => by ext y; by_cases eq : y = base <;> simp [eq]
  map_smul' := fun c f => by ext y; by_cases eq : y = base <;> simp [eq]
} : Module.End ℚ (X → ℚ))

private theorem avoid_apply (f : X → ℚ) (x : X) :
    avoid T base f x = T (fun y => if y = base then 0 else f y) x := rfl

private noncomputable def hit : X → ℚ := T (fun y => if y = base then 1 else 0)

private theorem split_step (f : X → ℚ) :
    T f = avoid T base f + f base • hit T base := by
  let outside (y : X) := if y = base then 0 else f y
  let atBase (y : X) : ℚ := if y = base then 1 else 0
  have eq : f = outside + f base • atBase := by
    ext y
    by_cases h : y = base <;> simp [outside,atBase,h]
  calc
    T f = T (outside + f base • atBase) := congrArg T eq
    _ = _ := by rw [map_add,map_smul]; rfl

/-- Reward in bag n+1 after n completed bags with no live return. -/
noncomputable def beforeReturn (reward : X → ℚ) (n : ℕ) : ℚ :=
  ((avoid T base)^n) reward base

/-- Mass of the first live return at the end of bag n+1. -/
noncomputable def firstReturn (n : ℕ) : ℚ := beforeReturn T base (hit T base) n

/-- Renewal at a single boundary state. Index zero of the reward means
the first bag. A return uses at least one bag, so every summand reads a
strictly earlier coefficient. -/
theorem split_at_return (reward : X → ℚ) (n : ℕ) :
    (T^n) reward base = beforeReturn T base reward n +
      ∑ i ∈ range n, firstReturn T base i * (T^(n-(i+1))) reward base := by
  induction n generalizing reward with
  | zero => simp [beforeReturn]
  | succ n ih =>
    have split : beforeReturn T base (T reward) n =
        beforeReturn T base reward (n+1) + firstReturn T base n * reward base := by
      unfold beforeReturn firstReturn
      rw [split_step T base reward,map_add,map_smul,pow_succ,Module.End.mul_apply]
      simp [beforeReturn,mul_comm]
    rw [pow_succ,Module.End.mul_apply,ih,split,sum_range_succ]
    have prior : ∀ i ∈ range n, (T^(n-(i+1))) (T reward) base =
        (T^(n+1-(i+1))) reward base := by
      intro i hi
      have lt := mem_range.mp hi
      rw [show n+1-(i+1) = (n-(i+1))+1 by omega,pow_succ,Module.End.mul_apply]
    simp_rw [show n+1-(n+1) = 0 by omega,pow_zero]
    rw [Finset.sum_congr rfl (fun i hi => congrArg (firstReturn T base i * ·) (prior i hi))]
    simp [add_assoc,add_comm]

end Split

/-- The power series for any reward equals the excursion series divided
by one minus the positive-time return series. Index zero of the loss
series represents bag one. Multiplication by X puts each return at its
actual length. -/
theorem renewal_identity {X : Type*} (T : Module.End ℚ (X → ℚ)) (base : X) (f : X → ℚ) :
    let F := PowerSeries.mk (fun n => (T^n) f base)
    let A := PowerSeries.mk (beforeReturn T base f)
    let R := PowerSeries.X * PowerSeries.mk (firstReturn T base)
    (1 - R) * F = A := by
  dsimp only
  rw [sub_mul,one_mul,mul_assoc]
  ext n
  induction n with
  | zero => simp [beforeReturn]
  | succ n _ =>
    rw [map_sub,PowerSeries.coeff_mk,PowerSeries.coeff_succ_X_mul,PowerSeries.coeff_mul,
      Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk]
    simp only [PowerSeries.coeff_mk]
    have h := split_at_return T base f (n+1)
    simp only [Nat.succ_sub_succ_eq_sub] at h
    linarith

/-- The two zero windows have the same length, including a window of
length zero. If the initial excursion and the full policy have their
first loss in bag k, the coefficient in that bag agrees exactly. -/
theorem zero_window_iff {X : Type*} (T : Module.End ℚ (X → ℚ)) (base : X) (f : X → ℚ) (D : ℕ) :
    (∀ n < D, (T^n) f base = 0) ↔ ∀ n < D, beforeReturn T base f n = 0 := by
  have first (n : ℕ) (prior : ∀ j < n, (T^j) f base = 0) :
      (T^n) f base = beforeReturn T base f n := by
    rw [split_at_return]
    suffices (∑ i ∈ range n, firstReturn T base i * (T^(n-(i+1))) f base) = 0 by rw [this,add_zero]
    apply sum_eq_zero
    intro i hi
    rw [prior _ (by have := mem_range.mp hi; omega),mul_zero]
  constructor
  · intro zero n hn
    exact (first n (fun j hj => zero j (hj.trans hn))).symm.trans (zero n hn)
  · intro zero n
    induction n using Nat.strong_induction_on with
    | h n ih =>
      intro hn
      exact (first n (fun j hj => ih j hj (hj.trans hn))).trans (zero n hn)

/-- Zero loss on the initial excursion characterizes zero loss forever,
including when eventual return has probability less than one. -/
theorem zero_iff_beforeReturn {X : Type*} (T : Module.End ℚ (X → ℚ)) (base : X) (f : X → ℚ) :
    (∀ n : ℕ, (T^n) f base = 0) ↔ ∀ n, beforeReturn T base f n = 0 := by
  constructor
  · intro h n
    exact (zero_window_iff T base f (n+1)).mp (fun i _ => h i) n (by omega)
  · intro h n
    exact (zero_window_iff T base f (n+1)).mpr (fun i _ => h i) n (by omega)

/-- At refill k, all live boards have the same occupied-cell residue. -/
theorem occupancy {σ : Solver standard} (v : ValidSolver standard σ)
    {k : ℕ} {b : Boundary σ} (a : Arrives k b) :
    (state b).board.count % 10 = (28*k)%10 := by
  obtain ⟨s,hs,_,last⟩ := a
  have fits (n : ℕ) : ({ σ (FirstLossBoundaryCutoff.trace σ s n) (s n) with piece := s n } : Placement).Valid standard := by
    have draw : s n ∈ (FirstLossBoundaryCutoff.trace σ s n).bag := by rw [FirstLossBoundaryCutoff.trace,adversarialTrace_bag]; exact hs n
    obtain ⟨piece,ok⟩ := v _ _ draw
    rwa [Placement.eta_of_piece_eq piece]
  have mass := ClearRate.adversarialTrace_count_mod_ten (GameState.init_board_wf _) fits (7*k)
  rw [← last]
  simpa only [GameState.init_board_count,Nat.zero_add,← Nat.mul_assoc] using mass

attribute [local irreducible] bagTransfer

private theorem avoid_advance {σ : Solver standard} (v : ValidSolver standard σ) (b : Boundary σ)
    {k : ℕ} {x : Boundary σ} (a : Arrives k x) (n : ℕ) (f : Boundary σ → ℚ)
    (zero : ∀ y, Arrives (k+n) y → f y = 0) : ((avoid (bagTransfer σ) b)^n) f x = 0 := by
  induction n generalizing k x with
  | zero => exact zero x a
  | succ n ih =>
    rw [pow_succ',Module.End.mul_apply]
    rw [avoid_apply]
    apply Eq.trans _ (show bagTransfer σ 0 x = 0 by rw [map_zero]; rfl)
    apply bagTransfer_congr v a
    intro y hy
    split_ifs
    · rfl
    · exact ih hy (fun z hz => zero z (by simpa only [Nat.succ_add,Nat.add_succ] using hz))

/-- The first-return series has support only at lengths 5,10,15,... bags.
This remains true if the same refill board is encountered along different
draw histories. The proof uses mass conservation at the successor time. -/
theorem return_period {σ : Solver standard} (v : ValidSolver standard σ)
    {k : ℕ} {b : Boundary σ} (start : Arrives k b) (n : ℕ) (off : ¬ 5 ∣ n+1) :
    firstReturn (bagTransfer σ) b n = 0 := by
  apply avoid_advance v b start n
  intro x hx
  unfold hit
  apply Eq.trans _ (show bagTransfer σ 0 x = 0 by rw [map_zero]; rfl)
  apply bagTransfer_congr v hx
  intro y hy
  have different : y ≠ b := by
    rintro rfl
    have u := occupancy v start
    have w := occupancy v hy
    omega
  simp [different]

/-- From empty, the first D excursion coefficients alone determine
universal survival. D can be any upper bound on the number of distinct
reachable live refill boards. No eventual-return premise is needed. -/
theorem solves_iff_excursion_window {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ b : Boundary σ, state b = GameState.init ∧ ∀ D, Fintype.card (Boundary σ) ≤ D →
      (SolvesTetrisValid standard σ ↔ ∀ n < D, beforeReturn (bagTransfer σ) b (bagHazard σ) n = 0) := by
  obtain ⟨b,empty,eq⟩ := future_init v
  refine ⟨b,empty,fun D cap => ?_⟩
  rw [← zero_window_iff]
  change SolvesTetrisValid standard σ ↔ ∀ n < D, future σ n b = 0
  constructor
  · intro sol n _
    have coeff (m : ℕ) : FirstLossMeasure.taylorCoeff width (live σ) (m+1) = 0 :=
      (coefficient_zero_iff m).mpr (fun s hs _ => sol.2 s hs _)
    have zero : bagMass σ n = 0 := by simp only [bagMass,coeff,sum_const_zero]
    exact_mod_cast (eq n).trans zero
  · intro safe
    apply (solves_iff_window v D cap).mpr
    intro n hn
    have zero : bagMass σ (n/7) = 0 := by rw [← eq,safe _ (by omega),Rat.cast_zero]
    have offs := (sum_eq_zero_iff_of_nonneg (f := fun j =>
      FirstLossMeasure.taylorCoeff width (live σ) (7*(n/7)+j+1)) (fun _ _ => ENNReal.toReal_nonneg)).mp zero
    simpa only [Nat.div_add_mod] using offs (n%7) (mem_range.mpr (Nat.mod_lt _ (by decide)))

end Tetris.FirstLossExcursion
