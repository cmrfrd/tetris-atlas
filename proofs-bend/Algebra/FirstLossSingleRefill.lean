import FirstLossPhaseCutoff
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# One possible live board at a five-bag checkpoint

A policy may allow arbitrary intermediate boards and early losses. Suppose
all paths that survive the first five bags end at the empty board. Each
five-bag block then restarts the same stationary policy, with an exact
rational survival factor m/5040^5. Both the block survival probabilities
and the bag-by-bag first-loss coefficients admit closed formulas.
-/

namespace Tetris.FirstLossSingleRefill

open FirstLossBoundaryCutoff FirstLossBoundaryOrder FirstLossPhaseCutoff FirstLossPolicySeries

/-- All surviving five-bag inputs lead to the same original board.
A policy that loses before the checkpoint on every input also satisfies
this shape hypothesis. The survival factor distinguishes that case. -/
def Restarts {σ : Solver standard} (b : Boundary σ) : Prop := ∀ y, Arrives 5 y → y = b

attribute [local irreducible] bagTransfer

/-- The empty board is a live reachable refill at time zero. -/
theorem at_empty {σ : Solver standard} {b : Boundary σ} (empty : state b = GameState.init) :
    Arrives 0 b := by
  obtain ⟨s,hs⟩ := exists_legalSequence
  refine ⟨s,hs,?_,empty.symm⟩
  intro j hj
  obtain rfl : j = 0 := by omega
  change ¬ GameState.init.lost standard
  decide

/-- Five bags multiply every future observable at the restart board by
the same factor. Only the first five-bag successors enter the hypothesis. -/
theorem five_step {σ : Solver standard} (v : ValidSolver standard σ) {b : Boundary σ}
    (empty : state b = GameState.init) (reset : Restarts b) (f : Boundary σ → ℚ) :
    ((bagTransfer σ)^5) f b = ((bagTransfer σ)^5) (fun _ => (1 : ℚ)) b * f b := by
  let U := (bagTransfer σ)^5
  let one : Boundary σ → ℚ := fun _ => 1
  have eq : U f b = U (f b • one) b := by
    apply transfer_pow_congr v (at_empty empty) 5
    intro y hy
    obtain rfl := reset y hy
    simp [one]
  rw [map_smul,Pi.smul_apply,smul_eq_mul] at eq
  change U f b = U one b * f b
  exact eq.trans (mul_comm (f b) (U one b))

private theorem blocks {σ : Solver standard} (v : ValidSolver standard σ) {b : Boundary σ}
    (empty : state b = GameState.init) (reset : Restarts b) (n : ℕ) (f : Boundary σ → ℚ) :
    ((bagTransfer σ)^(5*n)) f b = (((bagTransfer σ)^5) (fun _ => (1 : ℚ)) b)^n * f b := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ,Nat.add_comm (5*n),pow_add,Module.End.mul_apply,five_step v empty reset,ih,pow_succ]
    ring

/-- A single count m determines the entire tail. At ordinary bag k,
the hazard scales by a factor m/5040^5 every five bags, including all
losses in the middle of those bags. -/
theorem geometric {σ : Solver standard} (v : ValidSolver standard σ) {b : Boundary σ}
    (empty : state b = GameState.init) (reset : Restarts b) :
    ∃ m : ℕ, m ≤ 5040^5 ∧
      (∀ n : ℕ, ((bagTransfer σ)^(5*n)) (fun _ => (1 : ℚ)) b = ((m : ℚ)/5040^5)^n) ∧
      ∀ n t : ℕ, bagMass σ (5*n+t) = ((m : ℝ)/5040^5)^n * bagMass σ t := by
  obtain ⟨m,cap,mass⟩ := survival_at_empty v empty 5
  obtain ⟨origin,originEq,series⟩ := future_init v
  have same : origin = b := Subtype.ext (Subtype.ext (congrArg GameState.board (originEq.trans empty.symm)))
  subst origin
  refine ⟨m,cap,fun n => ?_,fun n t => ?_⟩
  · rw [blocks v empty reset,mass,mul_one]
  · rw [← series,← series]
    have h := blocks v empty reset n (((bagTransfer σ)^t) (bagHazard σ))
    rw [mass] at h
    unfold future
    rw [pow_add,Module.End.mul_apply]
    simpa only [Rat.cast_mul,Rat.cast_pow,Rat.cast_div,Rat.cast_natCast,Rat.cast_ofNat] using
      congrArg (fun x : ℚ => (x : ℝ)) h

/-- The normalized count of safe five-bag words is one exactly when the
policy survives every legal input forever. The test includes losses on
all draws before the checkpoint. -/
theorem solves_iff_full {σ : Solver standard} (v : ValidSolver standard σ) {b : Boundary σ}
    (empty : state b = GameState.init) (reset : Restarts b) :
    SolvesTetrisValid standard σ ↔ ((bagTransfer σ)^5) (fun _ => (1 : ℚ)) b = 1 := by
  constructor
  · intro sol
    exact (survival_full_iff v empty 5).mpr (fun s hs j _ => sol.2 s hs j)
  · intro full
    refine ⟨v,fun s hs j => ?_⟩
    have allBlocks : ((bagTransfer σ)^(5*j)) (fun _ => (1 : ℚ)) b = 1 := by
      rw [blocks v empty reset,full,one_pow,mul_one]
    exact (survival_full_iff v empty (5*j)).mp allBlocks s hs j (by omega)

/-- Under the five-bag restart hypothesis, any losing policy's probability
of surviving n whole blocks tends to zero. A single bad block excludes a
positive limiting survival probability, however rare that block is. -/
theorem survival_tends_to_zero {σ : Solver standard} (v : ValidSolver standard σ) {b : Boundary σ}
    (empty : state b = GameState.init) (reset : Restarts b) (loses : ¬ SolvesTetrisValid standard σ) :
    Filter.Tendsto (fun n : ℕ => (((bagTransfer σ)^(5*n)) (fun _ => (1 : ℚ)) b : ℝ))
      Filter.atTop (nhds 0) := by
  obtain ⟨m,cap,mass⟩ := survival_at_empty v empty 5
  have nonneg : 0 ≤ (m : ℝ)/5040^5 := by positivity
  have small : (m : ℝ)/5040^5 < 1 := by
    have notFull := mt (solves_iff_full v empty reset).mpr loses
    rw [mass] at notFull
    have strict : m < 5040^5 := lt_of_le_of_ne cap (by
      intro eq
      apply notFull
      rw [eq]
      norm_num)
    apply (div_lt_one (by positivity)).mpr
    exact_mod_cast strict
  have scaled (n : ℕ) : (((bagTransfer σ)^(5*n)) (fun _ => (1 : ℚ)) b : ℝ) = ((m : ℝ)/5040^5)^n := by
    rw [blocks v empty reset,mass,mul_one]
    push_cast
    rfl
  simpa only [scaled] using
    (tendsto_pow_atTop_nhds_zero_of_lt_one nonneg small :
      Filter.Tendsto (fun n : ℕ => ((m : ℝ)/5040^5)^n) Filter.atTop (nhds 0))

end Tetris.FirstLossSingleRefill
