import FirstLossPolicySeries
import Mathlib.Algebra.LinearRecurrence
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Identifying the minimal recurrence from a proved order bound

Suppose the true sequence is known to satisfy some homogeneous recurrence
of order D, even if its weights are unknown. A proposed order-d recurrence
is valid at every horizon if it holds on the first D offsets. Indeed, both
sides are solutions of the original recurrence. Their equality is determined
by their first D entries. At most D+d coefficients are needed for this test.

The resulting rectangular Hankel system is exact over a field. Its least
solvable width is the true minimal order. With no independently proved
order bound the same finite calculation has no such implication.
-/

namespace Tetris.FirstLossRecurrenceWindow

open Finset

variable {K : Type*} [Field K]

/-- The Hankel system for a proposed width d, using D successive offsets. -/
def hankel (a : ℕ → K) (D d : ℕ) : Matrix (Fin D) (Fin d) K := fun i j => a (i.val+j.val)

private theorem shift_solution (R : LinearRecurrence K) {a : ℕ → K} (sol : R.IsSolution a) (k : ℕ) :
    R.IsSolution (fun n => a (n+k)) := by
  intro n
  simpa only [Nat.add_right_comm n _ k] using sol (n+k)

/-- Only the order of the prior bound enters the finite test. The two
sets of recurrence weights may be unrelated and signed. -/
theorem finite_test {a : ℕ → K} (R : LinearRecurrence K) (known : R.IsSolution a)
    (d : ℕ) (w : Fin d → K) :
    (LinearRecurrence.mk d w).IsSolution a ↔
      (hankel a R.order d).mulVec w = fun i => a (i.val+d) := by
  let u (n : ℕ) := a (n+d)
  let v : ℕ → K := ∑ j : Fin d, w j • (fun n : ℕ => a (n+j.val))
  have value (n : ℕ) : v n = ∑ j : Fin d, w j * a (n+j.val) := by
    simp [v,Finset.sum_apply]
  have hv : v ∈ R.solSpace := R.solSpace.sum_mem fun j _ =>
    R.solSpace.smul_mem _ (shift_solution R known j.val)
  have hu := shift_solution R known d
  have eval (i : Fin R.order) : (hankel a R.order d).mulVec w i = v i := by
    rw [value]
    change (∑ j : Fin d, a (i.val+j.val) * w j) = _
    exact Finset.sum_congr rfl (fun (j : Fin d) _ => mul_comm (a (i+j.val)) (w j))
  constructor
  · intro rec
    funext i
    rw [eval,value]
    exact (rec i.val).symm
  · intro window
    have eq : u = v := (R.sol_eq_of_eq_init _ _ hu hv).mpr (by
      intro i hi
      exact (congrFun window ⟨i,mem_range.mp hi⟩).symm.trans (eval ⟨i,mem_range.mp hi⟩))
    intro n
    exact (congrFun eq n).trans (value n)

/-- For a nonsingular leading d by d Hankel block, the first 2d
coefficients determine the unique possible weights. The remaining
rectangular equations still have to pass the finite test. -/
theorem unique_weights {a : ℕ → K} {d : ℕ} (nonzero : (hankel a d d).det ≠ 0)
    {v w : Fin d → K} (hv : (hankel a d d).mulVec v = fun i => a (i.val+d))
    (hw : (hankel a d d).mulVec w = fun i => a (i.val+d)) : v = w := by
  exact (Matrix.mulVec_injective_iff_isUnit.mpr ((Matrix.isUnit_iff_isUnit_det _).mpr
    (isUnit_iff_ne_zero.mpr nonzero))) (hv.trans hw.symm)

/-- A finite certificate of *minimality* of a proposed order only needs
to rule out the immediately smaller width. Shorter recurrences pad by
shifting the identity forward. This includes the width-zero case. -/
theorem pad {a : ℕ → K} {d : ℕ} (w : Fin d → K)
    (rec : (LinearRecurrence.mk d w).IsSolution a) :
    ∃ w' : Fin (d+1) → K, (LinearRecurrence.mk (d+1) w').IsSolution a := by
  refine ⟨Fin.cons (α := fun _ => K) 0 w,?_⟩
  intro n
  change a (n+(d+1)) = ∑ j : Fin (d+1), Fin.cons (α := fun _ => K) 0 w j * a (n+j.val)
  rw [Fin.sum_univ_succ]
  simpa [Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using rec (n+1)

theorem pad_to {a : ℕ → K} {d e : ℕ} (le : d ≤ e)
    (h : ∃ w : Fin d → K, (LinearRecurrence.mk d w).IsSolution a) :
    ∃ w : Fin e → K, (LinearRecurrence.mk e w).IsSolution a := by
  induction e, le using Nat.le_induction with
  | base => exact h
  | succ e _ ih => obtain ⟨w,rec⟩ := ih; exact pad w rec

/-- Unknown weights of a prior order-D recurrence suffice. Checking D
equations per width distinguishes the exact minimum, including zero. -/
theorem minimal_iff {a : ℕ → K} {D : ℕ} (bound : ∃ u : Fin D → K, (LinearRecurrence.mk D u).IsSolution a)
    (d : ℕ) :
    ((∃ w : Fin d → K, (LinearRecurrence.mk d w).IsSolution a) ∧
      ∀ e < d, ¬∃ u : Fin e → K, (LinearRecurrence.mk e u).IsSolution a) ↔
    ((∃ w, (hankel a D d).mulVec w = fun i => a (i.val+d)) ∧
      ∀ e, e+1 = d → ¬∃ u, (hankel a D e).mulVec u = fun i => a (i.val+e)) := by
  obtain ⟨u,rec⟩ := bound
  have test (e : ℕ) : (∃ w : Fin e → K, (LinearRecurrence.mk e w).IsSolution a) ↔
      ∃ w, (hankel a D e).mulVec w = fun i => a (i.val+e) :=
    exists_congr (fun w => finite_test _ rec e w)
  constructor
  · rintro ⟨yes,no⟩
    exact ⟨(test d).mp yes,fun e eq fit => no e (by omega) ((test e).mpr fit)⟩
  · rintro ⟨yes,no⟩
    refine ⟨(test d).mpr yes,?_⟩
    intro e small witness
    exact no (d-1) (by omega) ((test _).mp (pad_to (by omega : e ≤ d-1) witness))

/-- Without a proved cap, even perfect agreement with the zero sequence
on N whole bags can hide unit first-loss mass in bag N+1. The fitted
zero recurrence fails at the first offset beyond that window. This is
an abstract series example and places no realizability assumption on a
Tetris policy. -/
theorem delayed_mass (N : ℕ) : ∃ a : ℕ → ℚ, (∀ k < N, a k = 0) ∧ a N = 1 ∧
    (hankel a N 0).mulVec 0 = (fun i => a (i.val+0)) ∧
    ¬(LinearRecurrence.mk 0 (fun _ => 0)).IsSolution a := by
  let a (k : ℕ) : ℚ := if k = N then 1 else 0
  have early (k : ℕ) (hk : k < N) : a k = 0 := if_neg hk.ne
  refine ⟨a,early,if_pos rfl,?_,?_⟩
  · funext i
    simp [early i.val i.isLt]
  · intro rec
    have := rec N
    change a (N+0) = ∑ j : Fin 0, 0 * a (N+j.val) at this
    simp [a] at this

/-- In the standard game, an independently proved cap and a finite fit
certify the short bag recurrence. Only its own first d bag masses need
the strict sub-prefix bound afterwards. -/
theorem solves_of_finite_fit {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    {D : ℕ} (bound : ∃ u : Fin D → ℝ, (LinearRecurrence.mk D u).IsSolution (FirstLossPolicySeries.bagMass σ))
    (d : ℕ) (w : Fin d → ℝ)
    (fit : (hankel (FirstLossPolicySeries.bagMass σ) D d).mulVec w =
      fun i => FirstLossPolicySeries.bagMass σ (i.val+d))
    (initial : ∀ k < d, FirstLossPolicySeries.bagMass σ k < 1 / (5040 : ℝ)^(k+1)) :
    SolvesTetrisValid GameConfig.standard σ := by
  obtain ⟨u,rec⟩ := bound
  exact FirstLossPolicySeries.solves_of_bag_recurrence legal d w ((finite_test _ rec d w).mpr fit) initial

end Tetris.FirstLossRecurrenceWindow
