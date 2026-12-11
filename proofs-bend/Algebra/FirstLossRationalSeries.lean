import FirstLossRecurrenceWindow
import Mathlib.RingTheory.PowerSeries.Trunc
import Mathlib.RingTheory.PowerSeries.Inverse

/-!
# A polynomial fraction for the full first-loss series

For a sequence a[0], a[1], ... and weights w[0], ..., w[d-1], form
Q(X) = 1 - sum_j w[j] X^(d-j). The recurrence of width d holds at
every offset exactly when Q times the series is a polynomial of degree
strictly below d. Its first d coefficients give the numerator P, and
Q has constant coefficient one. This is an identity of formal power
series and requires no evaluation or analytic convergence.

Here a[0] is loss on the first draw or in the first bag. Multiplication
by X restores the usual draw or bag index starting at one.
-/

namespace Tetris.FirstLossRationalSeries

open Finset
open scoped Polynomial PowerSeries

variable {K : Type*} [Field K]

/-- Reverse the recurrence weights to put lag one on X and lag d on X^d. -/
noncomputable def denominator {d : ℕ} (w : Fin d → K) : K[X] :=
  1 - ∑ j : Fin d, Polynomial.C (w j) * Polynomial.X^(d-j.val)

private theorem expand {d : ℕ} (w : Fin d → K) :
    ((denominator w : K[X]) : PowerSeries K) = 1 - ∑ j : Fin d, PowerSeries.C (w j) * PowerSeries.X^(d-j.val) := by
  change Polynomial.coeToPowerSeries.ringHom (denominator w) = _
  simp [denominator,map_sub,map_sum,map_mul,map_pow]

theorem normalized {d : ℕ} (w : Fin d → K) :
    PowerSeries.constantCoeff ((denominator w : K[X]) : PowerSeries K) = 1 := by
  rw [expand]
  simp only [map_sub,map_one,map_sum,map_mul,map_pow,PowerSeries.constantCoeff_X,PowerSeries.constantCoeff_C]
  have each (j : Fin d) : (0 : K) ^ (d-j.val) = 0 := zero_pow (by have := j.isLt; omega)
  simp [each]

/-- The coefficients past the numerator are exactly the recurrence residuals. -/
theorem residual {d : ℕ} (a : ℕ → K) (w : Fin d → K) (n : ℕ) :
    PowerSeries.coeff (n+d) (((denominator w : K[X]) : PowerSeries K) * PowerSeries.mk a) =
      a (n+d) - ∑ j : Fin d, w j * a (n+j.val) := by
  rw [expand,sub_mul,one_mul,Finset.sum_mul,map_sub,map_sum,PowerSeries.coeff_mk]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [mul_assoc,PowerSeries.coeff_C_mul,PowerSeries.coeff_X_pow_mul',if_pos (by omega),PowerSeries.coeff_mk]
  congr 2
  have := j.isLt
  omega

/-- Extract the polynomial numerator. This uses only a[0] through a[d-1]. -/
noncomputable def numerator {d : ℕ} (a : ℕ → K) (w : Fin d → K) : K[X] :=
  PowerSeries.trunc d (((denominator w : K[X]) : PowerSeries K) * PowerSeries.mk a)

theorem polynomial_identity {d : ℕ} (a : ℕ → K) (w : Fin d → K) :
    (LinearRecurrence.mk d w).IsSolution a ↔
      ((denominator w : K[X]) : PowerSeries K) * PowerSeries.mk a = (numerator a w : PowerSeries K) := by
  let f := ((denominator w : K[X]) : PowerSeries K) * PowerSeries.mk a
  have cutoff (n : ℕ) : PowerSeries.coeff n (numerator a w : PowerSeries K) =
      if n < d then PowerSeries.coeff n f else 0 := by
    rw [Polynomial.coeff_coe, numerator, PowerSeries.coeff_trunc]
  constructor
  · intro rec
    ext n
    rw [cutoff]
    split_ifs with small
    · rfl
    · obtain ⟨k,eq⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_gt small)
      rw [eq,Nat.add_comm d k,residual,rec k,sub_self]
  · intro eq n
    have h := congrArg (PowerSeries.coeff (R := K) (n+d)) eq
    rw [residual,cutoff,if_neg (by omega)] at h
    exact sub_eq_zero.mp h

theorem numerator_degree {d : ℕ} (a : ℕ → K) (w : Fin d → K) :
    (numerator a w).degree < d := PowerSeries.degree_trunc_lt _ _

/-- The first d entries determine P even before the recurrence is established. -/
theorem numerator_congr {d : ℕ} {a b : ℕ → K} (w : Fin d → K) (same : ∀ n < d, a n = b n) :
    numerator a w = numerator b w := by
  ext n
  simp only [numerator,PowerSeries.coeff_trunc]
  split_ifs with early
  · simp only [PowerSeries.coeff_mul,PowerSeries.coeff_mk]
    apply Finset.sum_congr rfl
    intro ij mem
    have eq := Finset.mem_antidiagonal.mp mem
    rw [same ij.2 (by omega)]
  · rfl

/-- The formal quotient uses the unique inverse of the normalized denominator.
No convergence at a real evaluation point is assumed. -/
theorem fraction {d : ℕ} (a : ℕ → K) (w : Fin d → K)
    (rec : (LinearRecurrence.mk d w).IsSolution a) :
    PowerSeries.mk a = (((denominator w : K[X]) : PowerSeries K))⁻¹ * (numerator a w : PowerSeries K) := by
  rw [← (polynomial_identity a w).mp rec,← mul_assoc]
  have norm := normalized w
  rw [PowerSeries.inv_mul_cancel _ (by rw [norm]; exact one_ne_zero),one_mul]

/-- The normalized denominator is invertible over formal series. -/
theorem denominator_unit {d : ℕ} (w : Fin d → K) :
    IsUnit ((denominator w : K[X]) : PowerSeries K) :=
  PowerSeries.isUnit_iff_constantCoeff.mpr (by rw [normalized]; exact isUnit_one)

/-- Closed form for the bag coefficients of the actual online solver. The
finite fit and a previously established order bound supply the recurrence. -/
theorem solver_fraction {σ : Solver GameConfig.standard} {D d : ℕ}
    (known : ∃ u : Fin D → ℝ, (LinearRecurrence.mk D u).IsSolution (FirstLossPolicySeries.bagMass σ))
    (w : Fin d → ℝ) (fit : (FirstLossRecurrenceWindow.hankel (FirstLossPolicySeries.bagMass σ) D d).mulVec w =
      fun i => FirstLossPolicySeries.bagMass σ (i.val+d)) :
    ((denominator w : ℝ[X]) : PowerSeries ℝ) * PowerSeries.mk (FirstLossPolicySeries.bagMass σ) =
      (numerator (FirstLossPolicySeries.bagMass σ) w : PowerSeries ℝ) := by
  obtain ⟨u,rec⟩ := known
  exact (polynomial_identity _ w).mp ((FirstLossRecurrenceWindow.finite_test _ rec d w).mpr fit)

/-- Given a proved denominator for the actual solver's bag sequence,
universal survival is equivalent to the finite numerator polynomial
being identically zero. This includes a width-zero recurrence. -/
theorem numerator_zero_iff_solves {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    {d : ℕ} (w : Fin d → ℝ) (rec : (LinearRecurrence.mk d w).IsSolution (FirstLossPolicySeries.bagMass σ)) :
    numerator (FirstLossPolicySeries.bagMass σ) w = 0 ↔ SolvesTetrisValid GameConfig.standard σ := by
  let a := FirstLossPolicySeries.bagMass σ
  have identity := (polynomial_identity a w).mp rec
  constructor
  · intro zero
    change numerator a w = 0 at zero
    rw [zero,Polynomial.coe_zero] at identity
    have noSeries := (mul_eq_zero.mp identity).resolve_left (denominator_unit w).ne_zero
    apply FirstLossPolicySeries.solves_of_bag_recurrence legal d w rec
    intro k _
    have h := congrArg (PowerSeries.coeff (R := ℝ) k) noSeries
    change a k < _
    rw [show a k = 0 by simpa using h]
    positivity
  · intro solves
    have coeffZero (n : ℕ) : FirstLossMeasure.taylorCoeff FirstLossPolicySeries.width
        (FirstLossPolicySeries.live σ) (n+1) = 0 :=
      (FirstLossPolicySeries.coefficient_zero_iff n).mpr (fun s hs _ => solves.2 s hs _)
    have noSeries : PowerSeries.mk a = 0 := by
      ext k
      simp [a,FirstLossPolicySeries.bagMass,coeffZero]
    rw [noSeries,mul_zero] at identity
    exact Polynomial.coe_eq_zero_iff.mp identity.symm

end Tetris.FirstLossRationalSeries
