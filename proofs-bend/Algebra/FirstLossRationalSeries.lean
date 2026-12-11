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

theorem denominator_degree {d : ℕ} (w : Fin d → K) : (denominator w).natDegree ≤ d := by
  apply (Polynomial.natDegree_sub_le _ _).trans
  apply max_le (by simp)
  apply Polynomial.natDegree_sum_le_of_forall_le
  intro j _
  exact (Polynomial.natDegree_C_mul_le _ _).trans (by simp)

private theorem ne_zero_den {d : ℕ} (w : Fin d → K) : denominator w ≠ 0 := by
  intro h
  have := normalized w
  rw [h,Polynomial.coe_zero,map_zero] at this
  exact zero_ne_one this

/-- Any polynomial fraction for the sequence agrees by cross multiplication
with the numerator and denominator of every certified recurrence. -/
theorem cross_multiply {a : ℕ → K} {P Q : K[X]} {d : ℕ} (w : Fin d → K)
    (known : (Q : PowerSeries K) * PowerSeries.mk a = (P : PowerSeries K))
    (rec : (LinearRecurrence.mk d w).IsSolution a) :
    P * denominator w = Q * numerator a w := by
  apply Polynomial.coe_injective
  rw [Polynomial.coe_mul,Polynomial.coe_mul,← known,← (polynomial_identity a w).mp rec]
  ring

/-- For a reduced presentation P/Q of the true series, *every* recurrence
has width at least the degree of Q and strictly greater than the degree
of P. The second condition detects a delayed polynomial loss even when
Q is one. The degree of the zero polynomial is minus infinity. -/
theorem reduced_degree_bounds {a : ℕ → K} {P Q : K[X]} (reduced : IsCoprime Q P)
    (nonzero : Q ≠ 0) (known : (Q : PowerSeries K) * PowerSeries.mk a = (P : PowerSeries K))
    {d : ℕ} (w : Fin d → K) (rec : (LinearRecurrence.mk d w).IsSolution a) :
    Q.natDegree ≤ d ∧ P.degree < d := by
  have cross := cross_multiply w known rec
  have divQ : Q ∣ denominator w := reduced.dvd_of_dvd_mul_left ⟨_,cross⟩
  obtain ⟨factor,hfactor⟩ := divQ
  have denNe := ne_zero_den w
  constructor
  · exact (Polynomial.natDegree_le_of_dvd ⟨factor,hfactor⟩ denNe).trans (denominator_degree w)
  · have mulEq : Q * (P * factor) = Q * numerator a w := by
      rw [← cross,hfactor]; ring
    have numEq := mul_left_cancel₀ nonzero mulEq
    by_cases zero : P = 0
    · simp [zero]
    · have factorNe : factor ≠ 0 := by intro eq; apply denNe; simp [hfactor,eq]
      have numNe : numerator a w ≠ 0 := numEq ▸ mul_ne_zero zero factorNe
      exact (Polynomial.degree_le_of_dvd ⟨factor,numEq.symm⟩ numNe).trans_lt (numerator_degree a w)

/-- Read the recurrence weights from a normalized polynomial of degree
at most d, padding any missing high coefficients with zeros. -/
private theorem recover {d : ℕ} (Q : K[X]) (unitCoeff : Q.coeff 0 = 1) (degree : Q.natDegree ≤ d) :
    denominator (fun j : Fin d => -Q.coeff (d-j.val)) = Q := by
  classical
  ext n
  simp only [denominator,Polynomial.coeff_sub,Polynomial.finset_sum_coeff,Polynomial.coeff_C_mul_X_pow]
  by_cases first : n = 0
  · subst n
    have vanish (j : Fin d) : ¬ (0 = d-j.val) := by have := j.isLt; omega
    simp [vanish,unitCoeff]
  · by_cases inside : n ≤ d
    · let pick : Fin d := ⟨d-n,by omega⟩
      have hit : n = d-pick.val := by dsimp [pick]; omega
      rw [Finset.sum_eq_single pick]
      · simp [Polynomial.coeff_one,first,← hit]
      · intro i _ different
        have miss : n ≠ d-i.val := by
          intro eq
          apply different
          apply Fin.ext
          change i.val = d-n
          have := i.isLt
          omega
        simp [miss]
      · simp
    · have miss (j : Fin d) : n ≠ d-j.val := by omega
      have zero := Polynomial.coeff_eq_zero_of_natDegree_lt (lt_of_le_of_lt degree (lt_of_not_ge inside))
      simp [Polynomial.coeff_one,first,miss,zero]

/-- A normalized reduced rational presentation gives the exact recurrence
order test. The least width d satisfies degree(Q) ≤ d and degree(P) < d.
The strict inequality retains any finite initial delay in the numerator. -/
theorem order_iff_degrees {a : ℕ → K} {P Q : K[X]} (reduced : IsCoprime Q P)
    (unitCoeff : Q.coeff 0 = 1) (known : (Q : PowerSeries K) * PowerSeries.mk a = (P : PowerSeries K))
    (d : ℕ) :
    (∃ w : Fin d → K, (LinearRecurrence.mk d w).IsSolution a) ↔ Q.natDegree ≤ d ∧ P.degree < d := by
  constructor
  · rintro ⟨w,rec⟩
    have ne : Q ≠ 0 := by intro zero; simp [zero] at unitCoeff
    exact reduced_degree_bounds reduced ne known w rec
  · rintro ⟨den,num⟩
    let w (j : Fin d) := -Q.coeff (d-j.val)
    have eq : denominator w = Q := recover Q unitCoeff den
    refine ⟨w,?_⟩
    intro n
    have h := residual a w n
    rw [eq,known,Polynomial.coeff_coe] at h
    have upper : (d : WithBot ℕ) ≤ ↑(n+d) := by exact_mod_cast Nat.le_add_left d n
    rw [Polynomial.coeff_eq_zero_of_degree_lt (num.trans_le upper)] at h
    exact sub_eq_zero.mp h.symm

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
