import FirstLossBoundaryOrder
import FirstLossRationalSeries

/-!
# Finite certificates from a solver's refill bound

The actual-game bag transfer supplies the prior recurrence budget needed
by finite identification. Any independently proved upper bound on the
number of reachable refill boards can be used without listing them.
-/

namespace Tetris.FirstLossBoundaryCertificate

open FirstLossBoundaryCutoff FirstLossBoundaryOrder FirstLossPolicySeries
open FirstLossRecurrenceWindow FirstLossRationalSeries
open scoped Polynomial PowerSeries

/-- Once the reachable-board budget D is proved, a proposed order-d
recurrence is exact iff it passes the first D Hankel equations. -/
theorem finite_fit {σ : Solver standard} (valid : ValidSolver standard σ)
    {D : ℕ} (cap : Fintype.card (Boundary σ) ≤ D) {d : ℕ} (w : Fin d → ℝ) :
    (LinearRecurrence.mk d w).IsSolution (bagMass σ) ↔
      (hankel (bagMass σ) D d).mulVec w = fun i => bagMass σ (i.val+d) := by
  obtain ⟨v,hv⟩ := bag_order valid
  obtain ⟨u,hu⟩ := pad_to cap ⟨fun i => (v i : ℝ),hv⟩
  exact finite_test (LinearRecurrence.mk D u) hu d w

/-- Every fixed valid standard solver has a normalized polynomial
fraction for its actual first-loss bag series. Its numerator vanishes
precisely for universal survival from the new-game state. -/
theorem polynomial_certificate {σ : Solver standard} (valid : ValidSolver standard σ) :
    ∃ (P Q : Polynomial ℝ),
      Q.coeff 0 = 1 ∧ Q.natDegree ≤ Fintype.card (Boundary σ) ∧
      P.degree < (Fintype.card (Boundary σ) : WithBot ℕ) ∧
      (Q : PowerSeries ℝ) * PowerSeries.mk (bagMass σ) = (P : PowerSeries ℝ) ∧
      (P = 0 ↔ SolvesTetrisValid standard σ) := by
  obtain ⟨u,rec⟩ := bag_order valid
  let w : Fin (Fintype.card (Boundary σ)) → ℝ := fun i => u i
  exact ⟨numerator (bagMass σ) w,denominator w,normalized w,denominator_degree w,
    numerator_degree _ w,(polynomial_identity _ w).mp rec,numerator_zero_iff_solves valid w rec⟩

/-- The discounted objective has a policy-independent positive gap above
zero. Even an infimum over an infinite family of valid stationary policies
can vanish only if some member actually survives against every legal input. -/
theorem infimum_zero_iff {I : Type*} (policy : I → Solver standard)
    (valid : ∀ i, ValidSolver standard (policy i)) {z : ENNReal} (positive : z ≠ 0)
    (discount : z ≤ 1) :
    (⨅ i, FirstLossMeasure.series width (live (policy i)) z) = 0 ↔
      ∃ i, SolvesTetrisValid standard (policy i) := by
  let D : ℕ := 1023^20
  let gap : ENNReal := (1 / (5040 : ENNReal)^D) * z^(7*D)
  have gap_pos : 0 < gap := by
    apply ENNReal.mul_pos_iff.mpr
    constructor
    · apply ENNReal.div_pos one_ne_zero
      exact ENNReal.pow_ne_top (by norm_num)
    · exact pos_iff_ne_zero.mpr (pow_ne_zero _ positive)
  constructor
  · intro zero
    have below : (⨅ i, FirstLossMeasure.series width (live (policy i)) z) < gap := zero ▸ gap_pos
    obtain ⟨i,hi⟩ := iInf_lt_iff.mp below
    exact ⟨i,solves_of_discount (valid i) (boundary_card_le _) discount hi⟩
  · rintro ⟨i,sol⟩
    have zero := (zero_iff_solves (valid i) positive).mpr sol
    exact le_antisymm ((iInf_le _ i).trans zero.le) bot_le

/-- Draw one occupies index zero, so the time-zero state contributes no
extra coefficient to the polynomial numerator. -/
noncomputable def pieceMass (σ : Solver standard) (n : ℕ) : ℝ :=
  FirstLossMeasure.taylorCoeff width (live σ) (n+1)

/-- The entire piece-by-piece sequence has a recurrence of order at most
7D. Only lags divisible by seven have nonzero weights. The intermediate
draw positions need no extra hypotheses. -/
theorem full_piece_order {σ : Solver standard} (valid : ValidSolver standard σ) :
    ∃ w : Fin (7*Fintype.card (Boundary σ)) → ℚ,
      (∀ i, ¬ 7 ∣ i.val → w i = 0) ∧
      (LinearRecurrence.mk _ (fun i => (w i : ℝ))).IsSolution (pieceMass σ) := by
  classical
  let D := Fintype.card (Boundary σ)
  obtain ⟨a,rec⟩ := piece_order valid
  let index (j : Fin D) : Fin (7*D) := ⟨7*j.val,Nat.mul_lt_mul_of_pos_left j.isLt (by decide)⟩
  let w (i : Fin (7*D)) : ℚ := ∑ j : Fin D, if i = index j then a j else 0
  refine ⟨w,?_,?_⟩
  · intro i skip
    exact Finset.sum_eq_zero fun j _ => if_neg (fun eq => skip ⟨j.val,congrArg Fin.val eq⟩)
  · intro n
    change pieceMass σ (n+7*D) = ∑ i : Fin (7*D), (w i : ℝ) * pieceMass σ (n+i.val)
    have expand (i : Fin (7*D)) : (w i : ℝ) * pieceMass σ (n+i.val) =
        ∑ j : Fin D, if i = index j then (a j : ℝ) * pieceMass σ (n+i.val) else 0 := by
      simp only [w,Rat.cast_sum,Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j _
      split_ifs <;> simp
    simp_rw [expand]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq',Finset.mem_univ,if_true,index]
    simpa only [pieceMass,Nat.zero_add,Nat.add_comm n] using rec 0 n

/-- A normalized polynomial certificate for the original draw-by-draw
first-loss sequence, including its full transient. -/
theorem piece_polynomial_certificate {σ : Solver standard} (valid : ValidSolver standard σ) :
    ∃ (P Q : Polynomial ℝ),
      Q.coeff 0 = 1 ∧ Q.natDegree ≤ 7*Fintype.card (Boundary σ) ∧
      P.degree < ((7*Fintype.card (Boundary σ) : ℕ) : WithBot ℕ) ∧
      (Q : PowerSeries ℝ) * PowerSeries.mk (pieceMass σ) = (P : PowerSeries ℝ) ∧
      (P = 0 ↔ SolvesTetrisValid standard σ) := by
  obtain ⟨a,_,rec⟩ := full_piece_order valid
  let w := fun i => (a i : ℝ)
  let P := numerator (pieceMass σ) w
  have identity := (polynomial_identity (pieceMass σ) w).mp rec
  refine ⟨P,denominator w,normalized w,denominator_degree w,numerator_degree _ w,identity,?_⟩
  constructor
  · intro zero
    change (denominator w : PowerSeries ℝ) * PowerSeries.mk (pieceMass σ) = (P : PowerSeries ℝ) at identity
    rw [zero,Polynomial.coe_zero] at identity
    have eq := (mul_eq_zero.mp identity).resolve_left (denominator_unit w).ne_zero
    apply (solves_iff_window valid _ le_rfl).mpr
    intro j _
    simpa [pieceMass] using congrArg (PowerSeries.coeff (R := ℝ) j) eq
  · intro solves
    have zero : PowerSeries.mk (pieceMass σ) = 0 := by
      ext n
      simpa [pieceMass] using
        (coefficient_zero_iff n).mpr (fun s hs _ => solves.2 s hs _)
    rw [zero,mul_zero] at identity
    exact Polynomial.coe_eq_zero_iff.mp identity.symm

/-- All bag-first-loss probabilities up to D bags have a common finite
denominator, including probabilities computed under different policies. -/
theorem cumulative_count (σ : Solver standard) (D : ℕ) :
    ∃ c : ℕ, (∑ k ∈ Finset.range D, bagMass σ k) = (c : ℝ) / (5040 : ℝ)^D := by
  induction D with
  | zero => exact ⟨0,by simp⟩
  | succ D ih =>
    obtain ⟨c,h⟩ := ih
    obtain ⟨a,ha⟩ := bag_mass_eq_count σ D
    refine ⟨5040*c+a,?_⟩
    rw [Finset.sum_range_succ,h,ha,pow_succ,Nat.cast_add,Nat.cast_mul]
    push_cast
    field_simp

/-- The exact finite-horizon objective attains a minimum in every
nonempty policy family, even one indexed by infinitely many parameters.
The horizon and its common denominator are independent of the policy. -/
theorem cumulative_minimum {I : Type*} [Nonempty I] (policy : I → Solver standard) (D : ℕ) :
    ∃ i, ∀ j, (∑ k ∈ Finset.range D, bagMass (policy i) k) ≤
      ∑ k ∈ Finset.range D, bagMass (policy j) k := by
  classical
  choose c hc using fun i => cumulative_count (policy i) D
  let realized (n : ℕ) := ∃ i, c i = n
  have existsCount : ∃ n, realized n := ⟨_,Classical.arbitrary I,rfl⟩
  obtain ⟨i,hi⟩ := Nat.find_spec existsCount
  refine ⟨i,fun j => ?_⟩
  rw [hc i,hc j]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast hi.trans_le (Nat.find_min' existsCount ⟨j,rfl⟩)

/-- At the reachable-board budget, even one failing finite prefix
contributes at least one unit to the common numerator. Thus the exact
finite objective detects universal survival from empty. -/
theorem cumulative_test {σ : Solver standard} (v : ValidSolver standard σ)
    {D : ℕ} (cap : Fintype.card (Boundary σ) ≤ D) :
    (∑ k ∈ Finset.range D, bagMass σ k) < 1 / (5040 : ℝ)^D ↔ SolvesTetrisValid standard σ := by
  have pos : (0 : ℝ) < (5040 : ℝ)^D := by positivity
  have nonneg (k : ℕ) : 0 ≤ bagMass σ k := Finset.sum_nonneg fun _ _ => ENNReal.toReal_nonneg
  constructor
  · intro below
    obtain ⟨c,h⟩ := cumulative_count σ D
    rw [h] at below
    have lt : c < 1 := by exact_mod_cast (div_lt_div_iff_of_pos_right pos).mp below
    rw [Nat.lt_one_iff.mp lt,Nat.cast_zero,zero_div] at h
    have allZero := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => nonneg k)).mp h
    apply (solves_iff_window v D cap).mpr
    intro n hn
    have hbag := allZero (n/7) (Finset.mem_range.mpr (by omega))
    have coeff := (Finset.sum_eq_zero_iff_of_nonneg (f := fun j =>
      FirstLossMeasure.taylorCoeff width (live σ) (7*(n/7)+j+1)) (fun _ _ => ENNReal.toReal_nonneg)).mp hbag
    simpa only [Nat.div_add_mod] using coeff (n%7) (Finset.mem_range.mpr (Nat.mod_lt _ (by decide)))
  · intro sol
    have zero (n : ℕ) : FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0 :=
      (coefficient_zero_iff n).mpr (fun s hs _ => sol.2 s hs _)
    simp [bagMass,zero,pos]

/-- One finite objective suffices for the existence question in any
nonempty family with a common refill budget. Its minimizing policy wins
exactly when the family contains a winning policy. -/
theorem optimal_finite_policy {I : Type*} [Nonempty I] (policy : I → Solver standard)
    (valid : ∀ i, ValidSolver standard (policy i)) (D : ℕ)
    (cap : ∀ i, Fintype.card (Boundary (policy i)) ≤ D) :
    ∃ i, (∀ j, (∑ k ∈ Finset.range D, bagMass (policy i) k) ≤
      ∑ k ∈ Finset.range D, bagMass (policy j) k) ∧
      (SolvesTetrisValid standard (policy i) ↔ ∃ j, SolvesTetrisValid standard (policy j)) := by
  obtain ⟨i,best⟩ := cumulative_minimum policy D
  refine ⟨i,best,fun sol => ⟨i,sol⟩,?_⟩
  rintro ⟨j,wins⟩
  exact (cumulative_test (valid i) (cap i)).mp
    (lt_of_le_of_lt (best j) ((cumulative_test (valid j) (cap j)).mpr wins))

end Tetris.FirstLossBoundaryCertificate
