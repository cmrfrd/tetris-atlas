import Mathlib.LinearAlgebra.Matrix.Charpoly.Minpoly
import Mathlib.Algebra.BigOperators.Field

/-!
# Recurrence order of the finite first-loss class calculation

The coefficient at offset zero is the probability of loss on the next piece.
The concrete state-to-class calculation is checked in `Proofs/FirstLossClasses.bend`.
Here the class numerator rows and their common denominator have the same
integer representation. All division in this file takes place in ℚ.
-/

namespace FirstLossClasses

/-- Class first-loss numerator after exactly `offset` successful pieces.
The subscript is the source class. The sum retains draw multiplicity. -/
def numerator {r : ℕ} (row : Matrix (Fin r) (Fin r) ℕ) (loss : Fin r → ℕ) :
    ℕ → Fin r → ℕ
  | 0 => loss
  | n + 1 => row.mulVec (numerator row loss n)

/-- Piece-level probabilities, with the denominator paid even on the losing draw. -/
def coefficient {r : ℕ} (row : Matrix (Fin r) (Fin r) ℕ) (loss : Fin r → ℕ)
    (L : ℕ) (n : ℕ) (c : Fin r) : ℚ :=
  numerator row loss n c / (L : ℚ) ^ (n + 1)

private def transition {r : ℕ} (row : Matrix (Fin r) (Fin r) ℕ) (L : ℕ) :
    Matrix (Fin r) (Fin r) ℚ := fun i j => (row i j : ℚ) / L

private theorem advance {r : ℕ} (row : Matrix (Fin r) (Fin r) ℕ) (loss : Fin r → ℕ)
    (L : ℕ) (n : ℕ) :
    coefficient row loss L (n + 1) = (transition row L).mulVec (coefficient row loss L n) := by
  funext i
  simp only [coefficient, numerator, Matrix.mulVec, dotProduct, transition,
    Nat.cast_sum, Nat.cast_mul, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j _
  rw [pow_succ (L : ℚ) (n + 1), mul_comm ((L : ℚ) ^ (n + 1)) (L : ℚ), div_mul_div_comm]

private theorem shifted {r : ℕ} (row : Matrix (Fin r) (Fin r) ℕ) (loss : Fin r → ℕ)
    (L n j : ℕ) :
    coefficient row loss L (n + j) = ((transition row L) ^ j).mulVec (coefficient row loss L n) := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [Nat.add_succ, advance, ih, Matrix.mulVec_mulVec, pow_succ']

/-- One set of rational weights works for every starting class and every
offset. Exactly `r` preceding values suffice, and the smallest order can be lower. -/
theorem order_le_classes {r : ℕ} (row : Matrix (Fin r) (Fin r) ℕ)
    (loss : Fin r → ℕ) (denomMinusOne : ℕ) :
    ∃ w : ℕ → ℚ, ∀ (n : ℕ) (c : Fin r),
      coefficient row loss (denomMinusOne + 1) (n + r) c =
        ∑ j ∈ Finset.range r, w j * coefficient row loss (denomMinusOne + 1) (n + j) c := by
  let L := denomMinusOne + 1
  let M := transition row L
  refine ⟨fun j => -M.charpoly.coeff j, ?_⟩
  intro n c
  have ch := Matrix.aeval_self_charpoly M
  rw [Polynomial.aeval_eq_sum_range, Matrix.charpoly_natDegree_eq_dim, Fintype.card_fin,
    Finset.sum_range_succ] at ch
  have top : M.charpoly.coeff r = 1 := by
    simpa using M.charpoly_monic.coeff_natDegree
  rw [top, one_smul] at ch
  have h := congrArg (fun N : Matrix (Fin r) (Fin r) ℚ =>
    N.mulVec (coefficient row loss L n) c) ch
  simp only [Matrix.add_mulVec, Matrix.sum_mulVec, Matrix.smul_mulVec, Pi.add_apply,
    Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.zero_mulVec, Pi.zero_apply] at h
  change coefficient row loss L (n + r) c =
    ∑ j ∈ Finset.range r, -M.charpoly.coeff j * coefficient row loss L (n + j) c
  simp_rw [shifted row loss L n, neg_mul, Finset.sum_neg_distrib]
  exact eq_neg_of_add_eq_zero_right h

/-- The cross-multiplied conclusion of the Bend class theorem suffices to
transfer the order bound to the original state coefficients. -/
theorem state_order_le_classes {State : Type*} {r : ℕ}
    (row : Matrix (Fin r) (Fin r) ℕ) (loss : Fin r → ℕ) (k : ℕ)
    (label : State → Fin r) (count prefixes : ℕ → State → ℕ)
    (positive : ∀ n x, 0 < prefixes n x)
    (exactClass : ∀ n x, count n x * (k + 1) ^ (n + 1) =
      numerator row loss n (label x) * prefixes n x) :
    ∃ w : ℕ → ℚ, ∀ n x, (count (n+r) x : ℚ) / prefixes (n+r) x =
      ∑ j ∈ Finset.range r, w j * ((count (n+j) x : ℚ) / prefixes (n+j) x) := by
  have agree (n : ℕ) (x : State) :
      (count n x : ℚ) / prefixes n x = coefficient row loss (k+1) n (label x) := by
    unfold coefficient
    have hp : (prefixes n x : ℚ) ≠ 0 := by exact_mod_cast (positive n x).ne'
    have hL : ((k+1 : ℕ) : ℚ) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero k
    apply (div_eq_div_iff hp (pow_ne_zero _ hL)).2
    exact_mod_cast exactClass n x
  obtain ⟨w, hw⟩ := order_le_classes row loss k
  refine ⟨w, ?_⟩
  intro n x
  simp_rw [agree]
  exact hw n (label x)

/- Real states need not be enumerated. Each state has a finite list of
successful draw slots (one per successful reveal), a count of first-piece
losses, and a positive denominator counting all legal reveals. -/
section Draws

variable {X : Type*} {r : ℕ} (domain : X → Prop) (label : X → Fin r)
  (slots : X → Finset ℕ) (next : X → ℕ → X) (draws failures : X → ℕ)

def firstLoss : ℕ → X → ℚ
  | 0, x => (failures x : ℚ) / draws x
  | n + 1, x => (∑ p ∈ slots x, firstLoss n (next x p)) / draws x

/-- A local equality for each destination indicator implies the transfer
equality for every vector of class values, including repeated destinations. -/
private theorem aggregate {s : Finset ℕ} (dest : ℕ → Fin r)
    (D : ℕ) (v : Fin r → ℚ) :
    (∑ p ∈ s, v (dest p)) / D =
      ∑ j, (((s.filter fun p => dest p = j).card : ℚ) / D) * v j := by
  have term (j : Fin r) :
      (((s.filter fun p => dest p = j).card : ℚ) / D) * v j =
        ∑ p ∈ s, (if dest p = j then v j else 0) / D := by
    rw [← Finset.sum_div, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    ring
  simp_rw [term]
  rw [Finset.sum_comm, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro p _
  rw [← Finset.sum_div]
  simp

variable {domain label slots next draws failures}
variable (row : Matrix (Fin r) (Fin r) ℕ) (loss : Fin r → ℕ) (k : ℕ)
  (closed : ∀ x, domain x → ∀ p ∈ slots x, domain (next x p))
  (immediate : ∀ x, domain x → (failures x : ℚ) / draws x = (loss (label x) : ℚ) / (k+1 : ℕ))
  (destinations : ∀ x, domain x → ∀ j, (((slots x).filter fun p => label (next x p) = j).card : ℚ) / draws x =
    (row (label x) j : ℚ) / (k+1 : ℕ))

include closed immediate destinations

/-- The rational class result directly from its two local row conditions. -/
theorem from_local_rows (n : ℕ) (x : X) (hx : domain x) :
    firstLoss slots next draws failures n x = coefficient row loss (k+1) n (label x) := by
  induction n generalizing x with
  | zero => simpa [firstLoss, coefficient, numerator] using immediate x hx
  | succ n ih =>
    rw [firstLoss, advance]
    calc
      _ = (∑ p ∈ slots x, coefficient row loss (k+1) n (label (next x p))) / draws x := by
        congr 1
        exact Finset.sum_congr rfl (fun p hp => ih _ (closed x hx p hp))
      _ = _ := by
        rw [aggregate (fun p => label (next x p)) (draws x) (coefficient row loss (k+1) n)]
        simp only [destinations x hx, Matrix.mulVec, dotProduct, transition]

/-- A single set of rational recurrence weights works on all states in the
closed domain and all piece offsets, from the local hypotheses alone. -/
theorem local_rows_order :
    ∃ w : ℕ → ℚ, ∀ n x, domain x →
      firstLoss slots next draws failures (n+r) x =
        ∑ j ∈ Finset.range r, w j * firstLoss slots next draws failures (n+j) x := by
  obtain ⟨w, hw⟩ := order_le_classes row loss k
  refine ⟨w, ?_⟩
  intro n x hx
  simp_rw [from_local_rows row loss k closed immediate destinations _ x hx]
  exact hw n (label x)

/-- Checking the first r pieces at one state now suffices to establish zero
first loss there at every later horizon, even when the weights are signed. -/
theorem zero_from_class_count (x : X) (hx : domain x)
    (initial : ∀ j < r, firstLoss slots next draws failures j x = 0) :
    ∀ n, firstLoss slots next draws failures n x = 0 := by
  obtain ⟨w, hw⟩ := local_rows_order row loss k closed immediate destinations
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases small : n < r
    · exact initial n small
    · have split : n - r + r = n := Nat.sub_add_cancel (by omega)
      have recurrence := hw (n-r) x hx
      rw [split] at recurrence
      rw [recurrence]
      apply Finset.sum_eq_zero
      intro j hj
      have hj' := Finset.mem_range.mp hj
      rw [ih (n-r+j) (by omega), mul_zero]

end Draws

end FirstLossClasses
