import Mathlib.LinearAlgebra.Matrix.Charpoly.Minpoly
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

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

/-! A certificate can use signed features that overlap. The features need
only be closed under averaging successful draws, and their span must contain
the immediate loss fraction. Neither a partition nor a board matrix is needed. -/

section Features

variable {X : Type*} {d : ℕ}
variable (domain : X → Prop) (slots : X → Finset ℕ) (next : X → ℕ → X)
  (draws failures : X → ℕ) (feature : X → Fin d → ℚ)
  (M : Matrix (Fin d) (Fin d) ℚ) (b : Fin d → ℚ)

def evalFeatures (f a : Fin d → ℚ) : ℚ := ∑ i, f i * a i

/-- Every scalar observation of the same d-dimensional linear evolution
shares one order-d recurrence, even when the output and initial vectors vary. -/
private theorem realization_order {d : ℕ} (M : Matrix (Fin d) (Fin d) ℚ)
    (v b : Fin d → ℚ) (n : ℕ) :
    evalFeatures v ((M^(n+d)).mulVec b) =
      ∑ j ∈ Finset.range d, -M.charpoly.coeff j * evalFeatures v ((M^(n+j)).mulVec b) := by
  have ch := Matrix.aeval_self_charpoly M
  rw [Polynomial.aeval_eq_sum_range, Matrix.charpoly_natDegree_eq_dim, Fintype.card_fin,
    Finset.sum_range_succ] at ch
  have top : M.charpoly.coeff d = 1 := by simpa using M.charpoly_monic.coeff_natDegree
  rw [top, one_smul] at ch
  have h := congrArg (fun N : Matrix (Fin d) (Fin d) ℚ =>
    evalFeatures v (N.mulVec ((M^n).mulVec b))) ch
  simp only [Matrix.add_mulVec, Matrix.sum_mulVec, Matrix.smul_mulVec, Pi.add_apply,
    Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.zero_mulVec, Pi.zero_apply,
    evalFeatures, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_zero, Finset.sum_const_zero] at h
  have repr (j : ℕ) : evalFeatures v ((M^(n+j)).mulVec b) =
      ∑ i, v i * ((M^j).mulVec ((M^n).mulVec b)) i := by
    rw [Nat.add_comm n j, pow_add, ← Matrix.mulVec_mulVec]
    rfl
  simp_rw [repr, neg_mul, Finset.sum_neg_distrib]
  apply eq_neg_of_add_eq_zero_right
  rw [Finset.sum_comm] at h
  simpa only [Finset.mul_sum, mul_left_comm (M.charpoly.coeff _)] using h

private theorem mix_features (x : X) (v : Fin d → ℚ)
    (mix : ∀ j, (∑ p ∈ slots x, feature (next x p) j) / draws x =
      ∑ i, feature x i * M i j) :
    (∑ p ∈ slots x, evalFeatures (feature (next x p)) v) / draws x =
      evalFeatures (feature x) (M.mulVec v) := by
  unfold evalFeatures
  rw [Finset.sum_comm, Finset.sum_div]
  simp_rw [← Finset.sum_mul, mul_div_right_comm, mix, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp [Matrix.mulVec, dotProduct, Finset.mul_sum, mul_assoc]

variable (closed : ∀ x, domain x → ∀ p ∈ slots x, domain (next x p))
  (loss_rep : ∀ x, domain x → (failures x : ℚ) / draws x = evalFeatures (feature x) b)
  (mix : ∀ x, domain x → ∀ j, (∑ p ∈ slots x, feature (next x p) j) / draws x =
    ∑ i, feature x i * M i j)

include closed loss_rep mix

/-- The whole coefficient sequence is represented by a d-vector propagated by
a fixed rational matrix. The state space may be infinite. -/
theorem feature_formula (n : ℕ) (x : X) (hx : domain x) :
    firstLoss slots next draws failures n x = evalFeatures (feature x) ((M^n).mulVec b) := by
  induction n generalizing x with
  | zero => simpa [firstLoss] using loss_rep x hx
  | succ n ih =>
    rw [firstLoss, pow_succ', ← Matrix.mulVec_mulVec]
    rw [← mix_features slots next draws feature M x _ (mix x hx)]
    congr 1
    exact Finset.sum_congr rfl (fun p hp => ih _ (closed x hx p hp))

/-- Local transfer of d signed features supplies one recurrence of order d
at every state of the certified domain. Linear independence is unnecessary. -/
theorem feature_order :
    ∃ w : ℕ → ℚ, ∀ (n : ℕ) (x : X), domain x →
      firstLoss slots next draws failures (n+d) x =
        ∑ j ∈ Finset.range d, w j * firstLoss slots next draws failures (n+j) x := by
  refine ⟨fun j => -M.charpoly.coeff j, ?_⟩
  intro n x hx
  simp_rw [feature_formula domain slots next draws failures feature M b closed loss_rep mix _ _ hx]
  exact realization_order M (feature x) b n

/-- A single state's first d offsets suffice, even with signed features. -/
theorem zero_from_feature_count (x : X) (hx : domain x)
    (initial : ∀ j < d, firstLoss slots next draws failures j x = 0) :
    ∀ n, firstLoss slots next draws failures n x = 0 := by
  obtain ⟨w, hw⟩ := feature_order domain slots next draws failures feature M b closed loss_rep mix
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases small : n < d
    · exact initial n small
    · have split : n - d + d = n := Nat.sub_add_cancel (by omega)
      have recurrence := hw (n-d) x hx
      rw [split] at recurrence
      rw [recurrence]
      exact Finset.sum_eq_zero fun j hj => by
        have := Finset.mem_range.mp hj
        rw [ih (n-d+j) (by omega), mul_zero]

/-- A finite coefficient matrix witnesses a *necessary* number of features.
Rows can come from different starting boards and different time offsets.
Columns can sample any later offsets. All entries refer to the same policy. -/
theorem coefficient_rank_bound {a c : ℕ} (x : Fin a → X) (hx : ∀ i, domain (x i))
    (start : Fin a → ℕ) (offset : Fin c → ℕ) :
    (Matrix.of fun i j =>
      firstLoss slots next draws failures (start i + offset j) (x i)).rank ≤ d := by
  let U : Matrix (Fin a) (Fin d) ℚ := fun i => (M ^ start i).vecMul (feature (x i))
  let W : Matrix (Fin d) (Fin c) ℚ := fun k j => ((M ^ offset j).mulVec b) k
  have factor : (Matrix.of fun i j =>
      firstLoss slots next draws failures (start i + offset j) (x i)) = U * W := by
    ext i j
    rw [Matrix.of_apply, feature_formula domain slots next draws failures feature M b closed loss_rep mix _ _ (hx i),
      pow_add, ← Matrix.mulVec_mulVec]
    exact Matrix.dotProduct_mulVec _ _ _
  rw [factor]
  exact (Matrix.rank_mul_le_left _ _).trans U.rank_le_width

/-- In particular a nonzero square minor of size k rules out every local
feature certificate of dimension less than k, using only exact coefficients. -/
theorem dimension_from_minor {k : ℕ} (x : Fin k → X) (hx : ∀ i, domain (x i))
    (start offset : Fin k → ℕ)
    (witness : (Matrix.of fun i j =>
      firstLoss slots next draws failures (start i + offset j) (x i)).det ≠ 0) : k ≤ d := by
  let H := Matrix.of fun i j => firstLoss slots next draws failures (start i + offset j) (x i)
  have full : H.rank = k := by
    simpa using H.rank_of_isUnit ((Matrix.isUnit_iff_isUnit_det H).mpr (isUnit_iff_ne_zero.mpr witness))
  exact full ▸ coefficient_rank_bound domain slots next draws failures feature M b closed loss_rep mix x hx start offset

/-- Probability that the first failure lies anywhere in the indicated
width-draw block. Each event is already normalized at its own piece horizon. -/
def blockLoss (width n : ℕ) (x : X) : ℚ :=
  ∑ j ∈ Finset.range width, firstLoss slots next draws failures (n*width+j) x

omit closed loss_rep mix in
private theorem eval_sum (v : Fin d → ℚ) (k : ℕ) (a : ℕ → Fin d → ℚ) :
    evalFeatures v (∑ j ∈ Finset.range k, a j) =
      ∑ j ∈ Finset.range k, evalFeatures v (a j) := by
  simp only [evalFeatures, Finset.sum_apply, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- The same d coordinates represent whole-bag losses. Advancing one
width-draw block uses M^width; the new immediate observable is the sum
of the width piece-horizon observations. -/
theorem block_feature_formula (width n : ℕ) (x : X) (hx : domain x) :
    blockLoss slots next draws failures width n x =
      evalFeatures (feature x) (((M^width)^n).mulVec
        (∑ j ∈ Finset.range width, (M^j).mulVec b)) := by
  unfold blockLoss
  rw [Matrix.mulVec_sum, eval_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [feature_formula domain slots next draws failures feature M b closed loss_rep mix _ _ hx,
    Matrix.mulVec_mulVec, ← pow_mul, ← pow_add, Nat.mul_comm n width]

/-- Blocking seven pieces into whole bags cannot increase this certified
upper bound on recurrence order. The recurrence weights can change. -/
theorem block_order (width : ℕ) :
    ∃ w : ℕ → ℚ, ∀ (n : ℕ) (x : X), domain x →
      blockLoss slots next draws failures width (n+d) x =
        ∑ j ∈ Finset.range d, w j * blockLoss slots next draws failures width (n+j) x := by
  refine ⟨fun j => -(M^width).charpoly.coeff j, ?_⟩
  intro n x hx
  simp_rw [block_feature_formula domain slots next draws failures feature M b closed loss_rep mix width _ _ hx]
  exact realization_order (M^width) (feature x) _ n

end Features

section Companion

variable {X : Type*} (domain : X → Prop)
  (slots : X → Finset ℕ) (next : X → ℕ → X) (draws failures : X → ℕ)

/-- A signed local feature certificate of the specified width. -/
def HasFeatures (d : ℕ) : Prop :=
  ∃ (feature : X → Fin d → ℚ) (M : Matrix (Fin d) (Fin d) ℚ) (b : Fin d → ℚ),
    (∀ x, domain x → (failures x : ℚ) / draws x = evalFeatures (feature x) b) ∧
    (∀ x, domain x → ∀ j, (∑ p ∈ slots x, feature (next x p) j) / draws x =
      ∑ i, feature x i * M i j)

/-- One recurrence identity on offsets 0 through d, throughout the domain.
The weights are shared by all states. -/
def HasLocalRecurrence (d : ℕ) : Prop :=
  ∃ w : Fin d → ℚ, ∀ x, domain x → firstLoss slots next draws failures d x =
    ∑ i, firstLoss slots next draws failures i.val x * w i

/-- The next coefficient shifts each coordinate one position. At the
last coordinate the recurrence weights supply the next coefficient. -/
private def companion {d : ℕ} (w : Fin d → ℚ) : Matrix (Fin d) (Fin d) ℚ :=
  fun i j => if h : j.val + 1 < d then (if i = ⟨j.val + 1, h⟩ then 1 else 0) else w i

/-- The first d coefficients themselves are features. A single local
identity supplies every transition of their companion realization. Width
zero describes the identically zero observable on the domain. -/
theorem features_of_recurrence (d : ℕ)
    (cert : HasLocalRecurrence domain slots next draws failures d) :
    HasFeatures domain slots next draws failures d := by
  classical
  obtain ⟨w, hw⟩ := cert
  let f := firstLoss slots next draws failures
  refine ⟨fun x i => f i.val x, companion w, fun i => if i.val = 0 then 1 else 0, ?_, ?_⟩
  · intro x hx
    cases d with
    | zero =>
      simpa [firstLoss, evalFeatures] using hw x hx
    | succ k =>
      change f 0 x = ∑ i : Fin (k+1), f i.val x * (if i.val = 0 then 1 else 0)
      rw [Fin.sum_univ_succ]
      simp
  · intro x hx j
    change f (j.val + 1) x = ∑ i, f i.val x * companion w i j
    by_cases h : j.val + 1 < d
    · simp [companion, h, mul_ite]
    · have last : j.val + 1 = d := by have := j.isLt; omega
      simp only [companion, dif_neg h]
      rw [last]
      exact hw x hx

/-- On a domain closed under successful draws, an order-d statewise
recurrence exists exactly when a d-dimensional local feature certificate
exists. No board class partition or enumeration occurs in either direction. -/
theorem features_iff_recurrence
    (closed : ∀ x, domain x → ∀ p ∈ slots x, domain (next x p)) (d : ℕ) :
    HasFeatures domain slots next draws failures d ↔
      HasLocalRecurrence domain slots next draws failures d := by
  constructor
  · rintro ⟨f, M, b, rep, mix⟩
    obtain ⟨w, hw⟩ := feature_order domain slots next draws failures f M b closed rep mix
    refine ⟨fun i => w i.val, fun x hx => ?_⟩
    simpa only [Nat.zero_add, ← Fin.sum_univ_eq_sum_range, mul_comm] using hw 0 x hx
  · exact features_of_recurrence domain slots next draws failures d

/-- A first nonzero coefficient at offset t rules out *any* feature
certificate of width at most t on a closed domain containing the state.
This lower bound uses the first failure alone, without computing a minor. -/
theorem dimension_of_delayed_loss
    (closed : ∀ x, domain x → ∀ p ∈ slots x, domain (next x p))
    {d t : ℕ} (cert : HasFeatures domain slots next draws failures d)
    (x : X) (hx : domain x)
    (early : ∀ i < t, firstLoss slots next draws failures i x = 0)
    (loss : firstLoss slots next draws failures t x ≠ 0) : t < d := by
  by_contra! small
  obtain ⟨f, M, b, rep, mix⟩ := cert
  exact loss (zero_from_feature_count domain slots next draws failures f M b closed rep mix
    x hx (fun j hj => early j (lt_of_lt_of_le hj small)) t)

end Companion

section PositiveReachability

variable {X : Type*} (slots : X → Finset ℕ) (next : X → ℕ → X) (draws failures : X → ℕ)

/-- States admitting a failing continuation of at most d draws. The set
is represented by its defining property and includes all successful
predecessors. Multiplicity matters for probabilities but not for positivity. -/
def doomed : ℕ → Set X
  | 0 => ∅
  | d + 1 => {x | 0 < failures x ∨ ∃ p ∈ slots x, next x p ∈ doomed d}

private theorem coeff_nonneg (n : ℕ) (x : X) : 0 ≤ firstLoss slots next draws failures n x := by
  induction n generalizing x with
  | zero => exact div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
  | succ n ih => exact div_nonneg (Finset.sum_nonneg fun p _ => ih _) (Nat.cast_nonneg _)

variable (positive : ∀ x, 0 < draws x)

include positive

/-- An unsafe continuation of at most d draws exists precisely when some
Taylor coefficient in the first d offsets is strictly positive. -/
theorem mem_doomed_iff (d : ℕ) (x : X) :
    x ∈ doomed slots next failures d ↔
      ∃ i < d, 0 < firstLoss slots next draws failures i x := by
  induction d generalizing x with
  | zero => simp [doomed]
  | succ d ih =>
    have den : 0 < (draws x : ℚ) := by exact_mod_cast positive x
    have at_zero : 0 < firstLoss slots next draws failures 0 x ↔ 0 < failures x := by
      rw [firstLoss, div_pos_iff_of_pos_right den]
      exact_mod_cast Iff.rfl
    have at_succ (j : ℕ) : 0 < firstLoss slots next draws failures (j + 1) x ↔
        ∃ p ∈ slots x, 0 < firstLoss slots next draws failures j (next x p) := by
      rw [firstLoss, div_pos_iff_of_pos_right den]
      exact Finset.sum_pos_iff_of_nonneg (fun p _ => coeff_nonneg slots next draws failures j _)
    change (0 < failures x ∨ ∃ p ∈ slots x, next x p ∈ doomed slots next failures d) ↔ _
    constructor
    · rintro (bad | ⟨p, hp, h⟩)
      · exact ⟨0, Nat.zero_lt_succ _, at_zero.mpr bad⟩
      · obtain ⟨j, hj, loss⟩ := (ih _).mp h
        exact ⟨j+1, by omega, (at_succ j).mpr ⟨p, hp, loss⟩⟩
    · rintro ⟨_ | j, lt, loss⟩
      · exact Or.inl (at_zero.mp loss)
      · obtain ⟨p, hp, h⟩ := (at_succ j).mp loss
        exact Or.inr ⟨p, hp, (ih _).mpr ⟨j, by omega, h⟩⟩

omit positive

/-- A single equality between consecutive backward layers makes all later
layers identical. It suffices to prove the equality once across states. -/
theorem doomed_stable {d : ℕ}
    (boundary : doomed slots next failures d = doomed slots next failures (d+1)) (k : ℕ) :
    doomed slots next failures (d+k) = doomed slots next failures d := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have h : doomed slots next failures (d+k+1) = doomed slots next failures (d+1) := by
      change {x | 0 < failures x ∨ ∃ p ∈ slots x, next x p ∈ doomed slots next failures (d+k)} = _
      rw [ih]
      rfl
    exact h.trans boundary.symm

/-- For a finite state space, backward layers stabilize by its cardinality.
This proof requires only strict growth of finite subsets and positivity of
every legal draw. It does not construct the transition matrix. -/
theorem finite_doomed_bound [Fintype X] :
    ∃ d ≤ Fintype.card X, doomed slots next failures d = doomed slots next failures (d+1) := by
  classical
  have mono (n : ℕ) : doomed slots next failures n ⊆ doomed slots next failures (n+1) := by
    induction n with
    | zero => exact Set.empty_subset _
    | succ n ih =>
      rintro x (loss | ⟨p, hp, h⟩)
      · exact Or.inl loss
      · exact Or.inr ⟨p, hp, ih h⟩
  by_contra! unequal
  let size (n : ℕ) := (doomed slots next failures n).toFinset.card
  have grow (n : ℕ) (hn : n ≤ Fintype.card X) : size n < size (n+1) := by
    apply Finset.card_lt_card
    exact Set.toFinset_ssubset_toFinset.mpr (ssubset_of_subset_of_ne (mono n) (unequal n hn))
  have lower (n : ℕ) (hn : n ≤ Fintype.card X + 1) : n ≤ size n := by
    induction n with
    | zero => omega
    | succ n ih =>
      have h := grow n (by omega)
      have h' := ih (by omega)
      omega
  have impossible := lower (Fintype.card X + 1) (le_refl _)
  have cap : size (Fintype.card X + 1) ≤ Fintype.card X := Finset.card_le_univ _
  omega

include positive

/-- N initial zeros at a single state certify every coefficient there when
there are N complete states. An earlier certified stabilization gives a
smaller cutoff by the same argument. -/
theorem zero_from_stabilization {d : ℕ} (x : X)
    (stable : doomed slots next failures d = doomed slots next failures (d+1))
    (initial : ∀ i < d, firstLoss slots next draws failures i x = 0) :
    ∀ n, firstLoss slots next draws failures n x = 0 := by
  intro n
  by_contra nonzero
  have pos := lt_of_le_of_ne (coeff_nonneg slots next draws failures n x) (Ne.symm nonzero)
  have yes := (mem_doomed_iff slots next draws failures positive (d+(n+1)) x).mpr
    ⟨n, by omega, pos⟩
  rw [doomed_stable slots next failures stable (n+1)] at yes
  obtain ⟨i, hi, loss⟩ := (mem_doomed_iff slots next draws failures positive d x).mp yes
  rw [initial i hi] at loss
  exact (lt_irrefl _ loss)

theorem zero_from_state_count [Fintype X] (x : X)
    (initial : ∀ i < Fintype.card X, firstLoss slots next draws failures i x = 0) :
    ∀ n, firstLoss slots next draws failures n x = 0 := by
  obtain ⟨d, hd, stable⟩ := finite_doomed_bound slots next failures
  exact zero_from_stabilization slots next draws failures positive x stable
    (fun i hi => initial i (lt_of_lt_of_le hi hd))

end PositiveReachability

section LocalWitness

variable {X : Type*} (slots : X → Finset ℕ) (next : X → ℕ → X) (draws failures : X → ℕ)

/-- A word of *successful* reveal slots under the fixed policy. Its length
is the number of actual moves used to reach the local witness. -/
inductive LivePath : X → ℕ → X → Prop
  | stop (x : X) : LivePath x 0 x
  | step {x y : X} {p n : ℕ} (available : p ∈ slots x)
      (tail : LivePath (next x p) n y) : LivePath x (n+1) y

/-- Signed failure of a candidate local recurrence at one offset and
state. Zero means the proposed coefficients satisfy that equation. -/
def residual (d : ℕ) (w : Fin d → ℚ) (i : ℕ) (x : X) : ℚ :=
  firstLoss slots next draws failures (i+d) x -
    ∑ j, w j * firstLoss slots next draws failures (i+j.val) x

/-- The residual itself obeys successful one-piece transfer, with each
draw counted at its actual multiplicity and divided by the legal draw count. -/
theorem residual_succ (d : ℕ) (w : Fin d → ℚ) (i : ℕ) (x : X) :
    residual slots next draws failures d w (i+1) x =
      (∑ p ∈ slots x, residual slots next draws failures d w i (next x p)) / draws x := by
  unfold residual
  simp only [Nat.succ_add, firstLoss]
  rw [Finset.sum_sub_distrib, sub_div]
  congr 1
  rw [Finset.sum_comm, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j _
  rw [← Finset.mul_sum, mul_div_assoc]

/-- If a proposed recurrence fails at offset i, there is a successful
path of exactly i moves from this state to a state where the *unshifted*
local equation fails. No linear independence or state-space size bound is
needed. A single nonzero signed average always has a nonzero summand. -/
theorem residual_witness (d : ℕ) (w : Fin d → ℚ) (i : ℕ) (x : X)
    (bad : residual slots next draws failures d w i x ≠ 0) :
    ∃ y, LivePath slots next x i y ∧ residual slots next draws failures d w 0 y ≠ 0 := by
  induction i generalizing x with
  | zero => exact ⟨x, .stop x, bad⟩
  | succ i ih =>
    have hit : ∃ p ∈ slots x, residual slots next draws failures d w i (next x p) ≠ 0 := by
      by_contra! absent
      apply bad
      rw [residual_succ, Finset.sum_eq_zero absent, zero_div]
    obtain ⟨p, hp, miss⟩ := hit
    obtain ⟨y, path, mismatch⟩ := ih (next x p) miss
    exact ⟨y, .step hp path, mismatch⟩

/-- It suffices to prove the unshifted identity on the successful
descendants of the actual initial state. No explicit invariant set or
transition table is needed in the statement. -/
theorem recurrence_of_reachable (d : ℕ) (w : Fin d → ℚ) (x : X)
    (cert : ∀ i y, LivePath slots next x i y → residual slots next draws failures d w 0 y = 0)
    (i : ℕ) : residual slots next draws failures d w i x = 0 := by
  by_contra bad
  obtain ⟨y, path, mismatch⟩ := residual_witness slots next draws failures d w i x bad
  exact mismatch (cert i y path)

end LocalWitness

section Potentials

variable {X : Type*} (slots : X → Finset ℕ) (next : X → ℕ → X) (draws failures : X → ℕ)

/-- Cumulative first-loss risk over the next n draws of the fixed policy. -/
def cumulative (n : ℕ) (x : X) : ℚ :=
  ∑ i ∈ Finset.range n, firstLoss slots next draws failures i x

/-- One reveal either loses immediately or starts a shorter live history.
The positive denominator includes the failed draws too. -/
theorem cumulative_succ (n : ℕ) (x : X) :
    cumulative slots next draws failures (n+1) x =
      ((failures x : ℚ) + ∑ p ∈ slots x, cumulative slots next draws failures n (next x p)) /
        draws x := by
  unfold cumulative
  rw [Finset.sum_range_succ', firstLoss]
  simp_rw [firstLoss, ← Finset.sum_div]
  rw [Finset.sum_comm, ← add_div, add_comm]

/-- A nonnegative super-solution of the one-draw loss equation on a
successful-closed domain bounds *all* finite-horizon risks. -/
theorem cumulative_le_potential (domain : X → Prop) (U : X → ℚ)
    (closed : ∀ x, domain x → ∀ p ∈ slots x, domain (next x p))
    (pos : ∀ x, domain x → 0 ≤ U x)
    (upper : ∀ x, domain x →
      ((failures x : ℚ) + ∑ p ∈ slots x, U (next x p)) / draws x ≤ U x)
    (n : ℕ) (x : X) (hx : domain x) :
    cumulative slots next draws failures n x ≤ U x := by
  induction n generalizing x with
  | zero => simpa [cumulative] using pos x hx
  | succ n ih =>
    rw [cumulative_succ]
    apply le_trans _ (upper x hx)
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    exact add_le_add_right (Finset.sum_le_sum fun p hp => ih _ (closed x hx p hp)) _

/-- A zero potential at the actual initial state forces zero at every
Taylor offset. Its values away from the initial state need only satisfy
inequalities and can be positive on failure-prone states. -/
theorem zero_of_potential (domain : X → Prop) (U : X → ℚ)
    (closed : ∀ x, domain x → ∀ p ∈ slots x, domain (next x p))
    (pos : ∀ x, domain x → 0 ≤ U x)
    (upper : ∀ x, domain x →
      ((failures x : ℚ) + ∑ p ∈ slots x, U (next x p)) / draws x ≤ U x)
    (x : X) (hx : domain x) (initial : U x = 0) (n : ℕ) :
    firstLoss slots next draws failures n x = 0 := by
  have cap := cumulative_le_potential slots next draws failures domain U closed pos upper (n+1) x hx
  rw [initial] at cap
  obtain hsum := le_antisymm cap (Finset.sum_nonneg fun i _ => coeff_nonneg slots next draws failures i x)
  exact (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => coeff_nonneg slots next draws failures i x)).mp hsum
    n (Finset.mem_range.mpr (Nat.lt_succ_self n))

end Potentials

end FirstLossClasses
