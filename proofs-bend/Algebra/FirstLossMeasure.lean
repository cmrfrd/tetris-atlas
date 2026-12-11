import Mathlib.Analysis.Calculus.IteratedDeriv.Defs
import Mathlib.Data.Finset.Sort
import Mathlib.Probability.ProductMeasure
import Mathlib.Probability.Distributions.Uniform

/-!
# The measure of first failure

At draw `i` a digit chooses an index in the ordered list of remaining pieces.
The radix is fixed by the bag phase, independent of the board and policy.
A prefix is a full tuple of digits, so its cylinder includes every continuation
after any earlier top-out. Piece legality is checked separately against
`Game.draw` in `Proofs/FirstLossPrefixes.bend`.
-/

namespace FirstLossMeasure

open MeasureTheory
open scoped ENNReal BigOperators

variable (radix : ℕ → ℕ) [∀ i, NeZero (radix i)]

abbrev Stream := (i : ℕ) → Fin (radix i)
abbrev Prefix (n : ℕ) := (i : Finset.range n) → Fin (radix i)

noncomputable def digit (i : ℕ) : Measure (Fin (radix i)) :=
  (PMF.uniformOfFintype _).toMeasure

instance (i : ℕ) : IsProbabilityMeasure (digit radix i) := by
  unfold digit
  infer_instance

noncomputable def law : Measure (Stream radix) :=
  Measure.infinitePi (digit radix)

instance : IsProbabilityMeasure (law radix) := by
  unfold law
  infer_instance

/-- The number of inputs of length n, including all words on losing plays. -/
def count (n : ℕ) := ∏ i ∈ Finset.range n, radix i

theorem count_pos (n : ℕ) : 0 < count radix n :=
  Finset.prod_pos (fun i _ => Nat.pos_of_ne_zero (NeZero.ne (radix i)))

omit [∀ i, NeZero (radix i)] in
theorem count_eq_card (n : ℕ) : count radix n = Fintype.card (Prefix radix n) := by
  simp [count, Prefix, Fintype.card_pi, Finset.prod_attach _ radix]

/-- Each finite projection of the infinite stream is uniform, including when
the projection ends part way through a bag. -/
theorem uniform_prefix (n : ℕ) :
    (law radix).map (Finset.range n).restrict =
      (PMF.uniformOfFintype (Prefix radix n)).toMeasure := by
  classical
  rw [law, Measure.infinitePi_map_restrict]
  apply Measure.ext_of_singleton
  intro p
  rw [Measure.pi_singleton, PMF.toMeasure_apply_singleton _ _ (measurableSet_singleton _),
    PMF.uniformOfFintype_apply]
  simp [digit, PMF.uniformOfFintype_apply, Fintype.card_pi]
  symm
  exact ENNReal.prod_inv_distrib (fun _ _ _ _ _ => Or.inr (ENNReal.natCast_ne_top _))

def cylinders (n : ℕ) (bad : Finset (Prefix radix n)) : Set (Stream radix) :=
  (Finset.range n).restrict ⁻¹' (bad : Set (Prefix radix n))

omit [∀ i, NeZero (radix i)] in
theorem measurable_cylinders (n : ℕ) (bad : Finset (Prefix radix n)) :
    MeasurableSet (cylinders radix n bad) :=
  bad.finite_toSet.measurableSet.preimage (Finset.measurable_restrict _)

/-- Exact probability of any set of finite words, in particular those whose
first failure falls on their last draw. -/
theorem cylinder_mass (n : ℕ) (bad : Finset (Prefix radix n)) :
    law radix (cylinders radix n bad) = bad.card / (count radix n : ℝ≥0∞) := by
  classical
  rw [cylinders, ← Measure.map_apply (Finset.measurable_restrict _) bad.finite_toSet.measurableSet,
    uniform_prefix, PMF.toMeasure_uniformOfFintype_apply _ bad.finite_toSet.measurableSet,
    count_eq_card]
  simp

/-- A nonempty finite set of legal prefixes has positive probability. -/
theorem cylinder_null_iff (n : ℕ) (bad : Finset (Prefix radix n)) :
    law radix (cylinders radix n bad) = 0 ↔ bad = ∅ := by
  rw [cylinder_mass, ENNReal.div_eq_zero_iff]
  simp

variable (bad : (n : ℕ) → Finset (Prefix radix (n+1)))

def eventualFailure : Set (Stream radix) := ⋃ n, cylinders radix (n+1) (bad n)

omit [∀ i, NeZero (radix i)] in
theorem measurable_failure : MeasurableSet (eventualFailure radix bad) :=
  MeasurableSet.iUnion fun n => measurable_cylinders radix (n+1) (bad n)

/-- A null set of failures implies universal safety for a finite-observation
loss condition, even though an individual infinite stream can have mass zero. -/
theorem null_iff_universal :
    law radix (eventualFailure radix bad) = 0 ↔ ∀ s : Stream radix, s ∉ eventualFailure radix bad := by
  constructor
  · intro h s hs
    obtain ⟨n, hs⟩ := Set.mem_iUnion.mp hs
    have hzero : law radix (cylinders radix (n+1) (bad n)) = 0 :=
      measure_mono_null (Set.subset_iUnion (fun j => cylinders radix (j+1) (bad j)) n) h
    simp [cylinders, (cylinder_null_iff radix _ _).mp hzero] at hs
  · intro h
    have he : eventualFailure radix bad = ∅ := Set.eq_empty_iff_forall_notMem.mpr h
    simp [he]

/-- Countable additivity identifies the sum of the Taylor coefficients at one.
Disjointness expresses that a given play has at most one first failure. -/
theorem total_first_loss (unique : Pairwise (fun n m => Disjoint (cylinders radix (n+1) (bad n)) (cylinders radix (m+1) (bad m)))) :
    law radix (eventualFailure radix bad) = ∑' n, (bad n).card / (count radix (n+1) : ℝ≥0∞) := by
  rw [eventualFailure, measure_iUnion unique (fun n => measurable_cylinders radix _ _)]
  simp_rw [cylinder_mass]


/-- Life is observed after each prefix, with the empty prefix preceding the
first move. A word first fails when all its proper predecessors are live
and its final position is dead. This also handles a nonabsorbing predicate. -/
noncomputable def firstAt (live : (n : ℕ) → Prefix radix n → Prop) (n : ℕ) :
    Finset (Prefix radix (n+1)) := by
  classical
  exact Finset.univ.filter fun p =>
    ¬ live (n+1) p ∧ ∀ j : Fin (n+1),
      live j.val (Finset.restrict₂ (π := fun i => Fin (radix i)) (Finset.range_mono (Nat.le_of_lt j.isLt)) p)

omit [∀ i, NeZero (radix i)] in
theorem mem_firstAt (live : (n : ℕ) → Prefix radix n → Prop) (n : ℕ) (s : Stream radix) :
    s ∈ cylinders radix (n+1) (firstAt radix live n) ↔
      ¬ live (n+1) ((Finset.range (n+1)).restrict s) ∧
      ∀ j < n+1, live j ((Finset.range j).restrict s) := by
  classical
  simp [cylinders, firstAt, Fin.forall_iff]
  intros
  rfl

omit [∀ i, NeZero (radix i)] in
theorem first_disjoint (live : (n : ℕ) → Prefix radix n → Prop) :
    Pairwise (fun n m => Disjoint (cylinders radix (n+1) (firstAt radix live n))
      (cylinders radix (m+1) (firstAt radix live m))) := by
  intro n m h
  apply Set.disjoint_left.mpr
  intro s hn hm
  have ha := (mem_firstAt radix live n s).mp hn
  have hb := (mem_firstAt radix live m s).mp hm
  rcases lt_or_gt_of_ne h with hlt | hgt
  · exact ha.1 (hb.2 (n+1) (by omega))
  · exact hb.1 (ha.2 (m+1) (by omega))

omit [∀ i, NeZero (radix i)] in
theorem ever_dead (live : (n : ℕ) → Prefix radix n → Prop)
    (start : ∀ p, live 0 p) (s : Stream radix) :
    s ∈ eventualFailure radix (firstAt radix live) ↔
      ∃ n, ¬ live n ((Finset.range n).restrict s) := by
  classical
  constructor
  · intro hs
    obtain ⟨n, hn⟩ := Set.mem_iUnion.mp hs
    exact ⟨_, ((mem_firstAt radix live n s).mp hn).1⟩
  · intro h
    let k := Nat.find h
    have dead : ¬ live k ((Finset.range k).restrict s) := Nat.find_spec h
    have pos : k ≠ 0 := by
      intro hk
      apply dead
      rw [hk]
      exact start _
    obtain ⟨n, hn⟩ := Nat.exists_eq_succ_of_ne_zero pos
    apply Set.mem_iUnion.mpr
    refine ⟨n, (mem_firstAt radix live n s).mpr ⟨Eq.mp (congrArg (fun t => ¬ live t ((Finset.range t).restrict s)) hn) dead, ?_⟩⟩
    intro j hj
    exact not_not.mp (Nat.find_min h (show j < k by omega))

/-- A discount greater than zero retains every finite witness of failure. -/
noncomputable def series (live : (n : ℕ) → Prefix radix n → Prop) (z : ℝ≥0∞) : ℝ≥0∞ :=
  ∑' n, law radix (cylinders radix (n+1) (firstAt radix live n)) * z^(n+1)

theorem series_one (live : (n : ℕ) → Prefix radix n → Prop) :
    series radix live 1 = law radix (eventualFailure radix (firstAt radix live)) := by
  rw [total_first_loss radix _ (first_disjoint radix live)]
  simp [series, cylinder_mass]

theorem series_le_one (live : (n : ℕ) → Prefix radix n → Prop) {z : ℝ≥0∞} (hz : z ≤ 1) :
    series radix live z ≤ 1 := by
  calc
    _ ≤ series radix live 1 := ENNReal.tsum_le_tsum fun n =>
      mul_le_mul_right (pow_le_pow_left' hz (n+1)) _
    _ = _ := series_one radix live
    _ ≤ 1 := prob_le_one

theorem zero_discount_iff_survival (live : (n : ℕ) → Prefix radix n → Prop)
    (start : ∀ p, live 0 p) {z : ℝ≥0∞} (hz : z ≠ 0) :
    series radix live z = 0 ↔ ∀ (s : Stream radix) n, live n ((Finset.range n).restrict s) := by
  classical
  have same : series radix live z = 0 ↔ series radix live 1 = 0 := by
    simp [series, ENNReal.tsum_eq_zero, hz]
  rw [same, series_one, null_iff_universal]
  simp_rw [ever_dead radix live start]
  simp

/-- The first possible loss is on piece one, so the constant coefficient is zero. -/
noncomputable def taylorCoeff (live : (n : ℕ) → Prefix radix n → Prop) : ℕ → ℝ
  | 0 => 0
  | n+1 => (law radix (cylinders radix (n+1) (firstAt radix live n))).toReal

noncomputable def powerSeries (live : (n : ℕ) → Prefix radix n → Prop) :=
  FormalMultilinearSeries.ofScalars ℝ (taylorCoeff radix live)

theorem unit_radius (live : (n : ℕ) → Prefix radix n → Prop) :
    1 ≤ (powerSeries radix live).radius := by
  apply (powerSeries radix live).le_radius_of_bound (r := 1) 1
  intro n
  simp only [powerSeries, FormalMultilinearSeries.ofScalars_norm, NNReal.coe_one, one_pow, mul_one]
  cases n with
  | zero => simp [taylorCoeff]
  | succ n =>
    simpa [taylorCoeff, Real.norm_eq_abs, abs_of_nonneg ENNReal.toReal_nonneg] using
      ENNReal.toReal_mono (by simp : (1 : ℝ≥0∞) ≠ ∞)
        (prob_le_one (μ := law radix) (s := cylinders radix (n+1) (firstAt radix live n)))

/-- An actual convergent Taylor expansion on the open real unit interval. -/
theorem analytic_series (live : (n : ℕ) → Prefix radix n → Prop) :
    HasFPowerSeriesOnBall (powerSeries radix live).sum (powerSeries radix live) 0 1 :=
  ((powerSeries radix live).hasFPowerSeriesOnBall (lt_of_lt_of_le zero_lt_one
    (unit_radius radix live))).mono zero_lt_one (unit_radius radix live)

theorem derivative_at_zero (live : (n : ℕ) → Prefix radix n → Prop) (n : ℕ) :
    iteratedDeriv n (powerSeries radix live).sum 0 = n.factorial * taylorCoeff radix live n := by
  rw [iteratedDeriv_eq_iteratedFDeriv]
  simpa [powerSeries, FormalMultilinearSeries.ofScalars_apply_eq, nsmul_eq_mul] using
    ((analytic_series radix live).factorial_smul 1 n).symm

section SevenBag

abbrev Piece := Fin 7
abbrev Bag := Finset Piece

def refill (b : Bag) : Bag := if b = ∅ then Finset.univ else b

def readyWidth (k : ℕ) : ℕ := if k = 0 then 7 else k

theorem refill_card (b : Bag) : (refill b).card = readyWidth b.card := by
  by_cases h : b = ∅ <;> simp [refill, readyWidth, h]

theorem readyWidth_pos (k : ℕ) : 0 < readyWidth k := by
  by_cases h : k = 0 <;> simp [readyWidth, h, Nat.pos_of_ne_zero]

/-- Deterministic branching factor at offset i, starting from a partial bag. -/
def bagRadix (k : ℕ) : ℕ → ℕ
  | 0 => readyWidth k
  | i+1 => bagRadix (readyWidth k - 1) i

instance (k i : ℕ) : NeZero (bagRadix k i) := by
  induction i generalizing k with
  | zero => exact ⟨(readyWidth_pos k).ne'⟩
  | succ i ih => exact ih _

/-- Same recurrence as the natural denominator in Bend, including width zero. -/
def bagCount : ℕ → ℕ → ℕ
  | 0, _ => 1
  | n+1, k => readyWidth k * bagCount n (readyWidth k - 1)

theorem radix_count (n k : ℕ) : count (bagRadix k) n = bagCount n k := by
  induction n generalizing k with
  | zero => simp [count, bagCount]
  | succ n ih =>
    rw [count, Finset.prod_range_succ', bagCount, ← ih]
    simp [bagRadix, count, Nat.mul_comm]

/-- A legal word keeps the actual revealed pieces. After a reveal the child
chooses from the previous bag with that piece removed. -/
def LegalWord : ℕ → Bag → Type
  | 0, _ => Unit
  | n+1, b => (p : ↥(refill b)) × LegalWord n ((refill b).erase p.val)

private def consDigits (r : ℕ → ℕ) (n : ℕ) :
    Prefix r (n+1) ≃ Fin (r 0) × Prefix (fun i => r (i+1)) n where
  toFun f := (f ⟨0, by simp⟩, fun i => f ⟨i+1, Finset.mem_range.mpr (by have := Finset.mem_range.mp i.2; omega)⟩)
  invFun q i := match h : i.val with
    | 0 => q.1
    | j+1 => q.2 ⟨j, Finset.mem_range.mpr (by have := Finset.mem_range.mp i.2; omega)⟩
  left_inv f := by
    funext ⟨i, hi⟩
    cases i <;> rfl
  right_inv q := by
    cases q
    rfl

/-- An inverse in both directions. Sorting the remaining pieces assigns
exactly one fresh rank to each legal reveal, even when a bag refills. -/
noncomputable def decode : (n : ℕ) → (b : Bag) → Prefix (bagRadix b.card) n ≃ LegalWord n b
  | 0, b => by
    letI : IsEmpty (Finset.range 0) := ⟨fun i => Nat.not_lt_zero i.val (Finset.mem_range.mp i.property)⟩
    exact Equiv.ofUnique _ Unit
  | n+1, b => by
    let e := (refill b).orderIsoOfFin (refill_card b)
    refine (consDigits (bagRadix b.card) n).trans ?_
    let tail (p : ↥(refill b)) :
        Prefix (fun i => bagRadix b.card (i+1)) n ≃ LegalWord n ((refill b).erase p.val) := by
      have h : ((refill b).erase p.val).card = readyWidth b.card - 1 := by
        rw [Finset.card_erase_of_mem p.property, refill_card]
      change Prefix (bagRadix (readyWidth b.card - 1)) n ≃ _
      rw [← h]
      exact decode n _
    exact (Equiv.sigmaEquivProd _ _).symm.trans
      ((Equiv.sigmaCongrLeft (β := fun _ : ↥(refill b) => Prefix (fun i => bagRadix b.card (i+1)) n) e.toEquiv).trans
        (Equiv.sigmaCongrRight tail))

/-- Selecting a set of legal piece words computes its probability on the
infinite digit stream exactly, with the same finite denominator as Bend. -/
theorem bag_word_mass (n : ℕ) (b : Bag) (bad : Finset (LegalWord n b)) :
    law (bagRadix b.card) (cylinders (bagRadix b.card) n
      (bad.map (decode n b).symm.toEmbedding)) = bad.card / (bagCount n b.card : ℝ≥0∞) := by
  rw [cylinder_mass, radix_count, Finset.card_map]

end SevenBag

end FirstLossMeasure
