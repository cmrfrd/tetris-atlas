import FirstLossMeasure
import Proofs.Safety.BagCadence

/-!
# The first-loss series of the standard online game

On draw n a digit ranges over exactly 7 − (n mod 7) choices. Label the
pieces remaining in the actual bag bijectively with those digits. The
result is a bijection on infinite streams that preserves every finite
observation. A coefficient therefore measures first loss in the game's
own hard-drop and clear-before-loss trace. Only the environment reads
the digits. The solver receives the same state and piece as before.
-/

namespace Tetris.FirstLossPolicySeries

open scoped ENNReal
open FirstLossMeasure (Prefix Stream)

def width (n : ℕ) := 7 - n%7

instance (n : ℕ) : NeZero (width n) := ⟨by unfold width; omega⟩

private theorem width_succ (n : ℕ) :
    width (n+1) = if width n = 1 then 7 else width n - 1 := by
  unfold width
  split_ifs <;> omega

private abbrev Phase (n : ℕ) := {b : Bag // b.card = width n}

private noncomputable def label {n : ℕ} (q : Phase n) : ↥q.val ≃ Fin (width n) :=
  Fintype.equivFinOfCardEq (by simp)

private noncomputable def atDigit {n : ℕ} (q : Phase n) (d : Fin (width n)) : ↥q.val :=
  (label q).symm d

private def advance {n : ℕ} (q : Phase n) (p : ↥q.val) : Phase (n+1) := by
  refine ⟨q.val.draw p,?_⟩
  rw [width_succ]
  have size := q.property
  split_ifs with singleton
  · exact Bag.card_draw_of_singleton p.property (size.trans singleton)
  · have pos := Finset.card_pos.mpr ⟨_,p.property⟩
    have more := Bag.card_draw_of_ge_two p.property (by omega)
    omega

private noncomputable def phase (digits : Stream width) : (n : ℕ) → Phase n
  | 0 => ⟨Bag.full,Bag.full_card⟩
  | n+1 => advance (phase digits n) (atDigit (phase digits n) (digits n))

noncomputable def reveal (digits : Stream width) (n : ℕ) : Piece :=
  atDigit (phase digits n) (digits n)

private theorem phase_bag (digits : Stream width) (n : ℕ) :
    (phase digits n).val = bagAt Bag.full (reveal digits) n := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (fun b : Bag => b.draw (reveal digits n)) ih

theorem reveal_legal (digits : Stream width) : LegalSequence (reveal digits) := by
  intro n
  rw [← phase_bag]
  exact (atDigit (phase digits n) (digits n)).property

noncomputable def encode (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) : Fin (width n) :=
  label ⟨bagAt Bag.full s n,BagCadence.bagAt_card hs n⟩ ⟨s n,hs n⟩

theorem reveal_encode (s : ℕ → Piece) (hs : LegalSequence s) : reveal (encode s hs) = s := by
  funext n
  induction n using Nat.strong_induction_on with
  | h n prev =>
    let q : Phase n := ⟨bagAt Bag.full s n,BagCadence.bagAt_card hs n⟩
    have eq : phase (encode s hs) n = q := Subtype.ext
      ((phase_bag _ _).trans (bagAt_congr _ _ _ n prev))
    change ((label (phase (encode s hs) n)).symm (label q ⟨s n,hs n⟩)).val = s n
    rw [eq,Equiv.symm_apply_apply]

theorem encode_reveal (digits : Stream width) : encode (reveal digits) (reveal_legal digits) = digits := by
  funext n
  let q : Phase n := ⟨bagAt Bag.full (reveal digits) n,BagCadence.bagAt_card (reveal_legal digits) n⟩
  have eq : q = phase digits n := Subtype.ext (phase_bag digits n).symm
  change label q ⟨reveal digits n,(reveal_legal digits) n⟩ = digits n
  apply (label q).symm.injective
  rw [Equiv.symm_apply_apply]
  apply Subtype.ext
  change reveal digits n = ((label q).symm (digits n)).val
  rw [eq]
  rfl

/-- Completing a finite digit prefix arbitrarily leaves all earlier
draws, and hence the actual settled state, identical. -/
private theorem phase_congr {d e : Stream width} (n : ℕ) (agree : ∀ k < n, d k = e k) :
    phase d n = phase e n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    change advance (phase d n) (atDigit (phase d n) (d n)) =
      advance (phase e n) (atDigit (phase e n) (e n))
    rw [ih (fun k hk => agree k (by omega)),agree n (by omega)]

/-- Extend a prefix by zero digits for evaluating its finite observations. -/
def complete {n : ℕ} (p : Prefix width n) : Stream width := fun k =>
  if h : k ∈ Finset.range n then p ⟨k,h⟩ else 0

/-- The next digit labels precisely the pieces available at this time. -/
noncomputable def drawEquiv (d : Stream width) (n : ℕ) :
    Fin (width n) ≃ ↥(bagAt Bag.full (reveal d) n) :=
  (label (phase d n)).symm.trans (Equiv.setCongr (by rw [phase_bag]))

/-- Histories agreeing before this draw use the same labeling of the current bag. -/
theorem drawEquiv_reveal {d e : Stream width} (n : ℕ) (agree : ∀ i < n, d i = e i) :
    (drawEquiv d n (e n)).val = reveal e n := by
  change ((label (phase d n)).symm (e n)).val = ((label (phase e n)).symm (e n)).val
  rw [phase_congr n agree]

theorem reveal_congr {d e : Stream width} (n : ℕ) (agree : ∀ i < n, d i = e i) :
    ∀ i < n, reveal d i = reveal e i := by
  intro i hi
  unfold reveal
  rw [phase_congr i (fun j hj => agree j (by omega)),agree i hi]

/-- Observable used by the series. The empty prefix is the initial board. -/
noncomputable def live (σ : Solver GameConfig.standard) (n : ℕ) (p : Prefix width n) : Prop :=
  ¬ (adversarialTrace GameConfig.standard σ (reveal (complete p)) GameState.init n).lost GameConfig.standard

theorem live_restrict (σ : Solver GameConfig.standard) (digits : Stream width) (n : ℕ) :
    live σ n ((Finset.range n).restrict digits) ↔
    ¬ (adversarialTrace GameConfig.standard σ (reveal digits) GameState.init n).lost GameConfig.standard := by
  let ds := complete ((Finset.range n).restrict digits)
  have agree (k : ℕ) (hk : k < n) : ds k = digits k := by
    simp [ds,complete,Finset.mem_range.mpr hk]
  have same := adversarialTrace_congr GameConfig.standard σ (reveal ds) (reveal digits) GameState.init n
    (fun k hk => by
      unfold reveal
      rw [phase_congr k (fun i hi => agree i (by omega)),agree k hk])
  unfold live
  rw [show adversarialTrace _ σ (reveal (complete ((Finset.range n).restrict digits))) _ n = _ from same]

/-- For any fixed valid policy, evaluating its first-loss series at one
strictly positive discount is equivalent to universal survival from empty. -/
theorem zero_iff_solves {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    {z : ℝ≥0∞} (hz : z ≠ 0) :
    FirstLossMeasure.series width (live σ) z = 0 ↔ SolvesTetrisValid GameConfig.standard σ := by
  have initial (p : Prefix width 0) : live σ 0 p := by
    change ¬ GameState.init.lost GameConfig.standard
    decide
  rw [FirstLossMeasure.zero_discount_iff_survival width (live σ) initial hz]
  constructor
  · intro all
    refine ⟨legal,fun s hs n => ?_⟩
    have safe := (live_restrict σ (encode s hs) n).mp (all _ _)
    rwa [reveal_encode] at safe
  · intro sol digits n
    exact (live_restrict σ digits n).mpr (sol.2 _ (reveal_legal digits) n)

/-- A coefficient vanishes exactly when no legal stream first tops out
on that draw. Positivity of every finite cylinder gives the converse
even for a failure witnessed by just one infinite sequence. -/
theorem coefficient_zero_iff {σ : Solver GameConfig.standard} (n : ℕ) :
    FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0 ↔
      ∀ s, LegalSequence s →
        (∀ j < n+1, ¬ (adversarialTrace GameConfig.standard σ s GameState.init j).lost GameConfig.standard) →
        ¬ (adversarialTrace GameConfig.standard σ s GameState.init (n+1)).lost GameConfig.standard := by
  classical
  let bad := FirstLossMeasure.firstAt width (live σ) n
  let event := FirstLossMeasure.cylinders width (n+1) bad
  have noEvent : FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0 ↔ ∀ d, d ∉ event := by
    change (FirstLossMeasure.law width event).toReal = 0 ↔ _
    rw [ENNReal.toReal_eq_zero_iff]
    have finite : FirstLossMeasure.law width event ≠ ∞ := MeasureTheory.measure_ne_top _ _
    simp only [finite,or_false]
    constructor
    · intro zero
      have empty := (FirstLossMeasure.cylinder_null_iff width (n+1) bad).mp zero
      simp [event,FirstLossMeasure.cylinders,empty]
    · intro none
      rw [Set.eq_empty_iff_forall_notMem.mpr none,MeasureTheory.measure_empty]
  rw [noEvent]
  constructor
  · intro none s hs prior lost
    let d := encode s hs
    apply none d
    apply (FirstLossMeasure.mem_firstAt width (live σ) n d).mpr
    have decode : reveal d = s := reveal_encode s hs
    refine ⟨?_,fun j hj => ?_⟩
    · intro ok
      have safe := (live_restrict σ d _).mp ok
      rw [decode] at safe
      exact safe lost
    · exact (live_restrict σ d _).mpr (decode.symm ▸ prior j hj)
  · intro safe d inside
    obtain ⟨dead,prior⟩ := (FirstLossMeasure.mem_firstAt width (live σ) n d).mp inside
    apply dead
    exact (live_restrict σ d _).mpr (safe _ (reveal_legal d)
      (fun j hj => (live_restrict σ d _).mp (prior j hj)))

/-- A finite zero window is equivalent to surviving all of its draws for
every legal sequence. The proof inducts over actual first losses. -/
theorem zero_window_iff (σ : Solver GameConfig.standard) (N : ℕ) :
    (∀ n < N, FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0) ↔
      ∀ s, LegalSequence s → ∀ j ≤ N,
        ¬ (adversarialTrace GameConfig.standard σ s GameState.init j).lost GameConfig.standard := by
  constructor
  · intro zeros s hs j
    induction j using Nat.strong_induction_on with
    | h j ih =>
      intro bound
      cases j with
      | zero =>
        change ¬ GameState.init.lost GameConfig.standard
        decide
      | succ j =>
        exact (coefficient_zero_iff j).mp (zeros j (by omega)) s hs (fun i hi => ih i hi (by omega))
  · intro safe n hn
    exact (coefficient_zero_iff n).mpr (fun s hs _ => safe s hs _ (by omega))

/-- A coefficient on draw n is an integer count divided by the number
of legal prefixes of length n, including prefixes that already failed. -/
theorem coefficient_eq_count (σ : Solver GameConfig.standard) (n : ℕ) :
    FirstLossMeasure.taylorCoeff width (live σ) (n+1) =
      ((FirstLossMeasure.firstAt width (live σ) n).card : ℝ) / FirstLossMeasure.count width (n+1) := by
  rw [FirstLossMeasure.taylorCoeff,FirstLossMeasure.cylinder_mass,ENNReal.toReal_div]
  simp

private theorem count_block (k : ℕ) :
    FirstLossMeasure.count width (7*k+7) = FirstLossMeasure.count width (7*k)*5040 := by
  unfold FirstLossMeasure.count
  rw [Finset.prod_range_add]
  have phase : ∀ i, width (7*k+i) = width i := fun i => by simp [width]
  simp_rw [phase]
  congr 1

theorem count_at_refill (k : ℕ) : FirstLossMeasure.count width (7*k) = 5040^k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Nat.mul_succ,count_block,ih,pow_succ]

/-- A first loss has mass at least one legal prefix. An upper bound below
that quantum rules out first loss even when it does not equal zero. -/
theorem zero_of_subprefix_bound (σ : Solver GameConfig.standard) (n : ℕ)
    (small : FirstLossMeasure.taylorCoeff width (live σ) (n+1) <
      1 / (FirstLossMeasure.count width (n+1) : ℝ)) :
    FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0 := by
  rw [coefficient_eq_count] at small ⊢
  have pos : 0 < (FirstLossMeasure.count width (n+1) : ℝ) := by
    exact_mod_cast FirstLossMeasure.count_pos width (n+1)
  have bound := (div_lt_div_iff_of_pos_right pos).mp small
  have few : (FirstLossMeasure.firstAt width (live σ) n).card < 1 := by exact_mod_cast bound
  have zero := Nat.lt_one_iff.mp few
  rw [zero,Nat.cast_zero,zero_div]

/-- Seven nonnegative coefficients form the probability of first loss in
one whole bag. The index starts at zero for the opening bag. -/
noncomputable def bagMass (σ : Solver GameConfig.standard) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.range 7, FirstLossMeasure.taylorCoeff width (live σ) (7*k+j+1)

private theorem count_succ (n : ℕ) :
    FirstLossMeasure.count width (n+1) = FirstLossMeasure.count width n * width n :=
  Finset.prod_range_succ _ _

private theorem count_dvd {i n : ℕ} (h : i ≤ n) :
    FirstLossMeasure.count width i ∣ FirstLossMeasure.count width n := by
  induction n, h using Nat.le_induction with
  | base => rfl
  | succ k _ ih => rw [count_succ]; exact ih.trans (dvd_mul_right _ _)

/-- Every whole-bag mass is an integer multiple of the mass of a complete
ordered-bag prefix. The denominator is shared by all seven offsets even
when a first loss occurs partway through the bag. -/
theorem bag_mass_eq_count (σ : Solver GameConfig.standard) (k : ℕ) :
    ∃ m : ℕ, bagMass σ k = (m : ℝ) / (5040 : ℝ)^(k+1) := by
  classical
  let D := FirstLossMeasure.count width (7*(k+1))
  let num (j : ℕ) := (FirstLossMeasure.firstAt width (live σ) (7*k+j)).card
  let den (j : ℕ) := FirstLossMeasure.count width (7*k+j+1)
  have pos (j : ℕ) : den j ≠ 0 := (FirstLossMeasure.count_pos width _).ne'
  have endPos : (D : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (FirstLossMeasure.count_pos width _).ne'
  have denEq : (D : ℝ) = (5040 : ℝ)^(k+1) := by
    dsimp only [D]
    rw [count_at_refill,Nat.cast_pow]
    rfl
  refine ⟨∑ j ∈ Finset.range 7, num j*(D/den j),?_⟩
  rw [← denEq,Nat.cast_sum,Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j hj
  have inside := Finset.mem_range.mp hj
  have divs : den j ∣ D := count_dvd (by omega : 7*k+j+1 ≤ 7*(k+1))
  have exactD := Nat.div_mul_cancel divs
  rw [coefficient_eq_count,Nat.cast_mul]
  change (num j : ℝ) / den j = _ / D
  apply (div_eq_div_iff (Nat.cast_ne_zero.mpr (pos j)) endPos).mpr
  calc
    (num j : ℝ) * D = (num j : ℝ) * (((D / den j : ℕ) : ℝ) * den j) := by
      congr 1
      exact_mod_cast exactD.symm
    _ = _ := (mul_assoc _ _ _).symm

private theorem bag_zero_pieces (σ : Solver GameConfig.standard) {k : ℕ}
    (zero : bagMass σ k = 0) (j : ℕ) (hj : j < 7) :
    FirstLossMeasure.taylorCoeff width (live σ) (7*k+j+1) = 0 := by
  exact (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => ENNReal.toReal_nonneg)).mp zero j (Finset.mem_range.mpr hj)

private theorem vanish_of_recurrence {a : ℕ → ℝ} (d : ℕ) (weight : Fin d → ℝ)
    (step : ∀ k, a (k+d) = ∑ j : Fin d, weight j * a (k+j))
    (initial : ∀ k < d, a k = 0) (k : ℕ) : a k = 0 := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    by_cases early : k < d
    · exact initial k early
    · have recur := step (k-d)
      rw [Nat.sub_add_cancel (by omega : d ≤ k)] at recur
      rw [recur]
      exact Finset.sum_eq_zero fun j _ => by rw [ih (k-d+j) (by have := j.isLt; omega),mul_zero]

/-- A single upper bound on the *whole* discounted series certifies all
draws through N. Any failure by then contributes at least one prefix's
probability times the smallest discount in the window. -/
theorem window_of_discount_bound (σ : Solver GameConfig.standard) (N : ℕ) {z : ℝ≥0∞}
    (discount : z ≤ 1)
    (bound : FirstLossMeasure.series width (live σ) z <
      (1 / (FirstLossMeasure.count width N : ℝ≥0∞)) * z^N) :
    ∀ n < N, FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0 := by
  intro n hn
  let bad := FirstLossMeasure.firstAt width (live σ) n
  by_cases zero : bad.card = 0
  · rw [coefficient_eq_count, show (FirstLossMeasure.firstAt width (live σ) n).card = 0 from zero]
    simp
  · exfalso
    have countLe : FirstLossMeasure.count width (n+1) ≤ FirstLossMeasure.count width N :=
      Nat.le_of_dvd (FirstLossMeasure.count_pos width N) (count_dvd hn)
    have one : (1 : ℝ≥0∞) ≤ bad.card := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr zero
    have mass := ENNReal.div_le_div one (show (FirstLossMeasure.count width (n+1) : ℝ≥0∞) ≤
        FirstLossMeasure.count width N by exact_mod_cast countLe)
    have power := pow_le_pow_right_of_le_one' discount (show n+1 ≤ N from hn)
    have lower := mul_le_mul' mass power
    have term : FirstLossMeasure.law width (FirstLossMeasure.cylinders width (n+1) bad) * z^(n+1) ≤
        FirstLossMeasure.series width (live σ) z := ENNReal.le_tsum n
    rw [FirstLossMeasure.cylinder_mass] at term
    exact (not_lt_of_ge (lower.trans term)) bound

/-- A certified safe opening has discounted risk at most z^(N+1), even
if all remaining streams fail on the very next draw. -/
theorem discount_le_of_zero_window (σ : Solver GameConfig.standard) (N : ℕ) {z : ℝ≥0∞}
    (discount : z ≤ 1) (zeros : ∀ n < N, FirstLossMeasure.taylorCoeff width (live σ) (n+1) = 0) :
    FirstLossMeasure.series width (live σ) z ≤ z^(N+1) := by
  let event n := FirstLossMeasure.cylinders width (n+1) (FirstLossMeasure.firstAt width (live σ) n)
  let mass n := FirstLossMeasure.law width (event n)
  have term (n : ℕ) : mass n * z^(n+1) ≤ mass n * z^(N+1) := by
    by_cases early : n < N
    · have zero := zeros n early
      change (mass n).toReal = 0 at zero
      have finite : mass n ≠ ∞ := MeasureTheory.measure_ne_top _ _
      rw [ENNReal.toReal_eq_zero_iff] at zero
      simp [zero.resolve_right finite]
    · exact mul_le_mul_right (pow_le_pow_right_of_le_one' discount (by omega)) _
  have total : (∑' n, mass n) ≤ 1 := by
    have := FirstLossMeasure.series_le_one width (live σ) (z := 1) le_rfl
    simpa [FirstLossMeasure.series,mass,event] using this
  calc
    FirstLossMeasure.series width (live σ) z ≤ ∑' n, mass n * z^(N+1) := ENNReal.tsum_le_tsum term
    _ = (∑' n, mass n) * z^(N+1) := ENNReal.tsum_mul_right
    _ ≤ z^(N+1) := (mul_le_mul_left total _).trans_eq (one_mul _)

/-- With a proved order for bag totals, one scalar bound at a single
discount suffices. On b bags the strict threshold is z^(7*b) / 5040^b.
The recurrence weights may be signed. -/
theorem solves_of_discounted_bag_bound {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    (d : ℕ) (weight : Fin d → ℝ)
    (propagate : ∀ k, bagMass σ (k+d) = ∑ j : Fin d, weight j * bagMass σ (k+j))
    {z : ℝ≥0∞} (discount : z ≤ 1)
    (bound : FirstLossMeasure.series width (live σ) z <
      (1 / (5040 : ℝ≥0∞)^d) * z^(7*d)) :
    SolvesTetrisValid GameConfig.standard σ := by
  have initial := window_of_discount_bound σ (7*d) discount (by simpa [count_at_refill] using bound)
  have bags := vanish_of_recurrence d weight propagate (fun k hk => Finset.sum_eq_zero
    (fun j hj => initial (7*k+j) (by have := Finset.mem_range.mp hj; omega)))
  have pieces (n : ℕ) := bag_zero_pieces σ (bags (n/7)) (n%7) (Nat.mod_lt _ (by decide))
  simp only [Nat.div_add_mod] at pieces
  exact ⟨legal,fun s hs n => (zero_window_iff σ n).mp (fun j _ => pieces j) s hs n le_rfl⟩

/-- One scalar recurrence for bag totals suffices, even if the seven
individual piece phases lack a common small recurrence. Each initial bag
is certified by a strict bound below one completed legal input prefix. -/
theorem solves_of_bag_recurrence {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    (d : ℕ) (weight : Fin d → ℝ)
    (propagate : ∀ k, bagMass σ (k+d) = ∑ j : Fin d, weight j * bagMass σ (k+j))
    (initial : ∀ k < d, bagMass σ k < 1 / (5040 : ℝ)^(k+1)) :
    SolvesTetrisValid GameConfig.standard σ := by
  have zero : ∀ k, bagMass σ k = 0 := by
    apply vanish_of_recurrence d weight propagate
    intro k early
    obtain ⟨m,hm⟩ := bag_mass_eq_count σ k
    have bound := initial k early
    rw [hm] at bound ⊢
    have small : m < 1 := by
      exact_mod_cast (div_lt_div_iff_of_pos_right (by positivity : 0 < (5040 : ℝ)^(k+1))).mp bound
    rw [Nat.lt_one_iff.mp small,Nat.cast_zero,zero_div]
  have pieces (n : ℕ) := bag_zero_pieces σ (zero (n/7)) (n%7) (Nat.mod_lt _ (by decide))
  simp only [Nat.div_add_mod] at pieces
  exact ⟨legal,fun s hs n => (zero_window_iff σ n).mp (fun j _ => pieces j) s hs n le_rfl⟩

/-- A strict sub-prefix bound on the first d coefficients plus a recurrence
of order d for this very policy implies universal survival. The recurrence
must hold for every offset. No bound on the board population is assumed. -/
theorem solves_of_recurrence {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    (d : ℕ) (weight : Fin d → ℝ)
    (propagate : ∀ n, FirstLossMeasure.taylorCoeff width (live σ) (n+d+1) =
      ∑ j : Fin d, weight j * FirstLossMeasure.taylorCoeff width (live σ) (n+j+1))
    (initial : ∀ n < d, FirstLossMeasure.taylorCoeff width (live σ) (n+1) <
      1 / (FirstLossMeasure.count width (n+1) : ℝ)) :
    SolvesTetrisValid GameConfig.standard σ := by
  have zero := vanish_of_recurrence (a := fun n => FirstLossMeasure.taylorCoeff width (live σ) (n+1))
    d weight propagate (fun n hn => zero_of_subprefix_bound σ n (initial n hn))
  exact ⟨legal, fun s hs n => (zero_window_iff σ n).mp (fun j _ => zero j) s hs n le_rfl⟩

end Tetris.FirstLossPolicySeries
