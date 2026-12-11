import FirstLossPolicySeries

/-!
# From legal digit prefixes to one-step transfer

A prefix contributes only while its entire history is live. Splitting off
its next digit gives precisely one extension per piece in the remaining
bag. This identifies the numerical Taylor coefficients of the measure
with repeated application of the killed one-step transition.
-/

namespace Tetris.FirstLossTransfer

open Finset FirstLossPolicySeries
open FirstLossMeasure (Prefix Stream count)

abbrev cfg := GameConfig.standard
abbrev Word := Prefix width
abbrev step (σ : Solver cfg) (g : GameState) (p : Piece) :=
  adversarialStep cfg g p (σ g p)

private def snoc {n : ℕ} (q : Word n) (d : Fin (width n)) : Word (n+1) := fun i =>
  if h : i.val < n then q ⟨i.val,mem_range.mpr h⟩
  else Fin.cast (congrArg width (by have := mem_range.mp i.property; omega : n = i.val)) d

private def splitWord (n : ℕ) : Word (n+1) ≃ Word n × Fin (width n) where
  toFun q := (fun i => q ⟨i.val,range_mono (Nat.le_succ n) i.property⟩,
    q ⟨n,mem_range.mpr (Nat.lt_succ_self n)⟩)
  invFun q := snoc q.1 q.2
  left_inv q := by
    funext i
    by_cases h : i.val < n
    · simp [snoc,h]
    · obtain ⟨u,hu⟩ := i
      change ¬ u < n at h
      have eq : u = n := by have := mem_range.mp hu; omega
      subst u
      simp [snoc]
  right_inv q := by
    apply Prod.ext
    · funext i
      simp [snoc,mem_range.mp i.property]
    · simp [snoc]

private theorem sum_extensions {A : Type*} [AddCommMonoid A] (n : ℕ) (f : Word (n+1) → A) :
    ∑ p, f p = ∑ q : Word n, ∑ d : Fin (width n), f (snoc q d) := by
  rw [← Fintype.sum_prod_type']
  exact (Equiv.sum_comp (splitWord n).symm f).symm

private noncomputable def seen (σ : Solver cfg) {n : ℕ} (q : Word n) :=
  adversarialTrace cfg σ (reveal (complete q)) GameState.init

private def Alive (σ : Solver cfg) {n : ℕ} (q : Word n) : Prop :=
  ∀ j ≤ n, ¬ (seen σ q j).lost cfg

private theorem previous {n : ℕ} (q : Word n) (d : Fin (width n)) (i : ℕ) (hi : i < n) :
    complete (snoc q d) i = complete q i := by
  simp [complete,snoc,hi,show i < n+1 by omega]

private theorem earlier (σ : Solver cfg) {n : ℕ} (q : Word n) (d : Fin (width n)) (i : ℕ) (hi : i ≤ n) :
    seen σ (snoc q d) i = seen σ q i := by
  apply adversarialTrace_congr
  exact reveal_congr i (fun j hj => previous q d j (by omega))

private noncomputable def piece {n : ℕ} (σ : Solver cfg) (q : Word n) :
    Fin (width n) ≃ ↥(seen σ q n).bag :=
  (drawEquiv (complete q) n).trans (Equiv.setCongr (by rw [seen,adversarialTrace_bag]))

private theorem extension (σ : Solver cfg) {n : ℕ} (q : Word n) (d : Fin (width n)) :
    seen σ (snoc q d) (n+1) = step σ (seen σ q n) (piece σ q d) := by
  have last : complete (snoc q d) n = d := by simp [complete,snoc]
  have he := drawEquiv_reveal (d := complete q) (e := complete (snoc q d)) n
    (fun i hi => (previous q d i hi).symm)
  rw [last] at he
  change step σ (seen σ (snoc q d) n) _ = _
  rw [earlier σ q d n le_rfl,← he]
  rfl

private theorem alive_snoc (σ : Solver cfg) {n : ℕ} (q : Word n) (d : Fin (width n)) :
    Alive σ (snoc q d) ↔ Alive σ q ∧ ¬ (step σ (seen σ q n) (piece σ q d)).lost cfg := by
  constructor
  · intro h
    exact ⟨fun i hi => earlier σ q d i hi ▸ h i (by omega),extension σ q d ▸ h _ le_rfl⟩
  · rintro ⟨prior,last⟩ i hi
    rcases Nat.lt_or_eq_of_le hi with lt | rfl
    · rw [earlier σ q d i (by omega)]
      exact prior i (by omega)
    · rwa [extension]

open scoped Classical

/-- Average the observable over the surviving successors of this draw.
The denominator includes every available piece, including immediate losses. -/
noncomputable def transfer (σ : Solver cfg) (f : GameState → ℚ) (g : GameState) : ℚ :=
  (∑ p : ↥g.bag, if (step σ g p).lost cfg then 0 else f (step σ g p)) / g.bag.card

/-- Probability that the next move loses, conditional on this live state. -/
noncomputable def hazard (σ : Solver cfg) (g : GameState) : ℚ :=
  (∑ p : ↥g.bag, if (step σ g p).lost cfg then (1 : ℚ) else 0) / g.bag.card

private noncomputable def expect (σ : Solver cfg) (n : ℕ) (f : GameState → ℚ) : ℚ :=
  (∑ q : Word n, if Alive σ q then f (seen σ q n) else 0) / count width n

private theorem mean_extend (σ : Solver cfg) (n : ℕ) (f : GameState → Piece → ℚ) :
    (∑ q : Word n, ∑ d : Fin (width n),
      if Alive σ q then f (seen σ q n) (piece σ q d) else 0) / (count width (n+1) : ℚ) =
    expect σ n (fun g => (∑ p : ↥g.bag, f g p) / g.bag.card) := by
  have radix (q : Word n) : (seen σ q n).bag.card = width n := by
    simpa using (Fintype.card_congr (piece σ q)).symm
  rw [show count width (n+1) = count width n * width n from prod_range_succ _ _,
    Nat.cast_mul,mul_comm,← div_div,expect,Finset.sum_div]
  congr 1
  apply sum_congr rfl
  intro q _
  rw [radix]
  by_cases alive : Alive σ q
  · simp only [if_pos alive]
    congr 1
    exact (piece σ q).sum_comp (fun p => f (seen σ q n) p)
  · simp [alive]

private theorem expect_succ (σ : Solver cfg) (n : ℕ) (f : GameState → ℚ) :
    expect σ (n+1) f = expect σ n (transfer σ f) := by
  unfold expect
  rw [sum_extensions]
  change _ = expect σ n (transfer σ f)
  unfold transfer
  rw [← mean_extend σ n (fun g p => if (step σ g p).lost cfg then 0 else f (step σ g p))]
  congr 1
  apply sum_congr rfl
  intro q _
  apply sum_congr rfl
  intro d _
  rw [alive_snoc,extension]
  split_ifs <;> tauto

private theorem first_snoc (σ : Solver cfg) {n : ℕ} (q : Word n) (d : Fin (width n)) :
    snoc q d ∈ FirstLossMeasure.firstAt width (live σ) n ↔
      Alive σ q ∧ (step σ (seen σ q n) (piece σ q d)).lost cfg := by
  let e := complete (snoc q d)
  have id : (range (n+1)).restrict e = snoc q d := by
    funext i
    simp [e,complete,Finset.restrict,i.property]
  have h := FirstLossMeasure.mem_firstAt width (live σ) n e
  change (range (n+1)).restrict e ∈ FirstLossMeasure.firstAt width (live σ) n ↔ _ at h
  rw (occs := .pos [1]) [id] at h
  rw [h]
  simp only [live_restrict,not_not]
  change ((seen σ (snoc q d) (n+1)).lost cfg ∧
    ∀ j < n+1, ¬ (seen σ (snoc q d) j).lost cfg) ↔ _
  rw [extension,and_comm]
  apply and_congr_left
  intro _
  unfold Alive
  exact forall_congr' fun j => ⟨fun h hj => earlier σ q d j hj ▸ h (by omega),
    fun h hj => (earlier σ q d j (by omega)).symm ▸ h (by omega)⟩

/-- Exact equality of the product-measure Taylor coefficient with a
finite rational average of the game's one-step hazard. -/
theorem coefficient_eq_expect (σ : Solver cfg) (n : ℕ) :
    FirstLossMeasure.taylorCoeff width (live σ) (n+1) = (expect σ n (hazard σ) : ℚ) := by
  rw [coefficient_eq_count]
  have eq : ((FirstLossMeasure.firstAt width (live σ) n).card : ℚ) / count width (n+1) =
      expect σ n (hazard σ) := by
    unfold hazard
    rw [← mean_extend σ n (fun g p => if (step σ g p).lost cfg then 1 else 0)]
    congr 1
    let bad := FirstLossMeasure.firstAt width (live σ) n
    have card : (bad.card : ℚ) = ∑ t : Word (n+1), if t ∈ bad then 1 else 0 := by simp
    rw [card,sum_extensions]
    apply sum_congr rfl
    intro q _
    apply sum_congr rfl
    intro d _
    change (if snoc q d ∈ FirstLossMeasure.firstAt width (live σ) n then _ else _) = _
    simp only [first_snoc]
    split_ifs <;> tauto
  rw [← eq]
  push_cast
  rfl

private theorem expect_iterate (σ : Solver cfg) (n : ℕ) (f : GameState → ℚ) :
    expect σ n f = ((transfer σ)^[n] f) GameState.init := by
  induction n generalizing f with
  | zero =>
    have ok (q : Word 0) : Alive σ q := by
      intro j hj
      have : j = 0 := by omega
      subst j
      change ¬ GameState.init.lost cfg
      decide
    simp [expect,ok,seen,count]
  | succ n ih => rw [expect_succ,ih,Function.iterate_succ_apply]

/-- The same killed transfer that computes first loss sends the constant
reward one to the exact probability of surviving the whole prefix. -/
theorem survival_quotient (σ : Solver cfg) (n : ℕ) :
    ∃ m ≤ count width n, ((transfer σ)^[n] (fun _ => (1 : ℚ))) GameState.init =
      (m : ℚ) / count width n := by
  classical
  let good := univ.filter (Alive σ (n := n))
  refine ⟨good.card,(card_le_univ good).trans_eq (FirstLossMeasure.count_eq_card width n).symm,?_⟩
  rw [← expect_iterate]
  unfold expect
  congr 1
  simp [good,Finset.sum_boole]

/-- A survival probability of one for a finite prefix is equivalent to
survival of every legal word through that horizon. -/
theorem survival_one_iff (σ : Solver cfg) (n : ℕ) :
    ((transfer σ)^[n] (fun _ => (1 : ℚ))) GameState.init = 1 ↔
      ∀ s, LegalSequence s → ∀ j ≤ n, ¬ (adversarialTrace cfg σ s GameState.init j).lost cfg := by
  classical
  rw [← expect_iterate]
  let good := univ.filter (Alive σ (n := n))
  have calcMass : expect σ n (fun _ => 1) = (good.card : ℚ)/count width n := by
    simp [expect,good,Finset.sum_boole]
  rw [calcMass,div_eq_one_iff_eq (Nat.cast_ne_zero.mpr (FirstLossMeasure.count_pos width n).ne')]
  have finite : (good.card : ℚ) = count width n ↔ ∀ q : Word n, Alive σ q := by
    rw [FirstLossMeasure.count_eq_card, Nat.cast_inj,← Finset.card_univ]
    simp only [good,card_filter_eq_iff,mem_univ,true_implies]
  rw [finite]
  constructor
  · intro yes s hs j hj
    let d := encode s hs
    let q := (range n).restrict d
    have agrees : ∀ i < j, reveal (complete q) i = s i := by
      intro i hi
      calc
        _ = reveal d i := reveal_congr j (fun k hk => by
          simp [complete,q,show k ∈ range n from mem_range.mpr (by omega)]) i hi
        _ = s i := congrFun (reveal_encode s hs) i
    have same := adversarialTrace_congr cfg σ (reveal (complete q)) s GameState.init j agrees
    rw [← same]
    exact yes q j hj
  · intro allSafe q
    exact allSafe _ (reveal_legal (complete q))

/-- The actual first-loss sequence is the orbit of a single rational
linear transfer operator evaluated at the new-game state. -/
theorem coefficient_eq_iterate (σ : Solver cfg) (n : ℕ) :
    FirstLossMeasure.taylorCoeff width (live σ) (n+1) =
      (((transfer σ)^[n] (hazard σ)) GameState.init : ℚ) := by
  rw [coefficient_eq_expect]
  congr 1
  exact expect_iterate σ n _

end Tetris.FirstLossTransfer
