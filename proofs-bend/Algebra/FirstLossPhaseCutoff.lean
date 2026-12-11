import FirstLossExcursion
import FirstLossRationalSeries

/-!
# A survival cutoff from one phase of the refill clock

If an online solver loses, take its globally shortest losing word. Sample
the live board every fifth refill, starting just after r bags for a chosen
r between zero and four. A repeat lets us splice out complete bags.
Bounding only the number of boards at this one residue therefore controls
the entire losing horizon. Other residues may each have many more boards.
-/

namespace Tetris.FirstLossPhaseCutoff

open FirstLossBoundaryCutoff FirstLossBoundaryOrder FirstLossPolicySeries

/-- The time slice r modulo five, on live legal histories from empty. -/
abbrev Slice (σ : Solver standard) (r : Fin 5) :=
  {b : Boundary σ // ∃ j : ℕ, Arrives (r.val+5*j) b}

noncomputable instance (σ : Solver standard) (r : Fin 5) : Fintype (Slice σ r) :=
  Fintype.ofFinite _

/-- A single boundary board cannot belong to two different slices. The
residue is determined by the observed board for every valid policy. -/
theorem same_slice {σ : Solver standard} (v : ValidSolver standard σ)
    {r q : Fin 5} {b : Boundary σ} (x : ∃ k : ℕ, Arrives (r.val+5*k) b)
    (y : ∃ k : ℕ, Arrives (q.val+5*k) b) : r = q := by
  obtain ⟨i,hi⟩ := x
  obtain ⟨j,hj⟩ := y
  have a := FirstLossExcursion.occupancy v hi
  have z := FirstLossExcursion.occupancy v hj
  apply Fin.ext
  omega

private theorem state_eq {x y : GameState} (board : x.board = y.board) (bag : x.bag = y.bag) : x = y := by
  cases x; cases y; simp_all

/-- Every reachable boundary board occurs in its unique occupied-cell
phase. A sum of the five slice sizes is exactly the old refill budget. -/
noncomputable def partition {σ : Solver standard} (v : ValidSolver standard σ) :
    (Σ r : Fin 5, Slice σ r) ≃ Boundary σ := by
  apply Equiv.ofBijective (fun x => x.2.val)
  constructor
  · rintro ⟨r,b,hr⟩ ⟨q,c,hq⟩ eq
    change b = c at eq
    subst c
    obtain rfl := same_slice v hr hq
    rfl
  · intro b
    obtain ⟨s,k,hs,alive,hb⟩ := b.property
    let r : Fin 5 := ⟨k%5,Nat.mod_lt _ (by decide)⟩
    refine ⟨⟨r,b,k/5,?_⟩,rfl⟩
    have clock : r.val+5*(k/5) = k := Nat.mod_add_div k 5
    rw [clock]
    refine ⟨s,hs,alive,?_⟩
    have bag : (FirstLossBoundaryCutoff.trace σ s (7*k)).bag = Bag.full := by
      rw [FirstLossBoundaryCutoff.trace,adversarialTrace_bag,bagAt_full_block hs]
    exact state_eq hb bag

theorem card_partition {σ : Solver standard} (v : ValidSolver standard σ) :
    (∑ r : Fin 5, Fintype.card (Slice σ r)) = Fintype.card (Boundary σ) := by
  simpa only [Fintype.card_sigma] using Fintype.card_congr (partition v)

/-- Choosing the best of the five checkpoint phases never lengthens the
old all-board horizon. When the slices have very different sizes the new
bound can be much smaller. -/
theorem best_le_total {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ r : Fin 5, r.val+5*Fintype.card (Slice σ r) ≤ Fintype.card (Boundary σ) := by
  let c (r : Fin 5) := Fintype.card (Slice σ r)
  have total := card_partition v
  change (∑ r, c r) = Fintype.card (Boundary σ) at total
  rw [Fin.sum_univ_five] at total
  by_contra! bad
  have bad' (r : Fin 5) : Fintype.card (Boundary σ) < r.val+5*c r := bad r
  have a := bad' 0
  have b := bad' 1
  have d := bad' 2
  have e := bad' 3
  have f := bad' 4
  norm_num only [Fin.val_zero,Fin.val_one,Fin.val_ofNat] at a b d e f
  omega

/-- Given a shortest losing word, it cannot pass more distinct monitored
refills than there are boards in that phase. This includes a loss in the
initial r bags or at a draw strictly between sampled refills. -/
theorem shortest_bound {σ : Solver standard} (v : ValidSolver standard σ) (r : Fin 5)
    {s : ℕ → Piece} (hs : LegalSequence s) {n : ℕ}
    (lost : (FirstLossBoundaryCutoff.trace σ s n).lost standard)
    (earliest : ∀ m < n, ∀ t, LegalSequence t → ¬ (FirstLossBoundaryCutoff.trace σ t m).lost standard) :
    n ≤ 7*(r.val+5*Fintype.card (Slice σ r)) := by
  classical
  by_contra! late
  let N := Fintype.card (Slice σ r)
  let k (i : Fin (N+1)) := r.val+5*i.val
  have prior (i : Fin (N+1)) : 7*k i < n := by
    have hi := i.isLt
    change 7*(r.val+5*N) < n at late
    dsimp [k]
    omega
  let board (i : Fin (N+1)) : Boundary σ := ⟨⟨_,
    inField v hs (earliest _ (prior i) _ hs)⟩,
    s,k i,hs,(fun j hj => earliest _ (hj.trans_lt (prior i)) _ hs),rfl⟩
  have arrives (i : Fin (N+1)) : Arrives (k i) (board i) := by
    refine ⟨s,hs,(fun j hj => earliest _ (hj.trans_lt (prior i)) _ hs),?_⟩
    have bag : (FirstLossBoundaryCutoff.trace σ s (7*k i)).bag = Bag.full := by
      rw [FirstLossBoundaryCutoff.trace,adversarialTrace_bag,bagAt_full_block hs]
    exact state_eq rfl bag
  let f (i : Fin (N+1)) : Slice σ r := ⟨board i,i.val,arrives i⟩
  obtain ⟨i,j,diff,eq⟩ := Fintype.exists_ne_map_eq_of_card_lt f (by
    rw [Fintype.card_fin]
    exact Nat.lt_succ_self N)
  have impossible (i j : Fin (N+1)) (lt : i.val < j.val) (same : f i = f j) : False := by
    have eqb := congrArg (fun x : Slice σ r => x.val.val.val) same
    have before : k i < k j := by dsimp [k]; omega
    obtain ⟨t,ht,death,sooner⟩ := shorten hs before (prior j).le eqb lost
    exact earliest _ sooner _ ht death
  rcases lt_or_gt_of_ne (Fin.val_ne_of_ne diff) with lt|gt
  · exact impossible i j lt eq
  · exact impossible j i gt eq.symm

/-- A cap C on a single slice certifies all Taylor coefficients from the
first r+5C bags. No size bounds on the four intervening slices are needed. -/
theorem solves_iff_window {σ : Solver standard} (v : ValidSolver standard σ)
    (r : Fin 5) {C : ℕ} (cap : Fintype.card (Slice σ r) ≤ C) :
    SolvesTetrisValid standard σ ↔ ∀ j < 7*(r.val+5*C),
      FirstLossMeasure.taylorCoeff width (live σ) (j+1) = 0 := by
  classical
  constructor
  · intro sol
    exact (FirstLossPolicySeries.zero_window_iff σ _).mpr (fun s hs j _ => sol.2 s hs j)
  · intro zero
    refine ⟨v,?_⟩
    intro s hs n lost
    let bad (m : ℕ) := ∃ t, LegalSequence t ∧ (FirstLossBoundaryCutoff.trace σ t m).lost standard
    have existsBad : ∃ m, bad m := ⟨n,s,hs,lost⟩
    obtain ⟨t,ht,death⟩ := Nat.find_spec existsBad
    have earliest : ∀ m < Nat.find existsBad, ∀ u, LegalSequence u →
        ¬ (FirstLossBoundaryCutoff.trace σ u m).lost standard :=
      fun m hm u hu h => Nat.find_min existsBad hm ⟨u,hu,h⟩
    have bound := shortest_bound v r ht death earliest
    exact (FirstLossPolicySeries.zero_window_iff σ _).mp zero _ ht _ (by omega) death

section Recurrence

variable {σ : Solver standard} (v : ValidSolver standard σ)

include v in
/-- After a fixed number of complete bags, only boards actually reachable
alive at the destination time can affect the expected payoff. -/
theorem transfer_pow_congr {k : ℕ} {b : Boundary σ} (atStart : Arrives k b)
    (m : ℕ) (f g : Boundary σ → ℚ) (agree : ∀ y, Arrives (k+m) y → f y = g y) :
    ((bagTransfer σ)^m) f b = ((bagTransfer σ)^m) g b := by
  induction m generalizing k b with
  | zero => exact agree b atStart
  | succ m ih =>
    rw [pow_succ',Module.End.mul_apply,Module.End.mul_apply]
    apply bagTransfer_congr v atStart
    intro y hy
    apply ih hy
    intro z hz
    exact agree z (by simpa only [Nat.succ_add,Nat.add_succ] using hz)

/- Restrict a linear operator to an invariant support. Only values on
the support may affect an output there. This allows arbitrary extensions
off the support and requires no explicit transition matrix. -/
private theorem support_order {X : Type*} (U : Module.End ℚ (X → ℚ)) (P : X → Prop)
    [Fintype {x // P x}]
    (locality : ∀ x, P x → ∀ f g : X → ℚ, (∀ y, P y → f y = g y) → U f x = U g x) :
    ∃ w : Fin (Fintype.card {x // P x}) → ℚ, ∀ n (f : X → ℚ) x, P x →
      (U^(n+Fintype.card {x // P x})) f x = ∑ i, w i * (U^(n+i.val)) f x := by
  classical
  let S := {x // P x}
  let cut : (X → ℚ) →ₗ[ℚ] (S → ℚ) :=
    { toFun := fun f b => f b.val, map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  let ext : (S → ℚ) →ₗ[ℚ] (X → ℚ) :=
    { toFun := fun f y => if h : P y then f ⟨y,h⟩ else 0
      map_add' := fun f g => by funext y; by_cases h : P y <;> simp [h]
      map_smul' := fun a f => by funext y; by_cases h : P y <;> simp [h] }
  let V := cut.comp (U.comp ext)
  have step (f : X → ℚ) : V (cut f) = cut (U f) := by
    funext b
    apply locality b.val b.property
    intro y hy
    change (if h : P y then cut f ⟨y,h⟩ else 0) = f y
    rw [dif_pos hy]
    rfl
  have powers (k : ℕ) (f : X → ℚ) : (V^k) (cut f) = cut ((U^k) f) := by
    induction k generalizing f with
    | zero => rfl
    | succ k ih => rw [pow_succ,Module.End.mul_apply,step,ih,pow_succ,Module.End.mul_apply]
  obtain ⟨w,rec⟩ := orbit_order V
  refine ⟨w,fun n f x hx => ?_⟩
  have eq := rec n (cut f) ⟨x,hx⟩
  simpa only [powers] using eq

include v in
/-- A cap for the Taylor recurrence follows from any one of the five
slices. After the first r bags, all five residue subsequences have the
same rational recurrence, with order at most the size of the chosen
slice. Initial loss in the first r bags stays in the transient. -/
theorem strided_order (r : Fin 5) :
    ∃ w : Fin (Fintype.card (Slice σ r)) → ℚ, ∀ n t : ℕ,
      bagMass σ (r.val+5*(n+Fintype.card (Slice σ r))+t) =
      ∑ i, (w i : ℝ) * bagMass σ (r.val+5*(n+i.val)+t) := by
  let P (b : Boundary σ) := ∃ k : ℕ, Arrives (r.val+5*k) b
  have locality (x : Boundary σ) (hx : P x) (f g : Boundary σ → ℚ) (agree : ∀ y, P y → f y = g y) :
      ((bagTransfer σ)^5) f x = ((bagTransfer σ)^5) g x := by
    obtain ⟨j,hj⟩ := hx
    apply transfer_pow_congr v hj 5 f g
    intro y hy
    exact agree y ⟨j+1,by rwa [show r.val+5*(j+1) = r.val+5*j+5 by omega]⟩
  obtain ⟨w,rec⟩ := support_order ((bagTransfer σ)^5) P locality
  obtain ⟨base,init,eq⟩ := future_init v
  have start : Arrives 0 base := by
    obtain ⟨s,hs⟩ := exists_legalSequence
    refine ⟨s,hs,?_,init.symm⟩
    intro j hj
    obtain rfl : j = 0 := by omega
    change ¬ GameState.init.lost standard
    decide
  refine ⟨w,?_⟩
  intro n t
  let T := bagTransfer σ
  let f := (T^t) (bagHazard σ)
  let C := Fintype.card (Slice σ r)
  let g (k : ℕ) := (T^(5*k)) f
  have localEq (b : Boundary σ) (hb : Arrives r.val b) :
      g (n+C) b = (∑ i : Fin C, w i • g (n+i.val)) b := by
    have h := rec n f b ⟨0,by simpa using hb⟩
    simpa only [← pow_mul,Finset.sum_apply,Pi.smul_apply,smul_eq_mul] using h
  have globalEq := transfer_pow_congr v start r.val (g (n+C)) (∑ i : Fin C, w i • g (n+i.val))
    (fun y hy => localEq y (by simpa using hy))
  have convertMass (k : ℕ) : (((T^r.val) (g k) base : ℚ) : ℝ) = bagMass σ (r.val+5*k+t) := by
    rw [← eq]
    unfold future
    simp only [pow_add,Module.End.mul_apply,T,g,f]
  rw [← convertMass]
  simp_rw [← convertMass]
  simp only [map_sum,map_smul,Finset.sum_apply,Pi.smul_apply,smul_eq_mul] at globalEq
  exact_mod_cast globalEq

include v in
/-- For the ordinary bag sequence, the r initial bags affect only the
numerator. The characteristic denominator uses powers divisible by five
and has degree at most 5C. The numerator has degree below r+5C. -/
theorem sparse_fraction (r : Fin 5) :
    let C := Fintype.card (Slice σ r)
    ∃ P Q : Polynomial ℝ, Q.coeff 0 = 1 ∧ Q.natDegree ≤ 5*C ∧
      (∀ k, ¬ 5 ∣ k → Q.coeff k = 0) ∧ P.degree < ((r.val+5*C : ℕ) : WithBot ℕ) ∧
      (Q : PowerSeries ℝ) * PowerSeries.mk (bagMass σ) = (P : PowerSeries ℝ) ∧
      (P = 0 ↔ SolvesTetrisValid standard σ) := by
  classical
  let C := Fintype.card (Slice σ r)
  let d := r.val+5*C
  obtain ⟨w,rec⟩ := strided_order v r
  let index (j : Fin C) : Fin d := ⟨r.val+5*j.val,by have h := j.isLt; dsimp [d]; omega⟩
  let u (i : Fin d) : ℝ := ∑ j : Fin C, if i = index j then (w j : ℝ) else 0
  have recurrence : (LinearRecurrence.mk d u).IsSolution (bagMass σ) := by
    intro n
    change bagMass σ (n+d) = ∑ i : Fin d, u i * bagMass σ (n+i.val)
    have expand (i : Fin d) : u i * bagMass σ (n+i.val) =
        ∑ j : Fin C, if i = index j then (w j : ℝ) * bagMass σ (n+i.val) else 0 := by
      simp only [u,Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j _
      split_ifs <;> simp
    simp_rw [expand]
    rw [Finset.sum_comm]
    simp only [Finset.sum_ite_eq',Finset.mem_univ,if_true,index]
    simpa only [d,Nat.zero_add,Nat.add_comm n] using rec 0 n
  let Q := FirstLossRationalSeries.denominator u
  have off (k : ℕ) (miss : ∀ j : Fin C, k ≠ 5*(C-j.val)) (nz : k ≠ 0) : Q.coeff k = 0 := by
    simp only [Q,FirstLossRationalSeries.denominator,Polynomial.coeff_sub,Polynomial.coeff_one,
      if_neg nz,Polynomial.finset_sum_coeff,Polynomial.coeff_C_mul,Polynomial.coeff_X_pow]
    suffices (∑ i : Fin d, u i * (if k = d-i.val then 1 else 0)) = 0 by
      simpa only [eq_comm (a := k),zero_sub,neg_eq_zero] using this
    apply Finset.sum_eq_zero
    intro i _
    by_cases lag : k = d-i.val
    · have zero : u i = 0 := by
        apply Finset.sum_eq_zero
        intro j _
        have ne : i ≠ index j := by
          intro eq
          have h := congrArg Fin.val eq
          change i.val = r.val+5*j.val at h
          dsimp [d] at lag
          have hj := j.isLt
          exact miss j (by omega)
        exact if_neg ne
      rw [zero,zero_mul]
    · simp [lag]
  have degree : Q.natDegree ≤ 5*C := Polynomial.natDegree_le_iff_coeff_eq_zero.mpr (fun k big =>
    off k (fun j h => by have hj := j.isLt; omega) (by omega))
  exact ⟨_,Q,FirstLossRationalSeries.normalized u,degree,
    fun k skip => off k (fun j eq => skip ⟨_,eq⟩) (fun eq => skip (eq ▸ dvd_zero _)),
    FirstLossRationalSeries.numerator_degree _ u,(FirstLossRationalSeries.polynomial_identity _ u).mp recurrence,
    FirstLossRationalSeries.numerator_zero_iff_solves v u recurrence⟩

end Recurrence

end Tetris.FirstLossPhaseCutoff
