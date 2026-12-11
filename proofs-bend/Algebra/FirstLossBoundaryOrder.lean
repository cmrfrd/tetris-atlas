import FirstLossBoundaryCutoff
import FirstLossTransfer
import Mathlib.LinearAlgebra.Charpoly.Basic
import Mathlib.Algebra.LinearRecurrence

/-!
# A recurrence for the actual bag masses

Compress seven applications of the killed transfer to the boards that can
occur alive at refill. Cayley–Hamilton supplies a common rational recurrence
for all observables at those refills. In particular it applies to the sum
of the seven possible first-loss offsets inside the next bag.
-/

namespace Tetris.FirstLossBoundaryOrder

open Finset FirstLossBoundaryCutoff FirstLossTransfer
open scoped Classical

private abbrev playTrace := FirstLossBoundaryCutoff.trace

private def At (σ : Solver standard) (n : ℕ) (g : GameState) : Prop :=
  ∃ s, LegalSequence s ∧ (∀ j ≤ n, ¬ (playTrace σ s j).lost standard) ∧ playTrace σ s n = g

private theorem at_step {σ : Solver standard} {n : ℕ} {g : GameState} (here : At σ n g)
    (p : ↥g.bag) (safe : ¬ (step σ g p).lost standard) : At σ (n+1) (step σ g p) := by
  obtain ⟨s,hs,live,eq⟩ := here
  have bag : bagAt Bag.full s n = g.bag := by rw [← eq,playTrace,adversarialTrace_bag]
  let b := (bagAt Bag.full s n).draw p
  let u := extendLegalAt s n p b (Bag.draw_nonempty _ _)
  have legal : LegalSequence u := extendLegalAt_legal hs (by rw [bag]; exact p.property) rfl
  have prior (j : ℕ) (hj : j ≤ n) : playTrace σ u j = playTrace σ s j :=
    adversarialTrace_congr _ _ _ _ _ _ (fun i hi => extendLegalAt_below (by omega))
  have now : playTrace σ u (n+1) = step σ g p := by
    change step σ (playTrace σ u n) (u n) = _
    rw [prior n le_rfl,eq,show u n = p from extendLegalAt_at]
  refine ⟨u,legal,?_,now⟩
  intro j hj
  rcases Nat.lt_or_eq_of_le hj with lt|rfl
  · rw [prior j (by omega)]
    exact live j (by omega)
  · rwa [now]

private noncomputable def move (σ : Solver standard) : Module.End ℚ (GameState → ℚ) where
  toFun := transfer σ
  map_add' f h := by
    funext g
    simp only [transfer,Pi.add_apply,← add_div,← Finset.sum_add_distrib]
    congr 1
    apply sum_congr rfl
    intro p _
    split_ifs <;> simp
  map_smul' c f := by
    funext g
    change _ = c * transfer σ f g
    simp only [transfer,Pi.smul_apply,smul_eq_mul,← mul_div_assoc,Finset.mul_sum]
    congr 1
    apply sum_congr rfl
    intro p _
    split_ifs <;> simp

private theorem transfer_congr {σ : Solver standard} {g : GameState} {n : ℕ} (here : At σ n g)
    (m : ℕ) (f h : GameState → ℚ) (agree : ∀ y, At σ (n+m) y → f y = h y) :
    ((move σ)^m) f g = ((move σ)^m) h g := by
  induction m generalizing n g with
  | zero => exact agree g here
  | succ m ih =>
    rw [pow_succ']
    change transfer σ _ g = transfer σ _ g
    unfold transfer
    congr 1
    apply sum_congr rfl
    intro p _
    split_ifs with lost
    · rfl
    · apply ih (at_step here p lost)
      intro y hy
      exact agree y (by simpa only [Nat.succ_add,Nat.add_succ] using hy)

private theorem coe_move (σ : Solver standard) : ⇑(move σ) = transfer σ := rfl

attribute [local irreducible] move

/-- Reconstruct the complete visible state from a refill board. -/
def state {σ : Solver standard} (b : Boundary σ) : GameState := ⟨b.val.val,Bag.full⟩

private theorem state_inj {σ : Solver standard} : Function.Injective (@state σ) :=
  fun _ _ eq => Subtype.ext (Subtype.ext (congrArg GameState.board eq))

private theorem at_boundary {σ : Solver standard} (b : Boundary σ) : ∃ k, At σ (7*k) (state b) := by
  obtain ⟨s,k,hs,h,eq⟩ := b.property
  refine ⟨k,s,hs,h,?_⟩
  have bag : (playTrace σ s (7*k)).bag = Bag.full := by rw [playTrace,adversarialTrace_bag,bagAt_full_block hs]
  change (playTrace σ s (7*k)).board = b.val.val at eq
  cases e : playTrace σ s (7*k) with
  | mk x y => rw [e] at bag eq; exact congrArg₂ GameState.mk eq bag

private theorem of_boundary {σ : Solver standard} (v : ValidSolver standard σ)
    {k : ℕ} {g : GameState} (h : At σ (7*k) g) : ∃ b : Boundary σ, state b = g := by
  obtain ⟨s,hs,ok,rfl⟩ := h
  refine ⟨⟨⟨_,inField v hs (ok _ le_rfl)⟩,s,k,hs,ok,rfl⟩,?_⟩
  have bag : (playTrace σ s (7*k)).bag = Bag.full := by rw [playTrace,adversarialTrace_bag,bagAt_full_block hs]
  change GameState.mk (playTrace σ s (7*k)).board Bag.full = _
  rw [← bag]

private def restrict (σ : Solver standard) : (GameState → ℚ) →ₗ[ℚ] (Boundary σ → ℚ) where
  toFun f b := f (state b)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

private noncomputable def extend (σ : Solver standard) : (Boundary σ → ℚ) →ₗ[ℚ] (GameState → ℚ) where
  toFun f g := if h : ∃ b : Boundary σ, state b = g then f h.choose else 0
  map_add' f h := by
    funext g
    simp only [Pi.add_apply]
    split_ifs <;> simp
  map_smul' c f := by
    funext g
    simp only [Pi.smul_apply,RingHom.id_apply]
    split_ifs <;> simp

private theorem extend_state {σ : Solver standard} (f : Boundary σ → ℚ) (b : Boundary σ) :
    extend σ f (state b) = f b := by
  have haveB : ∃ y : Boundary σ, state y = state b := ⟨b,rfl⟩
  change (if h : ∃ y : Boundary σ, state y = state b then f h.choose else 0) = _
  rw [dif_pos haveB,state_inj haveB.choose_spec]

private noncomputable def compress (σ : Solver standard) (m : ℕ) : Module.End ℚ (Boundary σ → ℚ) :=
  (restrict σ).comp (((move σ)^m).comp (extend σ))

private theorem compress_apply (σ : Solver standard) (m : ℕ) (f : Boundary σ → ℚ) (b : Boundary σ) :
    compress σ m f b = ((move σ)^m) (extend σ f) (state b) := rfl

/-- Expected boundary reward after seven further draws. A path killed during
the bag contributes zero. Only live reachable refill boards carry rewards. -/
noncomputable def bagTransfer (σ : Solver standard) := compress σ 7

attribute [local irreducible] compress

private theorem block_restrict {σ : Solver standard} (v : ValidSolver standard σ) (f : GameState → ℚ) :
    bagTransfer σ (restrict σ f) = restrict σ (((move σ)^7) f) := by
  funext b
  obtain ⟨k,hk⟩ := at_boundary b
  rw [bagTransfer,compress_apply]
  change _ = ((move σ)^7) f (state b)
  refine transfer_congr hk 7 (extend σ (restrict σ f)) f ?_
  intro y hy
  obtain ⟨c,rfl⟩ := of_boundary v (k := k+1) (by simpa only [Nat.mul_succ] using hy)
  exact extend_state (restrict σ f) c

private theorem block_pow {σ : Solver standard} (v : ValidSolver standard σ) (k : ℕ) (f : GameState → ℚ) :
    (bagTransfer σ ^ k) (restrict σ f) = restrict σ ((move σ ^ (7*k)) f) := by
  induction k generalizing f with
  | zero => rfl
  | succ k ih => rw [pow_succ,Module.End.mul_apply,block_restrict v,ih,Nat.mul_succ,pow_add,Module.End.mul_apply]

private theorem origin {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ b : Boundary σ, state b = GameState.init := by
  obtain ⟨s,hs⟩ := exists_legalSequence
  apply of_boundary v (k := 0)
  refine ⟨s,hs,?_,rfl⟩
  intro j hj
  obtain rfl : j = 0 := by omega
  change ¬ GameState.init.lost standard
  decide

/-- The killed transfer sends every reward bounded above by a nonnegative
constant to a reward with the same bound.
These statements include terminal losses partway through any bag. -/
theorem bag_bound {σ : Solver standard} (v : ValidSolver standard σ) (k : ℕ) (f : Boundary σ → ℚ)
    {c : ℚ} (pos : 0 ≤ c) (bound : ∀ b, f b ≤ c) (b : Boundary σ) : ((bagTransfer σ)^k) f b ≤ c := by
  have capped (n : ℕ) (h : GameState → ℚ) (le : ∀ g, h g ≤ c) : ∀ g, ((move σ)^n) h g ≤ c := by
    induction n with
    | zero => exact le
    | succ n ih =>
      intro g
      rw [pow_succ',Module.End.mul_apply]
      rw [coe_move]
      unfold transfer
      by_cases empty : g.bag.card = 0
      · simpa only [empty,Nat.cast_zero,div_zero] using pos
      · apply (div_le_iff₀ (Nat.cast_pos.mpr (Nat.pos_of_ne_zero empty))).mpr
        calc
          _ ≤ ∑ _ : ↥g.bag, c := sum_le_sum fun p _ => by split_ifs; exact pos; exact ih _
          _ = _ := by simp [mul_comm]
  let h := extend σ f
  have same : restrict σ h = f := funext (extend_state f)
  rw [← same,block_pow v]
  apply capped
  intro g
  change (if e : ∃ y : Boundary σ, state y = g then f e.choose else 0) ≤ c
  split_ifs
  · exact bound _
  · exact pos

/-- Read any full-state terminal reward after a whole number of bags
directly with the one-draw killed transfer. -/
theorem bag_reward {σ : Solver standard} (v : ValidSolver standard σ) (b : Boundary σ)
    (k : ℕ) (f : GameState → ℚ) :
    ((bagTransfer σ)^k) (fun y => f (state y)) b =
      ((transfer σ)^[7*k] f) (state b) := by
  have eq := congrFun (block_pow v k f) b
  change _ = ((move σ)^(7*k)) f (state b) at eq
  refine eq.trans ?_
  rw [Module.End.pow_apply,coe_move]

/-- A live arrival at this particular refill time, starting from empty. -/
def Arrives {σ : Solver standard} (k : ℕ) (b : Boundary σ) : Prop :=
  ∃ s, LegalSequence s ∧ (∀ j ≤ 7*k, ¬ (playTrace σ s j).lost standard) ∧
    playTrace σ s (7*k) = state b

/-- The bag transfer reads only successors reachable alive one refill
later. Agreement on this one time slice suffices. -/
theorem bagTransfer_congr {σ : Solver standard} (v : ValidSolver standard σ)
    {k : ℕ} {b : Boundary σ} (arrives : Arrives k b) (f g : Boundary σ → ℚ)
    (same : ∀ y, Arrives (k+1) y → f y = g y) :
    bagTransfer σ f b = bagTransfer σ g b := by
  rw [bagTransfer,compress_apply,compress_apply]
  apply transfer_congr (show At σ (7*k) (state b) from arrives)
  intro y hy
  have atNext : At σ (7*(k+1)) y := by simpa only [Nat.mul_succ] using hy
  obtain ⟨c,rfl⟩ := of_boundary v atNext
  rw [extend_state,extend_state]
  exact same c atNext

private theorem survival_transfer {σ : Solver standard} (v : ValidSolver standard σ)
    {b : Boundary σ} (empty : state b = GameState.init) (k : ℕ) :
    ((bagTransfer σ)^k) (fun _ => (1 : ℚ)) b =
    ((transfer σ)^[7*k] (fun _ => (1 : ℚ))) GameState.init := by
  simpa only [empty] using bag_reward v b k (fun _ => (1 : ℚ))

/-- Reward one counts surviving complete prefixes. On refills, each of
the 5040^k complete ordered inputs has the same weight. -/
theorem survival_at_empty {σ : Solver standard} (v : ValidSolver standard σ)
    {b : Boundary σ} (empty : state b = GameState.init) (k : ℕ) :
    ∃ m : ℕ, m ≤ 5040^k ∧ ((bagTransfer σ)^k) (fun _ => (1 : ℚ)) b = (m : ℚ)/(5040 : ℚ)^k := by
  obtain ⟨m,bound,eq⟩ := survival_quotient σ (7*k)
  rw [FirstLossPolicySeries.count_at_refill] at bound eq
  refine ⟨m,bound,(survival_transfer v empty k).trans ?_⟩
  simpa only [Nat.cast_pow,Nat.cast_ofNat] using eq

/-- A normalized survival mass of one at a refill includes every move
on every legal input through that horizon. -/
theorem survival_full_iff {σ : Solver standard} (v : ValidSolver standard σ)
    {b : Boundary σ} (empty : state b = GameState.init) (k : ℕ) :
    ((bagTransfer σ)^k) (fun _ => (1 : ℚ)) b = 1 ↔
      ∀ s, LegalSequence s → ∀ j ≤ 7*k, ¬ (playTrace σ s j).lost standard := by
  rw [survival_transfer v empty]
  exact survival_one_iff σ (7*k)

/-- Cayley–Hamilton applies at every refill to every terminal reward. Its
weights depend on the solver alone, including when the horizon ends partway
through a later bag. -/
theorem orbit_order {X : Type*} [Fintype X] (T : Module.End ℚ (X → ℚ)) :
    ∃ w : Fin (Fintype.card X) → ℚ, ∀ k (f : X → ℚ) x,
      (T^(k+Fintype.card X)) f x = ∑ j, w j * (T^(k+j.val)) f x := by
  let D := Fintype.card X
  have deg : T.charpoly.natDegree = D := by
    rw [LinearMap.charpoly_natDegree,Module.finrank_fintype_fun_eq_card]
  have ch := T.aeval_self_charpoly
  rw [Polynomial.aeval_eq_sum_range,deg,Finset.sum_range_succ] at ch
  have leading : T.charpoly.coeff D = 1 := deg ▸ T.charpoly_monic.coeff_natDegree
  rw [leading,one_smul] at ch
  refine ⟨fun j => -T.charpoly.coeff j,?_⟩
  intro k f x
  have h := congrArg (fun U : Module.End ℚ (X → ℚ) => U ((T^k) f) x) ch
  simp only [LinearMap.add_apply,LinearMap.sum_apply,LinearMap.smul_apply,LinearMap.zero_apply,
    Pi.add_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Pi.zero_apply] at h
  have add (j : ℕ) : (T^j) ((T^k) f) = (T^(k+j)) f := by rw [Nat.add_comm,pow_add,Module.End.mul_apply]
  simp only [add] at h
  simp only [neg_mul,Finset.sum_neg_distrib]
  rw [← Fin.sum_univ_eq_sum_range] at h
  exact eq_neg_of_add_eq_zero_right h

/-- All seven interleaved piece sequences in the real game share one
rational bag-shift recurrence, including every offset from the first bag. -/
theorem piece_order {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ w : Fin (Fintype.card (Boundary σ)) → ℚ, ∀ k j : ℕ,
      FirstLossMeasure.taylorCoeff FirstLossPolicySeries.width (FirstLossPolicySeries.live σ)
        (7*(k+Fintype.card (Boundary σ))+j+1) =
        ∑ i, (w i : ℝ) * FirstLossMeasure.taylorCoeff FirstLossPolicySeries.width
          (FirstLossPolicySeries.live σ) (7*(k+i.val)+j+1) := by
  obtain ⟨w,rec⟩ := orbit_order (bagTransfer σ)
  obtain ⟨b,hb⟩ := origin v
  refine ⟨w,?_⟩
  intro k j
  let f := ((move σ)^j) (hazard σ)
  let a (k : ℕ) := ((bagTransfer σ)^k) (restrict σ f) b
  have eq (k : ℕ) : FirstLossMeasure.taylorCoeff FirstLossPolicySeries.width
      (FirstLossPolicySeries.live σ) (7*k+j+1) = (a k : ℝ) := by
    rw [coefficient_eq_iterate]
    congr 1
    change _ = ((bagTransfer σ)^k) (restrict σ f) b
    rw [block_pow v]
    change _ = ((move σ)^(7*k)) (((move σ)^j) (hazard σ)) (state b)
    rw [hb,← Module.End.mul_apply,← pow_add,Module.End.pow_apply]
    rw [coe_move]
  simp_rw [eq]
  exact_mod_cast rec k (restrict σ f) b

/-- An unconditional order bound for the actual whole-bag Taylor series
of any valid stationary standard solver, with rational weights. -/
theorem bag_order {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ w : Fin (Fintype.card (Boundary σ)) → ℚ,
      (LinearRecurrence.mk _ (fun i => (w i : ℝ))).IsSolution (FirstLossPolicySeries.bagMass σ) := by
  obtain ⟨w,rec⟩ := piece_order v
  refine ⟨w,?_⟩
  intro k
  change (∑ j ∈ range 7, _) = ∑ i, (w i : ℝ) * (∑ j ∈ range 7, _)
  simp_rw [rec k,Finset.mul_sum]
  rw [Finset.sum_comm]

/-- Probability of first loss within the next bag starting alive at this refill. -/
noncomputable def bagHazard (σ : Solver standard) : Boundary σ → ℚ :=
  restrict σ (∑ j ∈ range 7, ((move σ)^j) (hazard σ))

/-- The conditional probability of first loss in bag k+1 when starting
from a given reachable refill board with a fresh bag. -/
noncomputable def future (σ : Solver standard) (k : ℕ) : Boundary σ → ℚ :=
  (bagTransfer σ ^ k) (bagHazard σ)

/-- From the empty board the compressed process computes exactly the
measure-defined first-loss probability, including losses inside the bag. -/
theorem future_init {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ b : Boundary σ, state b = GameState.init ∧
      ∀ k, (future σ k b : ℝ) = FirstLossPolicySeries.bagMass σ k := by
  obtain ⟨b,hb⟩ := origin v
  refine ⟨b,hb,?_⟩
  intro k
  unfold future bagHazard
  rw [block_pow v]
  change (↑(((move σ ^ (7*k)) (∑ j ∈ range 7, ((move σ)^j) (hazard σ))) (state b)) : ℝ) = _
  rw [hb,map_sum,Finset.sum_apply,Rat.cast_sum]
  apply sum_congr rfl
  intro j _
  rw [coefficient_eq_iterate,← Module.End.mul_apply,← pow_add,Module.End.pow_apply,coe_move]

/-- A single equality of rational functions on the reachable refill
boards suffices for the same recurrence at every later bag. -/
theorem local_iff_shared (σ : Solver standard) {d : ℕ} (w : Fin d → ℚ) :
    future σ d = ∑ i, w i • future σ i.val ↔
      ∀ n, future σ (n+d) = ∑ i, w i • future σ (n+i.val) := by
  constructor
  · intro local_eq n
    have shift (j : ℕ) : future σ (n+j) = (bagTransfer σ ^ n) (future σ j) := by
      rw [future,pow_add,Module.End.mul_apply]; rfl
    rw [shift,local_eq,map_sum]
    simp_rw [map_smul,← shift]
  · intro shared
    simpa only [Nat.zero_add] using shared 0

/-- For the actual measure series, checking a finite list of weights on
one bag shift at each reachable refill certifies the proposed order. -/
theorem bag_order_of_local {σ : Solver standard} (v : ValidSolver standard σ)
    {d : ℕ} (w : Fin d → ℚ) (cert : future σ d = ∑ i, w i • future σ i.val) :
    (LinearRecurrence.mk _ (fun i => (w i : ℝ))).IsSolution (FirstLossPolicySeries.bagMass σ) := by
  obtain ⟨b,_,eq⟩ := future_init v
  intro n
  change FirstLossPolicySeries.bagMass σ (n+d) = ∑ i, (w i : ℝ) * FirstLossPolicySeries.bagMass σ (n+i.val)
  simp_rw [← eq]
  have h := congrFun ((local_iff_shared σ w).mp cert n) b
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul] at h
  exact_mod_cast h

/-- Two reachable refill boards have identical conditional bag-loss
probabilities forever exactly when they agree through the first D bags.
D counts the reachable refill boards for the fixed solver. The boards may
have different successors and different move choices. -/
theorem same_future_iff (σ : Solver standard) (x y : Boundary σ) :
    (∀ k, future σ k x = future σ k y) ↔
      ∀ k < Fintype.card (Boundary σ), future σ k x = future σ k y := by
  obtain ⟨w,rec⟩ := orbit_order (bagTransfer σ)
  let R : LinearRecurrence ℚ := ⟨_,w⟩
  have sol (b : Boundary σ) : R.IsSolution (fun k => future σ k b) :=
    fun n => rec n (bagHazard σ) b
  constructor
  · exact fun h k _ => h k
  · intro window
    have eq := (R.sol_eq_of_eq_init _ _ (sol x) (sol y)).mpr
      (fun k hk => window k (mem_range.mp hk))
    exact congrFun eq

private theorem reduce_orbit {X C : Type*} [Fintype C] (U : Module.End ℚ (X → ℚ)) (f : X → ℚ)
    (label : X → C) (onto : Function.Surjective label)
    (agree : ∀ x y, label x = label y → ∀ k : ℕ, (U^k) f x = (U^k) f y) :
    ∃ w : Fin (Fintype.card C) → ℚ, ∀ n (x : X),
      (U^(n+Fintype.card C)) f x = ∑ i, w i * (U^(n+i.val)) f x := by
  let rep (c : C) := (onto c).choose
  have correct (c : C) : label (rep c) = c := (onto c).choose_spec
  let lift : (C → ℚ) →ₗ[ℚ] (X → ℚ) :=
    { toFun := fun f x => f (label x), map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  let read : (X → ℚ) →ₗ[ℚ] (C → ℚ) :=
    { toFun := fun f c => f (rep c), map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  let T := read.comp (U.comp lift)
  let h := read f
  have eq (k : ℕ) : ∀ x, (T^k) h (label x) = (U^k) f x := by
    induction k with
    | zero =>
      intro x
      exact agree _ x (correct (label x)) 0
    | succ k ih =>
      have lifted : lift ((T^k) h) = (U^k) f := funext ih
      intro x
      rw [pow_succ',Module.End.mul_apply]
      change U (lift ((T^k) h)) (rep (label x)) = _
      rw [lifted]
      have next : U ((U^k) f) = (U^(k+1)) f := by
        rw [pow_succ',Module.End.mul_apply]
      rw [next]
      exact agree _ x (correct (label x)) (k+1)
  obtain ⟨w,rec⟩ := orbit_order T
  refine ⟨w,?_⟩
  intro n x
  simp_rw [← eq]
  exact rec n h (label x)

/-- A finite sufficient condition for a smaller order. Boards with the same
label agree on the first D conditional bag masses. Their transitions may
have different distributions over labels. The reduced operator uses one
representative per label and reproduces the orbit of the bag hazard. -/
theorem order_of_labels {σ : Solver standard} (v : ValidSolver standard σ)
    {C : Type*} [Fintype C] (label : Boundary σ → C) (onto : Function.Surjective label)
    (agree : ∀ x y, label x = label y → ∀ k < Fintype.card (Boundary σ),
      future σ k x = future σ k y) :
    ∃ w : Fin (Fintype.card C) → ℚ,
      (LinearRecurrence.mk _ (fun i => (w i : ℝ))).IsSolution (FirstLossPolicySeries.bagMass σ) := by
  obtain ⟨w,rec⟩ := reduce_orbit (bagTransfer σ) (bagHazard σ) label onto
    (fun x y eq => (same_future_iff σ x y).mpr (agree x y eq))
  obtain ⟨b,_,init⟩ := future_init v
  refine ⟨w,?_⟩
  intro n
  change FirstLossPolicySeries.bagMass σ (n+_) = ∑ i, (w i : ℝ) * FirstLossPolicySeries.bagMass σ (n+i.val)
  simp_rw [← init]
  exact_mod_cast rec n b

/-- A canonical label records only the conditional probabilities of first
loss in each of the first D future bags. Only profiles realized by
reachable boards contribute to the bound. -/
noncomputable def profile {σ : Solver standard} (b : Boundary σ) (k : Fin (Fintype.card (Boundary σ))) : ℚ :=
  future σ k.val b

abbrev Profiles (σ : Solver standard) := Set.range (@profile σ)

noncomputable instance (σ : Solver standard) : Fintype (Profiles σ) := Fintype.ofFinite _

theorem profile_card_le (σ : Solver standard) : Fintype.card (Profiles σ) ≤ Fintype.card (Boundary σ) :=
  Fintype.card_le_of_surjective _ (Set.rangeFactorization_surjective (f := @profile σ))

/-- The number of numerically distinct reachable refill profiles is a
valid bag recurrence budget even if a profile fails to determine the
next profile on any particular piece order. -/
theorem profile_order {σ : Solver standard} (v : ValidSolver standard σ) :
    ∃ w : Fin (Fintype.card (Profiles σ)) → ℚ,
      (LinearRecurrence.mk _ (fun i => (w i : ℝ))).IsSolution (FirstLossPolicySeries.bagMass σ) := by
  apply order_of_labels v (Set.rangeFactorization (@profile σ)) Set.rangeFactorization_surjective
  intro x y eq k hk
  exact congrFun (congrArg Subtype.val eq) ⟨k,hk⟩

end Tetris.FirstLossBoundaryOrder
