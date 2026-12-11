import FirstLossBagRoof
import Mathlib.Order.Preorder.Finite

/-!
# Exact joint skyline guards for a fixed seven-piece plan

At each subset of a bag, discard any attainable skyline strictly dominated
by another candidate. Hard drops are monotone, so an omitted height vector
remains covered after every common continuation. Unlike combining ten
independent maxima, the resulting frontier contains only attainable vectors.
It can therefore decide any monotone bound on their joint gap burden exactly.
The recurrence is a finite mathematical specification. Its row width varies
with the starting skyline and placement plan.
-/

namespace Tetris.FirstLossBagFrontier

open Finset
open FirstLossBurial (Skyline roof Envelope burden)
open FirstLossBagRoof (Order run intake)

/-- Maximal attainable candidates under the pointwise order on heights. -/
noncomputable def maximalRows (rows : Finset Skyline) : Finset Skyline := by
  classical
  exact rows.filter (fun h => Maximal (· ∈ rows) h)

private theorem mem_maximalRows {rows : Finset Skyline} {h : Skyline} :
    h ∈ maximalRows rows ↔ Maximal (· ∈ rows) h := by
  classical
  simpa [maximalRows] using
    (and_iff_right_of_imp (fun (hm : Maximal (· ∈ rows) h) => hm.1) :
      (h ∈ rows ∧ Maximal (· ∈ rows) h) ↔ Maximal (· ∈ rows) h)

private theorem covered {rows : Finset Skyline} {h : Skyline} (mem : h ∈ rows) :
    ∃ g ∈ maximalRows rows, h ≤ g := by
  obtain ⟨g,le,hm⟩ := rows.exists_le_maximal mem
  exact ⟨g,mem_maximalRows.mpr hm,le⟩

/-- Insert a possible last draw into each predecessor row, then retain the
pointwise maxima in the partial order. Words in `Order` are newest first. -/
noncomputable def frontier (action : Piece → Placement) (h : Skyline) (S : Finset Piece) :
    Finset Skyline := by
  classical
  exact if S = ∅ then {h} else maximalRows (S.attach.biUnion fun p =>
    (frontier action h (S.erase p.val)).image (fun g => roof g (action p.val)))
termination_by S.card
decreasing_by exact card_erase_lt_of_mem p.property

theorem attainable (action : Piece → Placement) (h : Skyline) (S : Finset Piece) {g : Skyline}
    (mem : g ∈ frontier action h S) : ∃ w, Order S w ∧ run action h w = g := by
  classical
  by_cases empty : S = ∅
  · subst S
    rw [frontier,if_pos rfl,mem_singleton] at mem
    exact ⟨[],.empty,mem.symm⟩
  · rw [frontier,if_neg empty] at mem
    obtain ⟨p,_,hp⟩ := mem_biUnion.mp (mem_maximalRows.mp mem).1
    obtain ⟨x,hx,rfl⟩ := mem_image.mp hp
    obtain ⟨w,ord,rfl⟩ := attainable action h (S.erase p.val) hx
    exact ⟨p.val :: w,.put p.property ord,rfl⟩
termination_by S.card
decreasing_by exact card_erase_lt_of_mem p.property

theorem covers_order (action : Piece → Placement) (h : Skyline) {S : Finset Piece}
    {w : List Piece} (ord : Order S w) : ∃ g ∈ frontier action h S, run action h w ≤ g := by
  classical
  induction ord with
  | empty =>
    rw [frontier,if_pos rfl]
    exact ⟨h,mem_singleton_self _,le_rfl⟩
  | @put S w p hp _ ih =>
    obtain ⟨g,hg,le⟩ := ih
    have ne : S ≠ ∅ := nonempty_iff_ne_empty.mp ⟨p,hp⟩
    rw [frontier,if_neg ne]
    have member : roof g (action p) ∈ S.attach.biUnion (fun q =>
      (frontier action h (S.erase q.val)).image (fun x => roof x (action q.val))) :=
      mem_biUnion.mpr ⟨⟨p,hp⟩,mem_attach ..,mem_image_of_mem _ hg⟩
    obtain ⟨top,ht,above⟩ := covered member
    refine ⟨top,ht,le_trans ?_ above⟩
    exact fun j => FirstLossBagRoof.run_mono action le [p] j

/-- Two distinct retained vectors cannot dominate one another. -/
theorem antichain (action : Piece → Placement) (h : Skyline) (S : Finset Piece)
    {x y : Skyline} (hx : x ∈ frontier action h S) (hy : y ∈ frontier action h S)
    (le : x ≤ y) : x = y := by
  classical
  by_cases empty : S = ∅
  · subst S
    rw [frontier,if_pos rfl,mem_singleton] at hx hy
    exact hx.trans hy.symm
  · rw [frontier,if_neg empty] at hx hy
    exact le_antisymm le ((mem_maximalRows.mp hx).2 (mem_maximalRows.mp hy).1 le)

/-- An arbitrary monotone observation has precisely the same universal
bound on the pruned row and on all legal orders of the subset. -/
theorem guard_iff (action : Piece → Placement) (h : Skyline) (S : Finset Piece)
    (score : Skyline → ℕ) (mono : Monotone score) (limit : ℕ) :
    (∀ g ∈ frontier action h S, score g ≤ limit) ↔ ∀ w, Order S w → score (run action h w) ≤ limit := by
  constructor
  · intro guard w ord
    obtain ⟨g,hg,le⟩ := covers_order action h ord
    exact (mono le).trans (guard g hg)
  · intro guard g hg
    obtain ⟨w,ord,rfl⟩ := attainable action h S hg
    exact guard w ord

/-- With a shared subset, every order has delivered the same cells per
column. The pruned row consequently gives an exact joint-gap test. -/
theorem burden_iff (action : Piece → Placement) (start : Envelope) (S : Finset Piece)
    (limit : ℕ) (j : Fin 10) :
    (∀ g ∈ frontier action start.height S,
      burden ⟨g,fun i => start.delivered i + intake action S i⟩ j ≤ limit) ↔
    ∀ w, Order S w → burden ((w.reverse.map action).foldl Envelope.step start) j ≤ limit := by
  let d i := start.delivered i + intake action S i
  let score (h : Skyline) := burden ⟨h,d⟩ j
  have mono : Monotone score := fun x y le => FirstLossBagRoof.burden_mono x y d le j
  rw [guard_iff action start.height S score mono limit]
  apply forall_congr'
  intro w
  apply forall_congr'
  intro ord
  have vals := FirstLossBagRoof.played_envelope ord action start
  have heights := funext fun i => (vals i).1
  have counts := funext fun i => (vals i).2
  simp only [score,burden,Envelope.gaps,d,heights,counts]

/-- The opening passes the exact joint test with a unit of slack. -/
theorem opening_frontier (j : Fin 10) :
    ∀ g ∈ frontier FirstLossBurial.placement (fun _ => 0) Bag.full,
      burden ⟨g,fun i => 0 + intake FirstLossBurial.placement Bag.full i⟩ j ≤ 15 := by
  let start : Envelope := ⟨fun _ => 0,fun _ => 0⟩
  apply (burden_iff FirstLossBurial.placement start Bag.full 15 j).mpr
  intro w ord
  have eq (v : List Piece) : (v.reverse.map FirstLossBurial.placement).foldl Envelope.step start =
      FirstLossBurial.envelope v := by
    induction v with
    | nil => rfl
    | cons p v ih =>
      simp only [List.reverse_cons,List.map_append,List.map_singleton,List.foldl_append,List.foldl_cons,List.foldl_nil]
      exact congrArg (fun e => e.step (FirstLossBurial.placement p)) ih
  rw [eq]
  exact FirstLossBagRoof.opening_needs_joint_information.1 w ord j

open FirstLossProfile (standard state)

/-- It suffices that one causal solver renews its column quota and its
attainable frontier guard at every reachable refill. -/
theorem solves_of_frontier {σ : Solver standard} (legal : ValidSolver standard σ)
    (choose : GameState → Piece → Placement)
    (agree : ∀ s, LegalSequence s → ∀ k t, t < 7 → let n := 7*k+t
      ({σ (state σ s n) (s n) with piece := s n} : Placement) = choose (state σ s (7*k)) (s n))
    (quota : ∀ s, LegalSequence s → ∀ k, let g := state σ s (7*k)
      FirstLossBagRoof.balancedQuota g.board (choose g))
    (guard : ∀ s, LegalSequence s → ∀ k, let g := state σ s (7*k)
      ∀ h ∈ frontier (choose g) g.board.colHeight Bag.full, ∀ j : Fin 10,
        burden ⟨h,fun i => g.board.colCount i + intake (choose g) Bag.full i⟩ j ≤ 16) :
    SolvesTetrisValid standard σ := by
  apply FirstLossBagRoof.solves_of_order_guards legal choose agree quota
  intro s hs k w ord j
  let g := state σ s (7*k)
  let start : Envelope := ⟨g.board.colHeight,g.board.colCount⟩
  exact (burden_iff (choose g) start Bag.full 16 j).mp (fun h mem => guard s hs k h mem j) w ord

end Tetris.FirstLossBagFrontier
