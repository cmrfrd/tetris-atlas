import FirstLossReverseBag

/-!
# Largest repeatable refill family inside a finite candidate pool

Only the board at a refill is restricted to the pool. Placements during a bag
may pass through any live physical board. At each pass remove the boards that
cannot force the next refill into the surviving pool. Each strict pass removes
at least one board. Membership after n passes has an exact n-bag game meaning.
-/

namespace Tetris.FirstLossRefillCore

open FirstLossReverseBag FirstLossRefillPreimage Finset Experiments.FiveBagReset
private abbrev cfg := GameConfig.standard

/-- Pool membership is enforced at every refill, including the initial one. -/
def prune (s : Finset Board) : Finset Board := s ∩ layer s 7 Bag.full

def passes (pool : Finset Board) (n : ℕ) : Finset Board :=
  prune^[n] (pool.filter (Ready cfg))

theorem layer_mono {s t : Finset Board} (sub : s ⊆ t) (n : ℕ) (bag : Bag) :
    layer s n bag ⊆ layer t n bag := by
  induction n generalizing bag with
  | zero =>
    simp only [layer]
    split_ifs
    · exact filter_subset_filter _ sub
    · exact Subset.rfl
  | succ n ih =>
    simp only [layer]
    split_ifs with nonempty
    · intro b hb
      rw [mem_inf'] at hb ⊢
      intro p hp
      obtain ⟨ready,pl,hv,ht⟩ := (mem_onPiece ..).mp (hb p hp)
      exact (mem_onPiece ..).mpr ⟨ready,pl,hv,ih _ ht⟩
    · exact Subset.rfl

attribute [local irreducible] layer WinningTo

private theorem recurrence (pool : Finset Board) (k : ℕ) : passes pool (k+1) = prune (passes pool k) :=
  Function.iterate_succ_apply' ..

private theorem down (pool : Finset Board) (n : ℕ) : passes pool (n+1) ⊆ passes pool n := by
  change prune^[n+1] _ ⊆ _
  rw [Function.iterate_succ_apply']
  exact inter_subset_left

private theorem descending (pool : Finset Board) : Antitone (passes pool) :=
  antitone_nat_of_succ_le (down pool)

private theorem subset_initial (pool : Finset Board) (n : ℕ) :
    passes pool n ⊆ pool.filter (Ready cfg) := descending pool (Nat.zero_le n)

/-- A pass removes a board exactly when a bag can force the player out of
the preceding layer, or the board already failed a shorter horizon. -/
theorem mem_pass_succ (pool : Finset Board) (n : ℕ) (b : Board) :
    b ∈ passes pool (n+1) ↔ b ∈ pool ∧ Ready cfg b ∧
      WinningTo (atRefill (passes pool n)) 7 ⟨b,Bag.full⟩ := by
  have insertion (k : ℕ) (initial : b ∈ passes pool 0)
      (can : b ∈ layer (passes pool k) 7 Bag.full) : b ∈ passes pool (k+1) := by
    induction k with
    | zero => exact mem_inter.mpr ⟨initial,can⟩
    | succ k ih =>
      rw [recurrence]
      exact mem_inter.mpr ⟨ih (layer_mono (down pool k) _ _ can),can⟩
  constructor
  · intro h
    obtain ⟨inside,ready⟩ := mem_filter.mp (subset_initial pool (n+1) h)
    rw [recurrence] at h
    exact ⟨inside,ready,(mem_layer _ 7 ⟨b,Bag.full⟩ ready.1 ready.2.2 Bag.full_nonempty).mp
      (mem_inter.mp h).2⟩
  · rintro ⟨inside,ready,win⟩
    have init : b ∈ pool.filter (Ready cfg) := mem_filter.mpr ⟨inside,ready⟩
    have next := (mem_layer (passes pool n) 7 ⟨b,Bag.full⟩ ready.1 ready.2.2 Bag.full_nonempty).mpr win
    exact insertion n init next

/-- The greatest self-sustaining subfamily is reached after at most one
strict pass per physical board initially in the pool. -/
def core (pool : Finset Board) : Finset Board := passes pool (pool.filter (Ready cfg)).card

theorem stable (pool : Finset Board) : prune (core pool) = core pool := by
  let m := (pool.filter (Ready cfg)).card
  change prune (passes pool m) = passes pool m
  by_contra unstable
  have strict (i : ℕ) (hi : i ≤ m) : passes pool (i+1) ⊂ passes pool i := by
    refine Finset.ssubset_iff_subset_ne.mpr ⟨down pool i, ?_⟩
    intro fixed
    have prop (k : ℕ) : passes pool (i+k+1) = passes pool (i+k) := by
      induction k with
      | zero => simpa using fixed
      | succ k ih =>
        change passes pool ((i+k+1)+1) = passes pool ((i+k)+1)
        exact (recurrence pool _).trans ((congrArg prune ih).trans (recurrence pool _).symm)
    have last := prop (m-i)
    rw [Nat.add_sub_of_le hi] at last
    exact unstable ((recurrence pool m).symm.trans last)
  have bound (i : ℕ) (hi : i ≤ m+1) : (passes pool i).card + i ≤ m := by
    induction i with
    | zero => exact Nat.le_refl _
    | succ i ih =>
      have small := card_lt_card (strict i (by omega))
      have prior := ih (by omega)
      omega
  have := bound (m+1) le_rfl
  omega

/-- Every repeatable candidate within the pool survives every pruning pass. -/
theorem greatest {pool family : Finset Board}
    (inside : family ⊆ pool.filter (Ready cfg)) (closed : family ⊆ layer family 7 Bag.full) :
    family ⊆ core pool := by
  suffices ∀ n, family ⊆ passes pool n from this _
  intro n
  induction n with
  | zero => exact inside
  | succ n ih =>
    intro b hb
    rw [passes,Function.iterate_succ_apply']
    exact mem_inter.mpr ⟨ih hb, layer_mono ih 7 _ (closed hb)⟩

/-- A complete decision within the specified pool. A member lies in a repeatable
refill family. When that member is empty, the zero-series theorem applies. -/
theorem mem_core_iff (pool : Finset Board) (b : Board) :
    b ∈ core pool ↔ ∃ family ⊆ pool.filter (Ready cfg), b ∈ family ∧ family ⊆ layer family 7 Bag.full := by
  refine ⟨fun h => ⟨core pool, subset_initial pool _, h, ?_⟩, ?_⟩
  · intro x hx
    rw [← stable pool] at hx
    exact (mem_inter.mp hx).2
  · rintro ⟨_,inside,mem,closed⟩
    exact greatest inside closed mem

end Tetris.FirstLossRefillCore
