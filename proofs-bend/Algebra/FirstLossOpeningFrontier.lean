import FirstLossBagFrontier

/-!
# Exactly eight maximal first-bag skylines

The three opening lanes contribute two incomparable maxima each, and
their local orders can be interleaved independently. The eight possible
combinations all occur and no two dominate one another. Hence eight
attainable representatives are necessary and sufficient to dominate
every first-bag skyline. This count is for the opening envelope.
-/

namespace Tetris.FirstLossOpeningFrontier

open Finset
open FirstLossBurial (Skyline Envelope placement envelope owner refillEnvelope)
open FirstLossBagRoof (Order run)
open FirstLossBagFrontier (frontier)

private abbrev zeroSky : Skyline := fun _ => 0
private abbrev Side := Fin 3 → Bool
private abbrev top (side : Side) := (refillEnvelope side).height

private def witness (side : Side) : List Piece :=
  let left := if side 0 then [Piece.L,Piece.J] else [Piece.J,Piece.L]
  let middle := if side 1 then [Piece.Z,Piece.T] else [Piece.T,Piece.Z]
  let right := if side 2 then [Piece.O,Piece.I,Piece.S] else [Piece.S,Piece.I,Piece.O]
  left ++ middle ++ right

private theorem no_overhang (w : List Piece) (j : ℕ) (outside : 10 ≤ j) :
    (envelope w).height j = 0 := by
  induction w with
  | nil => rfl
  | cons p w ih =>
    have empty : SurfaceCalculus.cellsInCol (placement p) j = ∅ := by
      apply eq_empty_iff_forall_notMem.mpr
      intro x hx
      obtain ⟨cell,col⟩ := mem_filter.mp hx
      have fits := FirstLossBurial.placement_fits p x cell
      change (placement p).col+x.1 = j at col
      change (placement p).col+x.1 < 10 at fits
      omega
    change FirstLossBurial.roof _ _ j = 0
    simp [FirstLossBurial.roof,empty,ih]

private theorem ceiling_outside (side : Side) (j : ℕ) (outside : 10 ≤ j) : top side j = 0 := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le outside
  change (refillEnvelope side).height (10+k) = 0
  rw [Nat.add_comm]
  rfl

private theorem attained (side : Side) :
    Order Bag.full (witness side) ∧ run placement zeroSky (witness side) = top side := by
  constructor
  · apply FirstLossBagRoof.order_iff.mpr
    exact (by decide : ∀ s : Side, (witness s).Nodup ∧ (witness s).toFinset = Bag.full) side
  · rw [FirstLossBagRoof.opening_run]
    funext j
    by_cases inside : j < 10
    · rw [(FirstLossBurial.project (witness side) (owner j) j rfl).1]
      exact (by decide : ∀ s : Side, ∀ i : Fin 10,
        (envelope (FirstLossBurial.localWord (owner i) (witness s))).height i = top s i) side ⟨j,inside⟩
    · exact (no_overhang _ _ (by omega)).trans (ceiling_outside _ _ (by omega)).symm

private theorem covers {w : List Piece} (ord : Order Bag.full w) :
    ∃ side, run placement zeroSky w ≤ top side := by
  obtain ⟨nd,bag⟩ := FirstLossBagRoof.order_iff.mp ord
  have perm : w.Perm BagBurst.bag := List.perm_of_nodup_nodup_toFinset_eq nd (by decide)
    (bag.trans (by decide))
  obtain ⟨side,height⟩ := FirstLossBurial.order_cover w perm
  refine ⟨side,?_⟩
  rw [FirstLossBagRoof.opening_run]
  intro j
  by_cases inside : j < 10
  · exact height ⟨j,inside⟩
  · rw [no_overhang _ _ (by omega)]
    exact Nat.zero_le _

private theorem incomparable {a b : Side} (le : top a ≤ top b) : a = b := by
  exact (by decide : ∀ u v : Side, (∀ j : Fin 10, top u j ≤ top v j) → u = v) a b (fun j => le j)

/-- A skyline is maximal exactly when it combines three local maxima. -/
theorem mem_opening_iff (g : Skyline) :
    g ∈ frontier placement zeroSky Bag.full ↔ ∃ side : Fin 3 → Bool, g = (refillEnvelope side).height := by
  constructor
  · intro hg
    obtain ⟨w,ord,rfl⟩ := FirstLossBagFrontier.attainable _ _ _ hg
    obtain ⟨side,le⟩ := covers ord
    obtain ⟨valid,realize⟩ := attained side
    obtain ⟨next,hnext,higher⟩ := FirstLossBagFrontier.covers_order placement zeroSky valid
    rw [realize] at higher
    have eq := FirstLossBagFrontier.antichain _ _ _ hg hnext (le.trans higher)
    exact ⟨side,le_antisymm le (higher.trans eq.ge)⟩
  · rintro ⟨side,rfl⟩
    obtain ⟨valid,realize⟩ := attained side
    obtain ⟨next,hnext,le⟩ := FirstLossBagFrontier.covers_order placement zeroSky valid
    obtain ⟨w,ord,rfl⟩ := FirstLossBagFrontier.attainable _ _ _ hnext
    obtain ⟨side',above⟩ := covers ord
    rw [realize] at le
    obtain rfl := incomparable (le.trans above)
    change top side ∈ _
    rw [le_antisymm le above]
    exact hnext

/-- The 5,040 legal deals have exactly eight undominated joint skylines. -/
theorem opening_card : (frontier placement zeroSky Bag.full).card = 8 := by
  classical
  have eq : frontier placement zeroSky Bag.full = (univ : Finset Side).image top := by
    ext g
    simp only [mem_opening_iff,mem_image,mem_univ,true_and]
    exact exists_congr fun side => eq_comm
  rw [eq,card_image_of_injective _ (fun _ _ e => incomparable e.le),card_univ]
  decide

/-- Any list of attainable representatives covering all orders must include
each of the eight maximal skylines, regardless of the selection procedure. -/
theorem minimum_card (rows : Finset Skyline)
    (real : ∀ g ∈ rows, ∃ w, Order Bag.full w ∧ run placement zeroSky w = g)
    (cover : ∀ w, Order Bag.full w → ∃ g ∈ rows, run placement zeroSky w ≤ g) :
    8 ≤ rows.card := by
  rw [← opening_card]
  apply card_le_card
  intro h hh
  obtain ⟨side,rfl⟩ := (mem_opening_iff h).mp hh
  obtain ⟨ord,hit⟩ := attained side
  obtain ⟨g,mem,le⟩ := cover _ ord
  obtain ⟨w,valid,rfl⟩ := real g mem
  obtain ⟨side',above⟩ := covers valid
  rw [hit] at le
  obtain rfl := incomparable (le.trans above)
  change top side ∈ rows
  rw [le_antisymm le above]
  exact mem

end Tetris.FirstLossOpeningFrontier
