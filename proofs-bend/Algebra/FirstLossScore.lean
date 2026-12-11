import Proofs.Safety.SeamBridge
import Proofs.Invariants.Holes
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Rat.Cast.Order

/-!
# A scalar certificate for the standard Tetris game

For each possible reveal take the least successor score over its legal
hard drops. A lost successor costs one. Sum over the remaining bag.
A strict upper bound on this sum controls every reveal individually.
The score may depend on the settled board and the remaining pieces.
-/

namespace Tetris.FirstLossScore

abbrev standard := GameConfig.standard

noncomputable def cost (score : GameState → ℚ) (g : GameState) (p : Piece) (move : Placement) : ℚ :=
  let next := adversarialStep standard g p move
  if next.lost standard then 1 else score next

noncomputable def best (score : GameState → ℚ) (g : GameState) (p : Piece) : ℚ :=
  (Placement.allValidFor standard p).inf' (Placement.standard_allValidFor_nonempty p) (cost score g p)

noncomputable def total (score : GameState → ℚ) (g : GameState) : ℚ := ∑ p ∈ g.bag, best score g p

/-- The initial state meets the low-score threshold. At every live low-score
state, the best costs of all legal draws together lie strictly below high.
Any score outside the low region costs at least high. -/
structure Certificate (score : GameState → ℚ) (low high : ℚ) : Prop where
  nonnegative : ∀ g, 0 ≤ score g
  separated : low < high
  positive : 0 < high
  bounded : high ≤ 1
  initial : score GameState.init ≤ low
  gap : ∀ g, low < score g → high ≤ score g
  bound : ∀ g, ¬ g.lost standard → score g ≤ low → total score g < high

theorem best_nonnegative {score : GameState → ℚ} (pos : ∀ g, 0 ≤ score g)
    (g : GameState) (p : Piece) : 0 ≤ best score g p := by
  apply Finset.le_inf'
  intro move _
  dsimp only [cost]
  split
  · norm_num
  · exact pos _

/-- Every live state admitted by a sound score has universal safety.
Thus a legally possible immediate failure can rule out a score class. -/
theorem safe_of_low {score : GameState → ℚ} {low high : ℚ} (cert : Certificate score low high)
    {x : GameState} (live : ¬ x.lost standard) (inside : score x ≤ low) : x ∈ safe standard := by
  let K := {g : GameState | ¬ g.lost standard ∧ score g ≤ low}
  apply safe_greatest K _ (show x ∈ K from ⟨live,inside⟩)
  intro g hg
  refine ⟨hg.1, ?_⟩
  intro p hp
  have cheap : best score g p < high := lt_of_le_of_lt
    (Finset.single_le_sum (fun q _ => best_nonnegative cert.nonnegative g q) hp)
    (cert.bound g hg.1 hg.2)
  obtain ⟨move, valid, minimum⟩ := Finset.exists_mem_eq_inf'
    (Placement.standard_allValidFor_nonempty p) (cost score g p)
  change (Placement.allValidFor standard p).inf' _ _ < high at cheap
  rw [minimum] at cheap
  obtain ⟨piece, fits⟩ := (Placement.mem_allValidFor _ _ _).mp valid
  refine ⟨move,piece,fits,?_⟩
  dsimp only [cost] at cheap
  split at cheap
  · exact False.elim ((not_lt_of_ge cert.bounded) cheap)
  · rename_i live
    exact ⟨live, le_of_not_gt (fun h => (not_le_of_gt cheap) (cert.gap _ h))⟩

/-- A certified scalar gives a solver with the project's legal-action,
bag-transition, no-lookahead and universal survival specifications. -/
theorem solves {score : GameState → ℚ} {low high : ℚ} (cert : Certificate score low high) :
    TetrisSolvableValid :=
  tetrisSolvableValid_iff_init_safe.mpr (safe_of_low cert (GameState.init_not_lost _) cert.initial)

/-- If a live but losing state has the same features as the initial state,
no score computed solely from these features can satisfy the certificate.
This concerns all live states in the certificate's domain. -/
theorem excludes_features {Feature : Type*} (features : GameState → Feature) (x : GameState)
    (same : features x = features GameState.init) (live : ¬ x.lost standard)
    (losing : x ∉ safe standard) (readout : Feature → ℚ) (low high : ℚ) :
    ¬ Certificate (fun g => readout (features g)) low high := by
  intro certificate
  apply losing (safe_of_low certificate live ?_)
  change readout (features x) ≤ low
  rw [same]
  exact certificate.initial

/-- Completeness for the unrestricted score language. If a universal legal
solver exists, its winning region supplies a binary certificate. This
direction gives no bound on a formula computing the score. -/
theorem solvable_iff_certificate : TetrisSolvableValid ↔
    ∃ score : GameState → ℚ, (∀ g, score g = 0 ∨ score g = 1) ∧ Certificate score 0 1 := by
  classical
  constructor
  · intro existsSolver
    let score (g : GameState) : ℚ := if g ∈ safe standard then 0 else 1
    have binary (g : GameState) : score g = 0 ∨ score g = 1 := by unfold score; split <;> simp
    have pos (g : GameState) : 0 ≤ score g := by rcases binary g with h | h <;> simp [h]
    refine ⟨score,binary,⟨pos, by decide, by decide, le_rfl, ?_, ?_, ?_⟩⟩
    · simp [score,tetrisSolvableValid_iff_init_safe.mp existsSolver]
    · intro g h
      rcases binary g with zero | one
      · rw [zero] at h
        exact False.elim ((lt_irrefl (0 : ℚ)) h)
      · exact one.ge
    · intro g _ low
      have safe_g : g ∈ safe standard := by
        by_contra outside
        norm_num [score,outside] at low
      have zero (p : Piece) (hp : p ∈ g.bag) : best score g p = 0 := by
        obtain ⟨pl,hpl,hs⟩ := (mem_safe_iff_allValidFor.mp safe_g).2 p hp
        apply le_antisymm _ (best_nonnegative pos _ _)
        apply (Finset.inf'_le _ hpl).trans
        simp [cost,safe_not_lost hs,score,hs]
      unfold total
      rw [Finset.sum_eq_zero zero]
      norm_num
  · rintro ⟨_,_,cert⟩
    exact solves cert

/-- In normalized units, a strict mean cost below high divided by the
current bag cardinality certifies all its reveals. An empty bag in the
ambient state type contributes zero. Legal traces use the engine's refill. -/
theorem bound_of_mean {score : GameState → ℚ} {low high : ℚ} (pos : 0 < high)
    (mean : ∀ g, ¬ g.lost standard → score g ≤ low → g.bag.Nonempty →
      total score g / g.bag.card < high / g.bag.card)
    (g : GameState) (live : ¬ g.lost standard) (inside : score g ≤ low) : total score g < high := by
  by_cases h : g.bag.Nonempty
  · have den : (0 : ℚ) < g.bag.card := by exact_mod_cast Finset.card_pos.mpr h
    exact (div_lt_div_iff_of_pos_right den).mp (mean g live inside h)
  · simpa [total, Finset.not_nonempty_iff_eq_empty.mp h] using pos

/-- Reflection and other symmetries may restrict the proof to one
representative per class. Only low-score live states need a representative,
and its summed cost may overestimate the actual state's. No invariance
assumption about individual chosen placements is required. -/
theorem bound_of_representatives {score : GameState → ℚ} {low high : ℚ}
    (representative : Set GameState) (canon : GameState → GameState)
    (image : ∀ g, ¬ g.lost standard → score g ≤ low → canon g ∈ representative)
    (dominates : ∀ g, ¬ g.lost standard → score g ≤ low →
      total score g ≤ total score (canon g))
    (checked : ∀ r ∈ representative, total score r < high)
    (g : GameState) (live : ¬ g.lost standard) (inside : score g ≤ low) :
    total score g < high :=
  lt_of_le_of_lt (dominates g live inside) (checked _ (image g live inside))

section RestrictedDomain

/-- Treat leaving the candidate domain as an immediate bad outcome. This
allows an inexpensive score to share features with unreachable losing boards
outside D. Proving the local bound still covers every possible reveal. -/
noncomputable def guarded (D : Set GameState) (score : GameState → ℚ) (g : GameState) : ℚ := by
  classical
  exact if g ∈ D then score g else 1

theorem certificate_on_domain (D : Set GameState) (score : GameState → ℚ) (low high : ℚ)
    (initial : GameState.init ∈ D) (start : score GameState.init ≤ low)
    (nonneg : ∀ g ∈ D, 0 ≤ score g) (separated : low < high) (positive : 0 < high)
    (bounded : high ≤ 1) (gap : ∀ g ∈ D, low < score g → high ≤ score g)
    (local_bound : ∀ g ∈ D, ¬ g.lost standard → score g ≤ low →
      total (guarded D score) g < high) : Certificate (guarded D score) low high := by
  classical
  refine ⟨?_,separated,positive,bounded,?_,?_,?_⟩
  · intro g
    by_cases hin : g ∈ D
    · simpa [guarded,hin] using nonneg g hin
    · simp [guarded,hin]
  · simpa [guarded,initial] using start
  · intro g h
    by_cases hin : g ∈ D
    · simpa [guarded,hin] using gap g hin (by simpa [guarded,hin] using h)
    · simpa [guarded,hin] using bounded
  · intro g live hlow
    by_cases hin : g ∈ D
    · exact local_bound g hin live (by simpa [guarded,hin] using hlow)
    · have h : (1 : ℚ) ≤ low := by simpa [guarded,hin] using hlow
      exact False.elim ((not_le_of_gt (lt_of_lt_of_le separated bounded)) h)

end RestrictedDomain

namespace Comb

/-- The even columns are solid up to the ceiling. The odd columns are empty. -/
def columns : Finset ℕ := (Finset.range 5).image (fun i => 2*i)

def comb : GameState := ⟨columns ×ˢ Finset.range 20, Bag.full⟩

theorem mem_comb (j r : ℕ) : (j,r) ∈ comb.board ↔ j ∈ columns ∧ r < 20 := by
  simp [comb]

theorem comb_live : ¬ comb.lost GameConfig.standard := by
  apply (GameState.not_lost_iff_forall_row_lt _ _).2
  rintro ⟨j,r⟩ hr
  exact ((mem_comb j r).mp hr).2

theorem comb_rows (j : ℕ) : comb.board.colRows j = if j ∈ columns then Finset.range 20 else ∅ := by
  ext r
  simp only [Board.colRows,Finset.mem_image,Finset.mem_filter]
  by_cases hj : j ∈ columns
  · rw [if_pos hj,Finset.mem_range]
    constructor
    · rintro ⟨⟨c,t⟩,⟨inside,rfl⟩,rfl⟩
      exact ((mem_comb c t).mp inside).2
    · intro hr
      exact ⟨(j,r),⟨(mem_comb j r).mpr ⟨hj,hr⟩,rfl⟩,rfl⟩
  · rw [if_neg hj]
    constructor
    · rintro ⟨⟨c,t⟩,⟨inside,rfl⟩,_⟩
      exact False.elim (hj ((mem_comb c t).mp inside).1)
    · simp

theorem comb_holes : comb.board.holes GameConfig.standard = 0 := by
  apply (Board.holes_eq_zero_iff _ _).2
  intro j _
  unfold Board.colHoles Board.colHeight
  rw [comb_rows]
  split
  · decide
  · simp

/-- An O at any valid rotation and column touches a solid column with a
bottom cell. It also misses at least one empty column. Only shape offsets
and column parity enter this finite identity. -/
theorem square_columns : ∀ (r : Rotation) (c : Fin 9), ∃ a : Fin 2, ∃ w : Fin 10,
    (a.val,0) ∈ Piece.O.shapeUp r ∧ c.val+a.val ∈ columns ∧ w.val ∉ columns ∧
    ∀ cell ∈ Piece.O.shapeUp r, c.val+cell.1 ≠ w.val := by decide

theorem comb_loses_square (pl : Placement) (hp : pl.piece = .O) (valid : pl.Valid GameConfig.standard) :
    (adversarialStep GameConfig.standard comb .O pl).lost GameConfig.standard := by
  obtain ⟨p,r,c⟩ := pl
  change p = .O at hp
  subst p
  have right : (1,0) ∈ Piece.O.shapeUp r := by fin_cases r <;> decide
  have inside := valid _ right
  change c + 1 < 10 at inside
  obtain ⟨a,w,bottom,pillar,free,avoids⟩ := square_columns r ⟨c,by omega⟩
  let move : Placement := ⟨.O,r,c⟩
  have cell : (a.val,0) ∈ move.shapeUp := bottom
  have top := Board.lt_colHeight ((mem_comb (c+a) 19).mpr ⟨pillar,by decide⟩)
  have drop : 20 ≤ move.dropOffset comb.board := by
    have contact := Finset.le_sup (f := fun x : Coord => comb.board.colHeight (move.col+x.1) - x.2) cell
    change comb.board.colHeight (c+a.val) - 0 ≤ move.dropOffset comb.board at contact
    omega
  have clean : Seam.WellFree w.val comb.board := fun row h => free ((mem_comb _ row).mp h).1
  have no_clear := Seam.applyStep_eq_place_of_wellFree (cfg := GameConfig.standard) w.isLt clean
    (pl := move) avoids
  change Board.isLost GameConfig.standard (move.applyStep GameConfig.standard comb.board)
  rw [no_clear]
  refine ⟨(c+a,move.dropOffset comb.board),Finset.mem_union_right _ ?_,drop⟩
  exact Finset.mem_image.mpr ⟨(a,0),cell,by simp [move]⟩

theorem comb_unsafe : comb ∉ safe GameConfig.standard := by
  intro safeComb
  obtain ⟨pl,hp,hv,hs⟩ := safe_forall_step safeComb .O (by decide)
  exact (safe_not_lost hs) (comb_loses_square pl hp hv)

theorem comb_count : comb.board.count = 100 := by
  change (columns ×ˢ Finset.range 20).card = 100
  rw [Finset.card_product]
  have five : columns.card = 5 := by decide
  simp [five]

/-- This entire class of score functions gives the same answer on two
states that the certificate must separate. No reachability premise is
asserted for the comb under a particular policy. -/
theorem holes_bag_residue_insufficient
    (readout : Bag × ℕ × ℕ → ℚ) (low high : ℚ) :
    ¬ Certificate (fun g => readout (g.bag, g.board.holes standard, g.board.count % 10)) low high := by
  apply excludes_features (fun g => (g.bag,g.board.holes standard,g.board.count % 10)) comb
    _ comb_live comb_unsafe
  simp only [comb_holes,comb_count,GameState.init_bag,GameState.init_board_count]
  change (Bag.full,0,100 % 10) = (Bag.full,(∅ : Board).holes standard,0 % 10)
  simp

/-- A restricted-domain proof may keep an inexpensive score on its admitted
boards. If that score identifies the empty board with the comb, the domain
itself must separate them. -/
theorem domain_must_exclude (D : Set GameState) (score : GameState → ℚ) (low high : ℚ)
    (start : GameState.init ∈ D) (equal : score comb = score GameState.init)
    (cert : Certificate (guarded D score) low high) : comb ∉ D := by
  classical
  intro included
  apply comb_unsafe (safe_of_low cert comb_live ?_)
  simpa [guarded,included,start,equal] using cert.initial

end Comb

end Tetris.FirstLossScore
