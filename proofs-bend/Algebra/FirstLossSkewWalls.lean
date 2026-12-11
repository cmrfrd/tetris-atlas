import FirstLossReverseBag

/-!
# A reserved skew piece rules out whole families of nonempty refill targets

A cell protruding above another occupied column of the same shape cannot
be cleared when the corresponding square in that column is missing. Its
column is unchanged by gravity. In particular Z always leaves a cell off
the left wall and S always leaves a cell off the right wall.
-/

namespace Tetris.FirstLossSkewWalls

open Finset Experiments.FiveBagReset FirstLossReverseBag

/-- The column of an overhanging cell retains a witness after all line clears. -/
theorem survives_in_column {cfg : GameConfig} {b : Board} {pl : Placement}
    (valid : pl.Valid cfg) {a j e : ℕ}
    (high : (a,e) ∈ pl.shapeUp) (low : (j,0) ∈ pl.shapeUp) (hole : (j,e) ∉ pl.shapeUp) :
    ∃ r, (pl.col + a,r) ∈ pl.applyStep cfg b := by
  let d := pl.dropOffset b
  have cell : (pl.col + a, d + e) ∈ pl.place b :=
    Placement.dropped_subset_place b pl (mem_image_of_mem _ high)
  have keep : ¬ Board.isFull cfg (pl.place b) (d + e) := by
    intro full
    have other := full _ (mem_range.mpr (valid _ low))
    rcases mem_union.mp other with old | new
    · have above := Board.lt_colHeight old
      have bound := le_dropOffset_pair b pl low
      change d + e < b.colHeight (pl.col + j) at above
      change b.colHeight (pl.col + j) - 0 ≤ d at bound
      omega
    · obtain ⟨⟨x,y⟩, shape, eq⟩ := mem_image.mp new
      change (pl.col + x, d + y) = (pl.col + j, d + e) at eq
      simp only [Prod.mk.injEq, Nat.add_left_cancel_iff] at eq
      exact hole (eq.1 ▸ eq.2 ▸ shape)
  exact ⟨_, (Board.mem_clearLines_iff ..).mpr ⟨_,cell,keep,rfl⟩⟩

private theorem Z_witness (r : Rotation) :
    ∃ a j e : ℕ, 0 < a ∧ (a,e) ∈ Piece.Z.shapeUp r ∧ (j,0) ∈ Piece.Z.shapeUp r ∧
      (j,e) ∉ Piece.Z.shapeUp r := by
  fin_cases r
  · exact ⟨1,2,1,by decide,by decide,by decide,by decide⟩
  · exact ⟨1,0,2,by decide,by decide,by decide,by decide⟩
  · exact ⟨1,2,1,by decide,by decide,by decide,by decide⟩
  · exact ⟨1,0,2,by decide,by decide,by decide,by decide⟩

private theorem S_witness (r : Rotation) :
    ∃ a j e k h : ℕ, a < k ∧ (k,h) ∈ Piece.S.shapeUp r ∧
      (a,e) ∈ Piece.S.shapeUp r ∧ (j,0) ∈ Piece.S.shapeUp r ∧ (j,e) ∉ Piece.S.shapeUp r := by
  fin_cases r
  · exact ⟨1,0,1,2,1,by decide,by decide,by decide,by decide,by decide⟩
  · exact ⟨0,1,2,1,0,by decide,by decide,by decide,by decide,by decide⟩
  · exact ⟨1,0,1,2,1,by decide,by decide,by decide,by decide,by decide⟩
  · exact ⟨0,1,2,1,0,by decide,by decide,by decide,by decide,by decide⟩

/-- A Z finish always leaves an occupied cell strictly to the right of column zero. -/
theorem Z_off_left {cfg : GameConfig} (b : Board) {pl : Placement}
    (valid : pl.Valid cfg) (p : pl.piece = .Z) :
    ∃ c ∈ pl.applyStep cfg b, 0 < c.1 := by
  obtain ⟨a,j,e,pos,high,low,hole⟩ := Z_witness pl.rot
  have eq : pl.shapeUp = Piece.Z.shapeUp pl.rot := by rw [Placement.shapeUp,p]
  rw [← eq] at high low hole
  obtain ⟨r,h⟩ := survives_in_column (b := b) valid high low hole
  exact ⟨_, h, Nat.add_pos_right _ pos⟩

/-- An S finish always leaves a cell strictly to the left of the last column. -/
theorem S_off_right {cfg : GameConfig} (b : Board) {pl : Placement}
    (valid : pl.Valid cfg) (p : pl.piece = .S) :
    ∃ c ∈ pl.applyStep cfg b, c.1 + 1 < cfg.cols := by
  obtain ⟨a,j,e,k,t,lt,hk,high,low,hole⟩ := S_witness pl.rot
  have eq : pl.shapeUp = Piece.S.shapeUp pl.rot := by rw [Placement.shapeUp,p]
  rw [← eq] at high low hole hk
  obtain ⟨r,h⟩ := survives_in_column (b := b) valid high low hole
  have fit : pl.col + k < cfg.cols := valid _ hk
  refine ⟨_, h, ?_⟩
  change pl.col + a + 1 < cfg.cols
  omega

/-- With a last-piece obstruction, every remaining bag containing that piece
has an empty reverse layer at its next refill. The adversary can save it for last. -/
theorem reserve {targets : Finset Board} {p : Piece} (blocked : onPiece p targets = ∅)
    (bag : Bag) (hp : p ∈ bag) : layer targets bag.card bag = ∅ := by
  suffices ∀ n (b : Bag), b.card = n+1 → p ∈ b → layer targets (n+1) b = ∅ by
    have pos := card_pos.mpr ⟨p,hp⟩
    obtain ⟨n, size⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt pos)
    rw [size]
    exact this n bag size hp
  intro n
  induction n with
  | zero =>
    intro b size mem
    obtain ⟨q, rfl⟩ := card_eq_one.mp size
    obtain rfl := mem_singleton.mp mem
    apply eq_empty_of_forall_notMem
    intro x hx
    rw [layer, dif_pos (singleton_nonempty _), mem_inf'] at hx
    have h := hx p (mem_singleton_self p)
    rw [Bag.draw_singleton_eq_full, layer, if_pos rfl] at h
    obtain ⟨ready, pl, hv, reaches⟩ := (mem_onPiece ..).mp h
    have impossible := (mem_onPiece x p targets).mpr ⟨ready, pl, hv, (mem_filter.mp reaches).1⟩
    simp [blocked] at impossible
  | succ n ih =>
    intro b size mem
    have more : 1 < b.card := by omega
    have other : (b.erase p).Nonempty := by rw [← card_pos, card_erase_of_mem mem]; omega
    obtain ⟨q,hq⟩ := other
    obtain ⟨ne, canDraw⟩ := mem_erase.mp hq
    have next := ih (b.erase q) (by simp [card_erase_of_mem canDraw,size]) (mem_erase.mpr ⟨ne.symm,mem⟩)
    apply eq_empty_of_forall_notMem
    intro x hx
    rw [layer, dif_pos (show b.Nonempty from ⟨p,mem⟩), mem_inf'] at hx
    have h := hx q canDraw
    rw [Bag.draw_eq_erase_of_card_ge_two canDraw more, next] at h
    simp [onPiece] at h

/-- No online play from any full-bag board can force a refill confined to
the leftmost column, even when the target allows arbitrary heights and holes. -/
theorem no_left_wall {targets : Finset Board}
    (wall : ∀ b ∈ targets, ∀ c ∈ b, c.1 = 0) :
    layer targets 7 Bag.full = ∅ := by
  apply reserve (p := .Z) _ Bag.full (Bag.mem_full _)
  apply eq_empty_of_forall_notMem
  intro b hb
  obtain ⟨_,pl,legal,hit⟩ := (mem_onPiece ..).mp hb
  obtain ⟨same,valid⟩ := (Placement.mem_allValidFor ..).mp legal
  obtain ⟨c,hc,positive⟩ := Z_off_left b valid same
  have := wall _ hit c hc
  omega

/-- The mirror family at the rightmost column fails with S reserved. -/
theorem no_right_wall {targets : Finset Board}
    (wall : ∀ b ∈ targets, ∀ c ∈ b, c.1 + 1 = GameConfig.standard.cols) :
    layer targets 7 Bag.full = ∅ := by
  apply reserve (p := .S) _ Bag.full (Bag.mem_full _)
  apply eq_empty_of_forall_notMem
  intro b hb
  obtain ⟨_,pl,legal,hit⟩ := (mem_onPiece ..).mp hb
  obtain ⟨same,valid⟩ := (Placement.mem_allValidFor ..).mp legal
  obtain ⟨c,hc,short⟩ := S_off_right b valid same
  exact (Nat.ne_of_lt short) (wall _ hit c hc)

end Tetris.FirstLossSkewWalls
