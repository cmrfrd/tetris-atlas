import Proofs.Safety.AdversarialRate
import Proofs.Safety.BagBlock

/-!
# A necessary traffic bound across any fixed set of columns

Line clears remove the same number of cells per column. A live board can
absorb only bounded differences in average delivery to opposite sides of
a cut. The bound applies even if moves within each side depend on the full
visible board and bag. It limits how long any proper lane can retain the
same pieces every bag.
-/

namespace Tetris.FirstLossLaneDrift

abbrev standard := GameConfig.standard
abbrev Columns := Finset (Fin 10)

def load (σ : Solver standard) (s : ℕ → Piece) (n : ℕ) (cols : Columns) :=
  ∑ j ∈ cols, ClearRate.colDeliveredAdv σ s j n

/-- Sum the pairwise spread inequality across a cut. Each term on one
side occurs once for every column on the other side. -/
private theorem across (f : Fin 10 → ℕ) (spread : ∀ i j, f i ≤ f j + d) (a b : Columns) :
    b.card * (∑ i ∈ a, f i) ≤ a.card * (∑ j ∈ b, f j) + a.card * b.card * d := by
  have inner (i : Fin 10) := Finset.sum_le_sum (s := b) (fun j _ => spread i j)
  simp only [Finset.sum_const,Finset.sum_add_distrib,smul_eq_mul] at inner
  have outer := Finset.sum_le_sum (s := a) (fun i _ => inner i)
  simpa only [← Finset.mul_sum,Finset.sum_const,smul_eq_mul,Nat.mul_add,Nat.mul_assoc] using outer

/-- This holds at every draw, including within a bag. The tolerance is the
actual spread of column counts one wishes to allow at this instant. -/
theorem cut_spread (σ : Solver standard) (s : ℕ → Piece) (n d : ℕ) (a : Columns)
    (spread : ∀ i j : Fin 10, (adversarialTrace standard σ s GameState.init n).board.colCount i ≤
      (adversarialTrace standard σ s GameState.init n).board.colCount j + d) :
    aᶜ.card * load σ s n a ≤ a.card * load σ s n aᶜ + a.card * aᶜ.card * d ∧
    a.card * load σ s n aᶜ ≤ aᶜ.card * load σ s n a + a.card * aᶜ.card * d := by
  let f (i : Fin 10) := ClearRate.colDeliveredAdv σ s i n
  have same (i j : Fin 10) : f i ≤ f j + d := by
    have hi := ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) i.isLt n
    have hj := ClearRate.colDeliveredAdv_ledger (σ := σ) (s := s) j.isLt n
    dsimp only [f]
    rw [← hi,← hj,Nat.add_right_comm _ _ d]
    exact Nat.add_le_add_right (spread i j) _
  exact ⟨across f same a aᶜ,by simpa only [Nat.mul_comm aᶜ.card a.card] using across f same aᶜ a⟩

def drawLoad (cols : Columns) (move : Placement) := ∑ j ∈ cols, move.colProfile j

/-- Whole-bag load determined by piece identity. The move is otherwise
free to vary with the visible board and the remaining pieces. -/
theorem bag_load (σ : Solver standard) (s : ℕ → Piece) (hs : LegalSequence s) (cols : Columns)
    (perPiece : Piece → ℕ)
    (quota : ∀ n, let g := adversarialTrace standard σ s GameState.init n
      drawLoad cols ({σ g (s n) with piece := s n} : Placement) = perPiece (s n)) (k : ℕ) :
    load σ s (7*k) cols = k * (BagBurst.bag.map perPiece).sum := by
  have one (n : ℕ) : load σ s (n+1) cols = load σ s n cols + perPiece (s n) := by
    simp only [load,ClearRate.colDeliveredAdv_succ,Finset.sum_add_distrib]
    rw [← quota n]
    rfl
  induction k with
  | zero => simp [load,ClearRate.colDeliveredAdv]
  | succ k ih =>
    have partialLoad (r : ℕ) : load σ s (7*k+r) cols = load σ s (7*k) cols +
        ((List.range r).map fun i => perPiece (s (7*k+i))).sum := by
      induction r with
      | zero => simp
      | succ r prev =>
        rw [show 7*k+(r+1) = (7*k+r)+1 by omega,one,prev]
        simp [List.range_succ,Nat.add_assoc]
    have perm := ((isBagOrder_of_legal_block hs k).map perPiece).sum_eq
    simp only [bagBlock,List.map_map,Function.comp_def] at perm
    rw [Nat.mul_succ,partialLoad 7,perm,ih,Nat.succ_mul]

/-- When a fixed group of pieces deposits all four cells inside the cut
and every other piece deposits zero, each bag contributes exactly four times
the group's size. Fitting placements account for the complementary load. -/
theorem dedicated_loads (σ : Solver standard) (s : ℕ → Piece) (hs : LegalSequence s)
    (cols : Columns) (group : Finset Piece)
    (fits : ∀ n, let g := adversarialTrace standard σ s GameState.init n
      ({σ g (s n) with piece := s n} : Placement).Valid standard)
    (dedicated : ∀ n, let g := adversarialTrace standard σ s GameState.init n
      drawLoad cols ({σ g (s n) with piece := s n} : Placement) = if s n ∈ group then 4 else 0) (k : ℕ) :
    load σ s (7*k) cols = k * (4 * group.card) ∧
    load σ s (7*k) colsᶜ = k * (4 * (7-group.card)) := by
  have complement (n : ℕ) : let g := adversarialTrace standard σ s GameState.init n
      drawLoad colsᶜ ({σ g (s n) with piece := s n} : Placement) = if s n ∈ group then 0 else 4 := by
    let g := adversarialTrace standard σ s GameState.init n
    let a : Placement := {σ g (s n) with piece := s n}
    have four := Placement.sum_colProfile (fits n)
    have total := Finset.sum_add_sum_compl cols (fun i : Fin 10 => a.colProfile i)
    rw [Fin.sum_univ_eq_sum_range] at total
    change drawLoad cols a + drawLoad colsᶜ a = _ at total
    have inside := dedicated n
    change drawLoad cols a = _ at inside
    change drawLoad colsᶜ a = _
    change (∑ j ∈ Finset.range 10, a.colProfile j) = 4 at four
    split_ifs at inside ⊢ <;> omega
  have listSum (g : Finset Piece) : (BagBurst.bag.map (fun p => if p ∈ g then 4 else 0)).sum = 4*g.card := by
    have perm : BagBurst.bag.Perm (Finset.univ : Finset Piece).toList :=
      (List.Nodup.subperm (by decide : BagBurst.bag.Nodup) (fun p _ => by simp)).antisymm
        ((Finset.nodup_toList _).subperm (fun p _ => (by decide : ∀ p, p ∈ BagBurst.bag) p))
    rw [(perm.map _).sum_eq,Finset.sum_map_toList]
    simp [Nat.mul_comm]
  constructor
  · rw [bag_load σ s hs cols (fun p => if p ∈ group then 4 else 0) dedicated,listSum]
  · rw [bag_load σ s hs colsᶜ (fun p => if p ∈ group then 0 else 4) complement]
    simpa only [Finset.mem_compl,ite_not,Finset.card_compl,Piece.card_eq_seven] using
      congrArg (k * ·) (listSum groupᶜ)

/-- At an aligned boundary, the load bias in either direction is bounded
by the allowed spread times the number of cross-cut column pairs. -/
theorem quota_bound (σ : Solver standard) (s : ℕ → Piece) (k d : ℕ) (cols : Columns)
    (x y : ℕ) (left : load σ s (7*k) cols = k*x) (right : load σ s (7*k) colsᶜ = k*y)
    (spread : ∀ i j : Fin 10, (adversarialTrace standard σ s GameState.init (7*k)).board.colCount i ≤
      (adversarialTrace standard σ s GameState.init (7*k)).board.colCount j + d) :
    k*(colsᶜ.card*x) ≤ k*(cols.card*y) + cols.card*colsᶜ.card*d ∧
    k*(cols.card*y) ≤ k*(colsᶜ.card*x) + cols.card*colsᶜ.card*d := by
  simpa only [left,right,Nat.mul_left_comm _ k] using cut_spread σ s (7*k) d cols spread

/-- A one-cell boundary spread must already break by the sixth refill
if any proper fixed lane retains exactly the same pieces each bag. Even a
live 20-row board cannot sustain any such split for 106 bags. These are
upper bounds over all widths and all piece groups. -/
theorem permanent_lane_bounds (σ : Solver standard) (s : ℕ → Piece) (hs : LegalSequence s)
    (cols : Columns) (proper : 0 < cols.card ∧ cols.card < 10) (group : Finset Piece)
    (fits : ∀ n, let g := adversarialTrace standard σ s GameState.init n
      ({σ g (s n) with piece := s n} : Placement).Valid standard)
    (dedicated : ∀ n, let g := adversarialTrace standard σ s GameState.init n
      drawLoad cols ({σ g (s n) with piece := s n} : Placement) = if s n ∈ group then 4 else 0) :
    (¬ ∀ i j : Fin 10, (adversarialTrace standard σ s GameState.init (7*6)).board.colCount i ≤
      (adversarialTrace standard σ s GameState.init (7*6)).board.colCount j + 1) ∧
    (adversarialTrace standard σ s GameState.init (7*106)).lost standard := by
  let fitsCut (w g k d : ℕ) :=
    k*((10-w)*(4*g)) ≤ k*(w*(4*(7-g))) + w*(10-w)*d ∧
    k*(w*(4*(7-g))) ≤ k*((10-w)*(4*g)) + w*(10-w)*d
  have necessary (k d : ℕ) (spread : ∀ i j : Fin 10,
      (adversarialTrace standard σ s GameState.init (7*k)).board.colCount i ≤
      (adversarialTrace standard σ s GameState.init (7*k)).board.colCount j + d) :
      fitsCut cols.card group.card k d := by
    obtain ⟨left,right⟩ := dedicated_loads σ s hs cols group fits dedicated k
    simpa only [fitsCut,Finset.card_compl,Fintype.card_fin] using quota_bound σ s k d cols _ _ left right spread
  have finite : ∀ w : Fin 10, ∀ g : Fin 8, 0 < w.val →
      ¬ fitsCut w g 6 1 ∧ ¬ fitsCut w g 106 20 := by dsimp [fitsCut]; decide
  have size := Finset.card_le_univ group
  rw [Piece.card_eq_seven] at size
  obtain ⟨unbalanced,topped⟩ := finite ⟨cols.card,proper.2⟩ ⟨group.card,by omega⟩ proper.1
  refine ⟨fun balance => unbalanced (necessary 6 1 balance),?_⟩
  by_contra live
  apply topped (necessary 106 20 ?_)
  intro i j
  have bound := ClearRate.colCount_le_rows ((GameState.not_lost_iff_forall_row_lt _ _).mp live) i
  change _ ≤ 20 at bound
  omega

/-- In the opening's four-column I/O/S lane the sharper arithmetic is
12 cells inside versus 16 outside per bag. Column spread d can last
at most 3*d bags with that split, even with fully adaptive placements. -/
theorem four_column_limit (σ : Solver standard) (s : ℕ → Piece) (k d : ℕ) (cols : Columns)
    (width : cols.card = 4)
    (left : load σ s (7*k) cols = k*12) (right : load σ s (7*k) colsᶜ = k*16)
    (spread : ∀ i j : Fin 10, (adversarialTrace standard σ s GameState.init (7*k)).board.colCount i ≤
      (adversarialTrace standard σ s GameState.init (7*k)).board.colCount j + d) :
    k ≤ 3*d := by
  have bound := (quota_bound σ s k d cols _ _ left right spread).1
  rw [Finset.card_compl,Fintype.card_fin,width] at bound
  omega

end Tetris.FirstLossLaneDrift
