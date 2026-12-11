import FirstLossOpeningCycle

/-!
# Incompatibility of immediate survival with exact fifth-refill balance

On one live prefix a safe T placement exists. Requiring the three pieces
left in the bag to finish with equal column populations forces a different
T placement that loses immediately. The comparisons use the canonical
hard drop and quantify over every valid rotation and column.
-/

namespace Tetris.FirstLossOpeningConflict

open FirstLossBurial (standard)
open FirstLossOpeningCycle

/-- Remaining deliveries after the four observed pieces of the fifth bag. -/
def residualQuota (j : Fin 10) : ℕ := ![2,1,1,1,1,2,0,0,1,3] j

private theorem planned_quota : ∀ j : Fin 10,
    (fifth 3 .T).colProfile j + (fifth 3 .L).colProfile j + (fifth 3 .J).colProfile j =
      residualQuota j := by decide

private abbrev rightBay (a : Placement) := a.colProfile 8 = 1 ∧ a.colProfile 9 = 3

/-- Columns six and seven have zero residual capacity. Any piece touching
the two columns to their right must fit entirely in that bay. Its contents
are therefore delivered by exactly one tetromino. -/
private theorem bay_piece (p : Piece) (a : Placement)
    (legal : a ∈ Placement.allValidFor standard p)
    (bounded : ∀ j : Fin 10, a.colProfile j ≤ residualQuota j) (enters : 0 < a.colProfile 9) :
    rightBay a := by
  exact (by decide : ∀ p, ∀ a ∈ Placement.allValidFor standard p,
    (∀ j : Fin 10, a.colProfile j ≤ residualQuota j) → 0 < a.colProfile 9 → rightBay a)
    p a legal bounded enters

/-- If L or J filled the right bay, the two pieces left for the first six
columns could not realize their prescribed deliveries. -/
private theorem left_pair : ∀ p ∈ ([Piece.L,.J] : List Piece),
    ∀ t ∈ Placement.allValidFor standard .T, ∀ a ∈ Placement.allValidFor standard p,
      ¬ ∀ j : Fin 6, t.colProfile j + a.colProfile j = residualQuota ⟨j.val,by omega⟩ := by decide

/-- Even allowing the last two placements to adapt to the order, any
completion of this quota forces the same T move. -/
theorem forced_T (t l j : Placement)
    (ht : t ∈ Placement.allValidFor standard .T) (hl : l ∈ Placement.allValidFor standard .L)
    (hj : j ∈ Placement.allValidFor standard .J)
    (quota : ∀ c : Fin 10, t.colProfile c + l.colProfile c + j.colProfile c = residualQuota c) :
    t = fifth 3 .T := by
  have leftZero : ∀ p, ∀ a ∈ Placement.allValidFor standard p, rightBay a →
      ∀ c : Fin 6, a.colProfile c = 0 := by decide
  have rhs : rightBay t := by
    by_contra absent
    have t0 : t.colProfile 9 = 0 := by
      by_contra! positive
      exact absent (bay_piece .T t ht (fun c => by have := quota c; omega) (by omega))
    have total : t.colProfile 9 + l.colProfile 9 + j.colProfile 9 = 3 := quota 9
    by_cases right : 0 < l.colProfile 9
    · have bay := bay_piece .L l hl (fun c => by have := quota c; omega) right
      apply left_pair .J (by decide) t ht j hj
      intro c
      have h := quota ⟨c.val,by omega⟩
      have z := leftZero .L l hl bay c
      change t.colProfile c + l.colProfile c + j.colProfile c = _ at h
      omega
    · have bay := bay_piece .J j hj (fun c => by have := quota c; omega) (by omega)
      apply left_pair .L (by decide) t ht l hl
      intro c
      have h := quota ⟨c.val,by omega⟩
      have z := leftZero .J j hj bay c
      change t.colProfile c + l.colProfile c + j.colProfile c = _ at h
      omega
  exact (by decide : ∀ a ∈ Placement.allValidFor standard .T, rightBay a → a = fifth 3 .T) t ht rhs

/-- At this exact state, restoring equal physical counts after T, L and J
forces the advertised residual quota. This follows by comparing the
common clear deduction on two continuations and summing all ten columns. -/
theorem quota_of_flat (t l j : Placement)
    (ht : t ∈ Placement.allValidFor standard .T) (hl : l ∈ Placement.allValidFor standard .L)
    (hj : j ∈ Placement.allValidFor standard .J)
    (flat : ∀ a b : Fin 10,
      (j.applyStep standard (l.applyStep standard (t.applyStep standard (actual 32)))).colCount a =
      (j.applyStep standard (l.applyStep standard (t.applyStep standard (actual 32)))).colCount b) :
    ∀ c : Fin 10, t.colProfile c + l.colProfile c + j.colProfile c = residualQuota c := by
  let load (c : Fin 10) := t.colProfile c + l.colProfile c + j.colProfile c
  obtain ⟨n,h⟩ := FirstLossBurial.after_count [t,l,j] (actual 32)
  obtain ⟨m,hm⟩ := FirstLossBurial.after_count [fifth 3 .T,fifth 3 .L,fifth 3 .J] (actual 32)
  let a := j.applyStep standard (l.applyStep standard (t.applyStep standard (actual 32)))
  let b := afterFive 3 Board.empty (fun _ => canonicalDeal)
  have eq (c : Fin 10) : a.colCount c + n = (actual 32).colCount c + load c := by
    simpa [a,load,Nat.add_assoc] using h c
  have eq' (c : Fin 10) : b.colCount c + m = (actual 32).colCount c + residualQuota c := by
    rw [← planned_quota]
    simpa only [List.foldl_cons,List.foldl_nil,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
      Nat.add_zero,Nat.add_assoc] using hm c
  have uniform (c : Fin 10) : b.colCount c = b.colCount 0 :=
    (balanced_checkpoints 3 Board.empty (fun _ => canonicalDeal) (fun _ _ => rfl) c 0).2
  have relative (c : Fin 10) : load c + residualQuota 0 = residualQuota c + load 0 := by
    have a1 := eq c
    have a2 := eq 0
    have b1 := eq' c
    have b2 := eq' 0
    have x : a.colCount c = a.colCount 0 := flat c 0
    have y := uniform c
    simp only [Fin.val_zero] at a2 b2
    omega
  have four (p : Piece) (a : Placement) (ha : a ∈ Placement.allValidFor standard p) :
      (∑ c : Fin 10, a.colProfile c) = 4 := by
    rw [Fin.sum_univ_eq_sum_range]
    exact Placement.sum_colProfile ((Placement.mem_allValidFor _ _ _).mp ha).2
  have sumload : (∑ c : Fin 10, load c) = 12 := by
    simp only [load,Finset.sum_add_distrib,four _ _ ht,four _ _ hl,four _ _ hj]
  have sumquota : (∑ c : Fin 10, residualQuota c) = 12 := by decide
  have same := Finset.sum_congr (s₁ := Finset.univ) rfl (fun c _ => relative c)
  simp only [Finset.sum_add_distrib,sumload,sumquota,Finset.sum_const,Finset.card_univ,
    Fintype.card_fin,nsmul_eq_mul] at same
  intro c
  have := relative c
  change load c = residualQuota c
  omega

/-- On the witnessed prefix a fixed placement for each remaining piece
keeps both possible continuations after T alive through the refill. -/
def escape : Piece → Placement
  | .T => ⟨.T,0,1⟩
  | .L => ⟨.L,2,0⟩
  | .J => ⟨.J,2,3⟩
  | p => fifth 3 p

/-- Post-clear board under the three-piece fallback from the live draw-32 board. -/
def repair (w : List Piece) : Board :=
  w.foldl (fun b p => (escape p).applyStep standard b) (actual 32)

private def shown (w : List Piece) : Board := w.foldl (fun b p =>
  b ∪ (escape p).cellsAt (if p = .T then 17 else 18)) (replay 32)

private theorem append_repair (w : List Piece) (p : Piece) (same : repair w = shown w)
    (off : (escape p).dropOffset (shown w) = (if p = .T then 17 else 18))
    (noClear : Board.fullRows standard (shown (w++[p])) = ∅) : repair (w++[p]) = shown (w++[p]) := by
  have step : repair (w++[p]) = (escape p).applyStep standard (repair w) := by simp [repair]
  rw [step,same,Placement.applyStep_eq_clearLines_place]
  have place : (escape p).place (shown w) = shown (w++[p]) := by
    simp only [shown,List.foldl_append,List.foldl_cons,List.foldl_nil]
    change shown w ∪ (escape p).cellsAt ((escape p).dropOffset (shown w)) = _
    rw [off]
    rfl
  rw [place,Board.clearLines_eq_self_of_no_fullRows standard noClear]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem escape_survives :
    (∀ p, (escape p).piece = p ∧ (escape p).Valid standard) ∧
    ∀ w ∈ ([[.T],[.T,.L],[.T,.J],[.T,.L,.J],[.T,.J,.L]] : List (List Piece)),
      ¬ (repair w).isLost standard := by
  have zero : repair [] = shown [] := replay_exact 32 (by decide)
  have t := append_repair [] .T zero (by decide) (by decide)
  have tl := append_repair [.T] .L t (by decide) (by decide)
  have tj := append_repair [.T] .J t (by decide) (by decide)
  have tlj := append_repair [.T,.L] .J tl (by decide) (by decide)
  have tjl := append_repair [.T,.J] .L tj (by decide) (by decide)
  refine ⟨by decide,?_⟩
  intro w hw
  have eq : repair w = shown w := by
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hw
    rcases hw with rfl|rfl|rfl|rfl|rfl
    · exact t
    · exact tl
    · exact tj
    · exact tlj
    · exact tjl
  rw [eq]
  exact (by decide : ∀ v ∈ ([[.T],[.T,.L],[.T,.J],[.T,.L,.J],[.T,.J,.L]] : List (List Piece)),
    ¬ (shown v).isLost standard) w hw

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- On draw 33 there is a safe T placement, but every T placement allowing
completion of the scheduled five-bag quota loses immediately. -/
theorem quota_conflict :
    (∃ a ∈ Placement.allValidFor standard .T, ¬ (a.applyStep standard (actual 32)).isLost standard) ∧
    ∀ t ∈ Placement.allValidFor standard .T, ∀ l ∈ Placement.allValidFor standard .L,
      ∀ j ∈ Placement.allValidFor standard .J,
        (∀ c : Fin 10, t.colProfile c + l.colProfile c + j.colProfile c = residualQuota c) →
        (t.applyStep standard (actual 32)).isLost standard := by
  constructor
  · exact ⟨escape .T,(Placement.mem_allValidFor _ _ _).mpr (escape_survives.1 _),
      escape_survives.2 [.T] (by decide)⟩
  · intro t ht l hl j hj quota
    rw [forced_T t l j ht hl hj quota]
    change (actual 33).isLost standard
    exact canonical_loss_at_33

/-- On the legal T,L,J suffix after draw 32, every set of moves that
restores equal column counts at refill already loses on the T. -/
theorem flat_forces_loss (t l j : Placement)
    (ht : t ∈ Placement.allValidFor standard .T) (hl : l ∈ Placement.allValidFor standard .L)
    (hj : j ∈ Placement.allValidFor standard .J)
    (flat : ∀ a b : Fin 10,
      (j.applyStep standard (l.applyStep standard (t.applyStep standard (actual 32)))).colCount a =
      (j.applyStep standard (l.applyStep standard (t.applyStep standard (actual 32)))).colCount b) :
    (t.applyStep standard (actual 32)).isLost standard :=
  quota_conflict.2 t ht l hl j hj (quota_of_flat t l j ht hl hj flat)

end Tetris.FirstLossOpeningConflict
