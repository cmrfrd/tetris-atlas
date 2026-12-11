import Proofs.Safety.AdversarialRate
import Proofs.Invariants.SurfaceCalculus
import Proofs.Safety.BagBlock

/-!
# Bounding buried holes with a skyline that omits line clears

The envelope accumulates physical cell deliveries and plays each hard drop
on a skyline that ignores every line clear. Actual filled-column counts
differ from deliveries by the common number of clears. Actual heights plus
that same number lie below the envelope. Subtracting gives an upper bound on
real buried holes even when successive clears expose gaps below the surface.

A three-lane opening uses this comparison to bound every first-bag prefix.
Eight upper skylines cover the refill. Each possible eighth reveal admits a
safe plan choice. Holding that plan for the rest of the bag keeps the board
within thirteen rows and restores column balance at the second refill.
One further rearrangement reaches the third refill with column balance
and height at most nineteen. Reusing this same five-plan menu cannot
renew balance a fourth time along this construction.
-/

namespace Tetris.FirstLossBurial

abbrev standard := GameConfig.standard
abbrev Skyline := ℕ → ℕ

def offset (h : Skyline) (a : Placement) : ℕ :=
  a.shapeUp.sup fun cell => h (a.col + cell.1) - cell.2

def roof (h : Skyline) (a : Placement) (j : ℕ) : ℕ :=
  max (h j) ((SurfaceCalculus.cellsInCol a j).sup fun cell => offset h a + cell.2 + 1)

/-- The ceiling translates with cumulative clears, even for a piece whose
lowest cell over an individual high column is above the sprite floor. -/
theorem lifted_offset (b : Board) (clears : ℕ) (h : Skyline) (a : Placement) (valid : a.Valid standard)
    (bound : ∀ j < 10, b.colHeight j + clears ≤ h j) :
    a.dropOffset b + clears ≤ offset h a := by
  have atCell (x : Coord) (hx : x ∈ a.shapeUp) :
      h (a.col+x.1) - x.2 ≤ offset h a := Finset.le_sup (f := fun c : Coord => h (a.col+c.1)-c.2) hx
  obtain ⟨base,hbase,floor⟩ := Piece.shapeUp_row_zero_mem a.piece a.rot
  have baseBound := bound _ (valid base hbase)
  have baseOff := atCell base hbase
  rw [floor,Nat.sub_zero] at baseOff
  obtain ⟨x,hx,attains⟩ := Finset.exists_mem_eq_sup a.shapeUp a.shapeUp_nonempty
    (fun x => b.colHeight (a.col+x.1) - x.2)
  change a.dropOffset b = _ at attains
  have bx := bound _ (valid x hx)
  have ox := atCell x hx
  omega

theorem lifted_step (b : Board) (clears : ℕ) (h : Skyline) (a : Placement) (valid : a.Valid standard)
    (bound : ∀ j < 10, b.colHeight j + clears ≤ h j) (j : ℕ) (inside : j < 10) :
    (a.applyStep standard b).colHeight j +
      (clears + Board.linesCleared standard (a.place b)) ≤ roof h a j := by
  have falls := @HoleDebt.clearLines_colHeight_add_le standard (a.place b) j inside
  change (a.applyStep standard b).colHeight j + Board.linesCleared standard (a.place b) ≤ _ at falls
  have offsetBound := lifted_offset b clears h a valid bound
  have upper := bound j inside
  have fresh : (a.place b).colHeight j + clears ≤ roof h a j := by
    rw [SurfaceCalculus.colHeight_place_eq, ← max_add_add_right]
    refine max_le (upper.trans (le_max_left _ _)) ?_
    by_cases active : (SurfaceCalculus.cellsInCol a j).Nonempty
    · obtain ⟨x,hx,attains⟩ := Finset.exists_mem_eq_sup _ active (fun x => a.dropOffset b + x.2 + 1)
      rw [attains]
      calc
        a.dropOffset b + x.2 + 1 + clears ≤ offset h a + x.2 + 1 := by omega
        _ ≤ (SurfaceCalculus.cellsInCol a j).sup (fun c => offset h a + c.2 + 1) :=
          Finset.le_sup (f := fun c : Coord => offset h a + c.2 + 1) hx
        _ ≤ roof h a j := le_max_right _ _
    · rw [Finset.not_nonempty_iff_eq_empty.mp active,Finset.sup_empty,Nat.bot_eq_zero,Nat.zero_add]
      exact (Nat.le_add_left clears (b.colHeight j)).trans (upper.trans (le_max_left _ _))
  omega

structure Envelope where
  height : Skyline
  delivered : Skyline

def Envelope.step (e : Envelope) (a : Placement) : Envelope :=
  ⟨roof e.height a,fun j => e.delivered j + a.colProfile j⟩

def Covers (e : Envelope) (b : Board) (clears : ℕ) : Prop :=
  ∀ j < 10, b.colHeight j + clears ≤ e.height j ∧ b.colCount j + clears = e.delivered j

theorem covers_step {e : Envelope} {b : Board} {clears : ℕ} (covers : Covers e b clears)
    (a : Placement) (valid : a.Valid standard) :
    Covers (e.step a) (a.applyStep standard b) (clears + Board.linesCleared standard (a.place b)) := by
  intro j hj
  refine ⟨lifted_step b clears e.height a valid (fun k hk => (covers k hk).1) j hj,?_⟩
  change _ = e.delivered j + a.colProfile j
  have := (covers j hj).2
  have := applyStep_colCount standard b a hj
  omega

def Envelope.gaps (e : Envelope) (j : ℕ) := e.height j - e.delivered j

theorem holes_le {e : Envelope} {b : Board} {clears : ℕ} (covers : Covers e b clears) (j : ℕ) (hj : j < 10) :
    b.colHoles j ≤ e.gaps j := by
  obtain ⟨height,count⟩ := covers j hj
  have := ClearRate.colHeight_eq_colCount_add_colHoles b j
  unfold Envelope.gaps
  omega

/-! ## An online opening with balanced counts and bounded holes -/

/-- Columns 0–2 receive L/J, 3–5 receive Z/T, and 6–9 receive I/O/S.
One placement per visible piece suffices for every interleaving. -/
def placement (p : Piece) : Placement :=
  let (r, c) : Rotation × ℕ := match p with
    | .L => (1, 0) | .J => (3, 1)
    | .Z => (1, 3) | .T => (1, 4)
    | .I => (0, 6) | .O => (0, 6) | .S => (1, 8)
  ⟨p, r, c⟩

theorem placement_fits : ∀ p, (placement p).Valid standard := by decide

def policy : Solver standard := fun _ p => placement p

theorem valid_policy : ValidSolver standard policy := fun _ p _ => ⟨rfl, placement_fits p⟩

def lane : Piece → Fin 3
  | .L | .J => 0
  | .Z | .T => 1
  | _ => 2

def owner (j : ℕ) : Fin 3 := if j < 3 then 0 else if j < 6 then 1 else 2

private theorem footprint_lane : ∀ p, ∀ x ∈ (placement p).shapeUp, owner ((placement p).col+x.1) = lane p := by
  decide

/-- Read newest first so that extending a played prefix is one list constructor. -/
def envelope : List Piece → Envelope
  | [] => ⟨fun _ => 0, fun _ => 0⟩
  | p :: ps => (envelope ps).step (placement p)

def localWord (k : Fin 3) (ps : List Piece) := ps.filter (fun p => lane p == k)

/-- Line clears couple the physical lanes. In the bounding skyline, each
column reads only the history in its own lane. -/
theorem project (ps : List Piece) (k : Fin 3) (j : ℕ) (hj : owner j = k) :
    (envelope ps).height j = (envelope (localWord k ps)).height j ∧
    (envelope ps).delivered j = (envelope (localWord k ps)).delivered j := by
  induction ps generalizing j with
  | nil => exact ⟨rfl,rfl⟩
  | cons p ps ih =>
    let a := placement p
    obtain ⟨height,count⟩ := ih j hj
    by_cases here : lane p = k
    · have same : offset (envelope ps).height a = offset (envelope (localWord k ps)).height a := by
        apply Finset.sup_congr rfl
        intro x hx
        rw [(ih _ ((footprint_lane p x hx).trans here)).1]
      simp only [localWord,List.filter_cons,beq_iff_eq.mpr here,if_true]
      change max _ ((SurfaceCalculus.cellsInCol a j).sup _) = max _ ((SurfaceCalculus.cellsInCol a j).sup _) ∧
        (envelope ps).delivered j + a.colProfile j = _ + a.colProfile j
      exact ⟨by change roof _ a j = roof _ a j; unfold roof; rw [height,same]; rfl,congrArg (· + a.colProfile j) count⟩
    · have empty : SurfaceCalculus.cellsInCol a j = ∅ := by
        apply Finset.eq_empty_iff_forall_notMem.mpr
        intro x hx
        obtain ⟨mem,col⟩ := Finset.mem_filter.mp hx
        exact here ((footprint_lane p x mem).symm.trans ((congrArg owner col).trans hj))
      have skip : localWord k (p :: ps) = localWord k ps := by simp [localWord,here]
      rw [skip]
      change roof _ a j = _ ∧ (envelope ps).delivered j + (SurfaceCalculus.cellsInCol a j).card = _
      simp [roof,empty,height,count]

def pieces (k : Fin 3) : List Piece := ![[.L,.J],[.Z,.T],[.I,.O,.S]] k

def columns (k : Fin 3) : List ℕ := ![[0,1,2],[3,4,5],[6,7,8,9]] k

/-- All prefixes drawable without replacement from this small lane. -/
private def draws : ℕ → List Piece → List (List Piece)
  | 0, _ => [[]]
  | n+1, bag => [] :: bag.flatMap fun p => (draws n (bag.erase p)).map (p :: ·)

private theorem mem_draws (ps bag : List Piece) (n : ℕ) (hn : ps.Nodup)
    (subset : ps ⊆ bag) (length : ps.length ≤ n) : ps ∈ draws n bag := by
  induction n generalizing ps bag with
  | zero => obtain rfl : ps = [] := List.length_eq_zero_iff.mp (by omega); simp [draws]
  | succ n ih =>
    cases ps with
    | nil => simp [draws]
    | cons p ps =>
      obtain ⟨absent,distinct⟩ := List.nodup_cons.mp hn
      refine List.mem_cons.mpr (Or.inr (List.mem_flatMap.mpr ⟨p,subset List.mem_cons_self,?_⟩))
      refine List.mem_map.mpr ⟨ps,ih ps (bag.erase p) distinct ?_ (by simpa using length),rfl⟩
      intro q hq
      have different : q ≠ p := fun eq => absent (eq ▸ hq)
      rw [List.mem_erase_of_ne different]
      exact subset (List.mem_cons_of_mem _ hq)

def prefixes (k : Fin 3) := draws (pieces k).length (pieces k)

private theorem local_mem (k : Fin 3) (ps : List Piece) (hn : ps.Nodup) :
    localWord k ps ∈ prefixes k := by
  have subset : localWord k ps ⊆ pieces k := by
    intro p hp
    exact (by decide : ∀ p k, lane p = k → p ∈ pieces k) p k (beq_iff_eq.mp (List.mem_filter.mp hp).2)
  exact mem_draws _ _ _ (hn.filter _) subset (((hn.filter _).subperm subset).length_le)

def laneBudget (k : Fin 3) : ℕ := ![1,3,8] k

set_option maxHeartbeats 2000000 in
private theorem local_certificate : ∀ k : Fin 3, ∀ ps ∈ prefixes k,
    ((columns k).map (envelope ps).gaps).sum ≤ laneBudget k ∧
    ∀ j ∈ columns k, (envelope ps).gaps j ≤ 3 ∧ (envelope ps).height j ≤ 6 := by decide

private theorem gap_eq (ps : List Piece) (k : Fin 3) (j : ℕ) (hj : j ∈ columns k) :
    (envelope ps).gaps j = (envelope (localWord k ps)).gaps j := by
  have inLane : ∀ k : Fin 3, ∀ j ∈ columns k, owner j = k := by decide
  obtain ⟨h,c⟩ := project ps k j (inLane k j hj)
  simp only [Envelope.gaps,h,c]

theorem prefix_bounds (ps : List Piece) (hn : ps.Nodup) :
    (∑ j ∈ Finset.range 10, (envelope ps).gaps j) ≤ 12 ∧
    ∀ j : Fin 10, (envelope ps).gaps j ≤ 3 ∧ (envelope ps).height j ≤ 6 := by
  have localBound (k : Fin 3) := local_certificate k _ (local_mem k ps hn)
  constructor
  · have sums (k : Fin 3) : ((columns k).map (envelope ps).gaps).sum ≤ laneBudget k := by
      rw [List.map_congr_left (fun j hj => gap_eq ps k j hj)]
      exact (localBound k).1
    have l := sums 0
    have m := sums 1
    have r := sums 2
    change _ + (_ + (_ + 0)) ≤ 1 at l
    change _ + (_ + (_ + 0)) ≤ 3 at m
    change _ + (_ + (_ + (_ + 0))) ≤ 8 at r
    simp only [Finset.sum_range_succ, Finset.sum_range_zero]
    omega
  · intro j
    have mem : ∀ j : Fin 10, j.val ∈ columns (owner j) := by decide
    obtain ⟨g,h⟩ := (localBound (owner j)).2 j (mem j)
    rw [gap_eq ps _ j (mem j), (project ps (owner j) j rfl).1]
    exact ⟨g,h⟩

/-! ## The checked opening on the standard adversarial trace -/

abbrev state (s : ℕ → Piece) (n : ℕ) := adversarialTrace standard policy s GameState.init n

def history (s : ℕ → Piece) (n : ℕ) := ((List.range n).map s).reverse

private theorem history_succ (s : ℕ → Piece) (n : ℕ) :
    history s (n+1) = s n :: history s n := by simp [history,List.range_succ]

private theorem history_unique (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) (hn : n ≤ 7) :
    (history s n).Nodup := by
  apply List.nodup_reverse.mpr
  refine List.Nodup.map_on ?_ List.nodup_range
  intro i hi j hj eq
  rw [List.mem_range] at hi hj
  by_contra ne
  exact legal_from_full_distinct hs (by omega) (by omega) ne eq

/-- The cover holds for every sequence, even beyond the first bag. The
bound at a particular horizon comes from its permitted piece histories. -/
theorem trace_cover (s : ℕ → Piece) (n : ℕ) :
    Covers (envelope (history s n)) (state s n).board (ClearRate.clearedAdv standard policy s GameState.init n) := by
  induction n with
  | zero =>
    intro j _
    change (∅ : Board).colHeight j + 0 ≤ 0 ∧ (∅ : Board).colCount j + 0 = 0
    simp
  | succ n ih =>
    rw [history_succ]
    exact covers_step ih _ (placement_fits (s n))

private theorem sum_delivered (ps : List Piece) (j : ℕ) :
    (envelope ps).delivered j = (ps.map fun p => (placement p).colProfile j).sum := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    simp [envelope,Envelope.step,ih,Nat.add_comm]

private theorem full_history (s : ℕ → Piece) (hs : LegalSequence s) :
    (history s 7).Perm BagBurst.bag := by
  apply (List.reverse_perm ((List.range 7).map s)).trans
  simpa [bagBlock] using (isBagOrder_of_legal_block hs 0 : (bagBlock s 0).Perm BagBurst.bag)

/-- Each of the two lighter columns receives two cells; the other eight receive three. -/
def intake (j : ℕ) : ℕ := if j = 1 ∨ j = 3 then 2 else 3

private theorem full_intake (ps : List Piece) (order : ps.Perm BagBurst.bag) (j : Fin 10) :
    (envelope ps).delivered j = intake j := by
  rw [sum_delivered,(order.map _).sum_eq]
  exact (by decide : ∀ k : Fin 10, (BagBurst.bag.map fun p => (placement p).colProfile k).sum = intake k) j

/-- Every legal first bag delivers the same footprint, with the same clear
deduction in every column. The settled boundary is therefore balanced. -/
theorem boundary_balance (s : ℕ → Piece) (hs : LegalSequence s) (i j : Fin 10) :
    (state s 7).board.colCount i ≤ (state s 7).board.colCount j + 1 := by
  have h := trace_cover s 7
  have eqn (k : Fin 10) := (h k k.isLt).2.trans (full_intake _ (full_history s hs) k)
  have hi := eqn i
  have hj := eqn j
  unfold intake at hi hj
  split_ifs at hi hj <;> omega

/-- Every prefix, including the empty board and the cleared seventh
afterboard, lies at height at most six, with at most twelve holes in total
and three in any column. Thus the joint burden is at most fifteen. -/
theorem opening_safe (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) (hn : n ≤ 7) :
    ¬ (state s n).lost standard ∧ (state s n).board.holes standard ≤ 12 ∧
    ∀ j : Fin 10, (state s n).board.colHoles j ≤ 3 ∧ (state s n).board.colHeight j ≤ 6 := by
  let b := (state s n).board
  let clears := ClearRate.clearedAdv standard policy s GameState.init n
  have h := trace_cover s n
  obtain ⟨total,each⟩ := prefix_bounds _ (history_unique s hs n hn)
  have column (j : Fin 10) : b.colHoles j ≤ 3 ∧ b.colHeight j ≤ 6 :=
    ⟨(holes_le h j j.isLt).trans (each j).1,
      (Nat.le_add_right (b.colHeight j) clears).trans ((h j j.isLt).1.trans (each j).2)⟩
  refine ⟨?_,(Finset.sum_le_sum (fun j hj => holes_le h j (Finset.mem_range.mp hj))).trans total,column⟩
  have wf : b.WF standard := ClearRate.adversarialTrace_board_wf (σ := policy) (s := s) (GameState.init_board_wf standard)
    (fun k => placement_fits (s k)) n
  rintro ⟨⟨j,r⟩,mem,tooHigh⟩
  have inside := wf _ mem
  have height : b.colHeight j ≤ 6 := (column ⟨j,inside⟩).2
  have below : r < b.colHeight j := Board.lt_colHeight mem
  change 20 ≤ r at tooHigh
  omega

/-! ## Eight upper skylines at the first refill -/

/-- Each bit selects one local upper skyline. The last lane has four possible
exact skylines, of which two are dominated componentwise. -/
private def ceiling (side : Fin 3 → Bool) (j : ℕ) : ℕ :=
  match j with
  | 0 => if side 0 then 4 else 3
  | 1 => 2
  | 2 => if side 0 then 3 else 4
  | 3 => if side 1 then 3 else 2
  | 4 => 4
  | 5 => if side 1 then 3 else 5
  | 6 | 7 => if side 2 then 6 else 3
  | 8 => if side 2 then 4 else 6
  | 9 => if side 2 then 4 else 5
  | _ => 0

def refillEnvelope (side : Fin 3 → Bool) : Envelope := ⟨ceiling side,intake⟩

private theorem one_side : ∀ k : Fin 3, ∀ ps ∈ prefixes k, ps.length = (pieces k).length →
    ∃ b : Bool, ∀ j ∈ columns k, (envelope ps).height j ≤ ceiling (fun _ => b) j := by decide

/-- Every order of the opening bag is bounded by one of eight lane skylines. -/
theorem order_cover (ps : List Piece) (perm : ps.Perm BagBurst.bag) :
    ∃ side, ∀ j : Fin 10, (envelope ps).height j ≤ (refillEnvelope side).height j := by
  have length (k : Fin 3) : (localWord k ps).length = (pieces k).length := by
    have eqn := (perm.filter (fun p => lane p == k)).length_eq
    exact eqn.trans ((by decide : ∀ k, (localWord k BagBurst.bag).length = (pieces k).length) k)
  choose side bound using fun k => one_side k _ (local_mem k ps (perm.nodup_iff.mpr (by decide))) (length k)
  refine ⟨side,?_⟩
  intro j
  let k := owner j
  have mem := (by decide : ∀ i : Fin 10, i.val ∈ columns (owner i)) j
  have localHeight := (project ps k j rfl).1.le.trans (bound k j mem)
  have assemble : ceiling (fun _ => side k) j = ceiling side j := by
    dsimp only [k]
    fin_cases j <;> rfl
  exact localHeight.trans assemble.le

/-- The three local choices can be assembled independently. Counting these
eight envelopes neither identifies boards nor equates their futures. -/
theorem refill_cover (s : ℕ → Piece) (hs : LegalSequence s) :
    ∃ side : Fin 3 → Bool, ∃ clears, Covers (refillEnvelope side) (state s 7).board clears := by
  let ps := history s 7
  have perm := full_history s hs
  obtain ⟨side,height⟩ := order_cover ps perm
  let clears := ClearRate.clearedAdv standard policy s GameState.init 7
  have h := trace_cover s 7
  refine ⟨side,clears,?_⟩
  intro j inside
  exact ⟨(h j inside).1.trans (height ⟨j,inside⟩),(h j inside).2.trans (full_intake _ perm ⟨j,inside⟩)⟩

/-- Carry an envelope forward through any chronological continuation. The
clear counter remains a single shared offset at each step. -/
theorem covers_continuation {e : Envelope} {b : Board} {clears : ℕ}
    (covers : Covers e b clears) (moves : List Placement) (fits : ∀ a ∈ moves, a.Valid standard) :
    ∃ extra, Covers (moves.foldl Envelope.step e)
      (moves.foldl (fun board a => a.applyStep standard board) b) (clears + extra) := by
  induction moves generalizing e b clears with
  | nil => exact ⟨0,by simpa using covers⟩
  | cons a rest ih =>
    obtain ⟨extra,tail⟩ := ih (covers_step covers a (fits a List.mem_cons_self))
      (fun z hz => fits z (List.mem_cons_of_mem _ hz))
    exact ⟨_,by simpa only [List.foldl_cons,Nat.add_assoc] using tail⟩

/-- To bound holes after a continuation uniformly over all first-bag deals,
it suffices to bound its envelope gap on eight inputs. The moves need only
fit the board; the bound therefore applies to every branch of an online rule. -/
theorem continuation_holes (s : ℕ → Piece) (hs : LegalSequence s) (moves : List Placement)
    (fits : ∀ a ∈ moves, a.Valid standard) (j : Fin 10) (limit : ℕ)
    (bound : ∀ side, (moves.foldl Envelope.step (refillEnvelope side)).gaps j ≤ limit) :
    (moves.foldl (fun b a => a.applyStep standard b) (state s 7).board).colHoles j ≤ limit := by
  obtain ⟨side,clears,h⟩ := refill_cover s hs
  obtain ⟨extra,tail⟩ := covers_continuation h moves fits
  exact (holes_le tail j j.isLt).trans (bound side)

/-- A vertical I can always be deposited flush in any physical column. Its
four-cell rise matches its four-cell intake, so even the conservative
envelope gains no holes. This handles the tall piece at a bag handoff. -/
theorem upright_I_gap (e : Envelope) (c : Fin 10) (j : ℕ) :
    (e.step (⟨.I,1,c⟩ : Placement)).gaps j = e.gaps j := by
  let a : Placement := ⟨.I,1,c⟩
  have along : ∀ x ∈ Piece.I.shapeUp 1, x.1 = 0 ∧ x.2 ≤ 3 := by decide
  have base : (0,0) ∈ Piece.I.shapeUp 1 := by decide
  have tip : (0,3) ∈ Piece.I.shapeUp 1 := by decide
  have off : offset e.height a = e.height c := by
    apply le_antisymm
    · apply Finset.sup_le
      intro x hx
      change e.height (c.val+x.1) - x.2 ≤ e.height c
      rw [(along x hx).1,Nat.add_zero]
      exact Nat.sub_le _ _
    · simpa [a] using (Finset.le_sup (s := a.shapeUp) (f := fun x : Coord => e.height (c.val+x.1)-x.2) base)
  by_cases eq : j = c.val
  · subst j
    have full : SurfaceCalculus.cellsInCol a c = a.shapeUp := by
      apply Finset.filter_true_of_mem
      intro x hx
      change c.val+x.1 = c.val
      rw [(along x hx).1,Nat.add_zero]
    have roofAt : roof e.height a c = e.height c + 4 := by
      unfold roof
      rw [full,off]
      apply le_antisymm
      · refine max_le (by omega) (Finset.sup_le ?_)
        intro x hx
        have := (along x hx).2
        omega
      · refine le_trans ?_ (le_max_right _ _)
        exact (show e.height c + 3 + 1 = e.height c + 4 by omega).ge.trans
          (Finset.le_sup (s := a.shapeUp) (f := fun x : Coord => e.height c + x.2 + 1) tip)
    change roof e.height a c - (e.delivered c + (SurfaceCalculus.cellsInCol a c).card) = _
    rw [roofAt,full,a.shapeUp_card]
    exact Nat.add_sub_add_right _ _ _
  · have empty : SurfaceCalculus.cellsInCol a j = ∅ := by
      apply Finset.eq_empty_iff_forall_notMem.mpr
      intro x hx
      obtain ⟨mem,col⟩ := Finset.mem_filter.mp hx
      change c.val+x.1 = j at col
      exact eq (by simpa [(along x mem).1] using col.symm)
    change max _ ((SurfaceCalculus.cellsInCol a j).sup _) - (e.delivered j + (SurfaceCalculus.cellsInCol a j).card) = _
    simp [empty,Envelope.gaps]

/-- Every new cell is at or above its old column surface. Distinct cells
landing in one column occupy distinct row indices, so height rises by at
least the delivered population even on an abstract input skyline. -/
theorem roof_ge_intake (h : Skyline) (a : Placement) (j : ℕ) :
    h j + a.colProfile j ≤ roof h a j := by
  let cells := SurfaceCalculus.cellsInCol a j
  change h j + cells.card ≤ _
  by_cases active : cells.Nonempty
  · let f (x : Coord) := offset h a + x.2 + 1
    have base (x : Coord) (hx : x ∈ cells) : h j + 1 ≤ f x := by
      obtain ⟨mem,col⟩ := Finset.mem_filter.mp hx
      have cut : h (a.col+x.1) - x.2 ≤ offset h a :=
        Finset.le_sup (f := fun v : Coord => h (a.col+v.1) - v.2) mem
      change a.col+x.1 = j at col
      dsimp only [f]
      rw [col] at cut
      omega
    have inj : Set.InjOn f cells := by
      intro x hx y hy eq
      have ax : a.col+x.1 = j := (Finset.mem_filter.mp hx).2
      have ay : a.col+y.1 = j := (Finset.mem_filter.mp hy).2
      dsimp only [f] at eq
      exact Prod.ext (by omega) (by omega)
    exact (ClearRate.sup_ge_add_card active inj base).trans (le_max_right _ _)
  · rw [Finset.not_nonempty_iff_eq_empty.mp active,Finset.card_empty,Nat.add_zero]
    exact le_max_left _ _

theorem gap_mono (e : Envelope) (a : Placement) (j : ℕ) :
    e.gaps j ≤ (e.step a).gaps j := by
  have rise := roof_ge_intake e.height a j
  change e.height j - e.delivered j ≤ roof e.height a j - (e.delivered j + a.colProfile j)
  omega

/-- Any infinite path with an absolute cap on the envelope gaps eventually
buries no further cells in this column. The threshold depends on the path.
The finite sum version below obtains one threshold for all ten columns. -/
private theorem bounded_mono_stable (f : ℕ → ℕ) (mono : Monotone f) {cap : ℕ}
    (bounded : ∀ n, f n ≤ cap) : ∃ N, ∀ n ≥ N, f n = f N := by
  classical
  let attained := (Finset.range (cap+1)).filter (fun k => ∃ n, f n = k)
  have zero : f 0 ∈ attained := Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by have := bounded 0; omega),0,rfl⟩
  let maximum := attained.max' ⟨_,zero⟩
  obtain ⟨N,hN⟩ := (Finset.mem_filter.mp (Finset.max'_mem attained ⟨_,zero⟩)).2
  refine ⟨N,fun n hn => le_antisymm ?_ (mono hn)⟩
  rw [hN]
  exact Finset.le_max' attained _ (Finset.mem_filter.mpr
    ⟨Finset.mem_range.mpr (by have := bounded n; omega),n,rfl⟩)

/-- A bounded clear-free gap certificate forces an eventually exact
height increment in every column on every further move. Apply this to
any infinite branch of a proposed renewal proof. Actual clears can release
buried holes; this obstruction applies to the envelope which omits them. -/
theorem eventually_no_burial (e : ℕ → Envelope) (a : ℕ → Placement)
    (step : ∀ n, e (n+1) = (e n).step (a n))
    (consistent : ∀ n (j : Fin 10), (e n).delivered j ≤ (e n).height j) {cap : ℕ}
    (bounded : ∀ n, (∑ j : Fin 10, (e n).gaps j) ≤ cap) :
    ∃ N, ∀ n ≥ N, ∀ j : Fin 10, (e (n+1)).height j = (e n).height j + (a n).colProfile j := by
  let g (n : ℕ) (j : Fin 10) := (e n).gaps j
  have one (n : ℕ) (j : Fin 10) : g n j ≤ g (n+1) j := by
    change _ ≤ (e (n+1)).gaps j
    rw [step n]
    exact gap_mono _ _ _
  have mono : Monotone (fun n => ∑ j : Fin 10, g n j) :=
    monotone_nat_of_le_succ (fun n => Finset.sum_le_sum fun j _ => one n j)
  obtain ⟨N,stationary⟩ := bounded_mono_stable _ mono bounded
  refine ⟨N,fun n hn j => ?_⟩
  have same : g n j = g (n+1) j := by
    by_contra diff
    have strict := Finset.sum_lt_sum (s := (Finset.univ : Finset (Fin 10)))
      (fun z _ => one n z) ⟨j,Finset.mem_univ _,lt_of_le_of_ne (one n j) diff⟩
    have eq := (stationary n hn).trans (stationary (n+1) (by omega)).symm
    exact (ne_of_lt strict) eq
  have before := consistent n j
  have after := consistent (n+1) j
  have count : (e (n+1)).delivered j = (e n).delivered j + (a n).colProfile j := by rw [step]; rfl
  change (e n).height j - (e n).delivered j = (e (n+1)).height j - (e (n+1)).delivered j at same
  omega

/-! ## The first draw after the refill -/

/-- Four rearrangements of the opening lanes and a fifth plan for an upright
I in a light column. Each plan keeps the two-bag cell totals within one. -/
private def secondPlan (q : Fin 5) (p : Piece) : Placement :=
  if q = 4 then
    let (r,c) : Rotation × ℕ := match p with
      | .I => (1,3) | .O => (0,0) | .T => (0,4) | .S => (0,6)
      | .Z => (1,1) | .L => (0,7) | .J => (0,4)
    ⟨p,r,c⟩
  else
    let starts : Fin 5 → Fin 3 → ℕ := ![![7,0,3],![4,7,0],![7,4,0],![3,0,6],![0,3,6]]
    let a := placement p
    {a with col := a.col - (![0,3,6] (lane p)) + starts q (lane p)}

private theorem second_fits : ∀ q p, (secondPlan q p).piece = p ∧ (secondPlan q p).Valid standard := by decide

def burden (e : Envelope) (j : Fin 10) :=
  (∑ i ∈ Finset.range 10, e.gaps i) + e.gaps j

/-- Five candidate plans suffice on each of the eight covers. The successful
choice may depend on the cover and current draw, never the unseen order. -/
private theorem eighth_certificate : ∀ a b c : Bool, ∀ p : Piece, ∃ q : Fin 5,
    ∀ j : Fin 10, burden ((refillEnvelope ![a,b,c]).step (secondPlan q p)) j ≤ 16 ∧
      ((refillEnvelope ![a,b,c]).step (secondPlan q p)).height j ≤ 10 := by
  decide

private theorem completion_band : ∀ q : Fin 5, ∀ j : Fin 10,
    let cells := intake j + (BagBurst.bag.map fun p => (secondPlan q p).colProfile j).sum
    5 ≤ cells ∧ cells ≤ 6 := by decide

private theorem after_count (moves : List Placement) (b : Board) : ∃ clears, ∀ j : Fin 10,
    (moves.foldl (fun v a => a.applyStep standard v) b).colCount j + clears =
      b.colCount j + (moves.map fun a => a.colProfile j).sum := by
  induction moves generalizing b with
  | nil => exact ⟨0,fun _ => rfl⟩
  | cons a rest ih =>
    obtain ⟨lines,tail⟩ := ih (a.applyStep standard b)
    refine ⟨Board.linesCleared standard (a.place b) + lines,?_⟩
    intro j
    have first := applyStep_colCount standard b a j.isLt
    have later := tail j
    simp only [List.foldl_cons,List.map_cons,List.sum_cons]
    omega

/-- A legal plan that respects the next geometric guard and admits balanced
completion for every ordering of the other six pieces. -/
def AdmitsContinuation (b : Board) (p : Piece) (plan : Piece → Placement) : Prop :=
  (∀ t, (plan t).piece = t ∧ (plan t).Valid standard) ∧
  (let after := (plan p).applyStep standard b
   ¬ after.isLost standard ∧ ∀ j : Fin 10,
     after.holes standard + after.colHoles j ≤ 16 ∧ after.colHeight j ≤ 10) ∧
  ∀ rest : List Piece, (p :: rest).Perm BagBurst.bag →
    let after := ((p :: rest).map plan).foldl (fun v a => a.applyStep standard v) b
    ∀ i j : Fin 10, after.colCount i ≤ after.colCount j + 1

/-- An executable guard on a candidate's next afterboard. Every candidate
has its complete second-bag quota checked independently by `completion_band`. -/
def nextOK (b : Board) (p : Piece) (q : Fin 5) : Prop :=
  let after := (secondPlan q p).applyStep standard b
  ∀ j : Fin 10, after.holes standard + after.colHoles j ≤ 16 ∧ after.colHeight j ≤ 10

instance (b : Board) (p : Piece) (q : Fin 5) : Decidable (nextOK b p q) := by
  unfold nextOK
  infer_instance

/-- Pick the first passing plan using only the settled board and current
piece. The existence theorem at the refill makes the fallback unreachable
there. Each candidate gives moves for the whole bag by piece identity. -/
private def firstPassing (b : Board) (p : Piece) : Fin 5 :=
  ((List.finRange 5).find? fun q => decide (nextOK b p q)).getD 0

private theorem firstPassing_ok (b : Board) (p : Piece) (existsPlan : ∃ q, nextOK b p q) :
    nextOK b p (firstPassing b p) := by
  obtain ⟨good,h⟩ := existsPlan
  unfold firstPassing
  cases found : (List.finRange 5).find? (fun q => decide (nextOK b p q)) with
  | none =>
    have excluded := List.find?_eq_none.mp found good (List.mem_finRange good)
    simp [h] at excluded
  | some q =>
    change nextOK b p q
    exact of_decide_eq_true (show decide (nextOK b p q) = true from List.find?_some (p := fun k => decide (nextOK b p k)) found)

/-- The bag has just refilled, so after playing p the remaining six
distinct pieces are precisely the possible adversarial replies. -/
def repliesOK (b : Board) (p : Piece) (q : Fin 5) : Prop :=
  nextOK b p q ∧ ∀ t : Piece, t ≠ p → nextOK ((secondPlan q p).applyStep standard b) t q

instance (b : Board) (p : Piece) (q : Fin 5) : Decidable (repliesOK b p q) := by
  unfold repliesOK
  infer_instance

/-- Prefer a plan that handles every possible next reveal. If this finite
menu has no such plan, retain the guaranteed current-draw guard. -/
def selectPlan (b : Board) (p : Piece) : Fin 5 :=
  ((List.finRange 5).find? fun q => decide (repliesOK b p q)).getD (firstPassing b p)

private theorem selectPlan_ok (b : Board) (p : Piece) (existsPlan : ∃ q, nextOK b p q) :
    nextOK b p (selectPlan b p) := by
  unfold selectPlan
  cases found : (List.finRange 5).find? (fun k => decide (repliesOK b p k)) with
  | none => exact firstPassing_ok b p existsPlan
  | some q =>
    have good := List.find?_some (p := fun k => decide (repliesOK b p k)) found
    exact (of_decide_eq_true good).1

theorem selectPlan_replies (b : Board) (p : Piece) (existsPlan : ∃ q, repliesOK b p q) :
    repliesOK b p (selectPlan b p) := by
  obtain ⟨good,h⟩ := existsPlan
  unfold selectPlan
  cases found : (List.finRange 5).find? (fun k => decide (repliesOK b p k)) with
  | none =>
    have excluded := List.find?_eq_none.mp found good (List.mem_finRange good)
    simp [h] at excluded
  | some q => exact of_decide_eq_true (List.find?_some (p := fun k => decide (repliesOK b p k)) found)

/-- The verified response is an explicit function of the visible board
and current piece. Every endpoint of every first deal satisfies the
precondition; the function does not inspect which deal reached that board. -/
theorem online_refill_rule (s : ℕ → Piece) (hs : LegalSequence s) (p : Piece) :
    AdmitsContinuation (state s 7).board p (secondPlan (selectPlan (state s 7).board p)) := by
  let board := (state s 7).board
  obtain ⟨side,clears,h⟩ := refill_cover s hs
  have same : (![side 0,side 1,side 2] : Fin 3 → Bool) = side := by funext k; fin_cases k <;> rfl
  obtain ⟨winner,win⟩ := eighth_certificate (side 0) (side 1) (side 2) p
  rw [same] at win
  have works : nextOK board p winner := by
    let a := secondPlan winner p
    let e := (refillEnvelope side).step a
    have after := covers_step h a (second_fits winner p).2
    have total : (a.applyStep standard board).holes standard ≤ ∑ i ∈ Finset.range 10, e.gaps i :=
      Finset.sum_le_sum fun i hi => holes_le after i (Finset.mem_range.mp hi)
    intro j
    exact ⟨(Nat.add_le_add total (holes_le after j j.isLt)).trans (win j).1,
      (Nat.le_add_right _ _).trans ((after j j.isLt).1.trans (win j).2)⟩
  let q := selectPlan board p
  change AdmitsContinuation board p (secondPlan q)
  have ok := selectPlan_ok board p ⟨winner,works⟩
  refine ⟨second_fits q,⟨?_,ok⟩,?_⟩
  · let b := (secondPlan q p).applyStep standard board
    have wf := Placement.applyStep_wf (ClearRate.adversarialTrace_board_wf (σ := policy) (s := s)
      (GameState.init_board_wf standard) (fun i => placement_fits (s i)) 7) (second_fits q p).2
    rintro ⟨⟨j,r⟩,mem,loss⟩
    have height : b.colHeight j ≤ 10 := (ok ⟨j,wf _ mem⟩).2
    have below : r < b.colHeight j := Board.lt_colHeight mem
    change 20 ≤ r at loss
    omega
  · intro rest order
    dsimp only
    obtain ⟨extra,finished⟩ := after_count ((p :: rest).map (secondPlan q)) board
    intro i j
    simp only [List.map_map,Function.comp_def] at finished
    have balance (z : Fin 10) := completion_band q z
    have low := (balance j).1
    have high := (balance i).2
    have x := finished i
    have y := finished j
    rw [(order.map _).sum_eq] at x y
    have start (z : Fin 10) : board.colCount z + clears = intake z := (h z z.isLt).2
    have := start i
    have := start j
    omega

theorem eighth_draw (s : ℕ → Piece) (hs : LegalSequence s) (p : Piece) :
    ∃ plan, AdmitsContinuation (state s 7).board p plan := ⟨_,online_refill_rule s hs p⟩

/-- At the first refill the bag is full and 28 cells have been delivered.
Clears subtract ten at a time. Together these visible facts distinguish
the handoff from every earlier reveal. -/
def handoff (g : GameState) := g.bag.card = 7 ∧ g.board.count % 10 = 8

instance (g : GameState) : Decidable (handoff g) := by unfold handoff; infer_instance

def openingPolicy : Solver standard := fun g p =>
  if handoff g then secondPlan (selectPlan g.board p) p else placement p

theorem openingPolicy_valid : ValidSolver standard openingPolicy := by
  intro g p _
  unfold openingPolicy
  split_ifs
  · exact second_fits _ _
  · exact ⟨rfl,placement_fits _⟩

private theorem handoff_at (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) (hn : n ≤ 7) :
    handoff (state s n) ↔ n = 7 := by
  have clock := ClearRate.adversarialTrace_count_mod_ten (σ := policy) (s := s)
    (GameState.init_board_wf standard) (fun k => placement_fits (s k)) n
  simp only [GameState.init_board_count,Nat.zero_add] at clock
  change (state s n).board.count % 10 = _ at clock
  have bag : (state s n).bag.card = 7 - n % 7 := by
    rw [state,adversarialTrace_bag]
    exact BagCadence.bagAt_card hs n
  rw [handoff,clock,bag]
  omega

private theorem before_refill (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) (hn : n ≤ 7) :
    adversarialTrace standard openingPolicy s GameState.init n = state s n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [adversarialTrace_succ,ih (by omega)]
    have earlier : ¬ handoff (state s n) := fun h => by
      have := (handoff_at s hs n (by omega)).mp h
      omega
    simp only [openingPolicy,if_neg earlier]
    rfl

/-- A single stationary solver realizes all eight guarded moves from the
empty board, simultaneously on every legal sequence. No external draw
counter, saved plan, or first-bag history enters its interface. -/
theorem eight_draw_trace (s : ℕ → Piece) (hs : LegalSequence s) (n : ℕ) (hn : n ≤ 8) :
    let b := (adversarialTrace standard openingPolicy s GameState.init n).board
    ¬ b.isLost standard ∧ ∀ j : Fin 10, b.holes standard + b.colHoles j ≤ 16 ∧ b.colHeight j ≤ 10 := by
  by_cases early : n ≤ 7
  · rw [before_refill s hs n early]
    obtain ⟨live,total,cols⟩ := opening_safe s hs n early
    refine ⟨live,fun j => ?_⟩
    obtain ⟨gap,height⟩ := cols j
    exact ⟨by omega,by omega⟩
  · obtain rfl : n = 8 := by omega
    rw [show 8 = 7+1 by decide,adversarialTrace_succ,before_refill s hs 7 (by decide)]
    have now := (handoff_at s hs 7 (by decide)).mpr rfl
    let q := selectPlan (state s 7).board (s 7)
    simp only [openingPolicy,if_pos now,adversarialStep_board]
    rw [Placement.eta_of_piece_eq (second_fits q (s 7)).1]
    exact (online_refill_rule s hs (s 7)).2.1

/-! ## Completing the second bag with headroom -/

/-- The first four plans permute disjoint lanes. The upright-I plan
reserves col 3 and separates cols 0–2 from cols 4–9. -/
private def zone (q : Fin 5) (j : ℕ) : Fin 3 :=
  let cuts : Fin 5 → ℕ × ℕ := ![(3,7),(4,7),(4,7),(3,6),(3,4)]
  if j < (cuts q).1 then 0 else if j < (cuts q).2 then 1 else 2

private def zonePieces (q : Fin 5) (k : Fin 3) :=
  BagBurst.bag.filter fun p => zone q (secondPlan q p).col == k

/-- The true landing computation stays local on the clear-free skyline.
One lane's projected word has at most four distinct pieces. -/
private def skyWord (q : Fin 5) : List Piece → Skyline
  | [] => fun _ => 0
  | p :: rest => fun j => roof (skyWord q rest) (secondPlan q p) j

private def phaseWord (q : Fin 5) (k : Fin 3) (ps : List Piece) :=
  ps.filter (fun p => zone q (secondPlan q p).col == k)

private theorem in_plan_lane : ∀ q p, ∀ x ∈ (secondPlan q p).shapeUp,
    zone q ((secondPlan q p).col+x.1) = zone q (secondPlan q p).col := by decide

private theorem sky_projects (q : Fin 5) (ps : List Piece) (k : Fin 3) (j : ℕ) (hj : zone q j = k) :
    skyWord q ps j = skyWord q (phaseWord q k ps) j := by
  induction ps generalizing j with
  | nil => rfl
  | cons p ps ih =>
    let a := secondPlan q p
    by_cases here : zone q a.col = k
    · have off : offset (skyWord q ps) a = offset (skyWord q (phaseWord q k ps)) a := by
        apply Finset.sup_congr rfl
        intro x hx
        rw [ih _ ((in_plan_lane q p x hx).trans here)]
      have cons : phaseWord q k (p::ps) = p :: phaseWord q k ps := by
        change zone q (secondPlan q p).col = k at here
        simp [phaseWord,here]
      rw [cons]
      change roof _ a j = roof _ a j
      unfold roof
      rw [ih j hj,off]
    · have empty : SurfaceCalculus.cellsInCol a j = ∅ := by
        apply Finset.eq_empty_iff_forall_notMem.mpr
        intro x hx
        obtain ⟨mem,col⟩ := Finset.mem_filter.mp hx
        exact here ((in_plan_lane q p x mem).symm.trans ((congrArg (zone q) col).trans hj))
      have skip : phaseWord q k (p::ps) = phaseWord q k ps := by
        change zone q (secondPlan q p).col ≠ k at here
        simp [phaseWord,here]
      rw [skip]
      change roof _ a j = _
      simp [roof,empty,ih j hj]

/-- From a level skyline the four lane permutations rise at most six
rows. With the vertical I the wider right lane can rise seven. -/
private def rise (q : Fin 5) := if q = 4 then 7 else 6

private theorem laneRise : ∀ q k, ∀ ps ∈ draws (zonePieces q k).length (zonePieces q k),
    ∀ j : Fin 10, skyWord q ps j ≤ rise q := by decide

private theorem bounded_sky (q : Fin 5) (ps : List Piece) (distinct : ps.Nodup) (j : Fin 10) :
    skyWord q ps j ≤ rise q := by
  let k := zone q j
  let xs := phaseWord q k ps
  have subset : xs ⊆ zonePieces q k := by
    intro p hp
    exact List.mem_filter.mpr ⟨(by decide : ∀ p, p ∈ BagBurst.bag) p,(List.mem_filter.mp hp).2⟩
  have nd : xs.Nodup := distinct.filter _
  have present := mem_draws xs _ _ nd subset (nd.subperm subset).length_le
  exact (sky_projects q ps k j rfl).le.trans (laneRise q k xs present j)

private def playPlan (q : Fin 5) (b : Board) (word : List Piece) :=
  word.foldl (fun v p => (secondPlan q p).applyStep standard v) b

/-- Moving every input height up H moves the landing up by at most H.
This one-sided form remains valid for truncated subtraction at the floor. -/
private theorem roof_shift (h : Skyline) (H : ℕ) (a : Placement) (j : ℕ) :
    roof (fun i => H + h i) a j ≤ H + roof h a j := by
  have off : offset (fun i => H + h i) a ≤ H + offset h a := by
    apply Finset.sup_le
    intro x hx
    have base := Finset.le_sup (s := a.shapeUp) (f := fun c : Coord => h (a.col+c.1) - c.2) hx
    change h (a.col+x.1) - x.2 ≤ offset h a at base
    dsimp only
    omega
  apply max_le
  · exact Nat.add_le_add_left (le_max_left _ _) H
  · apply Finset.sup_le
    intro x hx
    have atCell := Finset.le_sup (s := SurfaceCalculus.cellsInCol a j) (f := fun c : Coord => offset h a + c.2 + 1) hx
    have target : offset h a+x.2+1 ≤ roof h a j := atCell.trans (le_max_right _ _)
    omega

private theorem height_from_sky (q : Fin 5) (b : Board) (H : ℕ) (start : ∀ j < 10, b.colHeight j ≤ H)
    (word : List Piece) (j : ℕ) (hj : j < 10) :
    (playPlan q b word).colHeight j ≤ H + skyWord q word.reverse j := by
  induction word using List.reverseRecOn generalizing j with
  | nil => simpa [playPlan,skyWord] using start j hj
  | append_singleton word p ih =>
    let a := secondPlan q p
    let base := playPlan q b word
    have bound := lifted_step base 0 (fun i => H + skyWord q word.reverse i) a (second_fits q p).2
      (fun i hi => by simpa using ih i hi) j hj
    have shifted := roof_shift (skyWord q word.reverse) H a j
    simp only [playPlan,List.foldl_append,List.foldl_cons,List.foldl_nil,List.reverse_append,
      List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,skyWord]
    exact ((Nat.le_add_right _ _).trans bound).trans shifted

private theorem headroom (q : Fin 5) (b : Board) (H : ℕ) (start : ∀ j < 10, b.colHeight j ≤ H)
    (word tail : List Piece) (order : (word ++ tail).Perm BagBurst.bag) (j : Fin 10) :
    (playPlan q b word).colHeight j ≤ H + rise q := by
  have distinct := (order.nodup_iff.mpr (by decide : BagBurst.bag.Nodup)).of_append_left
  exact (height_from_sky q b H start word j j.isLt).trans
    (Nat.add_le_add_left (bounded_sky q word.reverse (List.nodup_reverse.mpr distinct) j) H)

private theorem plan_wf (b : Board) (hb : b.WF standard) (q : Fin 5) (word : List Piece) :
    (playPlan q b word).WF standard := by
  exact List.foldlRecOn (motive := Board.WF standard) word
    (fun v p => (secondPlan q p).applyStep standard v) hb
    (fun _ hv p _ => Placement.applyStep_wf hv (second_fits q p).2)

/-- For every deal, every prefix of the chosen second plan stays within
thirteen rows. The policy can retain its selected plan for the six remaining
reveals. At the second refill that same plan gives balanced column counts. -/
theorem two_bag_headroom (s : ℕ → Piece) (hs : LegalSequence s) (p : Piece) (word tail : List Piece)
    (order : (word ++ tail).Perm BagBurst.bag) :
    let q := selectPlan (state s 7).board p
    let b := playPlan q (state s 7).board word
    ¬ b.isLost standard ∧ ∀ j, b.colHeight j ≤ 13 := by
  let q := selectPlan (state s 7).board p
  let board := (state s 7).board
  let b := playPlan q board word
  have wf := ClearRate.adversarialTrace_board_wf (σ := policy) (s := s) (GameState.init_board_wf standard)
    (fun k => placement_fits (s k)) 7
  have opening := (opening_safe s hs 7 (by decide)).2.2
  have start (j : ℕ) (hj : j < 10) : board.colHeight j ≤ 6 := (opening ⟨j,hj⟩).2
  have resultWF : b.WF standard := plan_wf board wf q word
  have low (x : Coord) (hx : x ∈ b) : x.2 < 13 := by
    have top := headroom q board 6 start word tail order ⟨x.1,resultWF _ hx⟩
    have below : x.2 < b.colHeight x.1 := Board.lt_colHeight hx
    change b.colHeight x.1 ≤ 6 + rise q at top
    have cap : rise q ≤ 7 := (by decide : ∀ q, rise q ≤ 7) q
    omega
  refine ⟨?_,fun j => Board.colHeight_le_of_forall_lt low j⟩
  exact (Board.not_isLost_iff_forall_row_lt _ _).mpr fun x hx => (low x hx).trans_le (by decide)

/-- Policy quantifiers for the entire second bag. Choose once from the
visible refill board and revealed piece. The same mapping then works for
every legal unseen suffix and every prefix of that suffix. -/
theorem second_bag_policy (s : ℕ → Piece) (hs : LegalSequence s) (p : Piece) :
    let plan := secondPlan (selectPlan (state s 7).board p)
    AdmitsContinuation (state s 7).board p plan ∧
      ∀ word tail : List Piece, (p :: (word ++ tail)).Perm BagBurst.bag →
        let b := ((p :: word).map plan).foldl (fun v a => a.applyStep standard v) (state s 7).board
        ¬ b.isLost standard ∧ ∀ j, b.colHeight j ≤ 13 := by
  refine ⟨online_refill_rule s hs p,?_⟩
  intro word tail order
  simpa only [List.foldl_map,Function.comp_def] using
    two_bag_headroom s hs p (p :: word) tail order

/-! ## The third refill -/

/-- Two rearrangements of the opening lanes suffice. The layout in bag
three depends only on the remembered plan of bag two. -/
private def thirdPhase (q : Fin 5) : Fin 5 := if q = 1 then 3 else 1

private theorem third_quota : ∀ q : Fin 5, ∀ j : Fin 10,
    let a := (BagBurst.bag.map fun p => (secondPlan q p).colProfile j).sum
    let b := (BagBurst.bag.map fun p => (secondPlan (thirdPhase q) p).colProfile j).sum
    8 ≤ intake j + a + b ∧ intake j + a + b ≤ 9 := by decide

private theorem plan_ledger (q : Fin 5) (b : Board) (word : List Piece) (order : word.Perm BagBurst.bag) :
    ∃ clears, ∀ j : Fin 10, (playPlan q b word).colCount j + clears =
      b.colCount j + (BagBurst.bag.map fun p => (secondPlan q p).colProfile j).sum := by
  obtain ⟨c,h⟩ := after_count (word.map (secondPlan q)) b
  refine ⟨c,fun j => ?_⟩
  have counts := h j
  simp only [List.map_map,Function.comp_def,List.foldl_map] at counts
  rw [(order.map _).sum_eq] at counts
  exact counts

/-- The third plan is fixed before any third-bag draw. Every legal prefix
stays within nineteen rows in the actual clear-before-loss model; the full
bag restores the one-cell boundary balance. No restriction on either order
is used to choose the plan. -/
theorem three_bag_policy (s : ℕ → Piece) (hs : LegalSequence s) (p : Piece) (rest : List Piece)
    (secondOrder : (p::rest).Perm BagBurst.bag) :
    let q := selectPlan (state s 7).board p
    let base := playPlan q (state s 7).board (p::rest)
    let r := thirdPhase q
    (∀ word tail : List Piece, (word ++ tail).Perm BagBurst.bag →
      let b := playPlan r base word
      ¬ b.isLost standard ∧ ∀ j, b.colHeight j ≤ 19) ∧
    (∀ word : List Piece, word.Perm BagBurst.bag → ∀ i j : Fin 10,
      (playPlan r base word).colCount i ≤ (playPlan r base word).colCount j + 1) := by
  let q := selectPlan (state s 7).board p
  let board := (state s 7).board
  let base := playPlan q board (p::rest)
  let r := thirdPhase q
  have opening := (opening_safe s hs 7 (by decide)).2.2
  have start (j : ℕ) (hj : j < 10) : board.colHeight j ≤ 6 := (opening ⟨j,hj⟩).2
  have toBase (j : ℕ) (hj : j < 10) : base.colHeight j ≤ 13 := by
    have bound := headroom q board 6 start (p::rest) [] (by simpa using secondOrder) ⟨j,hj⟩
    change base.colHeight j ≤ 6 + rise q at bound
    have cap := (by decide : ∀ q, rise q ≤ 7) q
    omega
  have wf := ClearRate.adversarialTrace_board_wf (σ := policy) (s := s) (GameState.init_board_wf standard)
    (fun i => placement_fits (s i)) 7
  constructor
  · intro word tail order
    let b := playPlan r base word
    have valid : b.WF standard := plan_wf _ (plan_wf board wf q _) r word
    have low (x : Coord) (hx : x ∈ b) : x.2 < 19 := by
      have top := headroom r base 13 toBase word tail order ⟨x.1,valid _ hx⟩
      have below : x.2 < b.colHeight x.1 := Board.lt_colHeight hx
      change b.colHeight x.1 ≤ 13 + rise r at top
      have cap : rise r = 6 := (by decide : ∀ q, rise (thirdPhase q) = 6) q
      omega
    exact ⟨(Board.not_isLost_iff_forall_row_lt _ _).mpr fun x hx => (low x hx).trans_le (by decide),
      fun j => Board.colHeight_le_of_forall_lt low j⟩
  · intro word order i j
    obtain ⟨side,first,h⟩ := refill_cover s hs
    obtain ⟨second,mid⟩ := plan_ledger q board (p::rest) secondOrder
    obtain ⟨third,last⟩ := plan_ledger r base word order
    have ledger (z : Fin 10) : (playPlan r base word).colCount z + (first+second+third) =
        intake z + (BagBurst.bag.map fun t => (secondPlan q t).colProfile z).sum +
          (BagBurst.bag.map fun t => (secondPlan r t).colProfile z).sum := by
      have one : board.colCount z + first = intake z := (h z z.isLt).2
      have two := mid z
      change base.colCount z + second = _ at two
      have three := last z
      omega
    have hi := (third_quota q i).2
    have lo := (third_quota q j).1
    have x := ledger i
    have y := ledger j
    dsimp only [r,base,board,q] at x y hi lo ⊢
    omega

/-- Across the concrete three-bag construction, reusing any of the same
five plans for bag four breaks balance. These comparisons depend only on
delivered cells. Every cleared row subtracts equally from every column. -/
theorem fourth_requires_new_plan (s : ℕ → Piece) (hs : LegalSequence s) (q t : Fin 5)
    (w₂ w₃ w₄ : List Piece) (o₂ : w₂.Perm BagBurst.bag) (o₃ : w₃.Perm BagBurst.bag)
    (o₄ : w₄.Perm BagBurst.bag) :
    let b₂ := playPlan q (state s 7).board w₂
    let b₃ := playPlan (thirdPhase q) b₂ w₃
    let b₄ := playPlan t b₃ w₄
    ∃ i j : Fin 10, b₄.colCount j + 2 ≤ b₄.colCount i := by
  let b₁ := (state s 7).board
  let b₂ := playPlan q b₁ w₂
  let b₃ := playPlan (thirdPhase q) b₂ w₃
  let b₄ := playPlan t b₃ w₄
  let amount (phase : Fin 5) (j : Fin 10) := (BagBurst.bag.map fun p => (secondPlan phase p).colProfile j).sum
  let total (q t : Fin 5) (i : Fin 10) := intake i + amount q i + amount (thirdPhase q) i + amount t i
  have table : ∀ q t : Fin 5, ∃ i j : Fin 10, total q t j + 2 ≤ total q t i := by
    dsimp only [total,amount]
    decide
  obtain ⟨i,j,diff⟩ := table q t
  obtain ⟨_,l₁,h₁⟩ := refill_cover s hs
  obtain ⟨l₂,h₂⟩ := plan_ledger q b₁ w₂ o₂
  obtain ⟨l₃,h₃⟩ := plan_ledger (thirdPhase q) b₂ w₃ o₃
  obtain ⟨l₄,h₄⟩ := plan_ledger t b₃ w₄ o₄
  have ledger (z : Fin 10) : b₄.colCount z + (l₁+l₂+l₃+l₄) = total q t z := by
    have one : b₁.colCount z + l₁ = intake z := (h₁ z z.isLt).2
    have two : b₂.colCount z + l₂ = b₁.colCount z + amount q z := h₂ z
    have three : b₃.colCount z + l₃ = b₂.colCount z + amount (thirdPhase q) z := h₃ z
    have four : b₄.colCount z + l₄ = b₃.colCount z + amount t z := h₄ z
    dsimp only [total]
    omega
  refine ⟨i,j,?_⟩
  change b₄.colCount j + 2 ≤ b₄.colCount i
  have := ledger i
  have := ledger j
  omega

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
/-- Two canonical O-first bags witness why checking only the current guard
can discard headroom unnecessarily. After O then I in the second bag the
first passing plan has burden 18. A single other plan protects against
all six possible second draws, and the selector finds one. -/
theorem ninth_draw_repair :
    let board : Board := BagBurst.bag.foldl (fun b p => (placement p).applyStep standard b) ∅
    let q := firstPassing board .O
    let after := playPlan q board [.O,.I]
    after.holes standard = 15 ∧ after.colHoles 5 = 3 ∧ repliesOK board .O (selectPlan board .O) := by
  dsimp only
  refine ⟨by decide,by decide,selectPlan_replies _ _ ⟨3,by decide⟩⟩

end Tetris.FirstLossBurial
