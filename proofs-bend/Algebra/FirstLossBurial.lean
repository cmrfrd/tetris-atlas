import Proofs.Safety.AdversarialRate
import Proofs.Invariants.SurfaceCalculus
import Proofs.Safety.BagBlock
import Proofs.Safety.HeadroomIterate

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
within fourteen rows and restores column balance at the second refill.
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

/-- The three local choices can be assembled independently. Counting these
eight envelopes neither identifies boards nor equates their futures. -/
theorem refill_cover (s : ℕ → Piece) (hs : LegalSequence s) :
    ∃ side : Fin 3 → Bool, ∃ clears, Covers (refillEnvelope side) (state s 7).board clears := by
  let ps := history s 7
  have perm := full_history s hs
  have distinct := history_unique s hs 7 (by decide)
  have length (k : Fin 3) : (localWord k ps).length = (pieces k).length := by
    have eqn := (perm.filter (fun p => lane p == k)).length_eq
    exact eqn.trans ((by decide : ∀ k, (localWord k BagBurst.bag).length = (pieces k).length) k)
  choose side bound using fun k => one_side k _ (local_mem k ps distinct) (length k)
  let clears := ClearRate.clearedAdv standard policy s GameState.init 7
  have h := trace_cover s 7
  refine ⟨side,clears,?_⟩
  intro j inside
  let k := owner j
  have mem := (by decide : ∀ i : Fin 10, i.val ∈ columns (owner i)) ⟨j,inside⟩
  have localHeight := ((project ps k j rfl).1.le.trans (bound k j mem))
  have assemble : ceiling (fun _ => side k) j = ceiling side j := by
    dsimp only [k]
    interval_cases j <;> rfl
  rw [assemble] at localHeight
  exact ⟨(h j inside).1.trans localHeight,(h j inside).2.trans (full_intake _ perm ⟨j,inside⟩)⟩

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

private def spriteWidth (a : Placement) := a.shapeUp.sup fun x => x.1 + 1
private def spriteHeight (a : Placement) := a.shapeUp.sup fun x => x.2 + 1

private theorem same_zone : ∀ q p, ∀ i : Fin 4, i.val < spriteWidth (secondPlan q p) →
    zone q ((secondPlan q p).col + i.val) = zone q (secondPlan q p).col := by decide

private def charge (q : Fin 5) (k : Fin 3) (p : Piece) :=
  let a := secondPlan q p
  if zone q a.col = k then spriteHeight a else 0

private theorem plan_charge : ∀ q k, (BagBurst.bag.map (charge q k)).sum ≤ 8 := by decide

private def playPlan (q : Fin 5) (b : Board) (word : List Piece) :=
  word.foldl (fun v p => (secondPlan q p).applyStep standard v) b

/-- The first refill has column height at most six.
More generally, the lane proof adds at most eight to any starting height
over a full second plan. -/
private theorem plan_height (q : Fin 5) (b : Board) (H : ℕ) (start : ∀ x ∈ b, x.2 < H)
    (word : List Piece) : ∀ x ∈ playPlan q b word, x.2 < H + (word.map (charge q (zone q x.1))).sum := by
  induction word using List.reverseRecOn with
  | nil => simpa [playPlan] using start
  | append_singleton word p ih =>
    let a := secondPlan q p
    let k := zone q a.col
    have same (j : ℕ) (lo : a.col ≤ j) (hi : j < a.col + spriteWidth a) : zone q j = k := by
      have width := (by decide : ∀ q p, spriteWidth (secondPlan q p) ≤ 4) q p
      change spriteWidth a ≤ 4 at width
      have h := same_zone q p ⟨j-a.col,by omega⟩ (by change j-a.col < spriteWidth a; omega)
      simpa only [show (secondPlan q p).col + (j-a.col) = j by change a.col + (j-a.col) = j; omega] using h
    intro x hx
    change x ∈ (word ++ [p]).foldl _ b at hx
    rw [List.foldl_append] at hx
    change x ∈ a.applyStep standard (playPlan q b word) at hx
    have widths (c : Coord) (hc : c ∈ a.shapeUp) : c.1 < spriteWidth a :=
      Finset.le_sup (f := fun v : Coord => v.1+1) hc
    have heights (c : Coord) (hc : c ∈ a.shapeUp) : c.2 < spriteHeight a :=
      Finset.le_sup (f := fun v : Coord => v.2+1) hc
    have onLane (z : Coord) (hz : z ∈ playPlan q b word) (lo : a.col ≤ z.1) (hi : z.1 < a.col + spriteWidth a) :
        z.2 < H + (word.map (charge q k)).sum := by
      simpa only [same z.1 lo hi] using ih z hz
    obtain ⟨z,hz,col,down⟩ | ⟨lo,hi,bound⟩ := applyStep_group_bound'
      (H := H + (word.map (charge q k)).sum) (w := spriteWidth a) (h := spriteHeight a)
      widths heights onLane hx
    · have old := ih z hz
      simp only [List.map_append,List.map_cons,List.map_nil,List.sum_append,List.sum_cons,List.sum_nil,col]
      omega
    · have loc := same x.1 lo hi
      have cost : charge q k p = spriteHeight a := by simp [charge,k,a]
      simp only [List.map_append,List.map_cons,List.map_nil,List.sum_append,List.sum_cons,List.sum_nil,loc,cost]
      omega

/-- For every deal, every prefix of the chosen second plan stays within
fourteen rows. The policy can retain its selected plan for the six remaining
reveals. At the second refill that same plan gives balanced column counts. -/
theorem two_bag_headroom (s : ℕ → Piece) (hs : LegalSequence s) (p : Piece) (word tail : List Piece)
    (order : (word ++ tail).Perm BagBurst.bag) :
    let q := selectPlan (state s 7).board p
    let b := playPlan q (state s 7).board word
    ¬ b.isLost standard ∧ ∀ j, b.colHeight j ≤ 14 := by
  let q := selectPlan (state s 7).board p
  let board := (state s 7).board
  let b := playPlan q board word
  have wf := ClearRate.adversarialTrace_board_wf (σ := policy) (s := s) (GameState.init_board_wf standard)
    (fun k => placement_fits (s k)) 7
  have opening := (opening_safe s hs 7 (by decide)).2.2
  have start (x : Coord) (hx : x ∈ board) : x.2 < 6 :=
    (Board.lt_colHeight hx).trans_le (opening ⟨x.1,wf _ hx⟩).2
  have low (x : Coord) (hx : x ∈ b) : x.2 < 14 := by
    let k := zone q x.1
    have bound := plan_height q board 6 start word x hx
    have sum := (order.map (charge q k)).sum_eq
    have cap := plan_charge q k
    rw [List.map_append,List.sum_append] at sum
    change x.2 < 6 + (word.map (charge q k)).sum at bound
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
        ¬ b.isLost standard ∧ ∀ j, b.colHeight j ≤ 14 := by
  refine ⟨online_refill_rule s hs p,?_⟩
  intro word tail order
  simpa only [List.foldl_map,Function.comp_def] using
    two_bag_headroom s hs p (p :: word) tail order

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
