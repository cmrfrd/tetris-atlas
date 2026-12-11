import FirstLossRefillCore

/-!
# Completeness of the refill certificate for universal zero first loss

If any valid solver survives from empty, take the finite family of physical
boards whose full-bag states belong to the canonical safety fixed point.
The safe-step theorem supplies a response after each reveal. Counting down
the actual bag gives membership in the reverse layer at the next refill.
This constructs a mathematical witness for the converse without imposing
a height or hole cap on the policy.
-/

namespace Tetris.FirstLossRefillCompleteness

open Finset FirstLossRefillPreimage FirstLossReverseBag FirstLossRefillCore Experiments.FiveBagReset
private abbrev cfg := GameConfig.standard

/-- All physical in-field boards. The definition states the completeness
result independently of a proposed small pool. -/
def allBoards : Finset Board :=
  (univ : Finset (InFieldBoard cfg)).image Subtype.val

private theorem physical_mem {b : Board} (r : Ready cfg b) : b ∈ allBoards := by
  let v : InFieldBoard cfg := ⟨b,r.1,(Board.not_isLost_iff_forall_row_lt ..).mp r.2.1⟩
  exact mem_image_of_mem (fun t : InFieldBoard cfg => t.val) (mem_univ v)

private noncomputable def family : Finset Board := by
  classical
  exact allBoards.filter fun b => Ready cfg b ∧ GameState.mk b Bag.full ∈ safe cfg

private theorem mem_family {g : GameState} (full : g.bag = Bag.full)
    (ready : Ready cfg g.board) (safeState : g ∈ safe cfg) : g ∈ atRefill family := by
  classical
  obtain ⟨b, bag⟩ := g
  change bag = Bag.full at full
  subst bag
  have mem : b ∈ family := mem_filter.mpr ⟨physical_mem ready,ready,safeState⟩
  exact mem_image.mpr ⟨b,mem_filter.mpr ⟨mem,ready⟩,rfl⟩

private theorem can_refill (n : ℕ) (g : GameState) (size : g.bag.card = n+1)
    (ready : Ready cfg g.board) (safeState : g ∈ safe cfg) : WinningTo (atRefill family) (n+1) g := by
  rw [winningTo_succ_iff]
  refine ⟨safe_not_lost safeState, ?_⟩
  intro p hp
  obtain ⟨pl,hv,safeNext⟩ := (mem_safe_iff_allValidFor.mp safeState).2 p hp
  obtain ⟨same,valid⟩ := (Placement.mem_allValidFor ..).mp hv
  let next := adversarialStep cfg g p pl
  have eq : next.board = pl.applyStep cfg g.board := by
    rw [show next.board = _ from adversarialStep_board cfg g p pl, Placement.eta_of_piece_eq same]
  have nextReady : Ready cfg next.board := by
    refine ⟨eq ▸ Placement.applyStep_wf ready.1 valid,safe_not_lost safeNext,?_⟩
    rw [eq]; exact fullRows_applyStep_eq_empty _ _ cfg.cols_pos
  refine ⟨pl,hv,?_⟩
  cases n with
  | zero =>
    apply mem_family (g := next) _ nextReady safeNext
    apply Bag.card_eq_seven_iff_eq_full next.bag |>.mp
    exact Bag.card_draw_of_singleton hp size
  | succ n =>
    apply can_refill n next _ nextReady safeNext
    change (g.bag.draw p).card = n+1
    rw [Bag.card_draw_of_ge_two hp (by omega),size]
    omega
termination_by n

attribute [local irreducible] allBoards core layer WinningTo

/-- Testing every physical refill board is complete in principle. The
finite pool version gives the same positive guarantee for any subfamily. -/
theorem init_mem_core_iff : (∅ : Board) ∈ core allBoards ↔ TetrisSolvableValid := by
  classical
  constructor
  · intro h
    obtain ⟨s,_,entry,closed⟩ := (mem_core_iff allBoards ∅).mp h
    obtain ⟨σ,valid,zero⟩ := zero_series_of_closed entry
      (fun _ hb => closed (mem_filter.mp hb).1)
    exact ⟨σ,(FirstLossPolicySeries.zero_iff_solves valid one_ne_zero).mp (zero 1 one_ne_zero)⟩
  · intro sol
    have start := tetrisSolvableValid_iff_init_safe.mp sol
    have r : Ready cfg (∅ : Board) := by decide
    apply (mem_core_iff allBoards ∅).mpr
    refine ⟨family, ?_, mem_filter.mpr ⟨physical_mem r,r,start⟩, ?_⟩
    · intro b h
      obtain ⟨inside,ready,_⟩ := mem_filter.mp h
      exact mem_filter.mpr ⟨inside,ready⟩
    · intro b h
      obtain ⟨_,ready,safeState⟩ := mem_filter.mp h
      exact (mem_layer family 7 ⟨b,Bag.full⟩ ready.1 ready.2.2 Bag.full_nonempty).mpr
        (can_refill 6 _ Bag.full_card ready safeState)

/-- For any fixed positive discount, existence of a valid solver with zero
first loss is exactly one membership test in the greatest refill family. -/
theorem zero_iff_core {z : ENNReal} (hz : z ≠ 0) :
    (∃ σ : Solver cfg, ValidSolver cfg σ ∧
      FirstLossMeasure.series FirstLossPolicySeries.width (FirstLossPolicySeries.live σ) z = 0) ↔
      (∅ : Board) ∈ core allBoards := by
  rw [init_mem_core_iff]
  exact ⟨fun ⟨σ,v,h⟩ => ⟨σ,(FirstLossPolicySeries.zero_iff_solves v hz).mp h⟩,
    fun ⟨σ,w⟩ => ⟨σ,w.1,(FirstLossPolicySeries.zero_iff_solves w.1 hz).mpr w⟩⟩

end Tetris.FirstLossRefillCompleteness
