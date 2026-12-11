import FirstLossRefillPreimage
import FirstLossPolicySeries
import Proofs.Experiments.FiveBagReset

/-!
# Exact online refill certificates by reversing a finite target family

After a reveal the player may choose any legal placement. Before the reveal
the board must work for every remaining piece. The finite inverse therefore
unions over placements and intersects over draws in that order. At depth zero
a live target counts only with a full bag.
-/

namespace Tetris.FirstLossReverseBag

open FirstLossRefillPreimage Finset Experiments.FiveBagReset
private abbrev cfg := GameConfig.standard

/-- All boards from which the revealed piece can enter the given target family. -/
def onPiece (p : Piece) (targets : Finset Board) : Finset Board :=
  targets.biUnion fun t => (Placement.allValidFor cfg p).biUnion (predecessors cfg t)

theorem mem_onPiece (b : Board) (p : Piece) (targets : Finset Board) :
    b ∈ onPiece p targets ↔ Ready cfg b ∧
      ∃ pl ∈ Placement.allValidFor cfg p, pl.applyStep cfg b ∈ targets := by
  simp only [onPiece, mem_biUnion]
  constructor
  · rintro ⟨t, ht, pl, hv, hb⟩
    obtain ⟨ready, eq⟩ := (mem_predecessors ((Placement.mem_allValidFor ..).mp hv).2).mp hb
    exact ⟨ready, pl, hv, eq ▸ ht⟩
  · rintro ⟨ready, pl, hv, ht⟩
    exact ⟨_, ht, pl, hv, (mem_predecessors ((Placement.mem_allValidFor ..).mp hv).2).mpr ⟨ready, rfl⟩⟩

/-- The exact reverse layer for a finite target at refill. The empty bag is
unreachable in the game, since its last draw immediately starts a fresh bag. -/
def layer (targets : Finset Board) : ℕ → Bag → Finset Board
  | 0, bag => if bag = Bag.full then targets.filter (Ready cfg) else ∅
  | n+1, bag => if h : bag.Nonempty then
      bag.inf' h (fun p => onPiece p (layer targets n (bag.draw p))) else ∅

/-- The terminal complete states, including the refill and liveness checks. -/
def atRefill (targets : Finset Board) : Finset GameState :=
  (targets.filter (Ready cfg)).image fun b => ⟨b, Bag.full⟩

/-- Membership in a reverse layer is equivalent to the canonical online
finite-horizon game. Its placements cannot use any future draw. -/
theorem mem_layer (targets : Finset Board) (n : ℕ) (g : GameState)
    (wf : Board.WF cfg g.board) (settled : Board.fullRows cfg g.board = ∅)
    (bag : g.bag.Nonempty) :
    g.board ∈ layer targets n g.bag ↔ WinningTo (atRefill targets) n g := by
  induction n generalizing g with
  | zero =>
    obtain ⟨b, rem⟩ := g
    simp only [layer, winningTo_zero_iff, atRefill, mem_image, mem_filter, GameState.mk.injEq]
    by_cases h : rem = Bag.full <;> simp [h, eq_comm (a := Bag.full)]
  | succ n ih =>
    rw [layer, dif_pos bag, Finset.mem_inf', winningTo_succ_iff]
    have after (p : Piece) (pl : Placement) (hv : pl ∈ Placement.allValidFor cfg p) :
        pl.applyStep cfg g.board ∈ layer targets n (g.bag.draw p) ↔
          WinningTo (atRefill targets) n (adversarialStep cfg g p pl) := by
      obtain ⟨same, valid⟩ := (Placement.mem_allValidFor ..).mp hv
      have eq : (adversarialStep cfg g p pl).board = pl.applyStep cfg g.board := by
        rw [adversarialStep_board, Placement.eta_of_piece_eq same]
      rw [← eq]
      apply ih
      · rw [eq]; exact Placement.applyStep_wf wf valid
      · rw [eq]; exact fullRows_applyStep_eq_empty _ _ cfg.cols_pos
      · exact Bag.draw_nonempty _ _
    constructor
    · intro h
      obtain ⟨p, hp⟩ := bag
      refine ⟨((mem_onPiece ..).mp (h p hp)).1.2.1, ?_⟩
      intro q hq
      obtain ⟨_, pl, hv, ht⟩ := (mem_onPiece ..).mp (h q hq)
      exact ⟨pl, hv, (after q pl hv).mp ht⟩
    · rintro ⟨live, win⟩ p hp
      obtain ⟨pl, hv, ht⟩ := win p hp
      exact (mem_onPiece ..).mpr ⟨⟨wf, live, settled⟩, pl, hv, (after p pl hv).mpr ht⟩

attribute [local irreducible] layer

/-- A single reverse inclusion certifies a full adversarial bag for every
live refill board in the source family. -/
theorem bagWinning_iff (source target : Finset Board) :
    BagWinning (atRefill source) (atRefill target) ↔
      source.filter (Ready cfg) ⊆ layer target 7 Bag.full := by
  constructor
  · intro win b hb
    have ready := (mem_filter.mp hb).2
    exact (mem_layer target 7 ⟨b, Bag.full⟩ ready.1 ready.2.2 Bag.full_nonempty).mpr
      (win _ (mem_image_of_mem _ hb))
  · intro inc g hg
    change g ∈ (source.filter (Ready cfg)).image (fun b => GameState.mk b Bag.full) at hg
    obtain ⟨b, hb, rfl⟩ := mem_image.mp hg
    have ready := (mem_filter.mp hb).2
    exact (mem_layer target 7 ⟨b, Bag.full⟩ ready.1 ready.2.2 Bag.full_nonempty).mp (inc hb)

/-- A closed family containing empty yields one valid solver with zero first-loss
series at every positive discount. The inclusion is a finite, decidable premise. -/
theorem zero_series_of_closed {targets : Finset Board}
    (entry : (∅ : Board) ∈ targets)
    (closed : targets.filter (Ready cfg) ⊆ layer targets 7 Bag.full) :
    ∃ σ : Solver cfg, ValidSolver cfg σ ∧ ∀ z : ENNReal, z ≠ 0 →
      FirstLossMeasure.series FirstLossPolicySeries.width (FirstLossPolicySeries.live σ) z = 0 := by
  have init : GameState.init ∈ atRefill targets := by
    apply mem_image.mpr
    exact ⟨∅, mem_filter.mpr ⟨entry, by decide⟩, rfl⟩
  obtain ⟨σ, win⟩ := tetrisSolvableValid_of_selfBagWinning
    ((bagWinning_iff targets targets).mpr closed) ((winningTo_zero_iff ..).mpr init)
  exact ⟨σ, win.1, fun _ hz => (FirstLossPolicySeries.zero_iff_solves win.1 hz).mpr win⟩

end Tetris.FirstLossReverseBag
