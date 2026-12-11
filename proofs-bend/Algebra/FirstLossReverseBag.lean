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

/-- A finite online certificate indexed only by the remaining bag. The terminal
board is in the refill family and each revealed piece leads to its indicated
child. No reachability or uniqueness of the intermediate boards is required. -/
theorem of_subset_policy (targets : Finset Board) (pieces : Bag)
    (position : Bag → Board) (reply : Bag → Piece → Placement)
    (target : position ∅ ∈ targets)
    (diagram : ∀ r ∈ pieces.powerset, Ready cfg (position r) ∧ ∀ p ∈ r,
      (reply r p).piece = p ∧ (reply r p).Valid cfg ∧
        (reply r p).applyStep cfg (position r) = position (r.erase p))
    {bag : Bag} (sub : bag ⊆ pieces) (nonempty : bag.Nonempty) :
    position bag ∈ layer targets bag.card bag := by
  have endReady := (diagram ∅ (mem_powerset.mpr (empty_subset _))).1
  have works (n : ℕ) (r : Bag) (inside : r ⊆ pieces) (size : r.card = n+1) :
      position r ∈ layer targets (n+1) r := by
    induction n generalizing r with
    | zero =>
      obtain ⟨p,rfl⟩ := card_eq_one.mp size
      rw [layer,dif_pos (singleton_nonempty p),mem_inf']
      intro q hq
      have same : q = p := mem_singleton.mp hq
      subst q
      rw [Bag.draw_singleton_eq_full,layer,if_pos rfl]
      obtain ⟨ready, choices⟩ := diagram _ (mem_powerset.mpr inside)
      obtain ⟨piece,valid,eq⟩ := choices p (mem_singleton_self _)
      rw [erase_singleton] at eq
      exact (mem_onPiece _ p _).mpr ⟨ready,reply {p} p,(Placement.mem_allValidFor ..).mpr
        ⟨piece,valid⟩,eq ▸ mem_filter.mpr ⟨target,endReady⟩⟩
    | succ n ih =>
      have more : 1 < r.card := by omega
      rw [layer,dif_pos (card_pos.mp (by omega : 0 < r.card)),mem_inf']
      intro p hp
      rw [Bag.draw_eq_erase_of_card_ge_two hp more]
      obtain ⟨ready,choices⟩ := diagram _ (mem_powerset.mpr inside)
      obtain ⟨piece,valid,eq⟩ := choices p hp
      have next := ih (r.erase p) ((erase_subset ..).trans inside) (by simp [card_erase_of_mem hp,size])
      exact (mem_onPiece _ p _).mpr ⟨ready,reply r p,(Placement.mem_allValidFor ..).mpr
        ⟨piece,valid⟩,eq ▸ next⟩
  obtain ⟨n,size⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt (card_pos.mpr nonempty))
  rw [size]
  exact works n bag sub size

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
