import FirstLossRecurrenceWindow
import FirstLossEnvelopeDrift
import FirstLossStripParity

/-!
# What a finite safe opening tells us about the actual series

Every legal stream under the strip rule first loses on draw 36. Consequently
the full series is the monomial z^36. The true minimum recurrence orders
are 36 by piece and six by bag. A small discounted value can coexist
with certain defeat.

For the balanced construction, renewing the checked one-bag envelope
would give zero at every discount.
-/

namespace Tetris.FirstLossPolicyExamples

open scoped ENNReal
open FirstLossPolicySeries
open FirstLossStrips (policy)

/-- The five-bag strip opening, measured on the infinite legal stream
space with a fresh uniformly distributed draw at each bag slot. -/
theorem strip_window (n : ℕ) (early : n < 35) :
    FirstLossMeasure.taylorCoeff width (live policy) (n+1) = 0 :=
  (zero_window_iff policy 35).mpr FirstLossStrips.legal_stream_thirty_five n early

private abbrev event (n : ℕ) :=
  FirstLossMeasure.cylinders width (n+1) (FirstLossMeasure.firstAt width (live policy) n)

/-- On the true stream space the entire first-loss event is a single
draw time. Every stream belongs to this event with offset 35. -/
theorem strip_event (n : ℕ) : event n = if n = 35 then Set.univ else ∅ := by
  classical
  ext d
  rw [FirstLossMeasure.mem_firstAt]
  have hs := reveal_legal d
  have safe (j : ℕ) (hj : j ≤ 35) := (live_restrict policy d j).mpr
    (FirstLossStrips.legal_stream_thirty_five (reveal d) hs j hj)
  have loss : ¬ live policy 36 ((Finset.range 36).restrict d) := fun alive =>
    (live_restrict policy d 36).mp alive (FirstLossStripParity.loss_on_draw_36 (reveal d) hs)
  by_cases hit : n = 35
  · subst n
    simpa using (show (¬ live policy 36 ((Finset.range 36).restrict d) ∧
      ∀ j < 36, live policy j ((Finset.range j).restrict d)) ↔ True from
        ⟨fun _ => trivial,fun _ => ⟨loss,fun j hj => safe j (by omega)⟩⟩)
  · rw [if_neg hit]
    change _ ↔ False
    refine ⟨?_,False.elim⟩
    rintro ⟨dead,prior⟩
    by_cases early : n < 35
    · exact dead (safe (n+1) (by omega))
    · exact loss (prior 36 (by omega))

/-- Coefficients are indexed by the draw number. -/
theorem strip_coefficient (n : ℕ) :
    FirstLossMeasure.taylorCoeff width (live policy) (n+1) = if n = 35 then 1 else 0 := by
  change (FirstLossMeasure.law width (event n)).toReal = _
  rw [strip_event]
  split_ifs <;> simp

/-- The earlier 47-draw deadline follows from the exact coefficient. -/
theorem strip_tail (n : ℕ) (late : 47 ≤ n) :
    FirstLossMeasure.taylorCoeff width (live policy) (n+1) = 0 := by
  rw [strip_coefficient, if_neg (by omega)]

theorem strip_finite_count_agrees (n : ℕ) :
    FirstLossMeasure.taylorCoeff width (live policy) (n+1) = (FirstLossStrips.probability (n+1) : ℝ) := by
  rw [strip_coefficient,FirstLossStripParity.probability]
  by_cases h : n = 35 <;> simp [h,show n+1 = 36 ↔ n = 35 by omega]

theorem strip_series (z : ℝ≥0∞) : FirstLossMeasure.series width (live policy) z = z^36 := by
  unfold FirstLossMeasure.series
  change (∑' n, FirstLossMeasure.law width (event n) * z^(n+1)) = _
  rw [tsum_eq_single 35]
  · simp [strip_event]
  · intro n other
    simp [strip_event,other]

theorem strip_discount {z : ℝ≥0∞} (positive : z ≠ 0) (_discount : z ≤ 1) :
    0 < FirstLossMeasure.series width (live policy) z ∧ FirstLossMeasure.series width (live policy) z ≤ z^36 := by
  rw [strip_series]
  exact ⟨pos_iff_ne_zero.mpr (pow_ne_zero _ positive),le_rfl⟩

theorem strip_series_one : FirstLossMeasure.series width (live policy) 1 = 1 := by simp [strip_series]

theorem strip_bag_mass (k : ℕ) : bagMass policy k = if k = 5 then 1 else 0 := by
  by_cases hit : k = 5
  · subst k
    simp [bagMass,strip_coefficient]
  · rw [if_neg hit]
    apply Finset.sum_eq_zero
    intro j hj
    have := Finset.mem_range.mp hj
    simp [strip_coefficient,show 7*k+j ≠ 35 by omega]

private theorem strip_loses : ¬ SolvesTetrisValid GameConfig.standard policy := by
  obtain ⟨s,hs,_⟩ := BagCadence.exists_periodic_legal_stream
  exact fun solves => (solves.2 s hs 36) (FirstLossStripParity.loss_on_draw_36 s hs)

/-- Any homogeneous piece recurrence must propagate past at least 35 opening zeros. -/
theorem strip_piece_order {d : ℕ} (w : Fin d → ℝ)
    (step : ∀ n, FirstLossMeasure.taylorCoeff width (live policy) (n+d+1) =
      ∑ j : Fin d, w j * FirstLossMeasure.taylorCoeff width (live policy) (n+j+1)) : 35 < d := by
  by_contra! small
  apply strip_loses (solves_of_recurrence FirstLossStrips.valid_policy d w step ?_)
  intro n hn
  rw [strip_window n (by omega)]
  exact one_div_pos.mpr (by exact_mod_cast FirstLossMeasure.count_pos width (n+1))

theorem strip_bag_order {d : ℕ} (w : Fin d → ℝ)
    (step : ∀ k, bagMass policy (k+d) = ∑ j : Fin d, w j * bagMass policy (k+j)) : 5 < d := by
  by_contra! small
  apply strip_loses (solves_of_bag_recurrence FirstLossStrips.valid_policy d w step ?_)
  intro k hk
  rw [strip_bag_mass,if_neg (by omega)]
  positivity

theorem strip_piece_order_iff (d : ℕ) :
    (∃ w : Fin d → ℝ, (LinearRecurrence.mk d w).IsSolution
      (fun n => FirstLossMeasure.taylorCoeff width (live policy) (n+1))) ↔ 36 ≤ d := by
  constructor
  · rintro ⟨w,step⟩; exact strip_piece_order w step
  · intro large
    refine ⟨fun _ => 0,?_⟩
    intro n
    simp [strip_coefficient,show n+d ≠ 35 by omega]

theorem strip_bag_order_iff (d : ℕ) :
    (∃ w : Fin d → ℝ, (LinearRecurrence.mk d w).IsSolution (bagMass policy)) ↔ 6 ≤ d := by
  constructor
  · rintro ⟨w,step⟩; exact strip_bag_order w step
  · intro large
    refine ⟨fun _ => 0,?_⟩
    intro n
    simp [strip_bag_mass,show n+d ≠ 5 by omega]

/-- The finite-support test at width six has a positive answer. -/
theorem strip_six_iff :
    (∃ w : Fin 6 → ℝ, (LinearRecurrence.mk 6 w).IsSolution (bagMass policy)) ↔ bagMass policy 6 = 0 := by
  simp [strip_bag_order_iff,strip_bag_mass]

/-- Six exact equations suffice for any candidate recurrence on this bag sequence. -/
theorem strip_six_row_test (d : ℕ) (w : Fin d → ℝ) :
    (LinearRecurrence.mk d w).IsSolution (bagMass policy) ↔
      (FirstLossRecurrenceWindow.hankel (bagMass policy) 6 d).mulVec w =
        fun i => bagMass policy (i.val+d) := by
  obtain ⟨u,step⟩ := (strip_bag_order_iff 6).mpr le_rfl
  exact FirstLossRecurrenceWindow.finite_test _ step _ _

/-- The original seven-row test follows by padding the exact recurrence. -/
theorem strip_finite_test (d : ℕ) (w : Fin d → ℝ) :
    (LinearRecurrence.mk d w).IsSolution (bagMass policy) ↔
      (FirstLossRecurrenceWindow.hankel (bagMass policy) 7 d).mulVec w =
        fun i => bagMass policy (i.val+d) := by
  obtain ⟨u,step⟩ := (strip_bag_order_iff 7).mpr (by decide)
  exact FirstLossRecurrenceWindow.finite_test _ step _ _

/-- The endpoint conditions give a sufficient geometric proof of a
vanishing analytic series. Constructing a policy with both conditions
for every refill is the remaining obligation. -/
theorem zero_of_endpoint_renewal {σ : Solver GameConfig.standard} (legal : ValidSolver GameConfig.standard σ)
    (balance : ∀ s, LegalSequence s → ∀ k, FirstLossProfile.Balanced (FirstLossProfile.state σ s (7*k)).board)
    (budget : ∀ s, LegalSequence s → ∀ k (j : Fin 10),
      FirstLossBurial.burden (FirstLossEnvelopeDrift.segment σ s (7*k) 7) j ≤ 16) {z : ℝ≥0∞} (hz : z ≠ 0) :
    FirstLossMeasure.series width (live σ) z = 0 :=
  (zero_iff_solves legal hz).mpr (FirstLossEnvelopeDrift.solves_of_bag_endpoints legal balance budget)

end Tetris.FirstLossPolicyExamples
