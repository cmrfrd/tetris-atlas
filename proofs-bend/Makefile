.PHONY: verify-roof-charged-correction verify-roof-charged-digits verify-roof-charged-join verify-roof-subtree verify-roof-structural-capacity verify-roof-correction-population verify-roof-correction-root verify-roof-prepared-masks verify-roof-relaxed-leaf verify-roof-relaxed-join verify-roof-bins verify-roof-canonical verify-roof-receipt verify-roof-direct bootstrap check test proof-index proof-index-test guide version verdict overnight-return diagnostic-return fair-return profile-return-lanes codec-snapshot codec-hole-free codec-memo codec-arithmetic codec-modular codec-mass codec-packed codec-image codec-wide codec-factored codec-row-sweep codec-row-sweep-wide codec-reachability codec-cap-gap codec-height-count codec-cap-prefix codec-cap-family-bench codec-cap-mixed-bench codec-cap-one-hole codec-roof-survey codec-roof-count

# Check the larger core proof entries in the first waves.
ENTRIES = Proofs/Choice.bend Examples/ALL.bend PROOF.bend Proofs/StrategyVerification.bend Proofs/Linear.bend Proofs/ReturnSearchVerification.bend Proofs/Process.bend Proofs/Value.bend Proofs/Markov.bend \
          Proofs/CodecCatalog.bend Proofs/CodecHoleFree.bend Proofs/CodecResidual.bend Proofs/CodecArithmetic.bend Proofs/CodecModular.bend Proofs/CodecMass.bend Proofs/CodecPacked.bend Proofs/CodecImageCheck.bend Proofs/CodecWide.bend Proofs/CodecFactored.bend Proofs/CodecConvolution.bend Proofs/CodecFactorOrder.bend Proofs/CodecCap.bend Proofs/CodecCacheDomain.bend Proofs/CodecBinomial.bend Proofs/CodecRowSweepTrackedArithmetic.bend Proofs/CodecDigits.bend Proofs/CodecDigitsFactored.bend Proofs/CodecDigitScale.bend Proofs/CodecDigitSubtract.bend Proofs/CodecWideRoute.bend Proofs/CodecWideSelect.bend Proofs/CodecWideRank.bend Proofs/CodecResidualReady.bend Proofs/CodecFreeRows.bend Proofs/CodecWeightedPascal.bend Proofs/CodecFreePhysical.bend Proofs/CodecFreeArithmetic.bend Proofs/CodecHoleBound.bend Proofs/CodecPrefixCharge.bend Proofs/CodecReachability.bend Proofs/CodecRoof.bend Proofs/CodecRoofLocal.bend Proofs/CodecRoofProfile.bend Proofs/CodecRoofBoard.bend Proofs/CodecRoofTop.bend Proofs/CodecRoofUpper.bend Proofs/CodecRoofRawCount.bend Proofs/CodecRoofUpperWords.bend Proofs/CodecRoofUpperMembership.bend Proofs/CodecRoofUpperTrace.bend Proofs/CodecRoofUpperPhysicalBin.bend Proofs/CodecRoofLayoutWeight.bend Proofs/CodecRoofUpperOptions.bend Proofs/CodecRoofForwardCount.bend Proofs/CodecRoofForwardProjection.bend Proofs/CodecRoofForwardScore.bend Proofs/CodecRoofForwardSelector.bend Proofs/CodecRoofForwardBounds.bend Proofs/CodecRoofLabelRead.bend Proofs/CodecRoofReferenceLabel.bend Proofs/CodecRoofByteBound.bend Proofs/CodecRoofMerge.bend Proofs/CodecRoofLayout.bend Proofs/CodecRoofSpan.bend Proofs/CodecRoofSpanWrite.bend Proofs/CodecRoofSpanInsert.bend Proofs/CodecRoofSpanScan.bend Proofs/CodecRoofLayer.bend Proofs/CodecRoofSchedule.bend Proofs/CodecRoofClass.bend Proofs/CodecRoofRepresentative.bend Proofs/CodecRoofWeights.bend Proofs/CodecRoofWeighted.bend Proofs/CodecRoofShiftPreimage.bend Proofs/CodecRoofWeightsFactored.bend Proofs/CodecRoofEmit.bend Proofs/CodecRoofEmitMass.bend Proofs/CodecRoofEmitBounds.bend Proofs/CodecRoofInsertEffect.bend Proofs/CodecArrayMass.bend Proofs/CodecArrayOrder.bend Proofs/CodecRoofSpanOrder.bend Proofs/CodecRoofSpanTotal.bend Proofs/CodecRoofLayerObservation.bend Proofs/CodecRoofInsertMass.bend Proofs/CodecRoofAdvanceMass.bend Proofs/CodecRoofGroupMass.bend Proofs/CodecRoofChoiceMass.bend Proofs/CodecRoofSpanMass.bend Proofs/CodecRoofLabelScore.bend Proofs/CodecRoofWeightedLayer.bend Proofs/CodecRoofStageScore.bend Proofs/CodecRoofWholeSource.bend Proofs/CodecRoofCompletedStage.bend Proofs/CodecRoofTerminalMass.bend Proofs/CodecRoofTerminalChoiceMass.bend Proofs/CodecRoofTerminalScore.bend Proofs/CodecRoofTerminalSpanMass.bend Proofs/CodecRoofCompletedTerminal.bend Proofs/CodecRoofBackward.bend Proofs/CodecRoofBackwardAgreement.bend Proofs/CodecRoofDirectStep.bend Proofs/CodecRoofDirectSelector.bend Proofs/CodecRoofSchedulerScore.bend Proofs/CodecRoofNativeKey.bend Proofs/CodecRoofNativeReference.bend Proofs/CodecArrayAll.bend Proofs/CodecRoofLayerSupport.bend Proofs/CodecRoofScanSupport.bend Proofs/CodecRoofScheduleBytes.bend Proofs/CodecRoofLayersSupport.bend Proofs/CodecRoofTerms.bend Proofs/CodecRoofTermSelect.bend Proofs/CodecRoofGroups.bend Proofs/CodecRoofUnion.bend Proofs/CodecRoofDense.bend Proofs/CodecRoofDenseSelect.bend Proofs/CodecRoofDenseRank.bend Proofs/CodecRoofDenseBudget.bend Proofs/CodecRoofLeading.bend Proofs/CodecRoofPrefix.bend Proofs/CodecRoofPrefixConsistency.bend Proofs/CodecRoofCorrection.bend Proofs/CodecRoofRecursiveCorrection.bend Proofs/CodecRoofCorrectionGuards.bend Proofs/CodecRoofRowPartition.bend Proofs/CodecRoofRelaxedPopulation.bend Proofs/CodecRoofRelaxedMasks.bend Proofs/CodecRoofRelaxedWeight.bend Proofs/CodecRoofSparseWeight.bend Proofs/CodecRoofRelaxedEmpty.bend Proofs/CodecHistogram.bend Proofs/CodecHistogramIndex.bend Proofs/CodecHistogramMasked.bend Proofs/CodecArrayAddress.bend Proofs/CodecArrayUpdate.bend Proofs/CodecRoofFrontierRoll.bend Proofs/CodecRoofRun.bend Proofs/CodecRoofCount.bend Proofs/CodecRoofBandCount.bend Proofs/CodecRoofBandDigits.bend Proofs/CodecRoofFactorBounds.bend Proofs/CodecRoofLowerDigits.bend Proofs/CodecRoofBinDigits.bend Proofs/CodecRoofHistogramDigits.bend Proofs/CodecRoofRelaxedCeiling.bend Proofs/CodecRoofLowerCeiling.bend Proofs/CodecDigitPower.bend Proofs/CodecRoofBandFoldDigits.bend Proofs/CodecRoofBandBudget.bend Proofs/CodecRoofJointBudget.bend Proofs/CodecRoofBandSum.bend Proofs/CodecRoofBandPairs.bend Proofs/CodecRoofReferenceTerms.bend Proofs/CodecRoofReferenceSum.bend Proofs/CodecRoofReferenceMerge.bend Proofs/CodecRoofSpectrumShape.bend Proofs/CodecRoofPrefixBand.bend Proofs/CodecRoofLowerScatter.bend Proofs/CodecRoofLowerLayer.bend Proofs/CodecRoofLowerAddress.bend Proofs/CodecRoofLowerSupport.bend Proofs/CodecRoofLowerSweep.bend Proofs/CodecRoofLowerPolynomial.bend Proofs/CodecRoofPopulation.bend Proofs/CodecRoofWeightedPolynomial.bend Proofs/CodecRoofPhysicalRow.bend Proofs/CodecRoofAssemblies.bend Proofs/CodecRoofAssemblyMembers.bend Proofs/CodecRoofAssemblyChoices.bend Proofs/CodecRoofAssemblySweep.bend Proofs/CodecRoofGrid.bend Proofs/CodecRoofNativeRows.bend Proofs/CodecRoofNativeEligibility.bend Proofs/CodecRoofBands.bend Proofs/CodecRoofBandStats.bend Proofs/CodecRoofBandPrefix.bend Proofs/CodecRoofRowMasks.bend Proofs/CodecRoofBandRows.bend Proofs/CodecRoofTerminalRows.bend Proofs/CodecRoofTraceChoice.bend Proofs/CodecRoofTraceRoll.bend Proofs/CodecRoofTraceRoof.bend Proofs/CodecRoofTraceAvailable.bend Proofs/CodecRoofTraceRange.bend Proofs/CodecRoofFullTrace.bend Proofs/CodecRoofTraceAdmission.bend Proofs/CodecRoofTraceGuarded.bend Proofs/CodecRoofBinGate.bend Proofs/CodecRoofFullBin.bend Proofs/CodecRoofBinRows.bend Proofs/CodecRoofBoardPairs.bend Proofs/CodecRoofPairLabels.bend Proofs/CodecRoofPairMembership.bend Proofs/CodecRoofFullPairs.bend Proofs/CodecRoofLowerCarrier.bend Proofs/CodecRoofUpperCarrier.bend Proofs/CodecRoofPairCarrier.bend Proofs/CodecRoofNativeProjection.bend Proofs/CodecRoofProjectedPair.bend Proofs/CodecRoofGridPopulation.bend Proofs/CodecRoofLowerGate.bend Proofs/CodecRoofPhysicalLower.bend Proofs/CodecRoofUpperCatalog.bend Proofs/CodecRoofCatalogBudget.bend Proofs/CodecRoofOccupiedCeiling.bend Proofs/CodecRoofPlayableGrid.bend Proofs/CodecRoofPrefixBins.bend Proofs/CodecRoofAdaptiveMiddle.bend Proofs/CodecRoofDirectTerms.bend Proofs/CodecRoofMissingOptions.bend Proofs/CodecRoofAcceptedLabel.bend Proofs/CodecRoofCatalogStructure.bend Proofs/CodecRoofCanonicalGate.bend Proofs/CodecCapGap.bend Proofs/CodecCapPrefix.bend Proofs/CodecCapLanguage.bend Proofs/CodecCapColumns.bend Proofs/CodecCapBoard.bend Proofs/CodecCapDisjoint.bend Proofs/CodecCapUnion.bend Proofs/CodecCapPhysical.bend Proofs/CodecCapHistory.bend Proofs/CodecCapCarrier.bend Proofs/CodecCapStats.bend Proofs/CodecCapDifference.bend Proofs/CodecCapEarlier.bend Proofs/CodecCapRank.bend Proofs/CodecCapSelect.bend Proofs/CodecCapSplit.bend Proofs/CodecCapSplitPhysical.bend Proofs/CodecCapSplitDisjoint.bend Proofs/CodecCapSplitColumn.bend Proofs/CodecCapSplitStats.bend Proofs/CodecCapMixed.bend Proofs/CodecCapMixedSafety.bend Proofs/CodecCapMixedDifference.bend Proofs/CodecExclusionWalk.bend Proofs/CodecCapMixedQuery.bend Proofs/CodecExclusionSelect.bend Proofs/CodecCapMixedSelect.bend Proofs/CodecCapBound.bend Proofs/CodecDifference.bend Proofs/CodecStateDifference.bend Examples/RunCodecReachability.bend Examples/RunCodecRoofSurvey.bend Examples/RunCodecRoofCount.bend Examples/RunCodecRoofBandCount.bend Examples/RunCodecRoofUpper.bend Examples/RunCodecRoofMerge.bend Examples/RunCodecRoofDense.bend Examples/RunCodecRoofLeading.bend Examples/RunCodecCapGapWide.bend Examples/RunCodecCapFamilyBench.bend Examples/RunCodecCapOneHole.bend Examples/RunCodecHeightCount.bend Examples/RunCodecCapPrefix.bend
ENTRIES += Proofs/CodecRoofCorrectionRows.bend Proofs/CodecRoofCorrectionCount.bend Proofs/CodecRoofCanonicalReadout.bend Proofs/CodecRoofWordPrefix.bend Proofs/CodecRoofWordInterval.bend Proofs/CodecRoofWordScope.bend Proofs/CodecRoofWordRoute.bend
ENTRIES += Proofs/CodecRoofSlice.bend Examples/RunCodecRoofSlice.bend
ENTRIES += Proofs/CodecRoofMemo.bend Examples/RunCodecRoofMemo.bend
ENTRIES += Proofs/CodecRoofRank.bend Examples/RunCodecRoofRank.bend
ENTRIES += Proofs/CodecRoofSelect.bend Examples/RunCodecRoofSelect.bend
ENTRIES += Proofs/CodecRoofSpectrum.bend Examples/RunCodecRoofSpectrum.bend
ENTRIES += Proofs/CodecRoofSpectrumCache.bend Proofs/CodecRoofSpectrumRank.bend Proofs/CodecRoofSpectrumSelect.bend
ENTRIES += Proofs/CodecRoofColumnRank.bend Proofs/CodecRoofUpperRange.bend Proofs/CodecRoofRangeMasks.bend Proofs/CodecRoofRangeAdd.bend Proofs/CodecRoofRangeCorrection.bend Proofs/CodecRoofCorrectionAdd.bend Proofs/CodecRoofByteOrder.bend Proofs/CodecRoofPrefixMass.bend Proofs/CodecRoofRangeWords.bend Proofs/CodecRoofRangeReadout.bend
ENTRIES += Proofs/CodecRoofRangeWordOrder.bend Proofs/CodecRoofPrefixMassTransport.bend Proofs/CodecRoofRangeAligned.bend Proofs/CodecRoofRankSubtract.bend
ENTRIES += Proofs/CodecRoofFit.bend Proofs/CodecRoofFitProfile.bend Proofs/CodecRoofFitEnd.bend
ENTRIES += Proofs/CodecRoofRetry.bend Examples/RunCodecRoofRetry.bend
ENTRIES += Proofs/CodecRoofFusedShift.bend Proofs/CodecRoofFusedTransport.bend
ENTRIES += Proofs/CodecRoofChargeFold.bend Proofs/CodecRoofChargeScale.bend Proofs/CodecRoofChargeEmit.bend
ENTRIES += Proofs/CodecRoofChargeExpand.bend Proofs/CodecRoofChargeReference.bend Proofs/CodecRoofChargeSpan.bend
ENTRIES += Proofs/CodecRoofChargeTerminal.bend Proofs/CodecRoofChargeSupport.bend Proofs/CodecRoofChargeFinal.bend Proofs/CodecRoofChargeSchedule.bend
export QUERY
SEARCH_FUEL ?= 32
BEAM_WIDTH ?= 4
ENTRIES += Proofs/CodecRoofChargeLimit.bend Proofs/CodecRoofChargeDigits.bend
ENTRIES += Proofs/CodecRoofChargeRoute.bend Proofs/CodecResidualTree.bend
ENTRIES += Proofs/CodecRowSweepRowGate.bend Proofs/CodecFreeNormal.bend Proofs/CodecFreeDigitNormal.bend Proofs/CodecFreeDigitValue.bend Proofs/CodecScalarLift.bend
ENTRIES += Proofs/CodecCatalogShort.bend Proofs/CodecSlotDepth.bend Proofs/CodecPrefixFrame.bend Proofs/CodecPublicId.bend Proofs/CodecExclusionRank.bend Proofs/CodecRoofChargedDispatch.bend

ENTRIES += Proofs/TrainingFeatures.bend Proofs/TrainingSearch.bend Proofs/TrainingEnvelope.bend Examples/RunValueModelCheck.bend Examples/RunValueSearchCheck.bend Examples/RunValueTraining.bend Examples/RunValueBench.bend

ENTRIES += Proofs/Safety.bend Proofs/SafetyClosure.bend Proofs/SafetySimulation.bend Proofs/SafetySymmetry.bend
ENTRIES += Proofs/PhasePolicy.bend Proofs/ValueHorizon.bend Examples/Safety.bend Examples/SafetyProbe.bend

ENTRIES += Proofs/SafetySuffix.bend Proofs/BagSubset.bend Proofs/BagSurvival.bend Proofs/HandoffBudget.bend Proofs/PhaseSearch.bend
ENTRIES += Examples/RenewalBounds.bend Examples/RunSafetySuffix.bend Examples/RunHandoffBudget.bend
ENTRIES += Proofs/BagFamily.bend Examples/BagFamily.bend Examples/RunBagFamily.bend
ENTRIES += Tetris/FamilySearch.bend Tetris/FamilyWalk.bend Tetris/FamilyGrow.bend Tetris/FamilyPlan.bend Tetris/FamilyPlanTree.bend Tetris/FamilyGuided.bend Tetris/FamilyReplay.bend Examples/RunFamilySearch.bend Examples/RunFamilyReplay.bend Examples/RunPlaceCheck.bend

ENTRIES += Proofs/LossRank.bend Proofs/HandoffBarrier.bend Proofs/RecoveryRank.bend
ENTRIES += Examples/BoundaryRanks.bend Examples/HandoffBarrier.bend Examples/RankedRecovery.bend
ENTRIES += Examples/RunProofHorizon.bend Examples/CheckBoundaryLoss.bend Examples/RunBoundaryBridge.bend

ENTRIES += Proofs/ReturnBranches.bend Examples/ReturnBranches.bend
ENTRIES += Proofs/ReturnGraft.bend Examples/ReturnGraft.bend Proofs/ReturnSymmetry.bend Examples/ReturnSymmetry.bend
ENTRIES += Proofs/BoundaryReturnPeriod.bend Examples/BoundaryReturnPeriod.bend Proofs/OpeningReturn.bend Proofs/FirstLossOpening.bend Proofs/FirstLossCheckpoint.bend Proofs/FirstLossSeries.bend Proofs/FirstLossClasses.bend Examples/FirstLossClasses.bend Proofs/BagLossSeries.bend Proofs/BagLossMass.bend Examples/BagLossSeries.bend
ENTRIES += Proofs/FirstLossRational.bend Proofs/FirstLossCutoff.bend Proofs/FirstLossTable.bend Proofs/FirstLossTableHandoff.bend Proofs/FirstLossRenewal.bend Proofs/FirstLossExcursion.bend Proofs/FirstLossExcursionMass.bend Proofs/FirstLossEmptyExcursion.bend Proofs/FirstLossExcursionZeros.bend Proofs/FirstLossExcursionCutoff.bend Proofs/FirstLossDrift.bend Proofs/FirstLossMirror.bend
ENTRIES += Proofs/FirstReturnPair.bend Proofs/FirstReturnCadence.bend Proofs/FirstReturnReconstruction.bend Proofs/FirstReturnLastPiece.bend Proofs/FirstLossExcursionBound.bend
ENTRIES += Proofs/FirstLossBank.bend Proofs/FirstLossSafety.bend Proofs/FirstLossPrefixes.bend Proofs/FirstLossClearHeight.bend Proofs/FirstLossSkyline.bend Examples/FirstLossSkyline.bend
ENTRIES += Proofs/ViabilityLanding.bend Proofs/ViabilitySprite.bend Proofs/ViabilityClearing.bend Proofs/ViabilityRows.bend Proofs/ViabilityRoof.bend
ENTRIES += Examples/ViabilityClasses.bend Examples/ViabilityGame.bend Examples/ViabilityFixtures.bend Examples/ViabilityHorizon.bend
ENTRIES += Examples/ViabilityReplay.bend Examples/ViabilityPolicy.bend Examples/ViabilitySharp.bend Examples/ViabilitySplit.bend
ENTRIES += Examples/RunViability.bend Examples/CheckViability.bend
ENTRIES += Proofs/FirstLossHandoff.bend Proofs/FirstLossHorizonPolicy.bend Proofs/FirstLossReachable.bend Proofs/FirstLossConjugate.bend
ENTRIES += Proofs/FirstLossMenu.bend Examples/FirstLossProfile.bend
ENTRIES += Proofs/BoardSet.bend Examples/BoardSet.bend Examples/RunBoardSet.bend
ENTRIES += Proofs/BoundaryFamily.bend Examples/BoundaryFamily.bend
ENTRIES += Proofs/Mirror.bend Proofs/MirrorFamily.bend
ENTRIES += Proofs/FamilyEntry.bend Examples/FamilyEntry.bend
ENTRIES += Proofs/LayeredFamily.bend Examples/LayeredFamily.bend
ENTRIES += Proofs/StrategyTable.bend Examples/StrategyTable.bend Proofs/TableFamily.bend
ENTRIES += Examples/StrategyTableData.bend Examples/StrategyTableZero.bend Examples/StrategyTableOne.bend Examples/StrategyTableJoin.bend
ENTRIES += Proofs/EveryMove.bend Examples/EveryMove.bend
ENTRIES += Proofs/MirrorLayers.bend Examples/MirrorLayers.bend
ENTRIES += Proofs/FamilyShards.bend Proofs/FamilyInsert.bend Proofs/FamilyCache.bend Proofs/FamilyCacheArray.bend
ENTRIES += Proofs/FamilyDraw.bend Proofs/FamilyShardCover.bend Examples/FamilyShardPair.bend
ENTRIES += Proofs/BagPhase.bend Proofs/FamilyPolicy.bend Proofs/FamilyPolicyCertificate.bend
ENTRIES += Proofs/FamilyStream.bend Proofs/FamilyDomain.bend Proofs/FamilyCoverage.bend Proofs/FamilyCertificate.bend
ENTRIES += Proofs/FamilyVerifier.bend Proofs/FamilyNotices.bend Proofs/FamilyReader.bend
ENTRIES += Examples/RunFamilyStream.bend Examples/CheckFamilyStream.bend Examples/RunFamilyCoverage.bend
ENTRIES += Proofs/Model.bend Examples/RunModelCheck.bend Examples/ModelReplayEmpty.bend
ENTRIES += Proofs/ModelColumn.bend Proofs/ModelPlace.bend Proofs/ModelClear.bend Proofs/ModelClearWord.bend Proofs/ModelLoss.bend Proofs/ModelLanding.bend Proofs/ModelWindow.bend Proofs/ModelRows.bend Proofs/ModelFill.bend Proofs/ModelShapes.bend Proofs/ModelFull.bend Proofs/ModelTopOut.bend Proofs/ModelBridge.bend
ENTRIES += Proofs/ModelWetCol.bend Proofs/ModelWet.bend Proofs/ModelPlaySame.bend Examples/ModelNormalGap.bend
ENTRIES += Proofs/ModelGoodRows.bend Proofs/ModelGoodPlace.bend Proofs/ModelGood.bend Proofs/ModelReplayBag.bend Proofs/ModelReplay.bend Examples/ModelReplayWins.bend
ENTRIES += Proofs/FastPlay.bend
ENTRIES += Tetris/FamilyTable.bend Tetris/FamilyLayer.bend Tetris/Chain.bend Proofs/ChainLink0Table.bend Proofs/ChainLink1Table.bend
ENTRIES += Tetris/Frame.bend Proofs/Frame.bend
ENTRIES += Tetris/WidthCert.bend Proofs/WidthCert.bend Proofs/ChainLink1Cert.bend
ENTRIES += Proofs/Invariant.bend Proofs/FamilyReturn.bend Proofs/FamilyRepresentative.bend Examples/Invariant.bend
# Generator regression (scripts/gen-family-proof.py): literals here, proof in CHAIN_ENTRIES.
ENTRIES += Tetris/WiringFamily.bend Proofs/WiringTable.bend Proofs/WiringTablePart0.bend Proofs/WiringTablePart1.bend Proofs/WiringTablePart2.bend Proofs/WiringTablePart3.bend
# Link proofs evaluate a whole strategy table, and the chain file imports
# every link; they are checked one at a time under the heavy budget.
CHAIN_ENTRIES = Proofs/ChainLink0.bend Proofs/ChainLink1.bend Proofs/ChainLink1Width.bend Proofs/Chain.bend
CHAIN_ENTRIES += Proofs/WiringFamily.bend Examples/OpeningPopulation.bend Examples/SecondBagWindow.bend Examples/SecondBagLoss.bend Examples/SecondBagGap.bend Examples/FirstReturnFiveBags.bend Examples/FirstReturnPair.bend

# The finite examples supply models for the generic class and timing parameters.
# The roof entry includes the shift, support, full-row and clearing arguments.
.PHONY: verify-viability-game verify-viability-roof verify-viability-fixtures verify-viability-replay
verify-viability-game:
	./scripts/check.sh Examples/ViabilityClasses.bend --verdict
	./scripts/check.sh Examples/ViabilityGame.bend --verdict

verify-viability-roof:
	./scripts/check.sh Proofs/ViabilityRoof.bend --verdict --roof-physical
	./scripts/check.sh Examples/ViabilityHorizon.bend --verdict --extended

verify-viability-fixtures:
	./scripts/check.sh Examples/ViabilityFixtures.bend --verdict --extended
	mkdir -p ../artifacts/viability-fixtures
	./scripts/bend Examples/ViabilityFixtures.bend -o ../artifacts/viability-fixtures/check
	(ulimit -t 10 && ../artifacts/viability-fixtures/check)

verify-viability-replay:
	./scripts/check.sh Examples/ViabilityPolicy.bend --verdict --extended
	./scripts/check.sh Examples/ViabilityReplay.bend --verdict
	mkdir -p ../artifacts
	./scripts/bend Examples/ViabilityReplay.bend -o ../artifacts/viability-replay
	result=$$(../artifacts/viability-replay) && test "$$result" = 'True{}'

.PHONY: verify-viability-sharp verify-viability-split viability-controls test-viability
verify-viability-sharp:
	./scripts/check.sh Examples/ViabilitySharp.bend --verdict

verify-viability-split:
	./scripts/check.sh Examples/ViabilitySplit.bend --verdict

viability-controls:
	mkdir -p ../artifacts/viability
	./scripts/bend Examples/RunViability.bend -o ../artifacts/viability/run
	./scripts/bend Examples/CheckViability.bend -o ../artifacts/viability/check

test-viability: viability-controls
	./scripts/check-viability.sh

# The table rows and symbolic implication receive independent kernel runs.
# The final source check composes their statements without replaying the
# entire table and the cutoff theory in a single kernel process.
.PHONY: verify-first-loss-second-bag
verify-first-loss-second-bag:
	./scripts/check.sh Proofs/FirstLossRenewal.bend --verdict --extended
	./scripts/check.sh Examples/SecondBagLoss.bend --verdict --heavy
	./scripts/check.sh Proofs/FirstLossTableHandoff.bend --verdict
	./scripts/check.sh Proofs/ChainLink1Check.bend --verdict --roof-physical
	./scripts/check.sh Examples/SecondBagRoots.bend --verdict --heavy
	./scripts/check.sh Examples/SecondBagGap.bend --check-only --heavy

.PHONY: verify-first-loss-opening
verify-first-loss-opening:
	./scripts/check.sh Proofs/FirstLossOpening.bend --verdict
	./scripts/check.sh Examples/OpeningPopulation.bend --verdict --heavy

# Use the project's pinned Lean/mathlib environment for the class-order bound.
LEAN_PROOF_DIR ?= ../../tetris-atlas-proofs/proofs
.PHONY: verify-first-loss-classes
verify-first-loss-classes:
	./scripts/check.sh Proofs/FirstLossClasses.bend
	./scripts/check.sh Examples/FirstLossClasses.bend
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossClasses.lean"
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossGame.lean"

.PHONY: verify-first-loss-profile
verify-first-loss-profile:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.AdversarialRate Proofs.Safety.BagBlock Proofs.Experiments.HoleyTopical
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossProfile.lean"
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossQuota.lean"
	./scripts/check.sh Proofs/FirstLossSafety.bend --verdict --extended
	./scripts/check.sh Examples/FirstLossProfile.bend --verdict --heavy

.PHONY: verify-first-loss-burial
verify-first-loss-burial:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.AdversarialRate Proofs.Safety.BagBlock Proofs.Invariants.SurfaceCalculus
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossBurial.lean"
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossLaneDrift.lean"

# The drift proof composes two local Lean modules with the sibling Lake project.
.PHONY: verify-first-loss-envelope
verify-first-loss-envelope:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Invariants.BagGrowth Proofs.Safety.AdversarialRate Proofs.Safety.BagBlock Proofs.Invariants.SurfaceCalculus Proofs.Experiments.HoleyTopical
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossBurial FirstLossProfile FirstLossEnvelopeDrift

.PHONY: verify-first-loss-bag-roof
verify-first-loss-bag-roof:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Invariants.BagGrowth Proofs.Safety.AdversarialRate Proofs.Safety.BagBlock Proofs.Invariants.SurfaceCalculus Proofs.Experiments.HoleyTopical
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossBurial FirstLossProfile FirstLossEnvelopeDrift FirstLossBagRoof FirstLossBagFrontier FirstLossOpeningFrontier

.PHONY: verify-first-loss-policy-series
verify-first-loss-policy-series:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.BagCadence Proofs.Safety.HeadroomIterate Proofs.Safety.BagBlock Proofs.Safety.AdversarialRate Proofs.Invariants.BagGrowth Proofs.Invariants.SurfaceCalculus Proofs.Experiments.HoleyTopical
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossMeasure FirstLossPolicySeries FirstLossRecurrenceWindow FirstLossRationalSeries FirstLossStrips FirstLossStripParity FirstLossBurial FirstLossProfile FirstLossEnvelopeDrift FirstLossPolicyExamples

.PHONY: verify-first-loss-boundary-order
verify-first-loss-boundary-order:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.BagCadence Proofs.Safety.BagBlock Proofs.Safety.AdversarialRate Proofs.Invariants.StateSpace
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossMeasure FirstLossPolicySeries FirstLossBoundaryCutoff FirstLossTransfer FirstLossBoundaryOrder FirstLossRecurrenceWindow FirstLossRationalSeries FirstLossBoundaryCertificate

.PHONY: verify-first-loss-excursion verify-first-loss-excursion-lean
.PHONY: verify-first-return verify-first-return-five-bags verify-first-return-geometry verify-first-return-pair
verify-first-return-pair:
	./scripts/check.sh Proofs/FirstReturnPair.bend --verdict
	./scripts/check.sh Examples/FirstReturnPair.bend --verdict --roof-composed

verify-first-return-five-bags:
	./scripts/check.sh Examples/FirstReturnFiveBags.bend --verdict --roof-composed

verify-first-return-geometry:
	./scripts/check.sh Proofs/FirstReturnLastPiece.bend --verdict --roof-composed

verify-first-return:
	./scripts/check.sh Proofs/FirstLossExcursionBound.bend --verdict --extended
	./scripts/check.sh Proofs/FirstReturnReconstruction.bend --verdict --extended
	./scripts/check.sh Proofs/FirstReturnSupport.bend --verdict --extended
	./scripts/check.sh Proofs/FirstReturnCadence.bend --verdict --roof-composed

verify-first-loss-excursion: verify-first-return
	./scripts/check.sh Proofs/FirstLossExcursionCutoff.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossExcursionZeros.bend --verdict
	./scripts/check.sh Proofs/FirstLossExcursion.bend --verdict
	./scripts/check.sh Proofs/FirstLossEmptyExcursion.bend --verdict
	./scripts/check.sh Proofs/FirstLossExcursionMass.bend --verdict

verify-first-loss-excursion-lean:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.BagCadence Proofs.Safety.BagBlock Proofs.Safety.AdversarialRate Proofs.Invariants.StateSpace
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossMeasure FirstLossPolicySeries FirstLossBoundaryCutoff FirstLossTransfer FirstLossBoundaryOrder FirstLossExcursion

.PHONY: verify-first-loss-phase-cutoff
verify-first-loss-phase-cutoff:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.BagCadence Proofs.Safety.BagBlock Proofs.Safety.AdversarialRate Proofs.Invariants.StateSpace
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossMeasure FirstLossPolicySeries FirstLossBoundaryCutoff FirstLossTransfer FirstLossBoundaryOrder FirstLossExcursion FirstLossRecurrenceWindow FirstLossRationalSeries FirstLossPhaseCutoff

.PHONY: verify-first-loss-empty-target
verify-first-loss-empty-target:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Experiments.FiveBagReset Proofs.Safety.BagCadence Proofs.Safety.BagBlock Proofs.Safety.AdversarialRate Proofs.Invariants.StateSpace
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossMeasure FirstLossPolicySeries FirstLossBoundaryCutoff FirstLossTransfer FirstLossBoundaryOrder FirstLossExcursion FirstLossRecurrenceWindow FirstLossRationalSeries FirstLossPhaseCutoff FirstLossSingleRefill FirstLossEmptyTarget

.PHONY: verify-first-loss-reverse-bag
verify-first-loss-reverse-bag:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Combinatorics.BoardCount Proofs.Experiments.FiveBagReset Proofs.Safety.BagCadence
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossMeasure FirstLossPolicySeries FirstLossRefillPreimage FirstLossReverseBag FirstLossRefillCore FirstLossRefillCompleteness FirstLossSkewWalls FirstLossRefillShelf

.PHONY: verify-first-loss-opening-cycle
verify-first-loss-opening-cycle:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.AdversarialRate Proofs.Invariants.SurfaceCalculus Proofs.Safety.BagBlock
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossBurial FirstLossOpeningCycle FirstLossOpeningConflict

.PHONY: verify-first-loss-score
verify-first-loss-score:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.SeamBridge Proofs.Invariants.Holes
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossScore.lean"

# The prefix and skyline developments have no runtime-dependent templates.
.PHONY: verify-first-loss-foundations
verify-first-loss-foundations:
	./scripts/check.sh Proofs/FirstLossHandoff.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossHorizonPolicy.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossReachable.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossConjugate.bend --verdict --roof-composed
	./scripts/check.sh Proofs/FirstLossRational.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossMirror.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossTable.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossBank.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossSafety.bend --verdict --extended
	./scripts/check.sh Proofs/FirstLossPrefixes.bend --verdict --heavy
	./scripts/check.sh Proofs/FirstLossClearHeight.bend --verdict --heavy
	./scripts/check.sh Examples/FirstLossSkyline.bend --verdict --heavy
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossMeasure.lean"

# The strip proof uses the standard-game Lean modules in the sibling proof project.
.PHONY: verify-first-loss-strips
verify-first-loss-strips:
	cd "$(LEAN_PROOF_DIR)" && lake build Proofs.Safety.HeadroomIterate Proofs.Safety.BagBlock Proofs.Safety.AdversarialRate Proofs.Invariants.SurfaceCalculus
	cd "$(LEAN_PROOF_DIR)" && lake env "$(CURDIR)/scripts/check-local-lean.sh" "$(CURDIR)/Algebra" FirstLossStrips FirstLossStripParity
	./scripts/check.sh Proofs/FirstLossClearProfile.bend --verdict --roof-physical
	./scripts/check.sh Proofs/FirstLossStrip.bend --verdict --roof-physical

# The drift verdict replays the column, placement and complete history laws.
.PHONY: verify-first-loss-drift
verify-first-loss-drift:
	./scripts/check.sh Proofs/FirstLossDrift.bend --verdict --roof-physical
	cd "$(LEAN_PROOF_DIR)" && lake env lean "$(CURDIR)/Algebra/FirstLossDrift.lean"

bootstrap:
	./scripts/bootstrap.sh

check:
	./scripts/check-entries.sh $(ENTRIES)
	./scripts/check-chain.sh $(CHAIN_ENTRIES)

test: check
	@./scripts/proof-index.sh "" >/dev/null
	@./scripts/test-proof-index.sh
	python3 -I -B scripts/family-bundle/test_bundle.py
	./scripts/check-negative.sh

# Gate for the open infinite-play theorem. See OBLIGATIONS.md and
# ../.agents/skills/research-director/SKILL.md.
.PHONY: frontier frontier-only frontier-lock
frontier: check frontier-only

frontier-only:
	./scripts/check-frontier.sh

# Rewrites the lock. Run only when setting up; the root and game are frozen.
frontier-lock:
	./scripts/frontier-digest.sh > frontier.lock

.PHONY: verify-bag-opening
verify-bag-opening:
	./scripts/check.sh Proofs/BagOpening.bend --check-only --heavy

.PHONY: safety-probe
safety-probe:
	mkdir -p ../artifacts/safety-proof
	./scripts/bend Examples/SafetyProbe.bend -o ../artifacts/safety-proof/probe

.PHONY: board-set-bench
board-set-bench:
	mkdir -p ../artifacts/board-set
	./scripts/bend Examples/RunBoardSet.bend -o ../artifacts/board-set/run
	@set -e; for n in 100000 1000000; do \
		(ulimit -t 120 && /usr/bin/time -l ../artifacts/board-set/run $$n +RTS --threads 1 --gpu off) > ../artifacts/board-set/$$n.log 2>&1; \
		grep -E 'n=|check=|maximum resident' ../artifacts/board-set/$$n.log; \
	done

# Point FAMILY_RUN at the original or extracted run/ directory. The archive
# is read only, and the native check rebuilds both tools in a new directory.
FAMILY_RUN ?= ../artifacts/certificate/run
.PHONY: verify-family-witness
verify-family-witness: verify-family-certificate
	./scripts/family-certificate.sh verify "$(FAMILY_RUN)"

.PHONY: verify-family-certificate
verify-family-certificate:
	./scripts/check.sh Examples/Invariant.bend --verdict
	./scripts/check.sh Proofs/FamilyReader.bend --verdict --roof-physical
	mkdir -p ../artifacts/family-check
	./scripts/bend Examples/CheckFamilyStream.bend -o ../artifacts/family-check/moves
	(ulimit -t 30 && ../artifacts/family-check/moves +RTS --threads 1 --gpu off) >../artifacts/family-check/moves.log
	grep -Fx "FAMILY_MOVES_OK bytes=1792 legal=162" ../artifacts/family-check/moves.log

.PHONY: bag-family
bag-family:
	mkdir -p ../artifacts/bag-family
	./scripts/bend Examples/RunBagFamily.bend -o ../artifacts/bag-family/probe

.PHONY: renewal-bounds
renewal-bounds:
	mkdir -p ../artifacts/safety-proof
	./scripts/bend Examples/RunSafetySuffix.bend -o ../artifacts/safety-proof/suffix-probe
	./scripts/bend Examples/RunHandoffBudget.bend -o ../artifacts/safety-proof/handoff-budget

.PHONY: boundary-proofs boundary-bridge
boundary-proofs:
	mkdir -p ../artifacts/boundary-proofs
	./scripts/bend Examples/RunProofHorizon.bend -o ../artifacts/boundary-proofs/horizon
	./scripts/bend Examples/CheckBoundaryLoss.bend -o ../artifacts/boundary-proofs/loss-bend
	./scripts/build-rust-example.sh Examples/SearchBoundaryHorizon.rs ../artifacts/boundary-proofs/horizon-rust

boundary-bridge:
	./scripts/check-boundary-bridge.sh

.PHONY: value-check
value-check:
	./scripts/check-value-training.sh

.PHONY: verify-row-sweep-reference-count verify-row-sweep-native-tracked verify-row-sweep-native-untracked verify-row-sweep-native-free verify-free-convolution verify-free-history verify-free-history-copies verify-free-replay verify-free-geometry verify-free-board verify-free-catalog verify-free-support verify-free-encoded verify-free-count verify-free-native-digits verify-free-native-value verify-free-native-weight
verify-row-sweep-reference-count:
	./scripts/check.sh Proofs/CodecRowSweepReferenceCount.bend --check-only --extended

verify-row-sweep-native-tracked:
	./scripts/check.sh Proofs/CodecRowSweepNativeTracked.bend --check-only --extended

verify-row-sweep-native-untracked:
	./scripts/check.sh Proofs/CodecRowSweepNativeUntracked.bend --check-only --extended

verify-row-sweep-native-free:
	./scripts/check.sh Proofs/CodecRowSweepNativeFree.bend --check-only --extended

verify-free-convolution:
	./scripts/check.sh Proofs/CodecFreeConvolution.bend --check-only --extended

verify-free-history:
	./scripts/check.sh Proofs/CodecFreeHistory.bend --check-only --extended

verify-free-history-copies:
	./scripts/check.sh Proofs/CodecFreeHistoryCopies.bend --check-only --extended

verify-free-replay:
	./scripts/check.sh Proofs/CodecFreeReplay.bend --check-only --extended

verify-free-geometry:
	./scripts/check.sh Proofs/CodecFreeGeometry.bend --check-only --extended

verify-free-board:
	./scripts/check.sh Proofs/CodecFreeBoardResidue.bend --check-only --extended

verify-free-catalog:
	./scripts/check.sh Proofs/CodecFreeCatalog.bend --check-only --extended

verify-free-support:
	./scripts/check.sh Proofs/CodecFreeSupport.bend --check-only --extended

verify-free-encoded:
	./scripts/check.sh Proofs/CodecFreeEncoded.bend --check-only --extended

verify-free-count:
	./scripts/check.sh Proofs/CodecFreeCount.bend --check-only --extended

verify-free-native-digits:
	./scripts/check.sh Proofs/CodecFreeNativeDigits.bend --check-only --extended

verify-free-native-value:
	./scripts/check.sh Proofs/CodecFreeNativeValue.bend --check-only --extended

verify-free-native-weight:
	./scripts/check.sh Proofs/CodecFreeNativeWeight.bend --check-only --extended

.PHONY: verify-public-prefix-count
verify-public-prefix-count:
	./scripts/check.sh Proofs/CodecPublicPrefix.bend --check-only --extended

.PHONY: verify-public-prefix-ready
verify-public-prefix-ready:
	./scripts/check.sh Proofs/CodecPublicPrefixReady.bend --check-only --long

.PHONY: verify-catalog-digit-budget
verify-catalog-digit-budget:
	./scripts/check.sh Proofs/CodecCatalogDigitBudget.bend --check-only --extended

.PHONY: verify-public-untracked
verify-public-untracked:
	./scripts/check.sh Proofs/CodecPublicUntracked.bend --check-only --long

.PHONY: verify-tracked-native-digits verify-tracked-native-value verify-tracked-native-weight verify-public-weights verify-cap-compile verify-cap-decode verify-cap-encode
verify-tracked-native-digits:
	./scripts/check.sh Proofs/CodecTrackedNativeDigits.bend --check-only --extended

verify-tracked-native-value:
	./scripts/check.sh Proofs/CodecTrackedNativeValue.bend --check-only --extended

verify-tracked-native-weight:
	./scripts/check.sh Proofs/CodecTrackedNativeWeight.bend --check-only --long

verify-public-weights:
	./scripts/check.sh Proofs/CodecPublicWeights.bend --check-only --long

verify-cap-compile:
	./scripts/check.sh Proofs/CodecCapCompile.bend --check-only --long

verify-cap-decode:
	./scripts/check.sh Proofs/CodecCapDecode.bend --check-only --long

verify-cap-encode:
	./scripts/check.sh Proofs/CodecCapEncode.bend --check-only --long

verify-roof-subtree:
	./scripts/check.sh Proofs/CodecRoofSubtree.bend --check-only --heavy

verify-roof-structural-capacity:
	./scripts/check.sh Proofs/CodecRoofStructuralCapacity.bend --check-only --heavy

verify-roof-correction-population:
	./scripts/check.sh Proofs/CodecRoofCorrectionPopulation.bend --check-only --heavy

verify-roof-correction-root:
	./scripts/check.sh Proofs/CodecRoofCorrectionRoot.bend --check-only --long

verify-roof-prepared-masks:
	./scripts/check.sh Proofs/CodecRoofPreparedMasks.bend --check-only --extended

verify-roof-relaxed-leaf:
	./scripts/check.sh Proofs/CodecRoofRelaxedLeaf.bend --check-only --heavy

verify-roof-relaxed-join:
	./scripts/check.sh Proofs/CodecRoofRelaxedReceipt.bend --check-only --long

verify-roof-charged-join:
	./scripts/check.sh Proofs/CodecRoofChargeReceipt.bend --check-only --heavy

verify-roof-charged-digits:
	./scripts/check.sh Proofs/CodecRoofChargeMeasureDigits.bend --check-only --extended

verify-roof-charged-correction:
	./scripts/check.sh Proofs/CodecRoofChargedCorrection.bend --check-only --roof-composed

.PHONY: verify-roof-physical-correction
verify-roof-physical-correction:
	./scripts/check.sh Proofs/CodecRoofPhysicalCorrection.bend --check-only --roof-physical

.PHONY: verify-roof-range-empty
verify-roof-range-empty:
	./scripts/check.sh Proofs/CodecRoofRangeEmpty.bend --check-only --extended

.PHONY: verify-roof-range-digits
verify-roof-range-digits:
	./scripts/check.sh Proofs/CodecRoofRangeDigits.bend --check-only --roof-composed

.PHONY: verify-roof-range-measure verify-roof-range-ceiling
verify-roof-range-measure:
	./scripts/check.sh Proofs/CodecRoofRangeMeasure.bend --check-only --roof-composed

verify-roof-range-ceiling:
	./scripts/check.sh Proofs/CodecRoofRangeCeiling.bend --check-only --heavy

.PHONY: verify-roof-range-leaf
verify-roof-range-leaf:
	./scripts/check.sh Proofs/CodecRoofRangeLeaf.bend --check-only --roof-physical

.PHONY: verify-roof-range-configured
verify-roof-range-configured:
	./scripts/check.sh Proofs/CodecRoofRangeConfigured.bend --check-only --roof-physical

.PHONY: verify-roof-range-pairs
verify-roof-range-pairs:
	./scripts/check.sh Proofs/CodecRoofRangePairs.bend --check-only --roof-composed

.PHONY: verify-roof-range-physical
verify-roof-range-physical:
	./scripts/check.sh Proofs/CodecRoofRangePhysical.bend --check-only --roof-physical

.PHONY: verify-roof-range-physical-receipt
verify-roof-range-physical-receipt:
	./scripts/check.sh Proofs/CodecRoofRangePhysicalReceipt.bend --check-only --roof-physical

.PHONY: verify-roof-range-word-mass
verify-roof-range-word-mass:
	./scripts/check.sh Proofs/CodecRoofRangeWordMass.bend --check-only --roof-composed

.PHONY: verify-roof-range-rank
verify-roof-range-rank:
	./scripts/check.sh Proofs/CodecRoofRangeRankReceipt.bend --check-only --roof-rank

.PHONY: verify-roof-fit-end-class
verify-roof-fit-end-class:
	./scripts/check.sh Proofs/CodecRoofFitEndClass.bend --check-only --extended

verify-roof-bins:
	./scripts/check.sh Proofs/CodecRoofRelaxedBins.bend --check-only --extended

verify-roof-canonical:
	./scripts/check.sh Proofs/CodecRoofCanonicalPopulation.bend --check-only --extended

verify-roof-receipt:
	./scripts/check.sh Proofs/CodecRoofPrefixPopulation.bend --check-only --extended

verify-roof-direct:
	./scripts/check.sh Proofs/CodecRoofDirectPopulation.bend --check-only --long

proof-index:
	@./scripts/proof-index.sh

proof-index-test:
	@./scripts/test-proof-index.sh

guide:
	./scripts/bend guide

version:
	./scripts/bend version

overnight-return:
	@./scripts/run-return-search.sh "$(SEARCH_FUEL)" "$(BEAM_WIDTH)"

diagnostic-return:
	@./scripts/run-return-search.sh "$(SEARCH_FUEL)" "$(BEAM_WIDTH)" diagnostics

fair-return:
	@./scripts/run-return-search.sh "$(SEARCH_FUEL)" "$(BEAM_WIDTH)" fair

profile-return-lanes:
	./scripts/profile-return-lanes.sh "$(SEARCH_FUEL)" "$(BEAM_WIDTH)"

codec-snapshot:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/EmitCodecCatalog.bend -o ../artifacts/codec/emit-catalog
	../artifacts/codec/emit-catalog > ../artifacts/codec/Generated.bend
	./scripts/check.sh ../artifacts/codec/Generated.bend

codec-hole-free:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecHoleFree.bend -o ../artifacts/codec/hole-free
	(ulimit -t 10 && ../artifacts/codec/hole-free)
	(ulimit -t 10 && ../artifacts/codec/hole-free tall)

codec-memo:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecMemo.bend -o ../artifacts/codec/memo
	(ulimit -t 10 && ../artifacts/codec/memo)
	(ulimit -t 10 && ../artifacts/codec/memo two)

codec-arithmetic:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecArithmetic.bend -o ../artifacts/codec/arithmetic
	(ulimit -t 10 && ../artifacts/codec/arithmetic)
	(ulimit -t 10 && ../artifacts/codec/arithmetic tall)

codec-modular:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecModular.bend -o ../artifacts/codec/modular
	(ulimit -t 10 && ../artifacts/codec/modular)

codec-mass:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecMass.bend -o ../artifacts/codec/mass
	(ulimit -t 10 && ../artifacts/codec/mass)
	(ulimit -t 10 && ../artifacts/codec/mass two)
	(ulimit -t 10 && ../artifacts/codec/mass compare)

codec-packed:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecPacked.bend -o ../artifacts/codec/packed
	(ulimit -t 10 && ../artifacts/codec/packed one compare)
	(ulimit -t 10 && ../artifacts/codec/packed two compare)

codec-image:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecImageCheck.bend -o ../artifacts/codec/image
	(ulimit -t 10 && ../artifacts/codec/image one)
	(ulimit -t 10 && ../artifacts/codec/image two)
	(ulimit -t 10 && ../artifacts/codec/image one snapshot)
	(ulimit -t 10 && ../artifacts/codec/image two snapshot)

codec-wide:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecWide.bend -o ../artifacts/codec/wide
	(ulimit -t 10 && ../artifacts/codec/wide)

codec-factored:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecFactored.bend -o ../artifacts/codec/factored
	(ulimit -t 10 && ../artifacts/codec/factored)
	(ulimit -t 10 && ../artifacts/codec/factored two)
	(ulimit -t 10 && ../artifacts/codec/factored one cached)
	(ulimit -t 10 && ../artifacts/codec/factored two cached)
	(ulimit -t 10 && ../artifacts/codec/factored capacity fallback)
	(ulimit -t 10 && ../artifacts/codec/factored tall)
	(ulimit -t 10 && ../artifacts/codec/factored reuse)
	(ulimit -t 10 && ../artifacts/codec/factored coverage)

codec-row-sweep:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecRowSweep.bend -o ../artifacts/codec/row-sweep-check
	(ulimit -t 10 && ../artifacts/codec/row-sweep-check small)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-check saturation)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-check)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-check tall)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-check larger)

codec-row-sweep-wide:
	mkdir -p ../artifacts/codec
	./scripts/bend Examples/RunCodecRowSweepWide.bend -o ../artifacts/codec/row-sweep-wide-check
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check grid)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check standard)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check weights)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check pending)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check zero)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check catalog)
	(ulimit -t 10 && ../artifacts/codec/row-sweep-wide-check four)

codec-reachability:
	mkdir -p ../artifacts/codec/reachability
	./scripts/bend Examples/RunCodecReachability.bend -o ../artifacts/codec/reachability/sample
	(ulimit -t 10 && ../artifacts/codec/reachability/sample controls)
	(ulimit -t 10 && ../artifacts/codec/reachability/sample full-control)
	(ulimit -t 10 && ../artifacts/codec/reachability/sample pair-control)

codec-cap-gap:
	mkdir -p ../artifacts/codec/cap-gap
	./scripts/bend Examples/RunCodecCapGapWide.bend -o ../artifacts/codec/cap-gap/check
	(ulimit -t 10 && ../artifacts/codec/cap-gap/check)
	(ulimit -t 10 && ../artifacts/codec/cap-gap/check family)
	(ulimit -t 10 && ../artifacts/codec/cap-gap/check mixed)

codec-height-count:
	mkdir -p ../artifacts/codec/height-count
	./scripts/bend Examples/RunCodecHeightCount.bend -o ../artifacts/codec/height-count/check
	(ulimit -t 10 && ../artifacts/codec/height-count/check)

codec-cap-prefix:
	mkdir -p ../artifacts/codec/cap-prefix
	./scripts/bend Examples/RunCodecCapPrefix.bend -o ../artifacts/codec/cap-prefix/check
	(ulimit -t 10 && ../artifacts/codec/cap-prefix/check)

codec-cap-family-bench:
	mkdir -p ../artifacts/codec/cap-family
	./scripts/bend Examples/RunCodecCapFamilyBench.bend -o ../artifacts/codec/cap-family/bench
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench structural)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench family)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench family)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench structural)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench structural nearby)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench family nearby)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench family nearby)
	(ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-family/bench structural nearby)

codec-cap-mixed-bench:
	mkdir -p ../artifacts/codec/cap-mixed
	./scripts/bend Examples/RunCodecCapFamilyBench.bend -o ../artifacts/codec/cap-mixed/bench
	@set -e; for workload in spaced split-nearby; do \
	  for mode in structural mixed mixed structural; do \
	    printf '%s %s\n' "$$workload" "$$mode"; \
	    (ulimit -t 10 && /usr/bin/time -lp ../artifacts/codec/cap-mixed/bench "$$mode" "$$workload"); \
	  done; \
	done

codec-cap-one-hole:
	mkdir -p ../artifacts/codec/cap-one-hole
	./scripts/bend Examples/RunCodecCapOneHole.bend -o ../artifacts/codec/cap-one-hole/check
	(ulimit -t 10 && ../artifacts/codec/cap-one-hole/check)

# Optional independent kernel gate; requires the separately installed backend.
verdict:
	@for entry in $(ENTRIES); do \
		printf 'Checking kernel verdict for %s\n' "$$entry"; \
		./scripts/check.sh "$$entry" --verdict || exit 1; \
	done

codec-roof-survey:
	mkdir -p ../artifacts/codec/predecessor-survey
	./scripts/bend Examples/RunCodecRoofSurvey.bend -o ../artifacts/codec/predecessor-survey/roof
	(ulimit -t 60 && ../artifacts/codec/predecessor-survey/roof > ../artifacts/codec/predecessor-survey/roof.csv)

codec-roof-count:
	mkdir -p ../artifacts/codec/predecessor-survey
	./scripts/bend Examples/RunCodecRoofCount.bend -o ../artifacts/codec/predecessor-survey/roof-count
	(ulimit -t 10 && ../artifacts/codec/predecessor-survey/roof-count)
	./scripts/bend Examples/RunCodecRoofBandCount.bend -o ../artifacts/codec/predecessor-survey/roof-band-count
	(ulimit -t 10 && ../artifacts/codec/predecessor-survey/roof-band-count)
	./scripts/bend Examples/RunCodecRoofUpper.bend -o ../artifacts/codec/predecessor-survey/roof-upper
	(ulimit -t 10 && ../artifacts/codec/predecessor-survey/roof-upper)
	./scripts/bend Examples/RunCodecRoofMerge.bend -o ../artifacts/codec/predecessor-survey/roof-merge
	(ulimit -t 10 && ../artifacts/codec/predecessor-survey/roof-merge)
	(ulimit -t 10 && ../artifacts/codec/predecessor-survey/roof-merge charged-check)

.PHONY: codec-roof-dense codec-roof-dense-exhaustive codec-roof-leading
codec-roof-dense:
	mkdir -p ../artifacts/codec/roof-dense
	./scripts/bend Examples/RunCodecRoofDense.bend -o ../artifacts/codec/roof-dense/run
	(ulimit -t 10 && ../artifacts/codec/roof-dense/run)

codec-roof-dense-exhaustive: codec-roof-dense
	(ulimit -t 30 && ../artifacts/codec/roof-dense/run exhaustive)

codec-roof-leading:
	mkdir -p ../artifacts/codec/roof-leading
	./scripts/bend Examples/RunCodecRoofLeading.bend -o ../artifacts/codec/roof-leading/run
	(ulimit -t 60 && ../artifacts/codec/roof-leading/run)

.PHONY: codec-roof-spectrum
codec-roof-spectrum:
	mkdir -p ../artifacts/codec/roof-spectrum
	./scripts/bend Examples/RunCodecRoofSpectrum.bend -o ../artifacts/codec/roof-spectrum/run
	@set -e; dir=../artifacts/codec/roof-spectrum; \
	(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" controls); \
	(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" ranges); \
	for mode in ordinary reused; do \
		(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" "$$mode") > "$$dir/$$mode.log"; \
		cat "$$dir/$$mode.log"; \
		sed -n '/^counts=/p' "$$dir/$$mode.log" > "$$dir/$$mode.counts"; \
	done; \
	diff -u "$$dir/ordinary.counts" "$$dir/reused.counts"

.PHONY: codec-roof-select
codec-roof-select:
	mkdir -p ../artifacts/codec/roof-sparse-select
	./scripts/bend Examples/RunCodecRoofSelect.bend -o ../artifacts/codec/roof-sparse-select/run
	@set -e; dir=../artifacts/codec/roof-sparse-select; \
	for mode in controls cached-controls ordinary sparse cached; do \
		(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" "$$mode") > "$$dir/$$mode.log"; \
		cat "$$dir/$$mode.log"; \
	done

.PHONY: codec-roof-rank
codec-roof-rank:
	mkdir -p ../artifacts/codec/roof-sparse-rank
	./scripts/bend Examples/RunCodecRoofRank.bend -o ../artifacts/codec/roof-sparse-rank/run
	@set -e; dir=../artifacts/codec/roof-sparse-rank; \
	(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" controls); \
	(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" cached-controls); \
	for mode in ordinary sparse cached; do \
		(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" "$$mode") > "$$dir/$$mode.log"; \
		cat "$$dir/$$mode.log"; \
		sed -n '/^ids=/p' "$$dir/$$mode.log" > "$$dir/$$mode.ids"; \
	done; \
	diff -u "$$dir/ordinary.ids" "$$dir/sparse.ids"; \
	diff -u "$$dir/sparse.ids" "$$dir/cached.ids"

.PHONY: codec-roof-memo
codec-roof-memo:
	mkdir -p ../artifacts/codec/roof-memo
	./scripts/bend Examples/RunCodecRoofMemo.bend -o ../artifacts/codec/roof-memo/run
	@set -e; dir=../artifacts/codec/roof-memo; \
	for mode in cold warm; do \
		(ulimit -t 60 && BENDRTS='--threads 1 --gpu off' "$$dir/run" "$$mode") > "$$dir/$$mode.log"; \
		cat "$$dir/$$mode.log"; \
		sed -n '/^ids=/p' "$$dir/$$mode.log" > "$$dir/$$mode.ids"; \
	done; \
	diff -u "$$dir/cold.ids" "$$dir/warm.ids"

.PHONY: codec-roof-slice
codec-roof-slice:
	mkdir -p ../artifacts/codec/roof-slice
	./scripts/bend Examples/RunCodecRoofSlice.bend -o ../artifacts/codec/roof-slice/run
	@set -e; dir=../artifacts/codec/roof-slice; \
	for mode in eight eight-warm seven seven-warm; do \
		(ulimit -t 35 && "$$dir/run" "$$mode") > "$$dir/$$mode.log"; \
		cat "$$dir/$$mode.log"; \
		sed -n '/^ids=/p' "$$dir/$$mode.log" > "$$dir/$$mode.ids"; \
	done; \
	diff -u "$$dir/eight.ids" "$$dir/eight-warm.ids"; \
	diff -u "$$dir/seven.ids" "$$dir/seven-warm.ids"


.PHONY: codec-roof-retry
codec-roof-retry:
	mkdir -p ../artifacts/codec/roof-retry
	./scripts/bend Examples/RunCodecRoofRetry.bend -o ../artifacts/codec/roof-retry/run
	(ulimit -t 25 && ../artifacts/codec/roof-retry/run)
