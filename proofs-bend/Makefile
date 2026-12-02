.PHONY: verify-roof-charged-correction verify-roof-charged-digits verify-roof-charged-join verify-roof-subtree verify-roof-structural-capacity verify-roof-correction-population verify-roof-correction-root verify-roof-prepared-masks verify-roof-relaxed-leaf verify-roof-relaxed-join verify-roof-bins verify-roof-canonical verify-roof-receipt verify-roof-direct bootstrap check test proof-index guide version verdict overnight-return diagnostic-return fair-return profile-return-lanes codec-snapshot codec-hole-free codec-memo codec-arithmetic codec-modular codec-mass codec-packed codec-image codec-wide codec-factored codec-row-sweep codec-row-sweep-wide codec-reachability codec-cap-gap codec-height-count codec-cap-prefix codec-cap-family-bench codec-cap-mixed-bench codec-cap-one-hole codec-roof-survey codec-roof-count

ENTRIES = PROOF.bend Proofs/StrategyVerification.bend Proofs/ReturnSearchVerification.bend \
          Proofs/Value.bend Proofs/Linear.bend Proofs/Markov.bend Proofs/Process.bend Proofs/Choice.bend Proofs/CodecCatalog.bend Proofs/CodecHoleFree.bend Proofs/CodecResidual.bend Proofs/CodecArithmetic.bend Proofs/CodecModular.bend Proofs/CodecMass.bend Proofs/CodecPacked.bend Proofs/CodecImageCheck.bend Proofs/CodecWide.bend Proofs/CodecFactored.bend Proofs/CodecConvolution.bend Proofs/CodecFactorOrder.bend Proofs/CodecCap.bend Proofs/CodecCacheDomain.bend Proofs/CodecBinomial.bend Proofs/CodecRowSweepTrackedArithmetic.bend Proofs/CodecDigits.bend Proofs/CodecDigitsFactored.bend Proofs/CodecDigitScale.bend Proofs/CodecDigitSubtract.bend Proofs/CodecWideRoute.bend Proofs/CodecWideSelect.bend Proofs/CodecWideRank.bend Proofs/CodecResidualReady.bend Proofs/CodecFreeRows.bend Proofs/CodecWeightedPascal.bend Proofs/CodecFreePhysical.bend Proofs/CodecFreeArithmetic.bend Proofs/CodecHoleBound.bend Proofs/CodecPrefixCharge.bend Proofs/CodecReachability.bend Proofs/CodecRoof.bend Proofs/CodecRoofLocal.bend Proofs/CodecRoofProfile.bend Proofs/CodecRoofBoard.bend Proofs/CodecRoofTop.bend Proofs/CodecRoofUpper.bend Proofs/CodecRoofRawCount.bend Proofs/CodecRoofUpperWords.bend Proofs/CodecRoofUpperMembership.bend Proofs/CodecRoofUpperTrace.bend Proofs/CodecRoofUpperPhysicalBin.bend Proofs/CodecRoofLayoutWeight.bend Proofs/CodecRoofUpperOptions.bend Proofs/CodecRoofForwardCount.bend Proofs/CodecRoofForwardProjection.bend Proofs/CodecRoofForwardScore.bend Proofs/CodecRoofForwardSelector.bend Proofs/CodecRoofForwardBounds.bend Proofs/CodecRoofLabelRead.bend Proofs/CodecRoofReferenceLabel.bend Proofs/CodecRoofByteBound.bend Proofs/CodecRoofMerge.bend Proofs/CodecRoofLayout.bend Proofs/CodecRoofSpan.bend Proofs/CodecRoofSpanWrite.bend Proofs/CodecRoofSpanInsert.bend Proofs/CodecRoofSpanScan.bend Proofs/CodecRoofLayer.bend Proofs/CodecRoofSchedule.bend Proofs/CodecRoofClass.bend Proofs/CodecRoofRepresentative.bend Proofs/CodecRoofWeights.bend Proofs/CodecRoofWeighted.bend Proofs/CodecRoofShiftPreimage.bend Proofs/CodecRoofWeightsFactored.bend Proofs/CodecRoofEmit.bend Proofs/CodecRoofEmitMass.bend Proofs/CodecRoofEmitBounds.bend Proofs/CodecRoofInsertEffect.bend Proofs/CodecArrayMass.bend Proofs/CodecArrayOrder.bend Proofs/CodecRoofSpanOrder.bend Proofs/CodecRoofSpanTotal.bend Proofs/CodecRoofLayerObservation.bend Proofs/CodecRoofInsertMass.bend Proofs/CodecRoofAdvanceMass.bend Proofs/CodecRoofGroupMass.bend Proofs/CodecRoofChoiceMass.bend Proofs/CodecRoofSpanMass.bend Proofs/CodecRoofLabelScore.bend Proofs/CodecRoofWeightedLayer.bend Proofs/CodecRoofStageScore.bend Proofs/CodecRoofWholeSource.bend Proofs/CodecRoofCompletedStage.bend Proofs/CodecRoofTerminalMass.bend Proofs/CodecRoofTerminalChoiceMass.bend Proofs/CodecRoofTerminalScore.bend Proofs/CodecRoofTerminalSpanMass.bend Proofs/CodecRoofCompletedTerminal.bend Proofs/CodecRoofBackward.bend Proofs/CodecRoofBackwardAgreement.bend Proofs/CodecRoofDirectStep.bend Proofs/CodecRoofDirectSelector.bend Proofs/CodecRoofSchedulerScore.bend Proofs/CodecRoofNativeKey.bend Proofs/CodecRoofNativeReference.bend Proofs/CodecArrayAll.bend Proofs/CodecRoofLayerSupport.bend Proofs/CodecRoofScanSupport.bend Proofs/CodecRoofScheduleBytes.bend Proofs/CodecRoofLayersSupport.bend Proofs/CodecRoofTerms.bend Proofs/CodecRoofTermSelect.bend Proofs/CodecRoofGroups.bend Proofs/CodecRoofUnion.bend Proofs/CodecRoofDense.bend Proofs/CodecRoofDenseSelect.bend Proofs/CodecRoofDenseRank.bend Proofs/CodecRoofDenseBudget.bend Proofs/CodecRoofLeading.bend Proofs/CodecRoofPrefix.bend Proofs/CodecRoofPrefixConsistency.bend Proofs/CodecRoofCorrection.bend Proofs/CodecRoofRecursiveCorrection.bend Proofs/CodecRoofCorrectionGuards.bend Proofs/CodecRoofRowPartition.bend Proofs/CodecRoofRelaxedPopulation.bend Proofs/CodecRoofRelaxedMasks.bend Proofs/CodecRoofRelaxedWeight.bend Proofs/CodecRoofSparseWeight.bend Proofs/CodecRoofRelaxedEmpty.bend Proofs/CodecHistogram.bend Proofs/CodecHistogramIndex.bend Proofs/CodecHistogramMasked.bend Proofs/CodecArrayAddress.bend Proofs/CodecArrayUpdate.bend Proofs/CodecRoofFrontierRoll.bend Proofs/CodecRoofRun.bend Proofs/CodecRoofCount.bend Proofs/CodecRoofBandCount.bend Proofs/CodecRoofBandDigits.bend Proofs/CodecRoofFactorBounds.bend Proofs/CodecRoofLowerDigits.bend Proofs/CodecRoofBinDigits.bend Proofs/CodecRoofHistogramDigits.bend Proofs/CodecRoofRelaxedCeiling.bend Proofs/CodecRoofLowerCeiling.bend Proofs/CodecDigitPower.bend Proofs/CodecRoofBandFoldDigits.bend Proofs/CodecRoofBandBudget.bend Proofs/CodecRoofJointBudget.bend Proofs/CodecRoofBandSum.bend Proofs/CodecRoofBandPairs.bend Proofs/CodecRoofReferenceTerms.bend Proofs/CodecRoofReferenceSum.bend Proofs/CodecRoofReferenceMerge.bend Proofs/CodecRoofSpectrumShape.bend Proofs/CodecRoofPrefixBand.bend Proofs/CodecRoofLowerScatter.bend Proofs/CodecRoofLowerLayer.bend Proofs/CodecRoofLowerAddress.bend Proofs/CodecRoofLowerSupport.bend Proofs/CodecRoofLowerSweep.bend Proofs/CodecRoofLowerPolynomial.bend Proofs/CodecRoofPopulation.bend Proofs/CodecRoofWeightedPolynomial.bend Proofs/CodecRoofPhysicalRow.bend Proofs/CodecRoofAssemblies.bend Proofs/CodecRoofAssemblyMembers.bend Proofs/CodecRoofAssemblyChoices.bend Proofs/CodecRoofAssemblySweep.bend Proofs/CodecRoofGrid.bend Proofs/CodecRoofNativeRows.bend Proofs/CodecRoofNativeEligibility.bend Proofs/CodecRoofBands.bend Proofs/CodecRoofBandStats.bend Proofs/CodecRoofBandPrefix.bend Proofs/CodecRoofRowMasks.bend Proofs/CodecRoofBandRows.bend Proofs/CodecRoofTerminalRows.bend Proofs/CodecRoofTraceChoice.bend Proofs/CodecRoofTraceRoll.bend Proofs/CodecRoofTraceRoof.bend Proofs/CodecRoofTraceAvailable.bend Proofs/CodecRoofTraceRange.bend Proofs/CodecRoofFullTrace.bend Proofs/CodecRoofTraceAdmission.bend Proofs/CodecRoofTraceGuarded.bend Proofs/CodecRoofBinGate.bend Proofs/CodecRoofFullBin.bend Proofs/CodecRoofBinRows.bend Proofs/CodecRoofBoardPairs.bend Proofs/CodecRoofPairLabels.bend Proofs/CodecRoofPairMembership.bend Proofs/CodecRoofFullPairs.bend Proofs/CodecRoofLowerCarrier.bend Proofs/CodecRoofUpperCarrier.bend Proofs/CodecRoofPairCarrier.bend Proofs/CodecRoofNativeProjection.bend Proofs/CodecRoofProjectedPair.bend Proofs/CodecRoofGridPopulation.bend Proofs/CodecRoofLowerGate.bend Proofs/CodecRoofPhysicalLower.bend Proofs/CodecRoofUpperCatalog.bend Proofs/CodecRoofCatalogBudget.bend Proofs/CodecRoofOccupiedCeiling.bend Proofs/CodecRoofPlayableGrid.bend Proofs/CodecRoofPrefixBins.bend Proofs/CodecRoofAdaptiveMiddle.bend Proofs/CodecRoofDirectTerms.bend Proofs/CodecRoofMissingOptions.bend Proofs/CodecRoofAcceptedLabel.bend Proofs/CodecRoofCatalogStructure.bend Proofs/CodecRoofCanonicalGate.bend Proofs/CodecCapGap.bend Proofs/CodecCapPrefix.bend Proofs/CodecCapLanguage.bend Proofs/CodecCapColumns.bend Proofs/CodecCapBoard.bend Proofs/CodecCapDisjoint.bend Proofs/CodecCapUnion.bend Proofs/CodecCapPhysical.bend Proofs/CodecCapHistory.bend Proofs/CodecCapCarrier.bend Proofs/CodecCapStats.bend Proofs/CodecCapDifference.bend Proofs/CodecCapEarlier.bend Proofs/CodecCapRank.bend Proofs/CodecCapSelect.bend Proofs/CodecCapSplit.bend Proofs/CodecCapSplitPhysical.bend Proofs/CodecCapSplitDisjoint.bend Proofs/CodecCapSplitColumn.bend Proofs/CodecCapSplitStats.bend Proofs/CodecCapMixed.bend Proofs/CodecCapMixedSafety.bend Proofs/CodecCapMixedDifference.bend Proofs/CodecExclusionWalk.bend Proofs/CodecCapMixedQuery.bend Proofs/CodecExclusionSelect.bend Proofs/CodecCapMixedSelect.bend Proofs/CodecCapBound.bend Proofs/CodecDifference.bend Proofs/CodecStateDifference.bend Examples/RunCodecReachability.bend Examples/RunCodecRoofSurvey.bend Examples/RunCodecRoofCount.bend Examples/RunCodecRoofBandCount.bend Examples/RunCodecRoofUpper.bend Examples/RunCodecRoofMerge.bend Examples/RunCodecRoofDense.bend Examples/RunCodecRoofLeading.bend Examples/RunCodecCapGapWide.bend Examples/RunCodecCapFamilyBench.bend Examples/RunCodecCapOneHole.bend Examples/RunCodecHeightCount.bend Examples/RunCodecCapPrefix.bend Examples/ALL.bend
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

bootstrap:
	./scripts/bootstrap.sh

check:
	@for entry in $(ENTRIES); do \
		printf 'Checking %s\n' "$$entry"; \
		./scripts/check.sh "$$entry" || exit 1; \
	done

test: check
	@./scripts/proof-index.sh "" >/dev/null
	./scripts/check-negative.sh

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
