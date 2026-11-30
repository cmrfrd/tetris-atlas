#!/bin/sh
# Join public Bend declarations to their checked bodies using their names.
set -eu
cd -- "$(dirname -- "$0")/.."

PROOF_QUERY=${1-${QUERY-}} awk '
/^def Laws\.[[:alnum:]_]+/ {
    name = $2
    sub(/^Laws\./, "", name)
    sub(/[^[:alnum:]_].*$/, "", name)
    body[name] = FILENAME ":" FNR
    next
}
/^# [0-9][0-9][0-9]*\. / {
    section = substr($0, 3)
    guarantee = ""
}
/^# Guarantees: / { guarantee = substr($0, 15) }
/^law [[:alnum:]_]+:/ {
    name = $2
    sub(/:$/, "", name)
    key = name
    gsub(/_/, " ", key)
    if (name in body) {
        location = body[name]
        delete body[name]
    } else {
        location = "missing proof body"
        status = 1
    }
    if (index(tolower(section " " key " " name " " guarantee), tolower(ENVIRON["PROOF_QUERY"]))) {
        if (section != previous) {
            if (previous != "") print ""
            print section
            previous = section
        }
        printf "%s  %s  %s\n", FILENAME ":" FNR, location, name
        if (guarantee != "") printf "  %s\n", guarantee
    }
    guarantee = ""
}
END {
    for (name in body) {
        print body[name] "  missing law declaration: " name
        status = 1
    }
    exit status
}
' PROOF.bend Proofs/StrategyVerification.bend Proofs/ReturnSearchVerification.bend Proofs/Value.bend Proofs/Linear.bend Proofs/Markov.bend Proofs/Process.bend Proofs/Choice.bend Proofs/BoardCodec.bend Proofs/CodecCatalog.bend Proofs/CodecOptimization.bend Proofs/CodecHoleFree.bend Proofs/CodecResidual.bend Proofs/CodecCounting.bend Proofs/CodecArithmetic.bend Proofs/CodecModular.bend Proofs/CodecMass.bend Proofs/CodecPacked.bend Proofs/CodecImageCheck.bend Proofs/CodecWide.bend Proofs/CodecFactored.bend Proofs/CodecConvolution.bend Proofs/CodecFactorOrder.bend Proofs/CodecCap.bend Proofs/CodecCacheDomain.bend Proofs/CodecBinomial.bend Proofs/CodecRowSweep.bend Proofs/CodecDigits.bend Proofs/CodecDigitsFactored.bend Proofs/CodecDigitSubtract.bend Proofs/CodecWideRoute.bend Proofs/CodecWideSelect.bend Proofs/CodecWideRank.bend Proofs/CodecResidualReady.bend Proofs/CodecFreeRows.bend Proofs/CodecFreeArithmetic.bend Proofs/CodecHoleBound.bend Proofs/CodecPrefixCharge.bend Proofs/CodecReachability.bend Proofs/CodecRoof.bend Proofs/CodecRoofLocal.bend Proofs/CodecRoofProfile.bend Proofs/CodecRoofBand.bend Proofs/CodecRoofBandDecision.bend Proofs/CodecRoofWindow.bend Proofs/CodecRoofBoard.bend Proofs/CodecRoofTop.bend Proofs/CodecRoofUpper.bend Proofs/CodecRoofRawCount.bend Proofs/CodecRoofForwardCount.bend Proofs/CodecRoofForwardProjection.bend Proofs/CodecRoofByteBound.bend Proofs/CodecRoofMerge.bend Proofs/CodecRoofLayout.bend Proofs/CodecRoofSpan.bend Proofs/CodecRoofSpanWrite.bend Proofs/CodecRoofSpanInsert.bend Proofs/CodecRoofSpanScan.bend Proofs/CodecRoofLayer.bend Proofs/CodecRoofSchedule.bend Proofs/CodecRoofClass.bend Proofs/CodecRoofRepresentative.bend Proofs/CodecRoofWeights.bend Proofs/CodecRoofWeighted.bend Proofs/CodecRoofShiftPreimage.bend Proofs/CodecRoofWeightsFactored.bend Proofs/CodecRoofEmit.bend Proofs/CodecRoofEmitMass.bend Proofs/CodecRoofEmitBounds.bend Proofs/CodecRoofInsertEffect.bend Proofs/CodecArrayMass.bend Proofs/CodecArrayOrder.bend Proofs/CodecRoofSpanOrder.bend Proofs/CodecRoofSpanTotal.bend Proofs/CodecRoofLayerObservation.bend Proofs/CodecRoofInsertMass.bend Proofs/CodecRoofAdvanceMass.bend Proofs/CodecRoofGroupMass.bend Proofs/CodecRoofChoiceMass.bend Proofs/CodecRoofSpanMass.bend Proofs/CodecRoofLabelScore.bend Proofs/CodecRoofWeightedLayer.bend Proofs/CodecRoofStageScore.bend Proofs/CodecRoofTerminalMass.bend Proofs/CodecRoofTerminalChoiceMass.bend Proofs/CodecRoofTerminalSpanMass.bend Proofs/CodecArrayAll.bend Proofs/CodecRoofLayerSupport.bend Proofs/CodecRoofScanSupport.bend Proofs/CodecRoofScheduleBytes.bend Proofs/CodecRoofLayersSupport.bend Proofs/CodecRoofTerms.bend Proofs/CodecRoofGroups.bend Proofs/CodecRoofUnion.bend Proofs/CodecRoofDense.bend Proofs/CodecRoofDenseSelect.bend Proofs/CodecRoofDenseRank.bend Proofs/CodecRoofDenseBudget.bend Proofs/CodecRoofLeading.bend Proofs/CodecRoofPrefix.bend Proofs/CodecRoofCorrection.bend Proofs/CodecHistogram.bend Proofs/CodecHistogramIndex.bend Proofs/CodecHistogramMasked.bend Proofs/CodecArrayAddress.bend Proofs/CodecArrayUpdate.bend Proofs/CodecRoofFrontier.bend Proofs/CodecRoofFrontierWitness.bend Proofs/CodecRoofFrontierRoll.bend Proofs/CodecRoofRun.bend Proofs/CodecRoofCount.bend Proofs/CodecRoofBandCount.bend Proofs/CodecCapGap.bend Proofs/CodecCapPrefix.bend Proofs/CodecCapLanguage.bend Proofs/CodecCapColumns.bend Proofs/CodecCapBoard.bend Proofs/CodecCapDisjoint.bend Proofs/CodecCapUnion.bend Proofs/CodecCapPhysical.bend Proofs/CodecCapHistory.bend Proofs/CodecCapCarrier.bend Proofs/CodecCapStats.bend Proofs/CodecCapDifference.bend Proofs/CodecCapEarlier.bend Proofs/CodecCapRank.bend Proofs/CodecCapSelect.bend Proofs/CodecCapSplit.bend Proofs/CodecCapSplitPhysical.bend Proofs/CodecCapSplitDisjoint.bend Proofs/CodecCapSplitColumn.bend Proofs/CodecCapSplitStats.bend Proofs/CodecCapMixed.bend Proofs/CodecCapMixedSafety.bend Proofs/CodecCapMixedDifference.bend Proofs/CodecExclusionWalk.bend Proofs/CodecCapMixedQuery.bend Proofs/CodecExclusionSelect.bend Proofs/CodecCapMixedSelect.bend Proofs/CodecCapBound.bend Proofs/CodecDifference.bend Proofs/CodecStateDifference.bend \
    LAWS.bend Proofs/StrategyLaws.bend Proofs/ReturnSearchLaws.bend Proofs/ValueLaws.bend Proofs/LinearLaws.bend Proofs/MarkovLaws.bend Proofs/ProcessLaws.bend Proofs/ChoiceLaws.bend Proofs/BoardCodecLaws.bend Proofs/CodecCatalogLaws.bend Proofs/CodecOptimizationLaws.bend Proofs/CodecHoleFreeLaws.bend Proofs/CodecResidualLaws.bend Proofs/CodecCountingLaws.bend Proofs/CodecArithmeticLaws.bend Proofs/CodecModularLaws.bend Proofs/CodecMassLaws.bend Proofs/CodecPackedLaws.bend Proofs/CodecImageCheckLaws.bend Proofs/CodecWideLaws.bend Proofs/CodecFactoredLaws.bend Proofs/CodecConvolutionLaws.bend Proofs/CodecFactorOrderLaws.bend Proofs/CodecCapLaws.bend Proofs/CodecCacheDomainLaws.bend Proofs/CodecBinomialLaws.bend Proofs/CodecRowSweepLaws.bend Proofs/CodecDigitsLaws.bend Proofs/CodecDigitsFactoredLaws.bend Proofs/CodecDigitSubtractLaws.bend Proofs/CodecWideRouteLaws.bend Proofs/CodecWideSelectLaws.bend Proofs/CodecWideRankLaws.bend Proofs/CodecResidualReadyLaws.bend Proofs/CodecFreeRowsLaws.bend Proofs/CodecFreeArithmeticLaws.bend Proofs/CodecHoleBoundLaws.bend Proofs/CodecPrefixChargeLaws.bend Proofs/CodecReachabilityLaws.bend Proofs/CodecRoofLaws.bend Proofs/CodecRoofLocalLaws.bend Proofs/CodecRoofProfileLaws.bend Proofs/CodecRoofBandLaws.bend Proofs/CodecRoofWindowLaws.bend Proofs/CodecRoofBoardLaws.bend Proofs/CodecRoofTopLaws.bend Proofs/CodecRoofUpperLaws.bend Proofs/CodecRoofRawCountLaws.bend Proofs/CodecRoofForwardCountLaws.bend Proofs/CodecRoofForwardProjectionLaws.bend Proofs/CodecRoofByteBoundLaws.bend Proofs/CodecRoofMergeLaws.bend Proofs/CodecRoofLayoutLaws.bend Proofs/CodecRoofSpanLaws.bend Proofs/CodecRoofSpanWriteLaws.bend Proofs/CodecRoofSpanInsertLaws.bend Proofs/CodecRoofSpanScanLaws.bend Proofs/CodecRoofLayerLaws.bend Proofs/CodecRoofScheduleLaws.bend Proofs/CodecRoofClassLaws.bend Proofs/CodecRoofRepresentativeLaws.bend Proofs/CodecRoofWeightsLaws.bend Proofs/CodecRoofWeightedLaws.bend Proofs/CodecRoofShiftPreimageLaws.bend Proofs/CodecRoofWeightsFactoredLaws.bend Proofs/CodecRoofEmitLaws.bend Proofs/CodecRoofEmitMassLaws.bend Proofs/CodecRoofEmitBoundsLaws.bend Proofs/CodecRoofInsertEffectLaws.bend Proofs/CodecArrayMassLaws.bend Proofs/CodecArrayOrderLaws.bend Proofs/CodecRoofSpanOrderLaws.bend Proofs/CodecRoofSpanTotalLaws.bend Proofs/CodecRoofLayerObservationLaws.bend Proofs/CodecRoofInsertMassLaws.bend Proofs/CodecRoofAdvanceMassLaws.bend Proofs/CodecRoofGroupMassLaws.bend Proofs/CodecRoofChoiceMassLaws.bend Proofs/CodecRoofSpanMassLaws.bend Proofs/CodecRoofLabelScoreLaws.bend Proofs/CodecRoofWeightedLayerLaws.bend Proofs/CodecRoofStageScoreLaws.bend Proofs/CodecRoofTerminalMassLaws.bend Proofs/CodecRoofTerminalChoiceMassLaws.bend Proofs/CodecRoofTerminalSpanMassLaws.bend Proofs/CodecArrayAllLaws.bend Proofs/CodecRoofLayerSupportLaws.bend Proofs/CodecRoofScanSupportLaws.bend Proofs/CodecRoofScheduleBytesLaws.bend Proofs/CodecRoofLayersSupportLaws.bend Proofs/CodecRoofTermsLaws.bend Proofs/CodecRoofGroupsLaws.bend Proofs/CodecRoofUnionLaws.bend Proofs/CodecRoofDenseLaws.bend Proofs/CodecRoofDenseSelectLaws.bend Proofs/CodecRoofDenseRankLaws.bend Proofs/CodecRoofDenseBudgetLaws.bend Proofs/CodecRoofLeadingLaws.bend Proofs/CodecRoofPrefixLaws.bend Proofs/CodecRoofCorrectionLaws.bend Proofs/CodecHistogramLaws.bend Proofs/CodecHistogramIndexLaws.bend Proofs/CodecHistogramMaskedLaws.bend Proofs/CodecArrayAddressLaws.bend Proofs/CodecArrayUpdateLaws.bend Proofs/CodecRoofFrontierLaws.bend Proofs/CodecRoofRunLaws.bend Proofs/CodecRoofCountLaws.bend Proofs/CodecRoofBandCountLaws.bend Proofs/CodecCapGapLaws.bend Proofs/CodecCapPrefixLaws.bend Proofs/CodecCapLanguageLaws.bend Proofs/CodecCapColumnsLaws.bend Proofs/CodecCapBoardLaws.bend Proofs/CodecCapDisjointLaws.bend Proofs/CodecCapUnionLaws.bend Proofs/CodecCapPhysicalLaws.bend Proofs/CodecCapHistoryLaws.bend Proofs/CodecCapCarrierLaws.bend Proofs/CodecCapStatsLaws.bend Proofs/CodecCapDifferenceLaws.bend Proofs/CodecCapEarlierLaws.bend Proofs/CodecCapRankLaws.bend Proofs/CodecCapSelectLaws.bend Proofs/CodecCapSplitLaws.bend Proofs/CodecCapSplitPhysicalLaws.bend Proofs/CodecCapSplitDisjointLaws.bend Proofs/CodecCapSplitColumnLaws.bend Proofs/CodecCapSplitStatsLaws.bend Proofs/CodecCapMixedLaws.bend Proofs/CodecCapMixedSafetyLaws.bend Proofs/CodecCapMixedDifferenceLaws.bend Proofs/CodecExclusionWalkLaws.bend Proofs/CodecCapMixedQueryLaws.bend Proofs/CodecExclusionSelectLaws.bend Proofs/CodecCapMixedSelectLaws.bend Proofs/CodecCapBoundLaws.bend Proofs/CodecDifferenceLaws.bend Proofs/CodecStateDifferenceLaws.bend
