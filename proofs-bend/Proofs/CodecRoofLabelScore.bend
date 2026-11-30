import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofWeighted.bend as WeightedProof
import ./CodecRoofWeightedLaws.bend as Weighted
import ./CodecRoofLayerObservation.bend as Observation
import ./CodecRoofLabelScoreLaws.bend as Laws

def Laws.codec_roof_byte_weight_pullback(C,mass,score,project,context,cap,cursor,column,byte,bins):
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  Weighted.codec_roof_shift_observation(~Laws.AtKey<C>,~(_ => mass),~Laws.at_key(~C,~score),Laws.AtKey{context,key},
    cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap,bins)
