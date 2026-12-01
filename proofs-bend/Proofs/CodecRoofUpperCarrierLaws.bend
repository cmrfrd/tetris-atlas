import Base
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofUpperWordsLaws.bend as Words

# 231. Rectangular carriers of materialized upper bands

def Represented(+width: Nat,+raw: Words.Layout()) -> Data:
  Sigma<&2,&2,Grid.Grid(width,8n),grid => {Grid.native_columns(width,8n,grid) == raw : Words.Layout()}>

# Guarantees: every emitted upper layout has exactly ten columns of eight cells, and packing its typed grid returns the original native words.
# Why it matters: reconstructing a counted upper layout cannot discard any high bits or manufacture missing columns.
law codec_roof_upper_layout_carriers:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +holes: Nat
  for +odd: Bool
  Lower.All(~Nat,~Words.Layout(),~Represented,10n,Weighted.layouts(prefix,cap,holes,odd))
