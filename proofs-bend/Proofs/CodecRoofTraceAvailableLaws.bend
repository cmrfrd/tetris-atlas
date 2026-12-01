import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofTerminalRowsLaws.bend as Terminal
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofUpperWordsLaws.bend as Words

# 220. Availability of every eligible native upper word

def byte_range(+bits: U32) -> Bool:
  +code = U32.to_nat(bits)
  Bool.and(Nat.is_le(16n,code),Nat.is_lt(code,256n))

def tall_bytes(layout: Words.Layout()) -> Bool:
  match layout:
    case Nil{}: True{}
    case Con{bits,rest}: Bool.and(byte_range(bits),tall_bytes(rest))

def Chosen(+layout: Words.Layout(),+selected: Maybe<&2,+List<Upper.Byte>>) -> Data:
  Sigma<&2,&2,+List<Upper.Byte>,word => Sigma<&2,&2,
    {selected == Some{word} : Maybe<&2,+List<Upper.Byte>>},_ => {Terminal.codes(word) == layout : Words.Layout()}>>

# Guarantees: every in-range upper layout that satisfies the compiled prefix masks is selected, with those exact byte codes in order.
# Why it matters: an eligible physical layout cannot disappear from the roof count because replay could not find its columns.
law codec_roof_prefix_upper_word_available:
  for +prefix: +List<Bool>
  for +layout: Words.Layout()
  for range: {tall_bytes(layout) == True{} : Bool}
  for fits: {Upper.fits_masks(12n,Upper.masks(10n,prefix),layout) == True{} : Bool}
  Chosen(layout,Choice.chosen(prefix,layout))
