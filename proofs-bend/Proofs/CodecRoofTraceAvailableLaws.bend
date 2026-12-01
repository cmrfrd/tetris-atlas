import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofUpperWordsLaws.bend as Words

# 220. Availability of every eligible native upper word

def Chosen(+layout: Words.Layout(),+selected: Maybe<&2,+List<Upper.Byte>>) -> Data:
  Sigma<&2,&2,+List<Upper.Byte>,word => Sigma<&2,&2,
    {selected == Some{word} : Maybe<&2,+List<Upper.Byte>>},_ => {Upper.codes(word) == layout : Words.Layout()}>>

# Guarantees: every in-range upper layout that satisfies the compiled prefix masks is selected, with those exact byte codes in order.
# Why it matters: an eligible physical layout cannot disappear from the roof count because replay could not find its columns.
law codec_roof_prefix_upper_word_available:
  for +prefix: +List<Bool>
  for +layout: Words.Layout()
  for range: {Upper.tall_bytes(layout) == True{} : Bool}
  for fits: {Upper.fits_masks(12n,Upper.masks(10n,prefix),layout) == True{} : Bool}
  Chosen(layout,Choice.chosen(prefix,layout))
