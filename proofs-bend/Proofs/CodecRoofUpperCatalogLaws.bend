import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words

# 238. Canonical catalog totals of the native upper word

def accumulate(stats: Catalog.BoardStats,prior: Options.Metrics) -> Options.Metrics:
  Catalog.Stats{_,_,cells,holes} = stats
  Options.Metrics{charged,occupied} = prior
  Options.Metrics{Nat.add(charged,holes),Nat.add(occupied,cells)}

# Guarantees: the native upper trace's physical hole and occupied-cell totals are the catalog's totals for the identical upper columns.
# Why it matters: the hole label and parity in the reference count use the same observations as the full-board catalog budget.
law codec_roof_upper_catalog_totals:
  for +upper: Words.Layout()
  for +prior: Options.Metrics
  {Trace.measure(upper,prior) == accumulate(Catalog.measure(upper),prior) : Options.Metrics}
