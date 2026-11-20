import Base
import ../Tetris/Game.bend as G
import ./History.bend as H
import ./BagHistory.bend as B
import ./BagRun.bend as R

def effective(+mask: U32) -> U32:
  G.refill(mask, U32.is_zero(mask))

# The partial bag is viewed just before its next draw: exhausted zero offers
# a fresh full bag. The original continuous trace retains its actual end mask.
type BagPartition<-records: +List<H.BagDraw>, -end: U32> is Type:
  BagPartition{bags: +List<+List<H.BagDraw>>, partial: +List<H.BagDraw>,
    cover: {records == R.append(R.flatten(bags), partial) : +List<H.BagDraw>},
    complete: B.Batches(bags), remainder: H.Epoch(127, partial, effective(end))}
