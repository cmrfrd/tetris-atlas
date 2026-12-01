import Base
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofCorrectionCountLaws.bend as Schedule
import ./CodecRoofDot.bend as Dot
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofStageBudget.bend as Fit

# 277. Canonical roof histogram weights across the prefix schedule

type Leaf is Data:
  Leaf{model: Polynomial.Polynomial,cap: Nat,border: Frontier.Border,cursor: Upper.Cursor}

def query(+cap: Nat,+border: Frontier.Border,+h: Nat,p: Bool) -> Raw.Query:
  Raw.Query{Packed.slot_depth(Upper.spectrum_slots(cap)),U32.from_nat(Bucket.slot(h,p)),cap,border}

def label(+leaf: Leaf,+h: Nat,+p: Bool) -> Nat:
  Leaf{_,cap,border,cursor} = leaf
  Raw.leaf(query(cap,border,h,p),cursor)

def weight(+leaf: Leaf,+h: Nat,+p: Bool) -> Nat:
  Leaf{model,cap,_,_} = leaf
  Budget.every(model,120n,120n,0n,h,Bool.pick(Nat,p,1n,0n),cap,2n)

type Scan is Data:
  Scan{leaf: Leaf,stages: +List<Upper.Stage>,options: +List<Upper.Byte>}

def count(+scan: Scan,+h: Nat,+p: Bool) -> Nat:
  Scan{Leaf{_,cap,border,cursor},stages,options} = scan
  Raw.recurrence(stages,options,cursor,query(cap,border,h,p))

def scan_weight(+scan: Scan,+h: Nat,+p: Bool) -> Nat:
  Scan{leaf,_,_} = scan
  weight(leaf,h,p)

def total(scan: Scan,size: Nat) -> Nat:
  Dot.dot(~Scan,~count,~scan_weight,scan,size)

# Guarantees: the weighted readout of all reserved native labels equals the canonical terminal sum of a bounded schedule.
# Why it matters: weighting each upper word at its terminal and weighting the grouped histogram are equivalent over the complete enumeration.
law codec_roof_canonical_histogram_weight_exact:
  for +model: Polynomial.Polynomial
  for +cap: Nat
  for +border: Frontier.Border
  for +stages: +List<Upper.Stage>
  for fit: Fit.Fits(0n,stages)
  for +bounded: Fit.StageFit(stages)
  {total(Scan{Leaf{model,cap,border,Upper.initial()},stages,Upper.head_options(stages)},1n+Nat.min(70n,cap)) ==
    Schedule.weighted(model,cap,border,stages,Upper.head_options(stages),Upper.initial()) : Nat}
