import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofPairCarrierLaws.bend as Carrier
import ./CodecRoofPairMembershipLaws.bend as Membership
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofWeightedPolynomialLaws.bend as Join

# 235. Explicit physical board population for a roof prefix

def FullGrid(+rows: Nat,+width: Nat) -> Data:
  Grid.Grid(width,Nat.add(rows,8n))

def restore_all(+rows: Nat,+width: Nat,pairs: +List<Pairs.BandPair>) -> +List<FullGrid(rows,width)>:
  match pairs:
    case Nil{}: []
    case Con{head,tail}: Con{Carrier.reconstruct(rows,width,head),restore_all(rows,width,tail)}

def population(+prefix: +List<Bool>,+rows: Nat,+cap: Nat) -> +List<FullGrid(rows,10n)>:
  restore_all(rows,10n,Pairs.all_pairs(prefix,rows,10n,cap,Upper.masks(10n,prefix)))

def same(+rows: Nat,+width: Nat,a: FullGrid(rows,width),b: FullGrid(rows,width)) -> Bool:
  Pairs.same(Carrier.project(rows,width,a),Carrier.project(rows,width,b))

def copies(+rows: Nat,+width: Nat,+board: FullGrid(rows,width),population: +List<FullGrid(rows,width)>) -> Nat:
  match population:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Bool.pick(Nat,same(rows,width,board,head),1n,0n),copies(rows,width,board,tail))

# Guarantees: the board comparator accepts exactly equal cell assignments.
# Why it matters: an occurrence in the explicit population is an occurrence of that actual board.
law codec_roof_grid_same_sound:
  for +rows: Nat
  for +width: Nat
  for +a: FullGrid(rows,width)
  for +b: FullGrid(rows,width)
  for checked: {same(rows,width,a,b) == True{} : Bool}
  {a == b : FullGrid(rows,width)}

# Guarantees: comparing a board to itself succeeds.
# Why it matters: the occurrence count includes every copy of the exact queried cell assignment.
law codec_roof_grid_same_self:
  for +rows: Nat
  for +width: Nat
  for +board: FullGrid(rows,width)
  {same(rows,width,board,board) == True{} : Bool}

# Guarantees: the complete weighted reference sum counts the explicitly reconstructed physical boards.
# Why it matters: the reference prefix sum can be related to a board population via exact, reversible representation changes.
law codec_roof_grid_population_length:
  for +prefix: +List<Bool>
  for +rows: Nat
  for +cap: Nat
  {List.length(&2,FullGrid(rows,10n),population(prefix,rows,cap)) ==
    Weighted.layout_total(prefix,Assembly.assembled_model(rows,10n,Upper.masks(10n,prefix)),
      Join.area(rows,10n),cap,Join.modulus(10n),1n+Terms.max_holes(cap),0n,0n) : Nat}

def accepted(+prefix: +List<Bool>,+rows: Nat,+cap: Nat,board: FullGrid(rows,10n)) -> Nat:
  +fixed = Upper.masks(10n,prefix)
  +area = Join.area(rows,10n)
  +cols = Grid.native_columns(10n,Nat.add(rows,8n),board)
  +top = Upper.shifted_layout(rows,cols)
  +target = Sweep.inspected(rows,1n+area,10n,fixed,Sweep.native_rows(rows,fixed,cols))
  Membership.expected(area,cap,Join.modulus(10n),top,target,Membership.geometry(prefix,top))

# Guarantees: a queried board occurs once or zero times in the reconstructed population according to its exact upper trace and inspected lower budget.
# Why it matters: the list counted by the reference sum contains no duplicate physical board and has a pointwise condition for completeness.
law codec_roof_grid_population_occurrences:
  for +prefix: +List<Bool>
  for +rows: Nat
  for +cap: Nat
  for +board: FullGrid(rows,10n)
  for +inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}
  {copies(rows,10n,board,population(prefix,rows,cap)) == accepted(prefix,rows,cap,board) : Nat}

# Guarantees: under the weighted-bin and native-budget contracts, an exact native receipt carries the physical board count. Deferred receipts preserve their work and peak counters.
# Why it matters: the native codec can certify the explicit population size without materializing its boards.
law codec_roof_grid_population_receipt:
  for ~mass: Digits.Number -> Nat
  for +prefix: +List<Bool>
  for +rows: Nat
  for +cap: Nat
  for +fuel: Nat
  for spectrum: Merge.Spectrum
  for -report: Merge.Report
  for weighted: Weighted.Agrees(~mass,prefix,Assembly.assembled_model(rows,10n,Upper.masks(10n,prefix)),
    Join.area(rows,10n),cap,Join.modulus(10n),spectrum)
  for native: Budget.Receipt(~mass,Assembly.assembled_model(rows,10n,Upper.masks(10n,prefix)),
    Join.area(rows,10n),cap,Join.modulus(10n),fuel,spectrum,report)
  Weighted.Receipt(~mass,List.length(&2,FullGrid(rows,10n),population(prefix,rows,cap)),fuel,spectrum,report)
