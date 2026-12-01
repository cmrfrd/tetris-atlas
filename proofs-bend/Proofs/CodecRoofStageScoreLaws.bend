import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofLabelScoreLaws.bend as Layer
import ./CodecRoofChoiceMassLaws.bend as Choice

# 159. Continuation scores for a column of original roof bytes

def destination(~C: Data,~project: Upper.Cursor -> Merge.Key,+column: U32,+byte: Upper.Byte,+source: Choice.Source<C>) -> Layer.AtKey<C>:
  Choice.Source{context,_,cursor,_} = source
  Layer.AtKey{context,project(Upper.with_column(cursor,column,byte))}

def open_score(~C: Data,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,
  +column: U32,+byte: Upper.Byte,+source: Choice.Source<C>,+holes: Nat,+odd: Bool) -> Nat:
  Upper.Byte{_,cost,cells} = byte
  Choice.Source{_,cap,_,_} = source
  Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap,
    destination(~C,~project,column,byte,source),holes,odd)

def gate(~C: Data,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+column: U32,+byte: Upper.Byte,+source: Choice.Source<C>,+holes: Nat,+odd: Bool) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: open_score(~C,~score,~project,column,byte,source,holes,odd)

def byte_score(~C: Data,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +byte: Upper.Byte,+source: Choice.Source<C>,+holes: Nat,+odd: Bool) -> Nat:
  +column = represent(byte)
  gate(~C,~score,~project,Choice.blocked(~C,source,column),column,byte,source,holes,odd)

def fixed_byte(~C: Data,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +source: Choice.Source<C>,+unit: Unit,+byte: Upper.Byte,+holes: Nat,+odd: Bool) -> Nat:
  byte_score(~C,~score,~project,~represent,byte,source,holes,odd)

def raw_score(~C: Data,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +raw: +List<Upper.Byte>,+source: Choice.Source<C>,+holes: Nat,+odd: Bool) -> Nat:
  Weight.sum_scores(~Unit,~Upper.Byte,~fixed_byte(~C,~score,~project,~represent,source),raw,Unit{},holes,odd)

def weighted_source(~C: Data,~mass: Digits.Number -> Nat,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +source: Choice.Source<C>,+raw: +List<Upper.Byte>,bins: +List<Weights.Bin>) -> Nat:
  Weight.weight(~Unit,~(_ => mass),~Weight.sum_scores(~Unit,~Upper.Byte,~fixed_byte(~C,~score,~project,~represent,source),raw),Unit{},bins)

# Guarantees: the grouped scan's source-slot contribution equals one weighted sum using the combined score of the original bytes.
# Why it matters: each source label's continuation score is defined independently of the source table's stored counts.
law codec_roof_grouped_source_score:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Layer.Score(~C)
  for ~project: Upper.Cursor -> Merge.Key
  for ~represent: Upper.Byte -> U32
  for +source: Choice.Source<C>
  for +raw: +List<Upper.Byte>
  for +bins: +List<Weights.Bin>
  {Choice.grouped(~C,~Layer.measure(~C,~mass,~score),~project,Choice.View{source,bins},Groups.choices(~represent,raw)) ==
    weighted_source(~C,~mass,~score,~project,~represent,source,raw,bins) : Nat}

# Guarantees: equal ceiling bits, hole charges and cell parity give equal continuation scores inside one relaxed geometry group.
# Why it matters: the backward score can count identical contributions with multiplicity independently of the coefficient table.
law codec_roof_relaxed_charge_score:
  for ~C: Data
  for ~score: Layer.Score(~C)
  for +source: Choice.Source<C>
  for +column: U32
  for +a: U32
  for +b: U32
  for +cost: Nat
  for +cells: Nat
  for +other: Nat
  for +holes: Nat
  for +odd: Bool
  for ceiling: {Cells.cell(U32.shln(a,12n),19n) == Cells.cell(U32.shln(b,12n),19n) : Bool}
  for parity: {Nat.is_eq(Nat.mod(cells,2n),1n) == Nat.is_eq(Nat.mod(other,2n),1n) : Bool}
  {gate(~C,~score,~Merge.relaxed_key,Choice.blocked(~C,source,column),column,Upper.Byte{a,cost,cells},source,holes,odd) ==
    gate(~C,~score,~Merge.relaxed_key,Choice.blocked(~C,source,column),column,Upper.Byte{b,cost,other},source,holes,odd) : Nat}
