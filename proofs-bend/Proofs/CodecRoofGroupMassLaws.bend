import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ./CodecRoofAdvanceMassLaws.bend as Mass

# 141. Exact intermediate counts from grouped roof choices

def bytes_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+cap: Nat,
  +cursor: Upper.Cursor,+column: U32,bytes: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  match bytes:
    case Nil{}: 0n
    case Con{head,rest}:
      Nat.add(Mass.shifted_amount(~mass,~project,wanted,holes,odd,cap,cursor,column,head,bins),
        bytes_amount(~mass,~project,wanted,holes,odd,cap,cursor,column,rest,bins))

def RunningTotal(~observe: Merge.Layer -> Nat,+total: Nat,state: Merge.Metered) -> Data:
  match state:
    case Merge.Running{_,Merge.More{layer}}: {observe(layer) == total : Nat}
    case Merge.Running{_,Merge.Last{_}}: Empty
    case _: Unit

def choice_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+wanted: Merge.Key,+holes: Nat,+odd: Bool,+cap: Nat,+cursor: Upper.Cursor,
  +column: U32,raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: bytes_amount(~mass,~project,wanted,holes,odd,cap,cursor,column,raw,bins)

def groups_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +wanted: Merge.Key,+holes: Nat,+odd: Bool,+cap: Nat,+cursor: Upper.Cursor,
  +shapes: +List<Game.Shape>,options: +List<Groups.Choice>,+bins: +List<Weights.Bin>) -> Nat:
  match options:
    case Nil{}: 0n
    case Con{Groups.Choice{+column,_,raw},rest}:
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      Nat.add(choice_amount(~mass,~project,blocked,wanted,holes,odd,cap,cursor,column,raw,bins),
        groups_amount(~mass,~project,wanted,holes,odd,cap,cursor,shapes,rest,bins))

# Guarantees: a complete grouped expansion increases each observed layer total by the sum of the admitted original bytes.
# Why it matters: repeated keys and rejected groups are accounted for by the actual native fuel and merge loop.
law codec_roof_grouped_choice_mass:
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~base: Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +wanted: Merge.Key
  for +holes: Nat
  for +odd: Bool
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +shapes: +List<Game.Shape>
  for +border: Frontier.Border
  for +cursor: Upper.Cursor
  for +bins: +List<Weights.Bin>
  for +options: +List<Groups.Choice>
  for +initial: Nat
  for run: Merge.Metered
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for known: RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),initial,run)
  RunningTotal(~Mass.layer_mass(~mass,wanted,holes,odd),
    Nat.add(initial,groups_amount(~mass,~project,wanted,holes,odd,cap,cursor,shapes,options,bins)),
    Merge.expand(~(a => b => Weights.merge_with(~each,a,b,base)),~project,
      options,Merge.Step{Merge.layout_limited(depth,allowance),shapes,cap,border},cursor,bins,run))
