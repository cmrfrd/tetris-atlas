import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./Bits.bend as Bits
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofTerminalMassLaws.bend as Terminal
import ./CodecRoofEmitBoundsLaws.bend as Bounds
import ./CodecRoofGroupsLaws.bend as G

# 145. Exact terminal counts through a complete choice expansion

type Pass is Data:
  Pass{layout: Merge.Layout,shapes: +List<Game.Shape>,cap: Nat,border: Frontier.Border,wanted: Nat,odd: Bool,read: U32}

def depth(pass: Pass) -> Nat:
  Pass{_,_,cap,_,_,_,_} = pass
  Terminal.native_depth(cap)

def index(pass: Pass) -> U32:
  Pass{_,_,_,_,_,_,read} = pass
  read

def step(pass: Pass) -> Merge.ScanStep:
  Pass{layout,shapes,cap,border,_,_,_} = pass
  Merge.Step{layout,shapes,cap,border}

def Domain(pass: Pass) -> Data:
  Pass{_,_,cap,_,wanted,odd,read} = pass
  Sigma<&2,&2,{Nat.is_lt(U32.to_nat(read),Bits.word_range(Terminal.native_depth(cap))) == True{} : Bool},
    _ => {U32.to_nat(read) == Emit.slot(wanted,odd) : Nat}>

def byte_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: Pass,+cursor: Upper.Cursor,+column: U32,byte: Upper.Byte,bins: +List<Weights.Bin>) -> Nat:
  Pass{layout,shapes,cap,border,wanted,odd,_} = pass
  Terminal.native_amount(~mass,~project,Merge.Step{layout,shapes,cap,border},cursor,column,byte,bins,wanted,odd)

def bytes_amount(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: Pass,+cursor: Upper.Cursor,+column: U32,raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  match raw:
    case Nil{}: 0n
    case Con{byte,rest}:
      Nat.add(byte_amount(~mass,~project,pass,cursor,column,byte,bins),bytes_amount(~mass,~project,pass,cursor,column,rest,bins))

def amount_choice(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+pass: Pass,+cursor: Upper.Cursor,+column: U32,raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>) -> Nat:
  match blocked:
    case True{}: 0n
    case False{}: bytes_amount(~mass,~project,pass,cursor,column,raw,bins)

def amount_groups(~mass: Digits.Number -> Nat,~project: Upper.Cursor -> Merge.Key,
  +pass: Pass,+cursor: Upper.Cursor,options: +List<Groups.Choice>,+bins: +List<Weights.Bin>) -> Nat:
  match pass options:
    case _ Nil{}: 0n
    case Pass{_,+shapes,_,_,_,_,_} Con{Groups.Choice{+column,_,raw},rest}:
      +blocked = Frontier.possible(Upper.with_window(cursor,column),shapes)
      Nat.add(amount_choice(~mass,~project,blocked,pass,cursor,column,raw,bins),
        amount_groups(~mass,~project,pass,cursor,rest,bins))

# Guarantees: a complete terminal expansion stores the previous total plus the guarded sum of all admitted original bytes.
# Why it matters: each final histogram bin can be counted through the actual grouped scan and its fuel checks.
law codec_roof_terminal_grouped_choice_mass:
  for ~join: Merge.CoefficientJoin()
  for ~mass: Digits.Number -> Nat
  for ~project: Upper.Cursor -> Merge.Key
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number -> {mass(Digits.add(a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for +pass: Pass
  for +cursor: Upper.Cursor
  for +options: +List<Groups.Choice>
  for +bins: +List<Weights.Bin>
  for +limit: Nat
  for +initial: Nat
  for run: Merge.Metered
  for +valid: Domain(pass)
  for +bin_bound: Bounds.HolesAtMost(limit,bins)
  for +upper: {Nat.is_le(Nat.add(limit,7n),70n) == True{} : Bool}
  for +small: G.GroupsFit(7n,options)
  for known: Terminal.NativeTotal(~mass,depth(pass),index(pass),initial,run)
  Terminal.NativeTotal(~mass,depth(pass),index(pass),Nat.add(initial,amount_groups(~mass,~project,pass,cursor,options,bins)),
    Merge.expand(~join,~project,options,step(pass),cursor,bins,run))
