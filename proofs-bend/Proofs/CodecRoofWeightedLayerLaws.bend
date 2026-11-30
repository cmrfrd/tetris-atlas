import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/Game.bend as Game
import ./CodecRoofWeightedLaws.bend as Weighted
import ./CodecRoofGroupMassLaws.bend as Group
import ./CodecRoofSpanMassLaws.bend as Span
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofWeightsLaws.bend as Coefficients

# 155. Continuation weights through native roof layer transfers

def Score(~C: Data) -> Type:
  @+context: C -> @+key: Merge.Key -> @+holes: Nat -> @+odd: Bool -> Nat

type AtKey<-C: Data> is Data:
  AtKey{context: C,key: Merge.Key}

def at_key(~C: Data,~score: Score(~C),+located: AtKey<C>,+holes: Nat,+odd: Bool) -> Nat:
  AtKey{context,key} = located
  score(context,key,holes,odd)

def measure(~C: Data,~mass: Digits.Number -> Nat,~score: Score(~C),
  +context: C,+key: Merge.Key,+bins: +List<Weights.Bin>) -> Nat:
  Weighted.weight(~AtKey<C>,~(_ => mass),~at_key(~C,~score),AtKey{context,key},bins)

def pullback(~C: Data,~mass: Digits.Number -> Nat,~score: Score(~C),~project: Upper.Cursor -> Merge.Key,
  +context: C,+cap: Nat,+cursor: Upper.Cursor,+column: U32,+byte: Upper.Byte,bins: +List<Weights.Bin>) -> Nat:
  Upper.Byte{_,cost,cells} = byte
  +key = project(Upper.with_column(cursor,column,byte))
  Weighted.pullback(~AtKey<C>,~(_ => mass),~at_key(~C,~score),AtKey{context,key},cost,Nat.is_eq(Nat.mod(cells,2n),1n),cap,bins)

# Guarantees: observing a byte's successor spectrum gives its source spectrum weighted by the successor scores.
# Why it matters: a continuation count can be carried backward through the actual charge, parity flip and cap.
law codec_roof_byte_weight_pullback:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Score(~C)
  for ~project: Upper.Cursor -> Merge.Key
  for +context: C
  for +cap: Nat
  for +cursor: Upper.Cursor
  for +column: U32
  for +byte: Upper.Byte
  for +bins: +List<Weights.Bin>
  {Observe.shifted_amount(~C,~measure(~C,~mass,~score),~project,context,cap,cursor,column,byte,bins) ==
    pullback(~C,~mass,~score,~project,context,cap,cursor,column,byte,bins) : Nat}

# Guarantees: every completed native intermediate scan into a fresh layer gives the sum weighted by arbitrary continuation counts.
# Why it matters: one equation observes all geometry keys, hole counts and parities simultaneously.
law codec_roof_weighted_scan:
  for ~C: Data
  for ~each: Nat -> Digits.Number -> Digits.Number -> Digits.Number
  for ~mass: Digits.Number -> Nat
  for ~score: Score(~C)
  for ~base: Nat
  for ~sum: @+a: Digits.Number -> @+b: Digits.Number ->
    {mass(each(base,a,b)) == Nat.add(mass(a),mass(b)) : Nat}
  for ~project: Upper.Cursor -> Merge.Key
  for +context: C
  for +depth: Nat
  for +allowance: Nat
  for +cap: Nat
  for +shapes: +List<Game.Shape>
  for +border: Frontier.Border
  for +raw: +List<Upper.Byte>
  for source: Merge.Layer
  for +fuel: Nat
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Group.RunningTotal(~Observe.layer_amount(~C,~measure(~C,~mass,~score),context),
    Span.observed_layer(~C,~measure(~C,~mass,~score),~project,context,
      Span.Pass{depth,allowance,cap,shapes,border,Groups.choices(~Groups.representative,raw)},source),
    Merge.scan_layer(~(a => b => Weights.merge_with(~each,a,b,base)),~project,
      Merge.layout_limited(depth,allowance),raw,shapes,cap,border,source,fuel,Merge.More{Merge.fresh(Merge.layout_limited(depth,allowance))}))

# Guarantees: the actual native seed has exactly the weight of one empty upper word.
# Why it matters: continuing a weighted scan from the seed counts its initial geometry and the even zero-hole state once.
law codec_roof_weighted_seed:
  for ~C: Data
  for ~mass: Digits.Number -> Nat
  for ~score: Score(~C)
  for +context: C
  for +seed: Merge.Key
  for +plan: Merge.Layout
  for zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for unit: {mass(Digits.single(1n)) == 1n : Nat}
  {Observe.layer_amount(~C,~measure(~C,~mass,~score),context,Merge.seeded_layer(plan,seed)) ==
    score(context,seed,0n,False{}) : Nat}

type TerminalBin is Data:
  TerminalBin{cap: Nat,border: Frontier.Border,holes: Nat,odd: Bool}

def indicator(accept: Bool,same_holes: Bool,expected: Bool,odd: Bool) -> Nat:
  Bool.pick(Nat,Bool.and(accept,Bool.and(same_holes,Bool.not(Bool.xor(expected,odd)))),1n,0n)

def terminal_score(+bin: TerminalBin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  TerminalBin{cap,border,wanted,parity} = bin
  indicator(Upper.terminal(Merge.cursor(key),cap,border),Nat.is_eq(holes,wanted),parity,odd)

# Guarantees: choosing the terminal indicator as the score retrieves the exact admitted histogram coefficient.
# Why it matters: the weighted intermediate equations share the same last-stage observation as the native histogram.
law codec_roof_terminal_bin_observation:
  for ~mass: Digits.Number -> Nat
  for +key: Merge.Key
  for +cap: Nat
  for +border: Frontier.Border
  for +holes: Nat
  for +odd: Bool
  for +bins: +List<Weights.Bin>
  {measure(~TerminalBin,~mass,~terminal_score,TerminalBin{cap,border,holes,odd},key,bins) ==
    Bool.pick(Nat,Upper.terminal(Merge.cursor(key),cap,border),Coefficients.total_mass(~(_ => mass),0n,holes,odd,bins),0n) : Nat}
