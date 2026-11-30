import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecRoofWeightsLaws.bend as Coefficients

type Bin is Data:
  Bin{cap: Nat,border: Frontier.Border,holes: Nat,odd: Bool}

def admitted(~mass: Digits.Number -> Nat,accept: Bool,+wanted: Nat,+odd: Bool,bins: +List<Weights.Bin>) -> Nat:
  Bool.pick(Nat,accept,Coefficients.total_mass(~(_ => mass),0n,wanted,odd,bins),0n)

def measure(~mass: Digits.Number -> Nat,+bin: Bin,+key: Merge.Key,bins: +List<Weights.Bin>) -> Nat:
  Bin{cap,border,holes,odd} = bin
  admitted(~mass,Upper.terminal(Merge.cursor(key),cap,border),holes,odd,bins)

def indicator(accept: Bool,same_holes: Bool,expected: Bool,odd: Bool) -> Nat:
  Bool.pick(Nat,Bool.and(accept,Bool.and(same_holes,Bool.not(Bool.xor(expected,odd)))),1n,0n)

def score(+bin: Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  Bin{cap,border,wanted,parity} = bin
  indicator(Upper.terminal(Merge.cursor(key),cap,border),Nat.is_eq(holes,wanted),parity,odd)
