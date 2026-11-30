import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofWeightsLaws.bend as Coefficients
import ./CodecRoofTerminalBin.bend as Bin

def admitted(~mass: Digits.Number -> Nat,accept: Bool,+wanted: Nat,+odd: Bool,bins: +List<Weights.Bin>) -> Nat:
  Bool.pick(Nat,accept,Coefficients.total_mass(~(_ => mass),0n,wanted,odd,bins),0n)

def measure(~mass: Digits.Number -> Nat,+bin: Bin.Bin,+key: Merge.Key,bins: +List<Weights.Bin>) -> Nat:
  Bin.Bin{cap,border,holes,odd} = bin
  admitted(~mass,Upper.terminal(Merge.cursor(key),cap,border),holes,odd,bins)
