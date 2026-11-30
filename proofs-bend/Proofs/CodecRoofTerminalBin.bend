import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier

type Bin is Data:
  Bin{cap: Nat,border: Frontier.Border,holes: Nat,odd: Bool}

def cap(bin: Bin) -> Nat:
  Bin{limit,_,_,_} = bin
  limit

def indicator(accept: Bool,same_holes: Bool,expected: Bool,odd: Bool) -> Nat:
  Bool.pick(Nat,Bool.and(accept,Bool.and(same_holes,Bool.not(Bool.xor(expected,odd)))),1n,0n)

def score(+bin: Bin,+key: Merge.Key,+holes: Nat,+odd: Bool) -> Nat:
  Bin{cap,border,wanted,parity} = bin
  indicator(Upper.terminal(Merge.cursor(key),cap,border),Nat.is_eq(holes,wanted),parity,odd)
