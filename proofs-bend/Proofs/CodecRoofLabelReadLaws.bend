import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Bits.bend as Bits
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofTerminalBin.bend as Bin

# 170. Exact roof labels at bounded histogram addresses

def query(+bin: Bin.Bin,+depth: Nat,+read: U32) -> Raw.Query:
  Bin.Bin{cap,border,_,_} = bin
  Raw.Query{depth,read,cap,border}

def index(bin: Bin.Bin) -> Nat:
  Bin.Bin{_,_,holes,odd} = bin
  Bucket.slot(holes,odd)

# Guarantees: the bounded cursor's masked deposit contributes to a reserved read exactly when it has the requested hole count and parity.
# Why it matters: the raw histogram can be compared directly with a continuation count for one exact label.
law codec_roof_cursor_label_read_exact:
  for +bin: Bin.Bin
  for +depth: Nat
  for +read: U32
  for +cursor: Upper.Cursor
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  for +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool}
  for +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool}
  for +exact: {U32.to_nat(read) == index(bin) : Nat}
  for +geometric: {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool}
  {Raw.leaf(query(bin,depth,read),cursor) == Bin.selected(bin,cursor) : Nat}
