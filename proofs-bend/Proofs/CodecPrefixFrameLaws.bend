import Base
import ./CodecRowSweepLiveColumnsLaws.bend as Live

# 402. Exact decomposition of a chronological prefix

def length(bits: +List<Bool>) -> Nat:
  List.length(&2,Bool,bits)

type Columns<-rows: Nat,-columns: Nat,-remaining: Nat,-prefix: +List<Bool>,
  -seen: Nat,-bottom: Nat,-suffix: Nat,-word: Word(seen)> is Data:
  Columns{done: +List<Word(rows)>,
    width: {Live.columns(rows,suffix,done) == columns : Nat},
    left: {Nat.add(1n+bottom,Nat.mul(suffix,rows)) == remaining : Nat},
    read: {Live.prefix_bits(rows,seen,done,word) == prefix : +List<Bool>}}

type Frame<-rows: Nat,-columns: Nat,-remaining: Nat,-prefix: +List<Bool>> is Data:
  Frame{seen: Nat,bottom: Nat,suffix: Nat,word: Word(seen),
    row_span: {Nat.add(seen,1n+bottom) == rows : Nat},
    columns: Columns<rows,columns,remaining,prefix,seen,bottom,suffix,word>}

# Guarantees: a fitting chronological prefix with a positive unread length has exact completed columns, an open slice, and an unread width.
# Why it matters: callers that hold raw bits can use the typed count proofs without a separately supplied decomposition.
law codec_prefix_frame:
  for +columns: Nat
  for +rows: Nat
  for +left: Nat
  for +prefix: +List<Bool>
  for fits: {Nat.add(length(prefix),1n+left) == Nat.mul(columns,rows) : Nat}
  Frame<rows,columns,1n+left,prefix>
