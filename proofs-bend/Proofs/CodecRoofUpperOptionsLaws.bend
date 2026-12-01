import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofUpperLaws.bend as Cursor

# 205. Exact native upper-column choices

def copies(+code: Nat,options: +List<Upper.Byte>) -> Nat:
  match options:
    case Nil{}: 0n
    case Con{Upper.Byte{bits,_,_},rest}:
      Nat.add(Bool.pick(Nat,Nat.is_eq(code,U32.to_nat(bits)),1n,0n),copies(code,rest))

def selected(+left: Nat,+offset: Nat,+yes: U32,+no: U32) -> Nat:
  Bool.pick(Nat,Bool.and(Nat.is_lt(offset,left),Upper.matches(U32.from_nat(16n+offset),yes,no)),1n,0n)

# Guarantees: an admissible upper-byte code appears once in the native options, and rejected or above-range codes appear zero times.
# Why it matters: the physical choices at a column have no duplicate branch even when the prefix fixes no bits.
law codec_roof_upper_option_copies:
  for +left: Nat
  for +offset: Nat
  for +yes: U32
  for +no: U32
  for +bound: {Nat.is_le(left,240n) == True{} : Bool}
  {copies(16n+offset,Upper.options(left,yes,no)) == selected(left,offset,yes,no) : Nat}

# Guarantees: all codes below the minimum height threshold are absent from the native option list.
# Why it matters: the accepted domain starts at byte 16, corresponding to physical height at least seventeen.
law codec_roof_upper_option_below_range:
  for +left: Nat
  for +code: Nat
  for +yes: U32
  for +no: U32
  for +bound: {Nat.is_le(left,240n) == True{} : Bool}
  for +below: {Nat.is_lt(code,16n) == True{} : Bool}
  {copies(code,Upper.options(left,yes,no)) == 0n : Nat}

def Accurate(options: +List<Upper.Byte>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{Upper.Byte{bits,holes,cells},rest}:
      Sigma<&2,&2,{cells == Cells.column_count(bits) : Nat},_ =>
        Sigma<&2,&2,{holes == Nat.sub(Game.height(bits),Cells.column_count(bits)) : Nat},_ => Accurate(rest)>>

# Guarantees: every native byte option carries its exact physical occupied-cell count and hole charge.
# Why it matters: parity and hole labels can be derived from the actual masks, independently of the optimized popcount.
law codec_roof_upper_options_physical_metrics:
  for +yes: U32
  for +no: U32
  Accurate(Upper.options(240n,yes,no))

type Metrics is Data:
  Metrics{holes: Nat,cells: Nat}

def measure_byte(byte: Upper.Byte,metrics: Metrics) -> Metrics:
  Upper.Byte{+bits,_,_} = byte
  Metrics{holes,cells} = metrics
  +actual = Cells.column_count(bits)
  Metrics{Nat.add(holes,Nat.sub(Game.height(bits),actual)),Nat.add(cells,actual)}

def measure(word: +List<Upper.Byte>,metrics: Metrics) -> Metrics:
  match word:
    case Nil{}: metrics
    case Con{head,tail}: measure(tail,measure_byte(head,metrics))

def Labeled(+cursor: Upper.Cursor,metrics: Metrics) -> Data:
  Metrics{+holes,cells} = metrics
  Sigma<&2,&2,{Cursor.spent(cursor) == holes : Nat},_ => {Cursor.parity(cursor) == Nat.mod(cells,2n) : Nat}>

# Guarantees: an upper word with accurate bytes has the native cursor's exact physical hole count and occupied-cell parity.
# Why it matters: the label used in the joint budget can be validated against the actual column masks.
law codec_roof_upper_word_label:
  for +word: +List<Upper.Byte>
  for physical: Accurate(word)
  Labeled(Cursor.append_word(word,Upper.initial()),measure(word,Metrics{0n,0n}))
