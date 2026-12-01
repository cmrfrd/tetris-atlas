import Base
import ../Tetris/CodecPrefix.bend as WordPrefix
import ./CodecRoofGridLaws.bend as Grid

# 211. Bijection between complete roof boards and their two bands

type Bands<-width: Nat,-low: Nat,-high: Nat> is Data:
  Bands{lower: Grid.Grid(low,width),upper: Grid.Grid(width,high)}

def drop(low: Nat,-high: Nat,word: Word(Nat.add(low,high))) -> Word(high):
  match low word:
    case 0n tail: tail
    case 1n+k WCon{_,tail}: drop(k,high,tail)

def lower_columns(width: Nat,+low: Nat,+high: Nat,board: Grid.Grid(width,Nat.add(low,high))) -> Grid.Grid(width,low):
  match width board:
    case 0n Unit{}: Unit{}
    case 1n+k Grid.Line{head,rest}:
      Grid.Line{Grid.fit(low,Nat.add(low,high),head),lower_columns(k,low,high,rest)}

def upper_columns(width: Nat,+low: Nat,+high: Nat,board: Grid.Grid(width,Nat.add(low,high))) -> Grid.Grid(width,high):
  match width board:
    case 0n Unit{}: Unit{}
    case 1n+k Grid.Line{head,rest}: Grid.Line{drop(low,high,head),upper_columns(k,low,high,rest)}

def zip_columns(width: Nat,+low: Nat,+high: Nat,lower: Grid.Grid(width,low),upper: Grid.Grid(width,high)) ->
  Grid.Grid(width,Nat.add(low,high)):
  match width lower upper:
    case 0n Unit{} Unit{}: Unit{}
    case 1n+k Grid.Line{a,more} Grid.Line{b,rest}:
      Grid.Line{WordPrefix.join(low,high,a,b),zip_columns(k,low,high,more,rest)}

def split(+width: Nat,+low: Nat,+high: Nat,+board: Grid.Grid(width,Nat.add(low,high))) -> Bands<width,low,high>:
  Bands{Grid.transpose(width,low,lower_columns(width,low,high,board)),upper_columns(width,low,high,board)}

def join(+width: Nat,+low: Nat,+high: Nat,bands: Bands<width,low,high>) -> Grid.Grid(width,Nat.add(low,high)):
  Bands{lower,upper} = bands
  zip_columns(width,low,high,Grid.transpose(low,width,lower),upper)

# Guarantees: splitting and rejoining a complete board returns exactly the starting column grid.
# Why it matters: the band representation preserves every playable cell.
law codec_roof_bands_join_split:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +board: Grid.Grid(width,Nat.add(low,high))
  {join(width,low,high,split(width,low,high,board)) == board : Grid.Grid(width,Nat.add(low,high))}

# Guarantees: rejoining the bands and splitting the result recovers both bands in their original order.
# Why it matters: two different pairs of band layouts cannot encode the same complete board.
law codec_roof_bands_split_join:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +bands: Bands<width,low,high>
  {split(width,low,high,join(width,low,high,bands)) == bands : Bands<width,low,high>}

def shifted(+low: Nat,columns: +List<U32>) -> +List<U32>:
  match columns:
    case Nil{}: []
    case Con{head,rest}: Con{U32.shrn(head,low),shifted(low,rest)}

def native_upper(+width: Nat,+low: Nat,+high: Nat,board: Grid.Grid(width,Nat.add(low,high))) -> +List<U32>:
  Grid.native_columns(width,high,upper_columns(width,low,high,board))

# Guarantees: packing the typed upper columns gives exactly the native full columns shifted down by the cut.
# Why it matters: the production upper byte enumerator and the upper half of the full-board bijection use the same words.
law codec_roof_bands_native_upper:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +board: Grid.Grid(width,Nat.add(low,high))
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  {native_upper(width,low,high,board) ==
    shifted(low,Grid.native_columns(width,Nat.add(low,high),board)) : +List<U32>}

# Guarantees: each lower-band row reads the same cell as the starting native column grid at the same physical coordinates.
# Why it matters: the lower sweep and the band bijection constrain the same cells within the prefix.
law codec_roof_bands_native_lower_cell:
  for +width: Nat
  for +low: Nat
  for +high: Nat
  for +board: Grid.Grid(width,Nat.add(low,high))
  for +row: Nat
  for +column: Nat
  for +inside: {Nat.is_le(Nat.add(low,high),32n) == True{} : Bool}
  for +below: {Nat.is_lt(row,low) == True{} : Bool}
  {Grid.cell(low,width,Grid.transpose(width,low,lower_columns(width,low,high,board)),row,column) ==
    Grid.native_cell(Grid.native_columns(width,Nat.add(low,high),board),column,row) : Bool}
