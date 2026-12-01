import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRowsLaws.bend as Gates
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofUpperLaws.bend as Cursor

# 216. Physical rows in the actual upper terminal test

def codes(word: +List<Upper.Byte>) -> +List<U32>:
  match word:
    case Nil{}: []
    case Con{Upper.Byte{bits,_,_},rest}: Con{bits,codes(rest)}

def read(all: Bool,cursor: Upper.Cursor) -> U32:
  Upper.Cursor{_,_,common,occupied,_,_} = cursor
  Bool.pick(U32,all,common,occupied)

def rest(cursor: Upper.Cursor,+cap: Nat,border: Frontier.Border) -> Bool:
  Upper.Cursor{tail,runs,_,_,holes,_} = cursor
  Bool.and(Nat.is_le(holes,cap),Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border))))

# Guarantees: the native upper terminal test on a word representing an eight-row grid uses exactly the physical row gate of that grid.
# Why it matters: the catalog and the actual upper cursor agree on full and empty rows, with a separate condition for geometry and the hole cap.
law codec_roof_terminal_rows_exact:
  for +others: Nat
  for +upper: Grid.Grid(1n+others,8n)
  for +word: +List<Upper.Byte>
  for +cap: Nat
  for +border: Frontier.Border
  for +matches: {codes(word) == Grid.native_columns(1n+others,8n,upper) : +List<U32>}
  {Upper.terminal(Cursor.append_word(word,Upper.initial()),cap,border) ==
    Bool.and(Gates.columns(1n+others,8n,upper),rest(Cursor.append_word(word,Upper.initial()),cap,border)) : Bool}
