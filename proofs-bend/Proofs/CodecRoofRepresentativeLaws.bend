import Base
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofClassLaws.bend as ClassLaws

# 147. Equivalence of raw and representative roof geometry

def reduce(+count: Nat,+before: Upper.Cursor) -> Upper.Cursor:
  Upper.Cursor{Upper.Tail{a,b,c},runs,common,occupied,holes,cells} = before
  Upper.Cursor{Upper.Tail{Class.representative_at(count,a),Class.representative_at(count,b),Class.representative_at(count,c)},
    runs,common,occupied,holes,cells}

def Exact(+count: Nat,+shapes: +List<Game.Shape>) -> Type:
  @+window: Game.Window4 ->
    {Frontier.possible(window,shapes) == Frontier.possible(ClassLaws.map_window(count,window),shapes) : Bool}

def Checks(+count: Nat,+shapes: +List<+List<Game.Shape>>) -> Type:
  match shapes:
    case Nil{}: Unit
    case Con{head,tail}: Exact(count,head) & Checks(count,tail)

def checks(plan: Frontier.Plan) -> +List<+List<Game.Shape>>:
  Frontier.Plan{stages,_} = plan
  stages

def border(plan: Frontier.Plan) -> Frontier.Border:
  Frontier.Plan{_,right} = plan
  right

# Guarantees: the initial cursor's zero columns are preserved at every observation bound.
# Why it matters: grouped and raw enumeration start with the same window and charges.
law codec_roof_representative_initial:
  for +count: Nat
  {reduce(count,Upper.initial()) == Upper.initial() : Upper.Cursor}

# Guarantees: every compiled interior check makes the same decision on raw columns and their representatives.
# Why it matters: geometry grouping can reuse the same placement gate for many different byte words.
law codec_roof_compiled_checks_exact:
  for +largest: Nat
  for +catalog: +List<Game.Piece>
  for +enough: {Nat.is_le(32n,largest) == True{} : Bool}
  Checks(1n+largest,checks(Frontier.assemble(catalog)))

# Guarantees: advancing a representative cursor agrees with replacing the raw successor's columns by representatives.
# Why it matters: grouping changes the placement window while preserving the row observations and charges of the original byte.
law codec_roof_representative_step:
  for +count: Nat
  for +before: Upper.Cursor
  for +byte: Upper.Byte
  {Upper.with_column(reduce(count,before),Groups.representative_at(count,byte),byte) == reduce(count,Upper.join(before,byte)) : Upper.Cursor}

# Guarantees: an exact shape check gives the same result before and after substituting the four representatives.
# Why it matters: the stage recurrence can test the ungrouped physical byte or the native group representative.
law codec_roof_representative_gate:
  for +count: Nat
  for +before: Upper.Cursor
  for +byte: Upper.Byte
  for +shapes: +List<Game.Shape>
  for exact: Exact(count,shapes)
  {Frontier.possible(Upper.window(before,byte),shapes) ==
    Frontier.possible(Upper.with_window(reduce(count,before),Groups.representative_at(count,byte)),shapes) : Bool}

# Guarantees: the compiled terminal test agrees on raw and representative geometry.
# Why it matters: the three right-wall checks use representatives without changing which hole and parity bucket is accepted.
law codec_roof_representative_terminal:
  for +largest: Nat
  for +before: Upper.Cursor
  for +cap: Nat
  for +catalog: +List<Game.Piece>
  for +enough: {Nat.is_le(32n,largest) == True{} : Bool}
  {Upper.terminal(before,cap,border(Frontier.assemble(catalog))) ==
    Upper.terminal(reduce(1n+largest,before),cap,border(Frontier.assemble(catalog))) : Bool}
