import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as Cells
import ../Tetris/Placement.bend as Place

# 19. Choice across horizons

def SameHeights(left: G.Window4, right: G.Window4) -> Type:
  G.Window4{a,b,c,d} = left
  G.Window4{e,f,g,h} = right
  {G.height(a) == G.height(e) : Nat} & {G.height(b) == G.height(f) : Nat} &
  {G.height(c) == G.height(g) : Nat} & {G.height(d) == G.height(h) : Nat}

# Guarantees: two windows with the same column heights add exactly the same
# tetromino cells when played with the same shape.
# Why it matters: buried geometry affects a shared move through line clearing
# and the settled result, while the hard-drop sprite can be computed once.
law equal_skylines_land_same_sprite:
  for +left: G.Window4
  for +right: G.Window4
  for +shape: G.Shape
  for heights: SameHeights(left, right)
  {Place.sprite_window(shape, Place.landing_shift(left, shape)) ==
    Place.sprite_window(shape, Place.landing_shift(right, shape)) : G.Window4}

# One row of independent column alternatives. The pair gives the chosen row
# bit for each of the two physical versions of that column.
type CellOptions is Data:
  Options{first: Bool, second: Bool}

def every_full(options: +List<CellOptions>) -> Bool:
  match options:
    case Nil{}: True{}
    case Con{Options{first, second}, rest}: Bool.and(Bool.and(first, second), every_full(rest))

def some_full(options: +List<CellOptions>) -> Bool:
  match options:
    case Nil{}: True{}
    case Con{Options{first, second}, rest}: Bool.and(Bool.or(first, second), some_full(rest))

def selected(options: CellOptions, second: Bool) -> Bool:
  Options{a, b} = options
  Bool.pick(Bool, second, b, a)

def AllFull(options: +List<CellOptions>) -> Type:
  match options:
    case Nil{}: Unit
    case Con{+head, rest}: ({selected(head, False{}) == True{} : Bool} & {selected(head, True{}) == True{} : Bool}) & AllFull(rest)

def FullChoice(options: +List<CellOptions>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{+head, rest}:
      Sigma<&2, &2, Bool, second => Sigma<&2, &2, {selected(head, second) == True{} : Bool}, _ => FullChoice(rest)>>

# Guarantees: the intersection test detects a row filled by every combination.
# Why it matters: it inspects each column's two alternatives once, regardless of the number of boards represented.
law independently_forced_row:
  for +options: +List<CellOptions>
  ({every_full(options) == True{} : Bool} -> AllFull(options)) &
  (AllFull(options) -> {every_full(options) == True{} : Bool})

# Guarantees: the union test detects a row filled by at least one combination.
# Why it matters: pairing the two tests classifies a row as always full, never full or dependent on hidden geometry.
law independently_possible_row:
  for +options: +List<CellOptions>
  ({some_full(options) == True{} : Bool} -> FullChoice(options)) &
  (FullChoice(options) -> {some_full(options) == True{} : Bool})

def RowChoices(options: +List<CellOptions>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{head, rest}: Sigma<&2, &2, Bool, _ => RowChoices(rest)>

def fills(+options: +List<CellOptions>, choice: RowChoices(options)) -> Bool:
  match options:
    case Nil{}: True{}
    case Con{head, rest}:
      (second, tail) = choice
      Bool.and(selected(head, second), fills(rest, tail))

# Guarantees: a forced row is full on any concrete assignment of variants.
law forced_row_covers_every_assignment:
  for +options: +List<CellOptions>
  for +choice: RowChoices(options)
  for forced: {every_full(options) == True{} : Bool}
  {fills(options, choice) == True{} : Bool}

# Guarantees: a row declared possible has a concrete assignment making it full.
law possible_row_has_filling_assignment:
  for +options: +List<CellOptions>
  for possible: {some_full(options) == True{} : Bool}
  Sigma<&2, &2, RowChoices(options), chosen => {fills(options, chosen) == True{} : Bool}>

# The first two words are the independent alternatives. The third word
# is the common landed sprite in this column, zero outside its footprint.
type ColumnOptions is Data:
  Columns{first: U32, second: U32, landed: U32}

def SelectColumns(options: +List<ColumnOptions>) -> Data:
  match options:
    case Nil{}: Unit
    case Con{head, rest}: Sigma<&2, &2, Bool, _ => SelectColumns(rest)>

def apply_masks(+cleared: U32, options: +List<ColumnOptions>) -> +List<ColumnOptions>:
  match options:
    case Nil{}: []
    case Con{Columns{first, second, +landed}, rest}:
      Con{Columns{Cells.filter_column(U32.or(first,landed),cleared),
        Cells.filter_column(U32.or(second,landed),cleared),0}, apply_masks(cleared,rest)}

def read_columns(+options: +List<ColumnOptions>, selected: SelectColumns(options)) -> +List<U32>:
  match options:
    case Nil{}: []
    case Con{Columns{first, second, landed}, rest}:
      (choice, tail) = selected
      Con{Bool.pick(U32, choice, second, first), read_columns(rest,tail)}

def choose_after_masks(+cleared: U32, +options: +List<ColumnOptions>, selected: SelectColumns(options)) -> +List<U32>:
  match options:
    case Nil{}: []
    case Con{Columns{first, second, landed}, rest}:
      (choice, tail) = selected
      Con{Cells.filter_column(U32.or(Bool.pick(U32, choice, second, first),landed),cleared),
        choose_after_masks(cleared,rest,tail)}

def rebind(+cleared: U32, +options: +List<ColumnOptions>, selected: SelectColumns(options)) ->
  SelectColumns(apply_masks(cleared,options)):
  match options:
    case Nil{}: Unit{}
    case Con{Columns{first,second,landed}, rest}:
      (choice, tail) = selected
      (choice, rebind(cleared,rest,tail))

# Guarantees: given a shared landed sprite and shared clear mask, updating
# each column's two alternatives once gives every exact concrete result.
# Why it matters: common clears preserve independence of the variant choices
# without visiting every combination.
law shared_masks_preserve_column_product:
  for +cleared: U32
  for +options: +List<ColumnOptions>
  for +selected: SelectColumns(options)
  {read_columns(apply_masks(cleared,options),rebind(cleared,options,selected)) ==
    choose_after_masks(cleared,options,selected) : +List<U32>}
