# Offline construction and exact configuration lookup for the reference codec.
import Base
import ./BoardCodec.bend as C
import ./Cells.bend as Cells
import ./Game.bend as G
import ./Solid.bend as Solid

type TetrisConfig is Data:
  Dimensions{columns: Nat, playable_rows: Nat}

type Key is Data:
  CodecKey{game: TetrisConfig, max_rows: Nat, max_num_holes: Nat}

def width(key: Key) -> Nat:
  CodecKey{Dimensions{columns, playable}, rows, holes} = key
  Nat.mul(columns, rows)

def Board(key: Key) -> Data:
  Word(width(key))

def valid(key: Key) -> Bool:
  CodecKey{Dimensions{+columns, +playable}, +rows, holes} = key
  Bool.and(Nat.is_le(1n, columns), Bool.and(Nat.is_le(columns, 14n),
    Bool.and(Nat.is_le(2n, rows), Bool.and(Nat.is_le(rows, playable), Nat.is_le(playable, 28n)))))

# The builder gives the rule right-to-left columns with each column bottom-first.
def mask(rows: Nat, bits: +List<Bool>) -> U32:
  match rows bits:
    case 0n _: 0
    case 1n+rest Nil{}: 0
    case 1n+rest Con{False{}, tail}: U32.shln(mask(rest, tail), 1n)
    case 1n+rest Con{True{}, tail}: U32.or(1, U32.shln(mask(rest, tail), 1n))

def columns(number: Nat, +rows: Nat, +bits: +List<Bool>) -> +List<U32>:
  match number:
    case 0n: []
    case 1n+rest: Con{mask(rows, bits), columns(rest, rows, List.drop(&2, Bool, bits, rows))}

type BoardStats is Data:
  Stats{common: U32, occupied: U32, cells: Nat, holes: Nat}

def add_column(+column: U32, +cells: Nat, stats: BoardStats) -> BoardStats:
  Stats{common, occupied, total, holes} = stats
  Stats{U32.and(common, column), U32.or(occupied, column), Nat.add(total, cells),
    Nat.add(holes, Nat.sub(G.height(column), cells))}

def measure(cols: +List<U32>) -> BoardStats:
  match cols:
    case Nil{}: Stats{4294967295, 0, 0n, 0n}
    case Con{+column, rest}: add_column(column, Cells.column_count(column), measure(rest))

def cell_modulus(remainder: Nat) -> Nat:
  match remainder:
    case 0n: 4n
    case 2n: 2n
    case _: 1n

def accepts_stats(column_count: Nat, hole_cap: Nat, stats: BoardStats) -> Bool:
  Stats{common, occupied, total, holes} = stats
  Bool.and(U32.is_zero(common), Bool.and(Solid.column_prefix(occupied),
    Bool.and(Nat.is_le(holes, hole_cap), Nat.is_eq(Nat.mod(total, cell_modulus(Nat.mod(column_count, 4n))), 0n))))

# The first rule family covers full rows, internal empty rows, target hole
# count, and occupied-cell congruence. Other exclusions can use the same builder.
def structural(key: Key, bits: +List<Bool>) -> Bool:
  CodecKey{Dimensions{+number, playable}, rows, holes} = key
  accepts_stats(number, holes, measure(columns(number, rows, bits)))

type Entry is Data:
  Entry{key: Key, table: C.Table<width(key)>}

def add_table(~rule: Key -> +List<Bool> -> Bool, +key: Key, admitted: Bool, more: Unit -> +List<Entry>) -> +List<Entry>:
  match admitted:
    case False{}: more(Unit{})
    case True{}: Con{Entry{key, C.build(~Key, ~rule, width(key), key, [])}, more(Unit{})}

def precompute(~rule: Key -> +List<Bool> -> Bool, +keys: +List<Key>) -> +List<Entry>:
  match keys:
    case Nil{}: []
    case Con{+key, +rest}: add_table(~rule, key, valid(key), unit => precompute(~rule, rest))


def lift_nat(+a: Nat, +b: Nat, same: Maybe<&2, {a == b : Nat}>) ->
  Maybe<&2, {1n+a == 1n+b : Nat}>:
  match same:
    case None{}: None{}
    case Some{yes}: Some{Equal.cong(Nat, Nat, n => 1n+n, a, b, yes)}

def equal_nat(+a: Nat, +b: Nat) -> Maybe<&2, {a == b : Nat}>:
  match a b:
    case 0n 0n: Some{{==}}
    case 0n 1n+y: None{}
    case 1n+x 0n: None{}
    case 1n+x 1n+y: lift_nat(x, y, equal_nat(x, y))

def equal_game(+columns: Nat, +native: Nat, +other_columns: Nat, +other_native: Nat,
  same_columns: Maybe<&2, {columns == other_columns : Nat}>,
  same_native: Maybe<&2, {native == other_native : Nat}>) ->
  Maybe<&2, {Dimensions{columns, native} == Dimensions{other_columns, other_native} : TetrisConfig}>:
  match same_columns same_native:
    case Some{across} Some{up}:
      %Equal.sym(Nat, columns, other_columns, across) : Maybe<&2, {Dimensions{_, native} == Dimensions{other_columns, other_native} : TetrisConfig}>
      %Equal.sym(Nat, native, other_native, up) : Maybe<&2, {Dimensions{other_columns, _} == Dimensions{other_columns, other_native} : TetrisConfig}>
      Some{{==}}
    case _ _: None{}

def equal_key(+game: TetrisConfig, +rows: Nat, +holes: Nat, +other: TetrisConfig, +their_rows: Nat, +their_holes: Nat,
  same_game: Maybe<&2, {game == other : TetrisConfig}>, same_rows: Maybe<&2, {rows == their_rows : Nat}>,
  same_holes: Maybe<&2, {holes == their_holes : Nat}>) ->
  Maybe<&2, {CodecKey{game, rows, holes} == CodecKey{other, their_rows, their_holes} : Key}>:
  match same_game same_rows same_holes:
    case Some{geometry} Some{height} Some{budget}:
      %Equal.sym(TetrisConfig, game, other, geometry) : Maybe<&2, {CodecKey{_, rows, holes} == CodecKey{other, their_rows, their_holes} : Key}>
      %Equal.sym(Nat, rows, their_rows, height) : Maybe<&2, {CodecKey{other, _, holes} == CodecKey{other, their_rows, their_holes} : Key}>
      %Equal.sym(Nat, holes, their_holes, budget) : Maybe<&2, {CodecKey{other, their_rows, _} == CodecKey{other, their_rows, their_holes} : Key}>
      Some{{==}}
    case _ _ _: None{}

def matching_game(+first: TetrisConfig, +second: TetrisConfig) -> Maybe<&2, {first == second : TetrisConfig}>:
  Dimensions{+a, +b} = first
  Dimensions{+x, +y} = second
  equal_game(a, b, x, y, equal_nat(a, x), equal_nat(b, y))

def matching_key(+first: Key, +second: Key) -> Maybe<&2, {first == second : Key}>:
  CodecKey{+a, +b, +c} = first
  CodecKey{+x, +y, +z} = second
  equal_key(a, b, c, x, y, z, matching_game(a, x), equal_nat(b, y), equal_nat(c, z))

def entry_key(entry: Entry) -> Key:
  Entry{stored, table} = entry
  stored

type Selection<-key: Key> is Data:
  Found{source: Entry, same: {entry_key(source) == key : Key}}

def use_table(+key: Key, +entry: Entry, matched: Maybe<&2, {entry_key(entry) == key : Key}>,
  more: Unit -> Maybe<&2, Selection<key>>) -> Maybe<&2, Selection<key>>:
  match matched:
    case None{}: more(Unit{})
    case Some{same}: Some{Found{entry, same}}

def lookup(+key: Key, entries: +List<Entry>) -> Maybe<&2, Selection<key>>:
  match entries:
    case Nil{}: None{}
    case Con{+head, rest}: use_table(key, head, matching_key(entry_key(head), key), unit => lookup(key, rest))

def selected_table(+key: Key, +stored: Key, table: C.Table<width(stored)>, same: {stored == key : Key}) ->
  C.Table<width(key)>:
  %same : C.Table<width(_)>
  table

def table_for(+key: Key, selection: Selection<key>) -> C.Table<width(key)>:
  Found{Entry{stored, table}, same} = selection
  selected_table(key, stored, table, same)

def present(-key: Key, selection: Maybe<&2, Selection<key>>) -> Bool:
  match selection:
    case None{}: False{}
    case Some{entry}: True{}

def key_present(-key: Key, -stored: Key, compared: Maybe<&2, {stored == key : Key}>, valid: Bool) -> Bool:
  match compared:
    case None{}: False{}
    case Some{same}: valid

def requested(+key: Key, keys: +List<Key>) -> Bool:
  match keys:
    case Nil{}: False{}
    case Con{+stored, rest}:
      Bool.or(key_present(key, stored, matching_key(stored, key), valid(stored)), requested(key, rest))

type BoardId<-key: Key> is Data:
  Id{value: Nat}

def attach(-key: Key, rank: Maybe<&2, Nat>) -> Maybe<&2, BoardId<key>>:
  match rank:
    case None{}: None{}
    case Some{index}: Some{Id{index}}

def rank_selected(+key: Key, loaded: Maybe<&2, Selection<key>>, board: Board(key)) ->
  Maybe<&2, BoardId<key>>:
  match loaded:
    case None{}: None{}
    case Some{entry}: attach(key, C.rank(width(key), table_for(key, entry), board))

def select_selected(+key: Key, loaded: Maybe<&2, Selection<key>>, id: BoardId<key>) ->
  Maybe<&2, Board(key)>:
  match loaded id:
    case None{} _: None{}
    case Some{entry} Id{index}: C.select(width(key), table_for(key, entry), index)

# Bind the key and its selected snapshot before supplying the runtime input.
def encode(~key: Key, ~loaded: Maybe<&2, Selection<key>>, board: Board(key)) ->
  Maybe<&2, BoardId<key>>:
  rank_selected(key, loaded, board)

def decode(~key: Key, ~loaded: Maybe<&2, Selection<key>>, id: BoardId<key>) ->
  Maybe<&2, Board(key)>:
  select_selected(key, loaded, id)
