import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as S

def gapped_target() -> G.Board:
  G.Board{15, 0, 9, 0, 0, 0, 0, 0, 0, 0}

def five_row_parent() -> G.Board:
  G.Board{15, 0, 9, 0, 16, 16, 16, 16, 16, 16}

# The fifth row is six old cells plus the I that fills its four-cell gap.
def clear_from_above_cap() ->
  {S.play_draw(G.draw(G.State{five_row_parent(), 127}, G.I{}), G.R0{}, 0n) ==
    G.Played{G.State{gapped_target(), 125}, 1n} : G.Outcome}:
  {==}

def full_key() -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 2n}

# Two separated caps. The left column is solid and the right has two holes.
def full_target() -> G.Board:
  G.Board{1048575, 0, 786429, 0, 0, 0, 0, 0, 0, 0}

# The board after a legal floor O drop in columns 4 and 5 of full_target.
# The native control checks this literal against the actual draw/play replay.
def full_target_o_lift() -> G.Board:
  G.Board{1048575, 0, 786429, 0, 3, 3, 0, 0, 0, 0}

def full_target_pair_family(board: G.Board) -> Bool:
  Reach.pair_member(full_target(), full_target_o_lift(), board)

def full_target_pair_empty() -> {full_target_pair_family(G.empty()) == False{} : Bool}:
  {==}

# Actual draw and O replay, with the four added cells represented by two low-row bits.
def full_target_o_replay() ->
  {S.play_draw(G.draw(G.State{full_target(), 127}, G.O{}), G.R0{}, 4n) ==
    G.Played{G.State{full_target_o_lift(), 126}, 0n} : G.Outcome}:
  {==}

def prepend_column(rows: Nat, +rest: Nat, +column: U32, suffix: Word(rest)) -> Word(Nat.add(rows, rest)):
  match rows:
    case 0n: suffix
    case 1n++lower: WCon{Cells.cell(column, lower), prepend_column(lower, rest, column, suffix)}

def pack_columns(columns: Nat, masks: +List<U32>) -> Word(Nat.mul(columns, 20n)):
  match columns masks:
    case 0n _: WNil{}
    case 1n+k Nil{}: Word.zero(Nat.mul(1n+k, 20n))
    case 1n++k Con{mask, tail}: prepend_column(20n, Nat.mul(k, 20n), mask, pack_columns(k, tail))

def full_word() -> Catalog.Board(full_key()):
  pack_columns(10n, Cells.columns(full_target()))

# The reference predicate and the streaming specification both accept this word.
def full_target_structural() ->
  {Catalog.structural(full_key(), Codec.collect(200n, [], full_word())) == True{} : Bool}:
  {==}

def full_target_streaming() ->
  {Residual.evaluate(200n, Residual.rules(full_key()), Residual.initial(full_key()), full_word()) == True{} : Bool}:
  {==}


def split_right_gap() -> G.Board:
  G.Board{1048573, 0, 786431, 0, 3, 3, 0, 0, 0, 0}

def split_left_gap() -> G.Board:
  G.Board{0, 0, 0, 0, 3, 3, 0, 983039, 0, 1048574}
