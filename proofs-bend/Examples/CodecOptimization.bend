import Base
import ./CodecCatalog.bend as Example
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as P

def table() -> C.Table<4n>:
  C.build(~Catalog.Key, ~Catalog.structural, 4n, Example.one_hole(), [])

def low_prefix() -> Word(2n):
  WCon{False{}, WCon{True{}, WNil{}}}

def occupied_suffix() -> Word(2n):
  WCon{True{}, WCon{False{}, WNil{}}}

def empty_suffix() -> Word(2n):
  WCon{False{}, WCon{False{}, WNil{}}}

def jump() -> P.Jump<2n>:
  P.entry(2n, 2n, table(), low_prefix())

law codec_prefix_crosses_two_earlier_boards:
  {P.base(2n, jump()) == 2n : Nat} &
  {P.rank_tail(2n, jump(), occupied_suffix()) == Some{2n} : Maybe<&2, Nat>} &
  {P.rank_tail(2n, jump(), empty_suffix()) == None{} : Maybe<&2, Nat>} &
  {C.select(4n, table(), 2n) == Some{Example.diagonal()} : Maybe<&2, Word(4n)>}

def codec_prefix_crosses_two_earlier_boards():
  ({==}, {==}, {==}, {==})

law codec_skip_keeps_all_assignments:
  {C.count(2n, P.repeat(2n, 0n, C.leaf(True{}))) == 4n : Nat} &
  {P.entry(2n, 0n, P.repeat(2n, 0n, C.leaf(True{})), occupied_suffix()) ==
    P.At{2n, C.leaf(True{})} : P.Jump<0n>}

def codec_skip_keeps_all_assignments():
  ({==}, {==})
