# Exact zero-hole codec selection for the catalog geometry.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecModular.bend as Native
import ./CodecWide.bend as Wide
import ./CodecWideCount.bend as W

type Codec<-key: Catalog.Key> is Data:
  Native{codec: Native.Compiled<key>}
  Wide{codec: Wide.Compiled<key>}

def widened(-key: Catalog.Key, compiled: Maybe<&2, Wide.Compiled<key>>) -> Maybe<&2, Codec<key>>:
  match compiled:
    case None{}: None{}
    case Some{codec}: Some{Wide{codec}}

def select_backend(+key: Catalog.Key, first: Maybe<&2, Native.Compiled<key>>) -> Maybe<&2, Codec<key>>:
  match first:
    case Some{codec}: Some{Native{codec}}
    case None{}: widened(key, Wide.compile(key))

def compile(+key: Catalog.Key) -> Maybe<&2, Codec<key>>:
  select_backend(key, Native.compile(key))

def capacity(+key: Catalog.Key, codec: Codec<key>) -> W.Count:
  match codec:
    case Native{inner}: W.from_nat(Native.capacity(key, inner))
    case Wide{inner}: Wide.capacity(key, inner)

def lift_rank(result: Maybe<&2, Nat>) -> Maybe<&2, W.Count>:
  match result:
    case None{}: None{}
    case Some{id}: Some{W.from_nat(id)}

def encode(+key: Catalog.Key, codec: Codec<key>, board: Catalog.Board(key)) -> Maybe<&2, W.Count>:
  match codec:
    case Native{inner}: lift_rank(Native.encode(key, inner, board))
    case Wide{inner}: Wide.encode(key, inner, board)

def decode_native(+key: Catalog.Key, inner: Native.Compiled<key>, index: Maybe<&2, Nat>) -> Maybe<&2, Catalog.Board(key)>:
  match index:
    case None{}: None{}
    case Some{id}: Native.decode(key, inner, id)

def decode(+key: Catalog.Key, codec: Codec<key>, id: W.Count) -> Maybe<&2, Catalog.Board(key)>:
  match codec:
    case Native{inner}: decode_native(key, inner, W.to_native(id))
    case Wide{inner}: Wide.decode(key, inner, id)
