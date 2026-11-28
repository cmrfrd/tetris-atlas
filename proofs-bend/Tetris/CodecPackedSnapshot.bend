# Versioned row representation accepted through independent rule replay.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecImageCheck.bend as V
import ./CodecPacked.bend as P

type Snapshot is Type:
  Snapshot{version: Nat, key: Catalog.Key, root: Nat, count: Nat, used: Nat, rows: List<P.Slot>}

def freeze(key: Catalog.Key, codec: P.Codec<key>) -> Snapshot:
  P.Codec{table, root, count, +used} = codec
  rows = List.drop(&1, P.Slot, Array.to_list(~P.Slot, table), 2n)
  Snapshot{1n, key, root, count, used, List.take(&1, P.Slot, rows, used)}

def same_key(expected: Catalog.Key, stored: Catalog.Key) -> Bool:
  Catalog.CodecKey{Catalog.Dimensions{a, b}, c, d} = expected
  Catalog.CodecKey{Catalog.Dimensions{w, x}, y, z} = stored
  Bool.and(Nat.is_eq(a, w), Bool.and(Nat.is_eq(b, x), Bool.and(Nat.is_eq(c, y), Nat.is_eq(d, z))))

def fill(remaining: Nat, +index: U32, rows: List<P.Slot>, table: Array<P.Slot>) -> Maybe<&1, Array<P.Slot>>:
  match remaining rows:
    case 0n Nil{}: Some{table}
    case 1n+k Con{first, rest}: fill(k, U32.inc(index), rest, Array.set(P.Slot, table, index, first))
    case _ _: None{}

def verify_filled(+key: Catalog.Key, root: Nat, count: Nat, used: Nat, credits: Nat, filled: Maybe<&1, Array<P.Slot>>) ->
  Maybe<&1, V.Verified<key>>:
  match filled:
    case None{}: None{}
    case Some{table}: V.verify(key, P.Codec{table, root, count, used}, credits)

def load_if(+key: Catalog.Key, root: Nat, count: Nat, +used: Nat, rows: List<P.Slot>, credits: Nat, ready: Bool) ->
  Maybe<&1, V.Verified<key>>:
  match ready:
    case False{}: None{}
    case True{}:
      depth = P.slot_depth(2n+used)
      verify_filled(key, root, count, used, credits, fill(used, 2, rows, Array.new(P.Slot, depth, P.Slot{0n, 0n})))

def load(+key: Catalog.Key, raw: Snapshot, max_records: Nat, max_visits: Nat) -> Maybe<&1, V.Verified<key>>:
  match raw:
    case Snapshot{1n, stored, root, count, +used, rows}:
      +fits = Bool.and(Nat.is_le(used, max_records), Nat.is_le(used, 16777214n))
      load_if(key, root, count, used, rows, max_visits, Bool.and(fits, Bool.and(Catalog.valid(key), same_key(key, stored))))
    case _: None{}
