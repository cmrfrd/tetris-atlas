import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCounting.bend as Counting

def offset(left: Nat, suffix: Filter.Earlier) -> Filter.Earlier:
  match suffix:
    case Filter.Excluded{}: Filter.Excluded{}
    case Filter.Before{lower}: Filter.Before{Nat.add(left, lower)}

# A zero branch comes before a one branch. The leaf determines exclusion.
def reference(+n: Nat, table: Codec.Table<n>, word: Word(n)) -> Filter.Earlier:
  match n table word:
    case 0n Codec.Table{_, False{}} WNil{}: Filter.Before{0n}
    case 0n Codec.Table{_, True{}} WNil{}: Filter.Excluded{}
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}} WCon{False{}, tail}: reference(k, zero, tail)
    case 1n+k Codec.Table{_, Codec.Fork{zero, one}} WCon{True{}, tail}:
      offset(Codec.count(k, zero), reference(k, one, tail))

def tree(~D: Data, ~step: D -> Bool -> D, ~accept: D -> Bool, +n: Nat, state: D) -> Codec.Table<n>:
  Counting.expand(~D, ~(_ => s => bit => step(s, bit)), ~accept, n, state)

def count(~D: Data, ~step: D -> Bool -> D, ~accept: D -> Bool, +n: Nat, state: D) -> Nat:
  Codec.count(n, tree(~D, ~step, ~accept, n, state))

def correct(base: Maybe<&2, Nat>, earlier: Filter.Earlier) -> Maybe<&2, Nat>:
  match base earlier:
    case Some{id} Filter.Before{skipped}: Some{Nat.sub(id, skipped)}
    case _ _: None{}
