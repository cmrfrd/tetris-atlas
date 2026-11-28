import Base
import ../Proofs/CodecOptimizationLaws.bend as Opt
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMemo.bend as M
import ../Tetris/CodecResidual.bend as R

def key(columns: Nat, rows: Nat, holes: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{columns, 20n}, rows, holes}

def agrees(+key: Catalog.Key) -> Bool:
  +n = Catalog.width(key)
  Opt.same_leaves(n, M.build(key), C.build(~Catalog.Key, ~Catalog.structural, n, key, []))

# Different moduli, exact and nontrivial hole caps, and every input word.
law codec_memo_matches_small_structural_tables:
  {agrees(key(2n, 2n, 0n)) == True{} : Bool} &
  {agrees(key(2n, 3n, 1n)) == True{} : Bool} &
  {agrees(key(3n, 2n, 1n)) == True{} : Bool} &
  {agrees(key(4n, 2n, 2n)) == True{} : Bool}

def codec_memo_matches_small_structural_tables():
  ({==}, {==}, {==}, {==})

def elementary() -> R.Rules:
  R.Rules{1n, 1}

def current() -> R.State:
  R.Live{0, 0, 0, 0, 0}

def misplaced() -> M.Memo(1n, elementary()):
  M.Level{Map.set(&2, Maybe<&2, M.Entry<1n, elementary()>>,
    Map.new(&2, Maybe<&2, M.Entry<1n, elementary()>>), M.key(elementary(), current()),
    Some{M.Cached{R.Rejected{}, R.rejected(1n), {==}}}), Unit{}}

law codec_memo_rechecks_the_entire_hit:
  {C.count(1n, M.table(1n, elementary(), current(), M.compile(1n, elementary(), current(), misplaced()))) == 2n : Nat}

def codec_memo_rechecks_the_entire_hit():
  {==}
