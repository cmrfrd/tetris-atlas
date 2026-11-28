import Base
import ./BoardCodecLaws.bend as Rank
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMemo.bend as M
import ../Tetris/CodecResidual.bend as R
import ../Tetris/CodecPrefix.bend as P

# 24. Memoized structural codec

def consume(+p: Nat, +n: Nat, +rules: R.Rules, state: R.State, prefix: Word(p)) -> R.State:
  match p prefix:
    case 0n WNil{}: state
    case 1n+k WCon{bit, more}: consume(k, n, rules, R.step(rules, Nat.add(k, n), state, bit), more)

# Guarantees: after a prefix the remaining structural decision depends only on the stored rule state and suffix.
# Why it matters: equivalent prefixes have identical future acceptance on every suffix word.
law codec_residual_prefix_exact:
  for +p: Nat
  for +n: Nat
  for +rules: R.Rules
  for +state: R.State
  for +prefix: Word(p)
  for +tail: Word(n)
  {R.evaluate(Nat.add(p, n), rules, state, P.join(p, n, prefix, tail)) ==
    R.evaluate(n, rules, consume(p, n, rules, state, prefix), tail) : Bool}

# Guarantees: the memoized compiler returns exactly the scalar reference tree for any well-typed input cache.
# Why it matters: a cache hit preserves the whole accepted language, completion counts and dense ID order.
law codec_memo_reference_exact:
  for +n: Nat
  for +rules: R.Rules
  for +state: R.State
  for cache: M.Memo(n, rules)
  {M.table(n, rules, state, M.compile(n, rules, state, cache)) == R.reference(n, rules, state) : C.Table<n>}

# Guarantees: the built root accepts exactly the words accepted by the streaming structural rule on the same key.
# Why it matters: the compiler cannot compress the key by admitting false positives or dropping accepted words.
law codec_memo_language_exact:
  for +key: Catalog.Key
  for +word: Word(Catalog.width(key))
  {C.accepted(Catalog.width(key), M.build(key), word) ==
    R.evaluate(Catalog.width(key), R.rules(key), R.initial(key), word) : Bool}

# Guarantees: the built root has exact counts throughout, in particular at every zero branch used for ranking.
# Why it matters: skipped memo work leaves the dense interval unchanged.
law codec_memo_counted:
  for +key: Catalog.Key
  Rank.Counted(Catalog.width(key), M.build(key))

# Guarantees: ranking accepts exactly the compiled words, assigns an in-range ID, and decoding that ID returns the original word.
# Why it matters: the memoized path retains the full inverse contract.
law codec_memo_rank_exact:
  for +key: Catalog.Key
  for +word: Word(Catalog.width(key))
  Rank.Encoding(Catalog.width(key), M.build(key), word, C.rank(Catalog.width(key), M.build(key), word))

# Guarantees: decoding succeeds exactly within the dense interval, and ranking the decoded word returns the same ID.
# Why it matters: the memoized codec generates neither holes nor duplicated IDs.
law codec_memo_select_exact:
  for +key: Catalog.Key
  for +id: Nat
  Rank.Decoding(Catalog.width(key), M.build(key), id, C.select(Catalog.width(key), M.build(key), id))
