import Base
import ../Examples/CodecMemo.bend as Fixtures
import ../Examples/RunCodecMemo.bend as Native
import ./CodecResidualLaws.bend as Laws
import ./CodecOptimization.bend as Optimization
import ./BoardCodecLaws.bend as Rank
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMemo.bend as M
import ../Tetris/CodecResidual.bend as R

def Laws.codec_residual_prefix_exact(p, n, rules, state, prefix, tail):
  match p prefix:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit, more}:
      Laws.codec_residual_prefix_exact(k, n, rules, R.step(rules, Nat.add(k, n), state, bit), more, tail)

def certified(-n: Nat, -rules: R.Rules, -state: R.State, result: M.Build<n, rules, state>) ->
  {M.table(n, rules, state, result) == R.reference(n, rules, state) : C.Table<n>}:
  M.Built{memo, table, exact} = result
  exact

def Laws.codec_memo_reference_exact(n, rules, state, cache):
  certified(n, rules, state, M.compile(n, rules, state, cache))

def key_exact(+key: Catalog.Key) ->
  {M.build(key) == R.reference(Catalog.width(key), R.rules(key), R.initial(key)) : C.Table<Catalog.width(key)>}:
  +n = Catalog.width(key)
  +rules = R.rules(key)
  Laws.codec_memo_reference_exact(n, rules, R.initial(key), M.empty(n, rules))

def reject_counted(n: Nat) -> Rank.Counted(n, R.rejected(n)):
  match n:
    case 0n: {==}
    case 1n+k:
      +children = reject_counted(k)
      ({==}, children, children)

def reference_counted(+n: Nat, +rules: R.Rules, +state: R.State) -> Rank.Counted(n, R.reference(n, rules, state)):
  match n state:
    case 0n current: {==}
    case 1n+k R.Rejected{}: reject_counted(1n+k)
    case 1n+k R.Live{a, b, c, d, e}:
      +live = {R.Live{a, b, c, d, e} : R.State}
      ({==}, reference_counted(k, rules, R.step(rules, k, live, False{})),
        reference_counted(k, rules, R.step(rules, k, live, True{})))

def Laws.codec_memo_counted(key):
  +n = Catalog.width(key)
  %Equal.sym(C.Table<n>, M.build(key), R.reference(n, R.rules(key), R.initial(key)), key_exact(key)) :
    Rank.Counted(n, _)
  reference_counted(n, R.rules(key), R.initial(key))

def reject_language(+n: Nat, +word: Word(n)) -> {C.accepted(n, R.rejected(n), word) == False{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, rest}: reject_language(k, rest)
    case 1n+k WCon{True{}, rest}: reject_language(k, rest)

def rejected_evaluate(+n: Nat, +rules: R.Rules, +word: Word(n)) ->
  {R.evaluate(n, rules, R.Rejected{}, word) == False{} : Bool}:
  match n rules word:
    case 0n R.Rules{rows, modulus} WNil{}: {==}
    case 1n+k R.Rules{+rows, +modulus} WCon{bit, rest}: rejected_evaluate(k, R.Rules{rows, modulus}, rest)

def reference_language(+n: Nat, +rules: R.Rules, +state: R.State, +word: Word(n)) ->
  {C.accepted(n, R.reference(n, rules, state), word) == R.evaluate(n, rules, state, word) : Bool}:
  match n state word:
    case 0n current WNil{}: {==}
    case 1n+k R.Rejected{} +whole:
      +declined = R.evaluate(1n+k, rules, R.Rejected{}, whole)
      Equal.trans(Bool, C.accepted(1n+k, R.rejected(1n+k), whole), False{}, declined,
        reject_language(1n+k, whole), Equal.sym(Bool, declined, False{}, rejected_evaluate(1n+k, rules, whole)))
    case 1n+k R.Live{a, b, c, d, e} WCon{False{}, rest}:
      reference_language(k, rules, R.step(rules, k, R.Live{a, b, c, d, e}, False{}), rest)
    case 1n+k R.Live{a, b, c, d, e} WCon{True{}, rest}:
      reference_language(k, rules, R.step(rules, k, R.Live{a, b, c, d, e}, True{}), rest)

def Laws.codec_memo_language_exact(key, word):
  +n = Catalog.width(key)
  +rules = R.rules(key)
  +start = R.initial(key)
  +reference = R.reference(n, rules, start)
  Equal.trans(Bool, C.accepted(n, M.build(key), word), C.accepted(n, reference, word), R.evaluate(n, rules, start, word),
    Equal.cong(C.Table<n>, Bool, root => C.accepted(n, root, word), M.build(key), reference, key_exact(key)),
    reference_language(n, rules, start, word))

def Laws.codec_memo_rank_exact(key, word):
  Rank.board_codec_rank_exact(Catalog.width(key), M.build(key), word, Laws.codec_memo_counted(key))

def Laws.codec_memo_select_exact(key, id):
  Rank.board_codec_select_exact(Catalog.width(key), M.build(key), id, Laws.codec_memo_counted(key))
