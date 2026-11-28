import Base
import ./CodecMassLaws.bend as Laws
import ../Examples/CodecMass.bend as Fixture
import ./CodecQuery.bend as Query
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecMass.bend as M
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecMemo.bend as Tree
import ../Tetris/CodecResidual.bend as R

def dead_zero(+n: Nat) -> {0n == C.count(n, R.rejected(n)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+k:
      Equal.cong(Nat, Nat, amount => Nat.add(amount, amount), 0n, C.count(k, R.rejected(k)), dead_zero(k))

def scalar_exact(+n: Nat, +rules: R.Rules, +state: R.State) ->
  {R.mass(n, rules, state) == C.count(n, R.reference(n, rules, state)) : Nat}:
  match n state:
    case 0n R.Rejected{}: {==}
    case 0n R.Live{a, b, c, d, e}: {==}
    case 1n+k R.Rejected{}: dead_zero(1n+k)
    case 1n+k R.Live{a, b, c, d, e}:
      +live = {R.Live{a, b, c, d, e} : R.State}
      +z = R.step(rules, k, live, False{})
      +o = R.step(rules, k, live, True{})
      Query.sum_exact(R.mass(k, rules, z), R.mass(k, rules, o), C.count(k, R.reference(k, rules, z)), C.count(k, R.reference(k, rules, o)),
        scalar_exact(k, rules, z), scalar_exact(k, rules, o))

def compiled_exact(-n: Nat, -rules: R.Rules, -state: R.State, result: M.Exact<n, rules, state>) ->
  {M.exact_count(n, rules, state, result) == R.mass(n, rules, state) : Nat}:
  M.Exact{count, proof} = result
  proof

def Laws.codec_mass_cached_exact(n, rules, state, cache):
  Equal.trans(Nat, M.count(n, rules, state, cache), R.mass(n, rules, state), C.count(n, R.reference(n, rules, state)),
    compiled_exact(n, rules, state, M.query(n, rules, state, cache)), scalar_exact(n, rules, state))

def reference_fork(+n: Nat, +rules: R.Rules, +state: R.State) ->
  {R.reference(1n+n, rules, state) == C.fork(n, R.reference(n, rules, R.step(rules, n, state, False{})),
    R.reference(n, rules, R.step(rules, n, state, True{}))) : C.Table<1n+n>}:
  match rules state:
    case R.Rules{+rows, +mod} R.Rejected{}:
      +dead = R.rejected(n)
      +rule = {R.Rules{rows, mod} : R.Rules}
      +same = Equal.sym(C.Table<n>, R.reference(n, rule, R.Rejected{}), dead, Tree.dead_reference(n, rule))
      Tree.fork_exact(n, dead, dead, R.reference(n, rule, R.Rejected{}), R.reference(n, rule, R.Rejected{}), same, same)
    case R.Rules{rows, mod} R.Live{a, b, c, d, e}: {==}

def rank_zero(+n: Nat, +rules: R.Rules, +state: R.State, +memo: M.Memo(n, rules), +tail: Word(n),
  lower: {M.rank_into(n, rules, R.step(rules, n, state, False{}), memo, tail) ==
    C.rank(n, R.reference(n, rules, R.step(rules, n, state, False{})), tail) : Maybe<&2, Nat>}) ->
  {M.rank_into(n, rules, R.step(rules, n, state, False{}), memo, tail) ==
    C.rank(1n+n, R.reference(1n+n, rules, state), WCon{False{}, tail}) : Maybe<&2, Nat>}:
  +tree = R.reference(1n+n, rules, state)
  +fork = C.fork(n, R.reference(n, rules, R.step(rules, n, state, False{})), R.reference(n, rules, R.step(rules, n, state, True{})))
  %Equal.sym(C.Table<1n+n>, tree, fork, reference_fork(n, rules, state)) :
    {M.rank_into(n, rules, R.step(rules, n, state, False{}), memo, tail) ==
      C.rank(1n+n, _, WCon{False{}, tail}) : Maybe<&2, Nat>}
  lower

def rank_one(+n: Nat, +rules: R.Rules, +state: R.State, +memo: M.Memo(n, rules), +tail: Word(n),
  lower: {M.rank_into(n, rules, R.step(rules, n, state, True{}), memo, tail) ==
    C.rank(n, R.reference(n, rules, R.step(rules, n, state, True{})), tail) : Maybe<&2, Nat>}) ->
  {C.offset(M.count(n, rules, R.step(rules, n, state, False{}), memo),
    M.rank_into(n, rules, R.step(rules, n, state, True{}), memo, tail)) ==
    C.rank(1n+n, R.reference(1n+n, rules, state), WCon{True{}, tail}) : Maybe<&2, Nat>}:
  +z = R.step(rules, n, state, False{})
  +o = R.step(rules, n, state, True{})
  +left = R.reference(n, rules, z)
  +right = R.reference(n, rules, o)
  +tree = R.reference(1n+n, rules, state)
  +fork = C.fork(n, left, right)
  %Equal.sym(C.Table<1n+n>, tree, fork, reference_fork(n, rules, state)) :
    {C.offset(M.count(n, rules, z, memo), M.rank_into(n, rules, o, memo, tail)) ==
      C.rank(1n+n, _, WCon{True{}, tail}) : Maybe<&2, Nat>}
  Query.shift_agrees(M.count(n, rules, z, memo), M.rank_into(n, rules, o, memo, tail),
    C.count(n, left), C.rank(n, right, tail), Laws.codec_mass_cached_exact(n, rules, z, memo), lower)

def Laws.codec_mass_rank_exact(n, rules, state, cache, word):
  match n cache word:
    case 0n Unit{} WNil{}: {==}
    case 1n+k M.Level{here, +down} WCon{False{}, +tail}:
      rank_zero(k, rules, state, down, tail, Laws.codec_mass_rank_exact(k, rules, R.step(rules, k, state, False{}), down, tail))
    case 1n+k M.Level{here, +down} WCon{True{}, +tail}:
      rank_one(k, rules, state, down, tail, Laws.codec_mass_rank_exact(k, rules, R.step(rules, k, state, True{}), down, tail))

def fork_select(+n: Nat, +rules: R.Rules, +state: R.State, +memo: M.Memo(n, rules), +id: Nat,
  zero: @+index: Nat -> {M.select_into(n, rules, R.step(rules, n, state, False{}), memo, index) ==
    C.select(n, R.reference(n, rules, R.step(rules, n, state, False{})), index) : Maybe<&2, Word(n)>},
  one: @+index: Nat -> {M.select_into(n, rules, R.step(rules, n, state, True{}), memo, index) ==
    C.select(n, R.reference(n, rules, R.step(rules, n, state, True{})), index) : Maybe<&2, Word(n)>}) ->
  {C.select_branch(n, C.route(M.count(n, rules, R.step(rules, n, state, False{}), memo), id),
    i => M.select_into(n, rules, R.step(rules, n, state, False{}), memo, i),
    i => M.select_into(n, rules, R.step(rules, n, state, True{}), memo, i)) ==
      C.select(1n+n, R.reference(1n+n, rules, state), id) : Maybe<&2, Word(1n+n)>}:
  +z = R.step(rules, n, state, False{})
  +o = R.step(rules, n, state, True{})
  +left = R.reference(n, rules, z)
  +right = R.reference(n, rules, o)
  +from = M.count(n, rules, z, memo)
  +to = C.count(n, left)
  %Equal.sym(C.Table<1n+n>, R.reference(1n+n, rules, state), C.fork(n, left, right), reference_fork(n, rules, state)) :
    {C.select_branch(n, C.route(from, id), i => M.select_into(n, rules, z, memo, i), i => M.select_into(n, rules, o, memo, i)) ==
      C.select(1n+n, _, id) : Maybe<&2, Word(1n+n)>}
  %Equal.sym(Nat, from, to, Laws.codec_mass_cached_exact(n, rules, z, memo)) :
    {C.select_branch(n, C.route(_, id), i => M.select_into(n, rules, z, memo, i), i => M.select_into(n, rules, o, memo, i)) ==
      C.select(1n+n, C.fork(n, left, right), id) : Maybe<&2, Word(1n+n)>}
  Query.branches_agree(n, C.route(to, id),
    i => M.select_into(n, rules, z, memo, i), i => M.select_into(n, rules, o, memo, i),
    i => C.select(n, left, i), i => C.select(n, right, i), zero, one)

def Laws.codec_mass_select_exact(n, rules, state, cache, id):
  match n cache:
    case 0n Unit{}: {==}
    case 1n+k M.Level{here, +down}:
      fork_select(k, rules, state, down, id,
        +i => Laws.codec_mass_select_exact(k, rules, R.step(rules, k, state, False{}), down, i),
        +i => Laws.codec_mass_select_exact(k, rules, R.step(rules, k, state, True{}), down, i))

def capacity_exact(+n: Nat, +rules: R.Rules, +state: R.State, built: M.Built<n, rules, state>) ->
  {M.count_of(n, rules, state, built) == C.count(n, R.reference(n, rules, state)) : Nat}:
  M.Built{memo, count, exact} = built
  Equal.trans(Nat, count, R.mass(n, rules, state), C.count(n, R.reference(n, rules, state)), exact, scalar_exact(n, rules, state))

def Laws.codec_mass_capacity_exact(key, codec):
  M.Codec{built} = codec
  capacity_exact(Catalog.width(key), R.rules(key), R.initial(key), built)

def Laws.codec_mass_encode_exact(key, codec, board):
  M.Codec{M.Built{memo, count, exact}} = codec
  Laws.codec_mass_rank_exact(Catalog.width(key), R.rules(key), R.initial(key), memo, board)

def Laws.codec_mass_decode_exact(key, codec, id):
  M.Codec{M.Built{memo, count, exact}} = codec
  Laws.codec_mass_select_exact(Catalog.width(key), R.rules(key), R.initial(key), memo, id)
