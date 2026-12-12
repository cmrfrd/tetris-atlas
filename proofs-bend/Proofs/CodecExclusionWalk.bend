import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Dense
import ./CodecDifference.bend as Counts
import ./CodecExclusionReference.bend as Ref
import ./CodecExclusionWalkLaws.bend as Laws

def terminal(~D: Data, ~step: D -> Bool -> D, ~mass: D -> Nat, +state: D, +accept: Bool, +removed: Nat,
  exact: {Codec.size(accept) == removed : Nat}) ->
  {Filter.earlier_with(~D, ~step, ~mass, 0n, state, removed, WNil{}) ==
    Ref.reference(0n, Codec.leaf(accept), WNil{}) : Filter.Earlier}:
  match accept:
    case False{}:
      %exact : {Filter.earlier_with(~D, ~step, ~mass, 0n, state, _, WNil{}) == Filter.Before{0n} : Filter.Earlier}
      {==}
    case True{}:
      %exact : {Filter.earlier_with(~D, ~step, ~mass, 0n, state, _, WNil{}) == Filter.Excluded{} : Filter.Earlier}
      {==}

def offset_exact(+left: Nat, +suffix: Filter.Earlier) ->
  {Filter.add_before(left, suffix) == Ref.offset(left, suffix) : Filter.Earlier}:
  match suffix:
    case Filter.Excluded{}: {==}
    case Filter.Before{_}: {==}

def empty_walk(~D: Data, ~step: D -> Bool -> D, ~accept: D -> Bool, ~mass: D -> Nat,
  +n: Nat, +state: D, +word: Word(n), +empty: {Ref.count(~D, ~step, ~accept, n, state) == 0n : Nat}) ->
  {Filter.Before{0n} == Ref.reference(n, Ref.tree(~D, ~step, ~accept, n, state), word) : Filter.Earlier}:
  match n word:
    case 0n WNil{}: terminal(~D, ~step, ~mass, state, accept(state), 0n, empty)
    case 1n+k WCon{False{}, tail}:
      +zero = step(state, False{})
      +one = step(state, True{})
      empty_walk(~D, ~step, ~accept, ~mass, k, zero, tail,
        A.left_of_add_eq_zero(Ref.count(~D, ~step, ~accept, k, zero), Ref.count(~D, ~step, ~accept, k, one), empty))
    case 1n+k WCon{True{}, tail}:
      +zero = step(state, False{})
      +one = step(state, True{})
      +z = Ref.count(~D, ~step, ~accept, k, zero)
      +o = Ref.count(~D, ~step, ~accept, k, one)
      +rest = Ref.reference(k, Ref.tree(~D, ~step, ~accept, k, one), tail)
      %Equal.sym(Nat, z, 0n, A.left_of_add_eq_zero(z, o, empty)) :
        {Filter.Before{0n} == Ref.offset(_, rest) : Filter.Earlier}
      Equal.cong(Filter.Earlier, Filter.Earlier, result => Ref.offset(0n, result),
        Filter.Before{0n}, rest, empty_walk(~D, ~step, ~accept, ~mass, k, one, tail, A.right_of_add_eq_zero(z, o, empty)))

def walk(~D: Data, ~step: D -> Bool -> D, ~accept: D -> Bool, ~mass: D -> Nat, ~Valid: Nat -> D -> Data,
  ~descend: @+n: Nat -> @+state: D -> @+bit: Bool -> Valid(1n+n, state) -> Valid(n, step(state, bit)),
  ~exact: @+n: Nat -> @+state: D -> Valid(n, state) -> {mass(state) == Ref.count(~D, ~step, ~accept, n, state) : Nat},
  +n: Nat, +state: D, +removed: Nat, +word: Word(n), +valid: Valid(n, state),
  agreed: {Ref.count(~D, ~step, ~accept, n, state) == removed : Nat}) ->
  {Filter.earlier_with(~D, ~step, ~mass, n, state, removed, word) ==
    Ref.reference(n, Ref.tree(~D, ~step, ~accept, n, state), word) : Filter.Earlier}:
  match n removed word:
    case _ 0n _: empty_walk(~D, ~step, ~accept, ~mass, n, state, word, agreed)
    case 0n 1n+r WNil{}: terminal(~D, ~step, ~mass, state, accept(state), 1n+r, agreed)
    case 1n++k 1n+r WCon{False{}, tail}:
      +zero = step(state, False{})
      +child = descend(k, state, False{}, valid)
      +z = Ref.count(~D, ~step, ~accept, k, zero)
      walk(~D, ~step, ~accept, ~mass, ~Valid, ~descend, ~exact, k, zero, mass(zero), tail, child,
        Equal.sym(Nat, mass(zero), z, exact(k, zero, child)))
    case 1n++k 1n++r WCon{True{}, +tail}:
      +zero = step(state, False{})
      +one = step(state, True{})
      +left = mass(zero)
      +z = Ref.count(~D, ~step, ~accept, k, zero)
      +o = Ref.count(~D, ~step, ~accept, k, one)
      +sub = Nat.sub(1n+r, left)
      +zero_exact = exact(k, zero, descend(k, state, False{}, valid))
      +one_mass = Equal.trans(Nat, o, Nat.sub(1n+r, z), sub, Counts.remaining(z, o, 1n+r, agreed),
        Equal.cong(Nat, Nat, value => Nat.sub(1n+r, value), z, left, Equal.sym(Nat, left, z, zero_exact)))
      +run = Filter.earlier_with(~D, ~step, ~mass, k, one, sub, tail)
      +ref = Ref.reference(k, Ref.tree(~D, ~step, ~accept, k, one), tail)
      +rest = walk(~D, ~step, ~accept, ~mass, ~Valid, ~descend, ~exact, k, one, sub, tail,
        descend(k, state, True{}, valid), one_mass)
      Equal.trans(Filter.Earlier, Filter.add_before(left, run), Ref.offset(left, run), Ref.offset(z, ref),
        offset_exact(left, run),
        Equal.trans(Filter.Earlier, Ref.offset(left, run), Ref.offset(left, ref), Ref.offset(z, ref),
          Equal.cong(Filter.Earlier, Filter.Earlier, result => Ref.offset(left, result), run, ref, rest),
          Equal.cong(Nat, Filter.Earlier, value => Ref.offset(value, ref), left, z, zero_exact)))

def Laws.codec_native_exclusion_walk_exact(D, step, accept, mass, Valid, descend, exact, n, state, word, valid):
  walk(~D, ~step, ~accept, ~mass, ~Valid, ~descend, ~exact, n, state, mass(state), word, valid,
    Equal.sym(Nat, mass(state), Ref.count(~D, ~step, ~accept, n, state), exact(n, state, valid)))

def descend_prefix(~D: Data, ~at: @+p: Nat -> Word(p) -> D, ~push: @+p: Nat -> Word(p) -> Bool -> Word(1n+p),
  ~step: D -> Bool -> D,
  ~append: @+p: Nat -> @+prefix: Word(p) -> @+bit: Bool -> {at(1n+p, push(p, prefix, bit)) == step(at(p, prefix), bit) : D},
  +width: Nat, +n: Nat, +state: D, +bit: Bool, proof: Laws.Rooted<D, at, width, 1n+n, state>) ->
  Laws.Rooted<D, at, width, n, step(state, bit)>:
  match proof:
    case Laws.Rooted{+p, +prefix, fits, same}:
      +stem = at(p, prefix)
      Laws.Rooted{1n+p, push(p, prefix, bit), Counts.next_width(p, n, width, fits),
        Equal.trans(D, at(1n+p, push(p, prefix, bit)), step(stem, bit), step(state, bit),
          append(p, prefix, bit), Equal.cong(D, D, cursor => step(cursor, bit), stem, state, same))}

def rooted_count(~D: Data, ~at: @+p: Nat -> Word(p) -> D, ~step: D -> Bool -> D, ~accept: D -> Bool, ~mass: D -> Nat, ~width: Nat,
  ~exact: @+n: Nat -> @+p: Nat -> @+prefix: Word(p) -> {Nat.add(p, n) == width : Nat} ->
    {mass(at(p, prefix)) == Ref.count(~D, ~step, ~accept, n, at(p, prefix)) : Nat},
  +n: Nat, +state: D, proof: Laws.Rooted<D, at, width, n, state>) ->
  {mass(state) == Ref.count(~D, ~step, ~accept, n, state) : Nat}:
  match proof:
    case Laws.Rooted{p, prefix, fits, same}:
      %same : {mass(_) == Ref.count(~D, ~step, ~accept, n, _) : Nat}
      exact(n, p, prefix, fits)

def rooted_at(~D: Data, ~at: @+p: Nat -> Word(p) -> D, ~push: @+p: Nat -> Word(p) -> Bool -> Word(1n+p),
  ~step: D -> Bool -> D, ~accept: D -> Bool, ~mass: D -> Nat, ~width: Nat,
  ~append: @+p: Nat -> @+prefix: Word(p) -> @+bit: Bool -> {at(1n+p, push(p, prefix, bit)) == step(at(p, prefix), bit) : D},
  ~exact: @+n: Nat -> @+p: Nat -> @+prefix: Word(p) -> {Nat.add(p, n) == width : Nat} ->
    {mass(at(p, prefix)) == Ref.count(~D, ~step, ~accept, n, at(p, prefix)) : Nat},
  +n: Nat, +p: Nat, +prefix: Word(p), +word: Word(n), +removed: Nat,
  +fits: {Nat.add(p, n) == width : Nat}, same: {mass(at(p, prefix)) == removed : Nat}) ->
  {Filter.earlier_with(~D, ~step, ~mass, n, at(p, prefix), removed, word) ==
    Ref.reference(n, Ref.tree(~D, ~step, ~accept, n, at(p, prefix)), word) : Filter.Earlier}:
  +state = at(p, prefix)
  +model = Ref.count(~D, ~step, ~accept, n, state)
  walk(~D, ~step, ~accept, ~mass,
    ~(n => s => Laws.Rooted<D, at, width, n, s>),
    ~(n => s => bit => proof => descend_prefix(~D, ~at, ~push, ~step, ~append, width, n, s, bit, proof)),
    ~(n => s => proof => rooted_count(~D, ~at, ~step, ~accept, ~mass, ~width, ~exact, n, s, proof)),
    n, state, removed, word, Laws.Rooted{p, prefix, fits, {==}},
    Equal.trans(Nat, model, mass(state), removed,
      Equal.sym(Nat, mass(state), model, exact(n, p, prefix, fits)), same))

def rooted(~D: Data, ~at: @+p: Nat -> Word(p) -> D, ~push: @+p: Nat -> Word(p) -> Bool -> Word(1n+p),
  ~step: D -> Bool -> D, ~accept: D -> Bool, ~mass: D -> Nat, ~width: Nat,
  ~append: @+p: Nat -> @+prefix: Word(p) -> @+bit: Bool -> {at(1n+p, push(p, prefix, bit)) == step(at(p, prefix), bit) : D},
  ~exact: @+n: Nat -> @+p: Nat -> @+prefix: Word(p) -> {Nat.add(p, n) == width : Nat} ->
    {mass(at(p, prefix)) == Ref.count(~D, ~step, ~accept, n, at(p, prefix)) : Nat},
  +n: Nat, +p: Nat, +prefix: Word(p), +word: Word(n), fits: {Nat.add(p, n) == width : Nat}) ->
  {Filter.earlier_with(~D, ~step, ~mass, n, at(p, prefix), mass(at(p, prefix)), word) ==
    Ref.reference(n, Ref.tree(~D, ~step, ~accept, n, at(p, prefix)), word) : Filter.Earlier}:
  rooted_at(~D, ~at, ~push, ~step, ~accept, ~mass, ~width, ~append, ~exact,
    n, p, prefix, word, mass(at(p, prefix)), fits, {==})

def Ranks(base: Maybe<&2, Nat>, earlier: Filter.Earlier, kept: Maybe<&2, Nat>) -> Data:
  match base earlier kept:
    case Some{id} Filter.Before{skipped} Some{after}: {Nat.add(skipped, after) == id : Nat}
    case _ Filter.Excluded{} None{}: Unit
    case None{} Filter.Before{_} None{}: Unit
    case _ _ _: Empty

def leaf(+base: Bool, +drop: Bool) -> Ranks(Codec.leaf_rank(base), Ref.reference(0n, Codec.leaf(drop), WNil{}),
  Codec.leaf_rank(Bool.and(base, Bool.not(drop)))):
  match base drop:
    case True{} False{}: {==}
    case True{} True{}: Unit{}
    case False{} False{}: Unit{}
    case False{} True{}: Unit{}

def sum_shift(+b: Nat, +d: Nat, +k: Nat, +id: Nat, +skipped: Nat, +after: Nat,
  partition: {b == Nat.add(d, k) : Nat}, split: {Nat.add(skipped, after) == id : Nat}) ->
  {Nat.add(Nat.add(d, skipped), Nat.add(k, after)) == Nat.add(b, id) : Nat}:
  %Equal.sym(Nat, b, Nat.add(d, k), partition) : {Nat.add(Nat.add(d, skipped), Nat.add(k, after)) == Nat.add(_, id) : Nat}
  %split : {Nat.add(Nat.add(d, skipped), Nat.add(k, after)) == Nat.add(Nat.add(d, k), _) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(d, skipped), Nat.add(k, after)), Nat.add(d, Nat.add(skipped, Nat.add(k, after))),
    A.add_assoc(d, skipped, Nat.add(k, after))) : {_ == Nat.add(Nat.add(d, k), Nat.add(skipped, after)) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(d, k), Nat.add(skipped, after)), Nat.add(d, Nat.add(k, Nat.add(skipped, after))),
    A.add_assoc(d, k, Nat.add(skipped, after))) :
    {Nat.add(d, Nat.add(skipped, Nat.add(k, after))) == _ : Nat}
  Equal.cong(Nat, Nat, rest => Nat.add(d, rest), Nat.add(skipped, Nat.add(k, after)), Nat.add(k, Nat.add(skipped, after)),
    A.add_swap(skipped, k, after))

def shift(+base: Maybe<&2, Nat>, +earlier: Filter.Earlier, +kept: Maybe<&2, Nat>,
  +b: Nat, +d: Nat, +k: Nat, partition: {b == Nat.add(d, k) : Nat}, relation: Ranks(base, earlier, kept)) ->
  Ranks(Codec.offset(b, base), Ref.offset(d, earlier), Codec.offset(k, kept)):
  match base earlier kept:
    case Some{id} Filter.Before{skipped} Some{after}: sum_shift(b, d, k, id, skipped, after, partition, relation)
    case _ Filter.Excluded{} None{}: Unit{}
    case None{} Filter.Before{_} None{}: Unit{}
    case Some{_} Filter.Before{_} None{}: relation
    case Some{_} Filter.Excluded{} Some{_}: relation
    case None{} Filter.Before{_} Some{_}: relation
    case None{} Filter.Excluded{} Some{_}: relation

def correction(+base: Maybe<&2, Nat>, +earlier: Filter.Earlier, +kept: Maybe<&2, Nat>, relation: Ranks(base, earlier, kept)) ->
  {Ref.correct(base, earlier) == kept : Maybe<&2, Nat>}:
  match base earlier kept:
    case Some{+id} Filter.Before{+skipped} Some{+after}:
      %relation : {Some{Nat.sub(_, skipped)} == Some{after} : Maybe<&2, Nat>}
      Equal.cong(Nat, Maybe<&2, Nat>, n => Some{n}, Nat.sub(Nat.add(skipped, after), skipped), after, Dense.shifted_sub(skipped, after))
    case _ Filter.Excluded{} None{}: {==}
    case None{} Filter.Before{_} None{}: {==}
    case Some{_} Filter.Before{_} None{}: Empty.absurd({Ref.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
    case Some{_} Filter.Excluded{} Some{_}: Empty.absurd({Ref.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
    case None{} Filter.Before{_} Some{_}: Empty.absurd({Ref.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
    case None{} Filter.Excluded{} Some{_}: Empty.absurd({Ref.correct(base, earlier) == kept : Maybe<&2, Nat>}, relation)
