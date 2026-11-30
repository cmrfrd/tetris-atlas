import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Dense
import ./CodecCapDifference.bend as Difference
import ./CodecCapEarlierLaws.bend as Laws
import ./CodecCapLanguage.bend as Language
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union

def ref_count(+n: Nat, cursor: Filter.BucketCursor) -> Nat:
  Codec.count(n, Union.reference(n, cursor))

def zero_left(+left: Nat, +right: Nat, empty: {Nat.add(left, right) == 0n : Nat}) -> {left == 0n : Nat}:
  match left:
    case 0n: {==}
    case 1n+k: Empty.absurd({1n+k == 0n : Nat}, Language.nonzero_zero(Nat.add(k, right), empty))

def zero_right(+left: Nat, +right: Nat, empty: {Nat.add(left, right) == 0n : Nat}) -> {right == 0n : Nat}:
  match left:
    case 0n: empty
    case 1n+k: Empty.absurd({right == 0n : Nat}, Language.nonzero_zero(Nat.add(k, right), empty))

def terminal(+cursor: Filter.BucketCursor, +accept: Bool, +removed: Nat, exact: {Codec.size(accept) == removed : Nat}) ->
  {Laws.native(0n, cursor, removed, WNil{}) == Laws.reference(0n, Codec.leaf(accept), WNil{}) : Filter.Earlier}:
  match accept:
    case False{}:
      %exact : {Laws.native(0n, cursor, _, WNil{}) == Filter.Before{0n} : Filter.Earlier}
      {==}
    case True{}:
      %exact : {Laws.native(0n, cursor, _, WNil{}) == Filter.Excluded{} : Filter.Earlier}
      {==}

def offset_exact(+left: Nat, +suffix: Filter.Earlier) ->
  {Filter.add_before(left, suffix) == Laws.offset(left, suffix) : Filter.Earlier}:
  match suffix:
    case Filter.Excluded{}: {==}
    case Filter.Before{_}: {==}

def empty_walk(+n: Nat, +cursor: Filter.BucketCursor, +word: Word(n),
  +empty: {ref_count(n, cursor) == 0n : Nat}) ->
  {Filter.Before{0n} == Laws.reference(n, Union.reference(n, cursor), word) : Filter.Earlier}:
  match n word:
    case 0n WNil{}: terminal(cursor, Union.accepts_family(cursor), 0n, empty)
    case 1n+k WCon{False{}, tail}:
      +zero = Filter.family_step(cursor, False{})
      +one = Filter.family_step(cursor, True{})
      empty_walk(k, zero, tail, zero_left(ref_count(k, zero), ref_count(k, one), empty))
    case 1n+k WCon{True{}, tail}:
      +zero = Filter.family_step(cursor, False{})
      +one = Filter.family_step(cursor, True{})
      no_zero = zero_left(ref_count(k, zero), ref_count(k, one), empty)
      no_one = zero_right(ref_count(k, zero), ref_count(k, one), empty)
      %Equal.sym(Nat, ref_count(k, zero), 0n, no_zero) :
        {Filter.Before{0n} == Laws.offset(_, Laws.reference(k, Union.reference(k, one), tail)) : Filter.Earlier}
      Equal.cong(Filter.Earlier, Filter.Earlier, result => Laws.offset(0n, result),
        Filter.Before{0n}, Laws.reference(k, Union.reference(k, one), tail), empty_walk(k, one, tail, no_one))

def next_width(+p: Nat, +k: Nat, width: {Nat.add(p, 1n+k) == 200n : Nat}) ->
  {Nat.add(1n+p, k) == 200n : Nat}:
  Equal.trans(Nat, 1n+Nat.add(p, k), Nat.add(p, 1n+k), 200n,
    Equal.sym(Nat, Nat.add(p, 1n+k), 1n+Nat.add(p, k), A.add_succ(p, k)), width)

def Exact(+n: Nat, +cursor: Filter.BucketCursor) -> Data:
  {Filter.family_mass(cursor) == ref_count(n, cursor) : Nat}

def child_exact(+p: Nat, +k: Nat, +prefix: Word(p), +bit: Bool,
  width: {Nat.add(1n+p, k) == 200n : Nat}) -> Exact(k, Filter.family_step(Laws.at(p, prefix), bit)):
  %Difference.scan_appended(p, Filter.family_start(), prefix, bit) : Exact(k, _)
  Union.codec_cap_union_prefix_mass_exact(1n+p, k, UnionProofs.push(p, prefix, bit), width)

def count_at_child(+p: Nat, +k: Nat, +prefix: Word(p), +bit: Bool, +removed: Nat,
  exact: {ref_count(k, Filter.family_step(Laws.at(p, prefix), bit)) == removed : Nat}) ->
  {ref_count(k, Laws.at(1n+p, UnionProofs.push(p, prefix, bit))) == removed : Nat}:
  +extended = Laws.at(1n+p, UnionProofs.push(p, prefix, bit))
  +child = Filter.family_step(Laws.at(p, prefix), bit)
  %Equal.sym(Filter.BucketCursor, extended, child, Difference.scan_appended(p, Filter.family_start(), prefix, bit)) :
    {ref_count(k, _) == removed : Nat}
  exact

def Walk(+n: Nat, +cursor: Filter.BucketCursor, +removed: Nat, +word: Word(n)) -> Data:
  {Laws.native(n, cursor, removed, word) == Laws.reference(n, Union.reference(n, cursor), word) : Filter.Earlier}

def remaining(+left: Nat, +right: Nat, +removed: Nat, exact: {Nat.add(left, right) == removed : Nat}) ->
  {right == Nat.sub(removed, left) : Nat}:
  %exact : {right == Nat.sub(_, left) : Nat}
  Equal.sym(Nat, Nat.sub(Nat.add(left, right), left), right, Dense.shifted_sub(left, right))

def walk(+n: Nat, +p: Nat, +prefix: Word(p), +removed: Nat, +word: Word(n),
  +width: {Nat.add(p, n) == 200n : Nat}, exact: {ref_count(n, Laws.at(p, prefix)) == removed : Nat}) ->
  Walk(n, Laws.at(p, prefix), removed, word):
  match n removed word:
    case _ 0n _: empty_walk(n, Laws.at(p, prefix), word, exact)
    case 0n 1n+r WNil{}: terminal(Laws.at(p, prefix), Union.accepts_family(Laws.at(p, prefix)), 1n+r, exact)
    case 1n++k 1n+r WCon{False{}, tail}:
      +next = next_width(p, k, width)
      +zero = Filter.family_step(Laws.at(p, prefix), False{})
      %Difference.scan_appended(p, Filter.family_start(), prefix, False{}) : Walk(k, _, Filter.family_mass(zero), tail)
      walk(k, 1n+p, UnionProofs.push(p, prefix, False{}), Filter.family_mass(zero), tail, next,
        count_at_child(p, k, prefix, False{}, Filter.family_mass(zero),
          Equal.sym(Nat, Filter.family_mass(zero), ref_count(k, zero), child_exact(p, k, prefix, False{}, next))))
    case 1n++k 1n++r WCon{True{}, +tail}:
      +next = next_width(p, k, width)
      +zero = Filter.family_step(Laws.at(p, prefix), False{})
      +one = Filter.family_step(Laws.at(p, prefix), True{})
      +left = Filter.family_mass(zero)
      +z = ref_count(k, zero)
      +o = ref_count(k, one)
      +sub = Nat.sub(1n+r, left)
      +zero_exact = child_exact(p, k, prefix, False{}, next)
      one_mass = Equal.trans(Nat, o, Nat.sub(1n+r, z), sub, remaining(z, o, 1n+r, exact),
        Equal.cong(Nat, Nat, mass => Nat.sub(1n+r, mass), z, left, Equal.sym(Nat, left, z, zero_exact)))
      +run = Laws.native(k, one, sub, tail)
      +reference = Laws.reference(k, Union.reference(k, one), tail)
      smaller : Walk(k, one, sub, tail) = (%Difference.scan_appended(p, Filter.family_start(), prefix, True{}) : Walk(k, _, sub, tail)
        walk(k, 1n+p, UnionProofs.push(p, prefix, True{}), sub, tail, next, count_at_child(p, k, prefix, True{}, sub, one_mass)))
      Equal.trans(Filter.Earlier, Filter.add_before(left, run), Laws.offset(left, run), Laws.offset(z, reference),
        offset_exact(left, run),
        Equal.trans(Filter.Earlier, Laws.offset(left, run), Laws.offset(left, reference), Laws.offset(z, reference),
          Equal.cong(Filter.Earlier, Filter.Earlier, result => Laws.offset(left, result), run, reference, smaller),
          Equal.cong(Nat, Filter.Earlier, mass => Laws.offset(mass, reference), left, z, zero_exact)))

def Laws.codec_two_cap_native_earlier_exact(n, p, prefix, word, width):
  +cursor = Laws.at(p, prefix)
  walk(n, p, prefix, Filter.family_mass(cursor), word, width,
    Equal.sym(Nat, Filter.family_mass(cursor), ref_count(n, cursor),
      Union.codec_cap_union_prefix_mass_exact(p, n, prefix, width)))
