import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapDisjointLaws.bend as D
import ./CodecCapMixedLaws.bend as Laws
import ./CodecCapSplit.bend as SplitProofs
import ./CodecCapSplitDisjoint.bend as SplitDisjointProofs
import ./CodecCapSplitDisjointLaws.bend as SD
import ./CodecCapSplitLaws.bend as Split
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union
import ./CodecDifference.bend as Difference
import ./CodecQuery.bend as Query

def split_root(+p: Nat, +word: Word(p)) -> Filter.BucketCursor:
  Filter.Buckets{SD.split_root(p, Board.Hole16{}, word), SD.split_root(p, Board.Hole17{}, word),
    SD.split_root(p, Board.Hole18{}, word)}

def components(+p: Nat, +a: Filter.BucketCursor, +x: Prefix.Cursor, +y: Prefix.Cursor, +z: Prefix.Cursor, +word: Word(p)) ->
  {Laws.read(p, Filter.Mixed{a, Filter.Buckets{x, y, z}}, word) ==
    Filter.Mixed{Union.read_family(p, a, word), Filter.Buckets{Split.read(p, x, word), Split.read(p, y, word), Split.read(p, z, word)}} :
    Filter.MixedCursor}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{+bit, tail}:
      components(k, Filter.family_step(a, bit), Prefix.split_step(x, bit), Prefix.split_step(y, bit), Prefix.split_step(z, bit), tail)

def normalized(+p: Nat, +word: Word(p)) -> Filter.MixedCursor:
  Filter.Mixed{Union.at(p, word), split_root(p, word)}

def at_components(+p: Nat, +word: Word(p)) -> {Laws.at(p, word) == normalized(p, word) : Filter.MixedCursor}:
  components(p, Filter.family_start(), Prefix.start(20n, 16n, 10n), Prefix.start(20n, 17n, 10n), Prefix.start(20n, 18n, 10n), word)

def count(+n: Nat, cursor: Filter.MixedCursor) -> Nat:
  Codec.count(n, Laws.tree(n, cursor))

def Mass(+n: Nat, +cursor: Filter.MixedCursor) -> Data:
  {Filter.mixed_mass(cursor) == count(n, cursor) : Nat}

def mass_at(+n: Nat, +from: Filter.MixedCursor, +to: Filter.MixedCursor,
  same: {from == to : Filter.MixedCursor}, exact: Mass(n, from)) -> Mass(n, to):
  %same : Mass(n, _)
  exact

def fork_from_counts(+mass: Nat, +zero: Nat, +one: Nat, +z: Nat, +o: Nat,
  root: {mass == Nat.add(z, o) : Nat}, left: {zero == z : Nat}, right: {one == o : Nat}) ->
  {mass == Nat.add(zero, one) : Nat}:
  Equal.trans(Nat, mass, Nat.add(z, o), Nat.add(zero, one), root,
    Equal.sym(Nat, Nat.add(zero, one), Nat.add(z, o), Query.sum_exact(zero, one, z, o, left, right)))

def normal_child_count(+p: Nat, +n: Nat, +word: Word(p), +bit: Bool, width: {Nat.add(1n+p, n) == 200n : Nat}) ->
  {Filter.family_mass(Filter.family_step(Union.at(p, word), bit)) ==
    UnionProofs.union_count(n, Filter.family_step(Union.at(p, word), bit)) : Nat}:
  %UnionProofs.scan_appended(p, Filter.family_start(), word, bit) :
    {Filter.family_mass(_) == UnionProofs.union_count(n, _) : Nat}
  Union.codec_cap_union_prefix_mass_exact(1n+p, n, UnionProofs.push(p, word, bit), width)

def normal_fork(+n: Nat, +p: Nat, +word: Word(p), +width: {Nat.add(p, 1n+n) == 200n : Nat}) ->
  {Filter.family_mass(Union.at(p, word)) == Nat.add(
    Filter.family_mass(Filter.family_step(Union.at(p, word), False{})),
    Filter.family_mass(Filter.family_step(Union.at(p, word), True{}))) : Nat}:
  +root = Union.at(p, word)
  +zero = Filter.family_step(root, False{})
  +one = Filter.family_step(root, True{})
  +child_width = Difference.next_width(p, n, 200n, width)
  fork_from_counts(Filter.family_mass(root), Filter.family_mass(zero), Filter.family_mass(one),
    UnionProofs.union_count(n, zero), UnionProofs.union_count(n, one),
    Union.codec_cap_union_prefix_mass_exact(p, 1n+n, word, width),
    normal_child_count(p, n, word, False{}, child_width), normal_child_count(p, n, word, True{}, child_width))

def split_count_exact(+n: Nat, +p: Nat, bucket: Board.Bucket, +word: Word(p), +width: {Nat.add(p, n) == 200n : Nat}) ->
  {Prefix.mass(SD.split_root(p, bucket, word)) == SplitProofs.split_count(n, SD.split_root(p, bucket, word)) : Nat}:
  match bucket:
    case Board.Hole16{}: Split.codec_cap_split_prefix_count_exact(20n, 16n, 10n, p, n, word, {==}, Equal.sym(Nat, Nat.add(p, n), 200n, width))
    case Board.Hole17{}: Split.codec_cap_split_prefix_count_exact(20n, 17n, 10n, p, n, word, {==}, Equal.sym(Nat, Nat.add(p, n), 200n, width))
    case Board.Hole18{}: Split.codec_cap_split_prefix_count_exact(20n, 18n, 10n, p, n, word, {==}, Equal.sym(Nat, Nat.add(p, n), 200n, width))

def split_read_push(+p: Nat, +cursor: Prefix.Cursor, +word: Word(p), +bit: Bool) ->
  {Split.read(1n+p, cursor, UnionProofs.push(p, word, bit)) == Prefix.split_step(Split.read(p, cursor, word), bit) : Prefix.Cursor}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{b, tail}: split_read_push(k, Prefix.split_step(cursor, b), tail, bit)

def split_child_count(+n: Nat, +p: Nat, +bucket: Board.Bucket, +word: Word(p), +bit: Bool, +width: {Nat.add(1n+p, n) == 200n : Nat}) ->
  {Prefix.mass(Prefix.split_step(SD.split_root(p, bucket, word), bit)) ==
    SplitProofs.split_count(n, Prefix.split_step(SD.split_root(p, bucket, word), bit)) : Nat}:
  %split_read_push(p, Prefix.start(20n, Board.highest(bucket), 10n), word, bit) :
    {Prefix.mass(_) == SplitProofs.split_count(n, _) : Nat}
  split_count_exact(n, 1n+p, bucket, UnionProofs.push(p, word, bit), width)

def split_fork(+n: Nat, +p: Nat, +bucket: Board.Bucket, +word: Word(p), +width: {Nat.add(p, 1n+n) == 200n : Nat}) ->
  {Prefix.mass(SD.split_root(p, bucket, word)) == Nat.add(
    Prefix.mass(Prefix.split_step(SD.split_root(p, bucket, word), False{})),
    Prefix.mass(Prefix.split_step(SD.split_root(p, bucket, word), True{}))) : Nat}:
  +root = SD.split_root(p, bucket, word)
  +zero = Prefix.split_step(root, False{})
  +one = Prefix.split_step(root, True{})
  +child_width = Difference.next_width(p, n, 200n, width)
  fork_from_counts(Prefix.mass(root), Prefix.mass(zero), Prefix.mass(one), SplitProofs.split_count(n, zero), SplitProofs.split_count(n, one),
    split_count_exact(1n+n, p, bucket, word, width), split_child_count(n, p, bucket, word, False{}, child_width),
    split_child_count(n, p, bucket, word, True{}, child_width))

def split_family_fork(+n: Nat, +p: Nat, +word: Word(p), +width: {Nat.add(p, 1n+n) == 200n : Nat}) ->
  {Filter.family_mass(split_root(p, word)) ==
    Nat.add(Filter.family_mass(Filter.split_family_step(split_root(p, word), False{})),
      Filter.family_mass(Filter.split_family_step(split_root(p, word), True{}))) : Nat}:
  +a = SD.split_root(p, Board.Hole16{}, word)
  +b = SD.split_root(p, Board.Hole17{}, word)
  +c = SD.split_root(p, Board.Hole18{}, word)
  +az = Prefix.mass(Prefix.split_step(a, False{}))
  +ao = Prefix.mass(Prefix.split_step(a, True{}))
  +bz = Prefix.mass(Prefix.split_step(b, False{}))
  +bo = Prefix.mass(Prefix.split_step(b, True{}))
  +cz = Prefix.mass(Prefix.split_step(c, False{}))
  +co = Prefix.mass(Prefix.split_step(c, True{}))
  Equal.trans(Nat, Filter.family_mass(split_root(p, word)),
    Nat.add(Nat.add(az, ao), Nat.add(Nat.add(bz, bo), Nat.add(cz, co))),
    Nat.add(Nat.add(az, Nat.add(bz, cz)), Nat.add(ao, Nat.add(bo, co))),
    UnionProofs.three_equal(Prefix.mass(a), Prefix.mass(b), Prefix.mass(c),
      Nat.add(az, ao), Nat.add(bz, bo), Nat.add(cz, co),
      split_fork(n, p, Board.Hole16{}, word, width), split_fork(n, p, Board.Hole17{}, word, width), split_fork(n, p, Board.Hole18{}, word, width)),
    UnionProofs.regroup_three(az, ao, bz, bo, cz, co))

def fork_mixed(+n: Nat, +p: Nat, +word: Word(p), +width: {Nat.add(p, 1n+n) == 200n : Nat}) ->
  {Filter.mixed_mass(normalized(p, word)) == Nat.add(
    Filter.mixed_mass(Filter.mixed_step(normalized(p, word), False{})),
    Filter.mixed_mass(Filter.mixed_step(normalized(p, word), True{}))) : Nat}:
  +orig = Union.at(p, word)
  +split = split_root(p, word)
  +az = Filter.family_mass(Filter.family_step(orig, False{}))
  +ao = Filter.family_mass(Filter.family_step(orig, True{}))
  +bz = Filter.family_mass(Filter.split_family_step(split, False{}))
  +bo = Filter.family_mass(Filter.split_family_step(split, True{}))
  Equal.trans(Nat, Filter.mixed_mass(normalized(p, word)), Nat.add(Nat.add(az, ao), Nat.add(bz, bo)),
    Nat.add(Nat.add(az, bz), Nat.add(ao, bo)),
    Query.sum_exact(Filter.family_mass(orig), Filter.family_mass(split), Nat.add(az, ao), Nat.add(bz, bo),
      normal_fork(n, p, word, width), split_family_fork(n, p, word, width)),
    Difference.regroup(az, ao, bz, bo))

def and_reverse(+a: Bool, +b: Bool, evidence: {Bool.and(b, a) == False{} : Bool}) ->
  {Bool.and(a, b) == False{} : Bool}:
  match a b:
    case True{} True{}: evidence
    case False{} _: {==}
    case True{} False{}: {==}

def misses_or(+a: Bool, b: Bool, +c: Bool, ab: {Bool.and(a, b) == False{} : Bool}, ac: {Bool.and(a, c) == False{} : Bool}) ->
  {Bool.and(a, Bool.or(b, c)) == False{} : Bool}:
  match a b:
    case False{} _: {==}
    case True{} False{}: ac
    case True{} True{}: ab

def or_misses(a: Bool, b: Bool, +c: Bool, ac: {Bool.and(a, c) == False{} : Bool}, bc: {Bool.and(b, c) == False{} : Bool}) ->
  {Bool.and(Bool.or(a, b), c) == False{} : Bool}:
  match a:
    case False{}: bc
    case True{}: ac

def normal_hit(+p: Nat, +bucket: Board.Bucket, word: Word(p)) -> Bool:
  Prefix.accept(D.read_root(p, bucket, word))

def split_hit(+p: Nat, +bucket: Board.Bucket, word: Word(p)) -> Bool:
  Prefix.accept(SD.split_root(p, bucket, word))

def misses_split(+p: Nat, +original: Board.Bucket, +word: Word(p), +width: {Nat.add(p, 0n) == 200n : Nat}) ->
  {Bool.and(normal_hit(p, original, word), Union.accepts_family(split_root(p, word))) == False{} : Bool}:
  +hit = normal_hit(p, original, word)
  +b = split_hit(p, Board.Hole16{}, word)
  +c = split_hit(p, Board.Hole17{}, word)
  +d = split_hit(p, Board.Hole18{}, word)
  misses_or(hit, b, Bool.or(c, d),
    SD.codec_cap_original_and_split_prefix_disjoint(p, 0n, original, Board.Hole16{}, word, WNil{}, width),
    misses_or(hit, c, d, SD.codec_cap_original_and_split_prefix_disjoint(p, 0n, original, Board.Hole17{}, word, WNil{}, width),
      SD.codec_cap_original_and_split_prefix_disjoint(p, 0n, original, Board.Hole18{}, word, WNil{}, width)))

def groups_disjoint(+p: Nat, +word: Word(p), +width: {Nat.add(p, 0n) == 200n : Nat}) ->
  {Bool.and(Union.accepts_family(Union.at(p, word)), Union.accepts_family(split_root(p, word))) == False{} : Bool}:
  +a = normal_hit(p, Board.Hole16{}, word)
  +b = normal_hit(p, Board.Hole17{}, word)
  +c = normal_hit(p, Board.Hole18{}, word)
  +split = Union.accepts_family(split_root(p, word))
  %Equal.sym(Filter.BucketCursor, Union.at(p, word), UnionProofs.after(p, word),
    UnionProofs.projection(p, Prefix.start(20n, 16n, 10n), Prefix.start(20n, 17n, 10n),
      Prefix.start(20n, 18n, 10n), word)) : {Bool.and(Union.accepts_family(_), split) == False{} : Bool}
  or_misses(a, Bool.or(b, c), split, misses_split(p, Board.Hole16{}, word, width),
    or_misses(b, c, split, misses_split(p, Board.Hole17{}, word, width), misses_split(p, Board.Hole18{}, word, width)))

def split_terminal(+p: Nat, +word: Word(p), +width: {Nat.add(p, 0n) == 200n : Nat}) ->
  {Filter.family_mass(split_root(p, word)) == Codec.size(Union.accepts_family(split_root(p, word))) : Nat}:
  +a = SD.split_root(p, Board.Hole16{}, word)
  +b = SD.split_root(p, Board.Hole17{}, word)
  +c = SD.split_root(p, Board.Hole18{}, word)
  +x = Prefix.accept(a)
  +y = Prefix.accept(b)
  +z = Prefix.accept(c)
  Equal.trans(Nat, Filter.family_mass(split_root(p, word)), Nat.add(Codec.size(x), Nat.add(Codec.size(y), Codec.size(z))),
    Codec.size(Union.accepts_family(split_root(p, word))),
    UnionProofs.three_equal(Prefix.mass(a), Prefix.mass(b), Prefix.mass(c), Codec.size(x), Codec.size(y), Codec.size(z),
      split_count_exact(0n, p, Board.Hole16{}, word, width), split_count_exact(0n, p, Board.Hole17{}, word, width),
      split_count_exact(0n, p, Board.Hole18{}, word, width)),
    UnionProofs.leaf_union(x, y, z,
      and_reverse(x, y, SD.codec_cap_split_prefix_buckets_disjoint(p, 0n, Board.Hole16{}, Board.Hole17{}, word, WNil{}, width, {==})),
      and_reverse(x, z, SD.codec_cap_split_prefix_buckets_disjoint(p, 0n, Board.Hole16{}, Board.Hole18{}, word, WNil{}, width, {==})),
      and_reverse(y, z, SD.codec_cap_split_prefix_buckets_disjoint(p, 0n, Board.Hole17{}, Board.Hole18{}, word, WNil{}, width, {==}))))

def leaf_disjoint(a: Bool, b: Bool, proof: {Bool.and(a, b) == False{} : Bool}) ->
  {Nat.add(Codec.size(a), Codec.size(b)) == Codec.size(Bool.or(a, b)) : Nat}:
  match a b:
    case True{} True{}: Empty.absurd({2n == 1n : Nat}, A.false_true(Equal.sym(Bool, True{}, False{}, proof)))
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def leaf(+p: Nat, +word: Word(p), +width: {Nat.add(p, 0n) == 200n : Nat}) -> Mass(0n, normalized(p, word)):
  +orig = Union.at(p, word)
  +split = split_root(p, word)
  +a = Union.accepts_family(orig)
  +b = Union.accepts_family(split)
  Equal.trans(Nat, Filter.mixed_mass(normalized(p, word)), Nat.add(Codec.size(a), Codec.size(b)),
    count(0n, normalized(p, word)),
    Query.sum_exact(Filter.family_mass(orig), Filter.family_mass(split), Codec.size(a), Codec.size(b),
      Union.codec_cap_union_prefix_mass_exact(p, 0n, word, width), split_terminal(p, word, width)),
    leaf_disjoint(a, b, groups_disjoint(p, word, width)))

def ForkMass(+cursor: Filter.MixedCursor) -> Data:
  {Filter.mixed_mass(cursor) == Nat.add(Filter.mixed_mass(Filter.mixed_step(cursor, False{})),
    Filter.mixed_mass(Filter.mixed_step(cursor, True{}))) : Nat}

def rooted_fork(+n: Nat, +p: Nat, +prefix: Word(p), +width: {Nat.add(p, 1n+n) == 200n : Nat}) ->
  ForkMass(Laws.at(p, prefix)):
  %Equal.sym(Filter.MixedCursor, Laws.at(p, prefix), normalized(p, prefix), at_components(p, prefix)) : ForkMass(_)
  fork_mixed(n, p, prefix, width)

def read_push(+p: Nat, +cursor: Filter.MixedCursor, +prefix: Word(p), +bit: Bool) ->
  {Laws.read(1n+p, cursor, UnionProofs.push(p, prefix, bit)) == Filter.mixed_step(Laws.read(p, cursor, prefix), bit) : Filter.MixedCursor}:
  match p prefix:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, tail}: read_push(k, Filter.mixed_step(cursor, head), tail, bit)

def Laws.codec_cap_mixed_prefix_count_exact(n, p, prefix, width):
  match n:
    case 0n:
      mass_at(0n, normalized(p, prefix), Laws.at(p, prefix),
        Equal.sym(Filter.MixedCursor, Laws.at(p, prefix), normalized(p, prefix), at_components(p, prefix)),
        leaf(p, prefix, width))
    case 1n+k:
      +cursor = Laws.at(p, prefix)
      +zero = Filter.mixed_step(cursor, False{})
      +one = Filter.mixed_step(cursor, True{})
      +zp = UnionProofs.push(p, prefix, False{})
      +op = UnionProofs.push(p, prefix, True{})
      +child_width = Difference.next_width(p, k, 200n, width)
      +m0 = mass_at(k, Laws.at(1n+p, zp), zero, read_push(p, Filter.mixed_start(), prefix, False{}),
        Laws.codec_cap_mixed_prefix_count_exact(k, 1n+p, zp, child_width))
      +m1 = mass_at(k, Laws.at(1n+p, op), one, read_push(p, Filter.mixed_start(), prefix, True{}),
        Laws.codec_cap_mixed_prefix_count_exact(k, 1n+p, op, child_width))
      Equal.trans(Nat, Filter.mixed_mass(cursor), Nat.add(Filter.mixed_mass(zero), Filter.mixed_mass(one)), count(1n+k, cursor),
        rooted_fork(k, p, prefix, width),
        Query.sum_exact(Filter.mixed_mass(zero), Filter.mixed_mass(one), count(k, zero), count(k, one), m0, m1))
