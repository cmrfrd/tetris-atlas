import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapDisjoint.bend as DisjointProofs
import ./CodecCapDisjointLaws.bend as Disjoint
import ./CodecCapLanguage.bend as LanguageProofs
import ./CodecCapLanguageLaws.bend as Language
import ./CodecCapUnionLaws.bend as Laws
import ./CodecDifference.bend as Difference
import ./CodecQuery.bend as Query

def bucket16(+p: Nat, word: Word(p)) -> Prefix.Cursor:
  Disjoint.read_root(p, Board.Hole16{}, word)

def bucket17(+p: Nat, word: Word(p)) -> Prefix.Cursor:
  Disjoint.read_root(p, Board.Hole17{}, word)

def bucket18(+p: Nat, word: Word(p)) -> Prefix.Cursor:
  Disjoint.read_root(p, Board.Hole18{}, word)

def after(+p: Nat, +word: Word(p)) -> Filter.BucketCursor:
  Filter.Buckets{bucket16(p, word), bucket17(p, word), bucket18(p, word)}

def read_cursor(+p: Nat, +cursor: Prefix.Cursor, word: Word(p)) -> Prefix.Cursor:
  Prefix.Cursor{+rows, +hole, scan} = cursor
  Prefix.Cursor{rows, hole, Language.read_prefix(p, rows, hole, scan, word)}

def projection(+p: Nat, +a: Prefix.Cursor, +b: Prefix.Cursor, +c: Prefix.Cursor, +word: Word(p)) ->
  {Laws.read_family(p, Filter.Buckets{a, b, c}, word) ==
    Filter.Buckets{read_cursor(p, a, word), read_cursor(p, b, word), read_cursor(p, c, word)} : Filter.BucketCursor}:
  match p a b c word:
    case 0n Prefix.Cursor{_, _, _} Prefix.Cursor{_, _, _} Prefix.Cursor{_, _, _} WNil{}: {==}
    case 1n+k Prefix.Cursor{_, _, _} Prefix.Cursor{_, _, _} Prefix.Cursor{_, _, _} WCon{+bit, tail}:
      projection(k, Prefix.step(a, bit), Prefix.step(b, bit), Prefix.step(c, bit), tail)

def bucket_count(+n: Nat, cursor: Prefix.Cursor) -> Nat:
  Codec.count(n, Language.tree(n, cursor))

def summed_counts(+n: Nat, cursor: Filter.BucketCursor) -> Nat:
  Filter.Buckets{a, b, c} = cursor
  Nat.add(bucket_count(n, a), Nat.add(bucket_count(n, b), bucket_count(n, c)))

def union_count(+n: Nat, cursor: Filter.BucketCursor) -> Nat:
  Codec.count(n, Laws.reference(n, cursor))

def three_equal(+a: Nat, +b: Nat, +c: Nat, +aa: Nat, +bb: Nat, +cc: Nat,
  pa: {a == aa : Nat}, pb: {b == bb : Nat}, pc: {c == cc : Nat}) ->
  {Nat.add(a, Nat.add(b, c)) == Nat.add(aa, Nat.add(bb, cc)) : Nat}:
  Query.sum_exact(a, Nat.add(b, c), aa, Nat.add(bb, cc), pa, Query.sum_exact(b, c, bb, cc, pb, pc))

def bucket_prefix_exact(+p: Nat, +n: Nat, +bucket: Board.Bucket, +word: Word(p), width: {200n == Nat.add(p, n) : Nat}) ->
  {Prefix.mass(Disjoint.read_root(p, bucket, word)) == bucket_count(n, Disjoint.read_root(p, bucket, word)) : Nat}:
  match bucket:
    case Board.Hole16{}: Language.codec_cap_prefix_root_prefix_count_exact(20n, 16n, 10n, p, n, word, {==}, width)
    case Board.Hole17{}: Language.codec_cap_prefix_root_prefix_count_exact(20n, 17n, 10n, p, n, word, {==}, width)
    case Board.Hole18{}: Language.codec_cap_prefix_root_prefix_count_exact(20n, 18n, 10n, p, n, word, {==}, width)

def summed_exact(+p: Nat, +n: Nat, +word: Word(p), +width: {Nat.add(p, n) == 200n : Nat}) ->
  {Filter.family_mass(after(p, word)) == summed_counts(n, after(p, word)) : Nat}:
  +a = bucket16(p, word)
  +b = bucket17(p, word)
  +c = bucket18(p, word)
  +rev = Equal.sym(Nat, Nat.add(p, n), 200n, width)
  three_equal(Prefix.mass(a), Prefix.mass(b), Prefix.mass(c), bucket_count(n, a), bucket_count(n, b), bucket_count(n, c),
    bucket_prefix_exact(p, n, Board.Hole16{}, word, rev),
    bucket_prefix_exact(p, n, Board.Hole17{}, word, rev),
    bucket_prefix_exact(p, n, Board.Hole18{}, word, rev))

def leaf_union(a: Bool, b: Bool, c: Bool,
  ab: {Bool.and(a, b) == False{} : Bool}, ac: {Bool.and(a, c) == False{} : Bool},
  bc: {Bool.and(b, c) == False{} : Bool}) ->
  {Nat.add(Codec.size(a), Nat.add(Codec.size(b), Codec.size(c))) == Codec.size(Bool.or(a, Bool.or(b, c))) : Nat}:
  match a b c:
    case False{} False{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: Empty.absurd({2n == 1n : Nat}, A.false_true(Equal.sym(Bool, True{}, False{}, bc)))
    case True{} False{} False{}: {==}
    case True{} False{} True{}: Empty.absurd({2n == 1n : Nat}, A.false_true(Equal.sym(Bool, True{}, False{}, ac)))
    case True{} True{} False{}: Empty.absurd({2n == 1n : Nat}, A.false_true(Equal.sym(Bool, True{}, False{}, ab)))
    case True{} True{} True{}: Empty.absurd({3n == 1n : Nat}, A.false_true(Equal.sym(Bool, True{}, False{}, ab)))

def terminal_union(+p: Nat, +word: Word(p), +width: {Nat.add(p, 0n) == 200n : Nat}) ->
  {summed_counts(0n, after(p, word)) == union_count(0n, after(p, word)) : Nat}:
  leaf_union(Prefix.accept(bucket16(p, word)), Prefix.accept(bucket17(p, word)), Prefix.accept(bucket18(p, word)),
    Disjoint.codec_cap_prefix_buckets_disjoint(p, 0n, Board.Hole16{}, Board.Hole17{}, word, WNil{}, width, {==}),
    Disjoint.codec_cap_prefix_buckets_disjoint(p, 0n, Board.Hole16{}, Board.Hole18{}, word, WNil{}, width, {==}),
    Disjoint.codec_cap_prefix_buckets_disjoint(p, 0n, Board.Hole17{}, Board.Hole18{}, word, WNil{}, width, {==}))

def push(+p: Nat, word: Word(p), bit: Bool) -> Word(1n+p):
  match p word:
    case 0n WNil{}: WCon{bit, WNil{}}
    case 1n+k WCon{head, tail}: WCon{head, push(k, tail, bit)}

def scan_push(+p: Nat, +rows: Nat, +y: Nat, +scan: Prefix.Scan, +word: Word(p), +bit: Bool) ->
  {Language.read_prefix(1n+p, rows, y, scan, push(p, word, bit)) ==
    Prefix.scan_step(rows, y, Language.read_prefix(p, rows, y, scan, word), bit) : Prefix.Scan}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, tail}: scan_push(k, rows, y, Prefix.scan_step(rows, y, scan, head), tail, bit)

def bucket_push(+p: Nat, +bucket: Board.Bucket, +word: Word(p), +bit: Bool) ->
  {Disjoint.read_root(1n+p, bucket, push(p, word, bit)) ==
    Prefix.step(Disjoint.read_root(p, bucket, word), bit) : Prefix.Cursor}:
  +y = Board.highest(bucket)
  +seed = Language.initial_scan(20n, y, 10n)
  Equal.cong(Prefix.Scan, Prefix.Cursor, scan => Prefix.Cursor{20n, y, scan},
    Language.read_prefix(1n+p, 20n, y, seed, push(p, word, bit)),
    Prefix.scan_step(20n, y, Language.read_prefix(p, 20n, y, seed, word), bit), scan_push(p, 20n, y, seed, word, bit))

def push_family(+p: Nat, +word: Word(p), +bit: Bool) ->
  {after(1n+p, push(p, word, bit)) == Filter.family_step(after(p, word), bit) : Filter.BucketCursor}:
  +next = push(p, word, bit)
  %bucket_push(p, Board.Hole16{}, word, bit) :
    {after(1n+p, next) == Filter.Buckets{_, Prefix.step(bucket17(p, word), bit), Prefix.step(bucket18(p, word), bit)} : Filter.BucketCursor}
  %bucket_push(p, Board.Hole17{}, word, bit) :
    {after(1n+p, next) == Filter.Buckets{bucket16(1n+p, next), _, Prefix.step(bucket18(p, word), bit)} : Filter.BucketCursor}
  %bucket_push(p, Board.Hole18{}, word, bit) :
    {after(1n+p, next) == Filter.Buckets{bucket16(1n+p, next), bucket17(1n+p, next), _} : Filter.BucketCursor}
  {==}

def regroup_three(+za: Nat, +oa: Nat, +zb: Nat, +ob: Nat, +zc: Nat, +oc: Nat) ->
  {Nat.add(Nat.add(za, oa), Nat.add(Nat.add(zb, ob), Nat.add(zc, oc))) ==
    Nat.add(Nat.add(za, Nat.add(zb, zc)), Nat.add(oa, Nat.add(ob, oc))) : Nat}:
  +a = Nat.add(za, oa)
  +here = Nat.add(Nat.add(zb, ob), Nat.add(zc, oc))
  +grouped = Nat.add(Nat.add(zb, zc), Nat.add(ob, oc))
  Equal.trans(Nat, Nat.add(a, here), Nat.add(a, grouped),
    Nat.add(Nat.add(za, Nat.add(zb, zc)), Nat.add(oa, Nat.add(ob, oc))),
    Equal.cong(Nat, Nat, count => Nat.add(a, count), here, grouped, Difference.regroup(zb, ob, zc, oc)),
    Difference.regroup(za, oa, Nat.add(zb, zc), Nat.add(ob, oc)))

def summed_forks(+n: Nat, cursor: Filter.BucketCursor) ->
  {summed_counts(1n+n, cursor) ==
    Nat.add(summed_counts(n, Filter.family_step(cursor, False{})), summed_counts(n, Filter.family_step(cursor, True{}))) : Nat}:
  match cursor:
    case Filter.Buckets{+a, +b, +c}:
      regroup_three(bucket_count(n, Prefix.step(a, False{})), bucket_count(n, Prefix.step(a, True{})),
        bucket_count(n, Prefix.step(b, False{})), bucket_count(n, Prefix.step(b, True{})),
        bucket_count(n, Prefix.step(c, False{})), bucket_count(n, Prefix.step(c, True{})))

def moved_child(+n: Nat, +from: Filter.BucketCursor, +to: Filter.BucketCursor, same: {from == to : Filter.BucketCursor},
  exact: {summed_counts(n, from) == union_count(n, from) : Nat}) ->
  {summed_counts(n, to) == union_count(n, to) : Nat}:
  %same : {summed_counts(n, _) == union_count(n, _) : Nat}
  exact

def union_exact(+n: Nat, +p: Nat, +word: Word(p), width: {Nat.add(p, n) == 200n : Nat}) ->
  {summed_counts(n, after(p, word)) == union_count(n, after(p, word)) : Nat}:
  match n:
    case 0n: terminal_union(p, word, width)
    case 1n+k:
      +cursor = after(p, word)
      +zero = Filter.family_step(cursor, False{})
      +one = Filter.family_step(cursor, True{})
      +pushed_zero = push(p, word, False{})
      +pushed_one = push(p, word, True{})
      +next_width = Equal.trans(Nat, 1n+Nat.add(p, k), Nat.add(p, 1n+k), 200n,
        Equal.sym(Nat, Nat.add(p, 1n+k), 1n+Nat.add(p, k), A.add_succ(p, k)), width)
      Equal.trans(Nat, summed_counts(1n+k, cursor), Nat.add(summed_counts(k, zero), summed_counts(k, one)),
        Nat.add(union_count(k, zero), union_count(k, one)),
        summed_forks(k, cursor),
        Query.sum_exact(summed_counts(k, zero), summed_counts(k, one), union_count(k, zero), union_count(k, one),
          moved_child(k, after(1n+p, pushed_zero), zero, push_family(p, word, False{}),
            union_exact(k, 1n+p, pushed_zero, next_width)),
          moved_child(k, after(1n+p, pushed_one), one, push_family(p, word, True{}),
            union_exact(k, 1n+p, pushed_one, next_width))))

def Laws.codec_cap_union_prefix_mass_exact(p, n, word, width):
  +cursor = Laws.read_family(p, Filter.family_start(), word)
  +parts = after(p, word)
  +same = projection(p, Prefix.start(20n, 16n, 10n), Prefix.start(20n, 17n, 10n), Prefix.start(20n, 18n, 10n), word)
  Equal.trans(Nat, Filter.family_mass(cursor), Filter.family_mass(parts), union_count(n, cursor),
    Equal.cong(Filter.BucketCursor, Nat, body => Filter.family_mass(body), cursor, parts, same),
    Equal.trans(Nat, Filter.family_mass(parts), summed_counts(n, parts), union_count(n, cursor),
      summed_exact(p, n, word, width),
      Equal.trans(Nat, summed_counts(n, parts), union_count(n, parts), union_count(n, cursor),
        union_exact(n, p, word, width),
        Equal.cong(Filter.BucketCursor, Nat, body => union_count(n, body),
          parts, cursor, Equal.sym(Filter.BucketCursor, cursor, parts, same)))))

def collect_appended(+p: Nat, +prior: +List<Bool>, +word: Word(p), +bit: Bool) ->
  {Codec.collect(1n+p, prior, push(p, word, bit)) ==
    Con{bit, Codec.collect(p, prior, word)} : +List<Bool>}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, tail}: collect_appended(k, Con{head, prior}, tail, bit)

def scan_appended(+p: Nat, +cursor: Filter.BucketCursor, +word: Word(p), +bit: Bool) ->
  {Laws.read_family(1n+p, cursor, push(p, word, bit)) ==
    Filter.family_step(Laws.read_family(p, cursor, word), bit) : Filter.BucketCursor}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{head, tail}: scan_appended(k, Filter.family_step(cursor, head), tail, bit)
