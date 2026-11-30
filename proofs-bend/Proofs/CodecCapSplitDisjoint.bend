import Base
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/CodecPrefix.bend as Words
import ./Arithmetic.bend as A
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapDisjoint.bend as OriginalProofs
import ./CodecCapDisjointLaws.bend as Original
import ./CodecCapGeometry.bend as GeometryProofs
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapPhysical.bend as Physical
import ./CodecCapSplit.bend as SplitProofs
import ./CodecCapSplitLaws.bend as Split
import ./CodecCapSplitDisjointLaws.bend as Laws
import ./CodecCapSplitPhysical.bend as PhysicalSplit
import ./CodecCapSplitPhysicalLaws.bend as SplitPhysical

def full_column_rejects(bucket: Board.Bucket) ->
  {Board.classify_mode(bucket, True{}, Word.not(20n, Word.zero(20n))) == Column.Invalid{} : Column.Form}:
  match bucket:
    case Board.Hole16{}: {==}
    case Board.Hole17{}: {==}
    case Board.Hole18{}: {==}

def original_solid_is_full(+bucket: Board.Bucket, +word: Word(20n), has_solid: {Board.classify(bucket, word) == Column.SolidCap{} : Column.Form}) ->
  {word == Word.not(20n, Word.zero(20n)) : Word(20n)}:
  match bucket:
    case Board.Hole16{}: Physical.take_solid(word, Board.classify(bucket, word), has_solid, Physical.solid_shape(2n, 16n, word))
    case Board.Hole17{}: Physical.take_solid(word, Board.classify(bucket, word), has_solid, Physical.solid_shape(1n, 17n, word))
    case Board.Hole18{}: Physical.take_solid(word, Board.classify(bucket, word), has_solid, Physical.solid_shape(0n, 18n, word))

def full_is_conflict(+source: Board.Bucket, +other: Board.Bucket, +head: Word(20n),
  has_solid: {Board.classify(source, head) == Column.SolidCap{} : Column.Form}) ->
  {Board.classify_mode(other, True{}, head) == Column.Invalid{} : Column.Form}:
  %Equal.sym(Word(20n), head, Word.not(20n, Word.zero(20n)), original_solid_is_full(source, head, has_solid)) :
    {Board.classify_mode(other, True{}, _) == Column.Invalid{} : Column.Form}
  full_column_rejects(other)

def empty_or_ordinary(+ok: Bool, height: Nat) ->
  {Column.gapped(PhysicalSplit.physical_form(Column.if_form(ok, Column.Ordinary{height}))) == False{} : Bool}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def ordinary_has_no_cap(+n: Nat, +y: Nat, +tail: Word(n)) ->
  {Column.gapped(PhysicalSplit.physical_form(Column.ordinary(n, y, tail))) == False{} : Bool}:
  match n tail:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, rest}: ordinary_has_no_cap(k, y, rest)
    case 1n+k WCon{True{}, rest}:
      empty_or_ordinary(Bool.and(Nat.is_le(1n+k, y), Nat.is_eq(Column.holes(k, rest), 0n)), 1n+k)

def split_solid_shape(+a: Nat, +y: Nat, +word: Word(2n+Nat.add(a, y)),
  mark: {Column.classify_mode(a, y, True{}, word) == Column.SolidCap{} : Column.Form}) ->
  PhysicalSplit.RoleShape<1n+a, y, False{}, word>:
  match word:
    case WCon{False{}, +tail}:
      +form = Column.ordinary(1n+Nat.add(a, y), y, tail)
      Empty.absurd(PhysicalSplit.RoleShape<1n+a, y, False{}, word>,
        A.false_true(Equal.trans(Bool, False{}, Column.gapped(PhysicalSplit.physical_form(form)), True{},
          Equal.sym(Bool, Column.gapped(PhysicalSplit.physical_form(form)), False{}, ordinary_has_no_cap(1n+Nat.add(a, y), y, tail)),
          Equal.cong(Column.Form, Bool, f => Column.gapped(PhysicalSplit.physical_form(f)), form, Column.SolidCap{}, mark))))
    case WCon{True{}, +tail}:
      +form = Column.cap_mode(a, y, True{}, tail)
      %mark : PhysicalSplit.Shape(1n+a, y, word, _)
      PhysicalSplit.extend_shape(a, y, tail, form, PhysicalSplit.cap_shape(a, y, tail))

def hole_17_rejects_16(+head: Word(20n), shape: PhysicalSplit.RoleShape<2n, 17n, False{}, head>) ->
  {Board.classify_mode(Board.Hole16{}, True{}, head) == Column.Invalid{} : Column.Form}:
  match shape:
    case PhysicalSplit.RoleShape{+lower, exact, _}:
      %Equal.sym(Word(20n), head, PhysicalSplit.role_word(2n, 17n, False{}, lower), exact) :
        {Board.classify_mode(Board.Hole16{}, True{}, _) == Column.Invalid{} : Column.Form}
      {==}

def hole_18_rejects_16(+head: Word(20n), shape: PhysicalSplit.RoleShape<1n, 18n, False{}, head>) ->
  {Board.classify_mode(Board.Hole16{}, True{}, head) == Column.Invalid{} : Column.Form}:
  match shape:
    case PhysicalSplit.RoleShape{+lower, exact, _}:
      %Equal.sym(Word(20n), head, PhysicalSplit.role_word(1n, 18n, False{}, lower), exact) :
        {Board.classify_mode(Board.Hole16{}, True{}, _) == Column.Invalid{} : Column.Form}
      {==}

def hole_18_rejects_17(+head: Word(20n), shape: PhysicalSplit.RoleShape<1n, 18n, False{}, head>) ->
  {Board.classify_mode(Board.Hole17{}, True{}, head) == Column.Invalid{} : Column.Form}:
  match shape:
    case PhysicalSplit.RoleShape{+lower, exact, _}:
      %Equal.sym(Word(20n), head, PhysicalSplit.role_word(1n, 18n, False{}, lower), exact) :
        {Board.classify_mode(Board.Hole17{}, True{}, _) == Column.Invalid{} : Column.Form}
      {==}

def higher_hole_is_conflict(+high: Board.Bucket, +low: Board.Bucket, +head: Word(20n),
  ordered: {Original.earlier(low, high) == True{} : Bool},
  mark: {Board.classify_mode(high, True{}, head) == Column.SolidCap{} : Column.Form}) ->
  {Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}:
  match high low:
    case Board.Hole17{} Board.Hole16{}: hole_17_rejects_16(head, split_solid_shape(1n, 17n, head, mark))
    case Board.Hole18{} Board.Hole16{}: hole_18_rejects_16(head, split_solid_shape(0n, 18n, head, mark))
    case Board.Hole18{} Board.Hole17{}: hole_18_rejects_17(head, split_solid_shape(0n, 18n, head, mark))
    case Board.Hole16{} Board.Hole16{}: Empty.absurd({Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole16{} Board.Hole17{}: Empty.absurd({Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole16{} Board.Hole18{}: Empty.absurd({Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole17{} Board.Hole17{}: Empty.absurd({Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole17{} Board.Hole18{}: Empty.absurd({Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole18{} Board.Hole18{}: Empty.absurd({Board.classify_mode(low, True{}, head) == Column.Invalid{} : Column.Form}, A.false_true(ordered))

def pending_solid(+phase: Board.Phase, +form: Column.Form,
  before: {OriginalProofs.pending(PhysicalSplit.swap_phase(phase)) == True{} : Bool},
  no_solid: {Column.gapped(PhysicalSplit.physical_form(form)) == False{} : Bool}) ->
  {OriginalProofs.pending(PhysicalSplit.swap_phase(Board.apply_column(phase, form))) == True{} : Bool}:
  +actual = PhysicalSplit.swap_phase(Board.apply_column(phase, form))
  +expected = Board.apply_column(PhysicalSplit.swap_phase(phase), PhysicalSplit.physical_form(form))
  Equal.trans(Bool, OriginalProofs.pending(actual), OriginalProofs.pending(expected), True{},
    Equal.cong(Board.Phase, Bool, p => OriginalProofs.pending(p), actual, expected, PhysicalSplit.swap_apply(phase, form)),
    OriginalProofs.pending_after(PhysicalSplit.swap_phase(phase), PhysicalSplit.physical_form(form), before, no_solid))

def missing_solid(+phase: Board.Phase, pending: {OriginalProofs.pending(PhysicalSplit.swap_phase(phase)) == True{} : Bool}) ->
  {Board.phase_accepts(phase) == False{} : Bool}:
  Equal.trans(Bool, Board.phase_accepts(phase), Board.phase_accepts(PhysicalSplit.swap_phase(phase)), False{},
    Equal.sym(Bool, Board.phase_accepts(PhysicalSplit.swap_phase(phase)), Board.phase_accepts(phase),
      PhysicalSplit.swap_accept(phase)),
    OriginalProofs.pending_rejects(PhysicalSplit.swap_phase(phase), pending))

def parse_rejected(+n: Nat, +bucket: Board.Bucket, layout: Geometry.Columns(n)) ->
  {Geometry.parse_columns_mode(n, bucket, True{}, Board.Rejected{}, layout) == Board.Rejected{} : Board.Phase}:
  match n layout:
    case 0n Unit{}: {==}
    case 1n+k Geometry.ColumnCons{_, tail}: parse_rejected(k, bucket, tail)

def is_solid(+form: Column.Form, yes: {Column.gapped(PhysicalSplit.physical_form(form)) == True{} : Bool}) ->
  {form == Column.SolidCap{} : Column.Form}:
  match form:
    case Column.SolidCap{}: {==}
    case Column.Invalid{}: Empty.absurd({form == Column.SolidCap{} : Column.Form}, A.false_true(yes))
    case Column.Ordinary{_}: Empty.absurd({form == Column.SolidCap{} : Column.Form}, A.false_true(yes))
    case Column.GappedCap{}: Empty.absurd({form == Column.SolidCap{} : Column.Form}, A.false_true(yes))

def Clash(split: Bool, source: Board.Bucket, other: Board.Bucket) -> Data:
  match split:
    case False{}: Unit
    case True{}: {Original.earlier(other, source) == True{} : Bool}

def invalidates_other(+split: Bool, +source: Board.Bucket, +other: Board.Bucket, +head: Word(20n),
  mark: {Board.classify_mode(source, split, head) == Column.SolidCap{} : Column.Form}, clash: Clash(split, source, other)) ->
  {Board.classify_mode(other, True{}, head) == Column.Invalid{} : Column.Form}:
  match split:
    case False{}: full_is_conflict(source, other, head, mark)
    case True{}: higher_hole_is_conflict(source, other, head, clash, mark)

def rejects_with(+n: Nat, +bucket: Board.Bucket, +phase: Board.Phase, +form: Column.Form, +tail: Geometry.Columns(n),
  invalid: {form == Column.Invalid{} : Column.Form}) ->
  {Board.phase_accepts(Geometry.parse_columns_mode(n, bucket, True{}, Board.apply_column(phase, form), tail)) == False{} : Bool}:
  %Equal.sym(Column.Form, form, Column.Invalid{}, invalid) :
    {Board.phase_accepts(Geometry.parse_columns_mode(n, bucket, True{}, Board.apply_column(phase, _), tail)) == False{} : Bool}
  %Equal.sym(Board.Phase, Board.apply_column(phase, Column.Invalid{}), Board.Rejected{}, OriginalProofs.invalid_rejects(phase)) :
    {Board.phase_accepts(Geometry.parse_columns_mode(n, bucket, True{}, _, tail)) == False{} : Bool}
  Equal.cong(Board.Phase, Bool, p => Board.phase_accepts(p),
    Geometry.parse_columns_mode(n, bucket, True{}, Board.Rejected{}, tail), Board.Rejected{}, parse_rejected(n, bucket, tail))

def accept_from(+n: Nat, +bucket: Board.Bucket, +split: Bool, +phase: Board.Phase, layout: Geometry.Columns(n)) -> Bool:
  Board.phase_accepts(Geometry.parse_columns_mode(n, bucket, split, phase, layout))

def marker_result(+n: Nat, +source: Board.Bucket, +other: Board.Bucket, +split: Bool, +one: Board.Phase, +two: Board.Phase,
  +head: Word(20n), +tail: Geometry.Columns(n), +clash: Clash(split, source, other),
  absent: {Column.gapped(PhysicalSplit.physical_form(Board.classify_mode(source, split, head))) == False{} : Bool} ->
    {Bool.and(accept_from(n, source, split, Board.apply_word_mode(source, split, one, head), tail),
      accept_from(n, other, True{}, Board.apply_word_mode(other, True{}, two, head), tail)) == False{} : Bool},
  marker: Bool,
  seen: {Column.gapped(PhysicalSplit.physical_form(Board.classify_mode(source, split, head))) == marker : Bool}) ->
  {Bool.and(accept_from(n, source, split, Board.apply_word_mode(source, split, one, head), tail),
    accept_from(n, other, True{}, Board.apply_word_mode(other, True{}, two, head), tail)) == False{} : Bool}:
  match marker:
    case False{}: absent(seen)
    case True{}:
      +form = Board.classify_mode(source, split, head)
      +left = Board.apply_column(one, form)
      +right = Board.apply_word_mode(other, True{}, two, head)
      +yes = accept_from(n, source, split, left, tail)
      Equal.trans(Bool, Bool.and(yes, accept_from(n, other, True{}, right, tail)), Bool.and(yes, False{}), False{},
        Equal.cong(Bool, Bool, live => Bool.and(yes, live), accept_from(n, other, True{}, right, tail), False{},
          rejects_with(n, other, two, Board.classify_mode(other, True{}, head), tail, invalidates_other(split, source, other, head, is_solid(form, seen), clash))),
        OriginalProofs.false_and_right(yes))

def conflict_at_marker(+n: Nat, +split: Bool, +source: Board.Bucket, +other: Board.Bucket,
  +one: Board.Phase, +two: Board.Phase, +layout: Geometry.Columns(n), +clash: Clash(split, source, other),
  need: {OriginalProofs.pending(PhysicalSplit.swap_phase(one)) == True{} : Bool}) ->
  {Bool.and(accept_from(n, source, split, one, layout), accept_from(n, other, True{}, two, layout)) == False{} : Bool}:
  match n layout:
    case 0n Unit{}:
      Equal.cong(Bool, Bool, yes => Bool.and(yes, Board.phase_accepts(two)), Board.phase_accepts(one), False{},
        missing_solid(one, need))
    case 1n+k Geometry.ColumnCons{+head, +tail}:
      +form = Board.classify_mode(source, split, head)
      +left = Board.apply_column(one, form)
      +right = Board.apply_word_mode(other, True{}, two, head)
      marker_result(k, source, other, split, one, two, head, tail, clash,
        miss => conflict_at_marker(k, split, source, other, left, right, tail, clash, pending_solid(one, form, need, miss)),
        Column.gapped(PhysicalSplit.physical_form(form)), {==})

def acceptance_in_layout(+bucket: Board.Bucket, +split: Bool, +word: Word(200n)) ->
  {Board.phase_accepts(Board.parse_mode(10n, bucket, split, Board.start(), word)) ==
    accept_from(10n, bucket, split, Board.start(), Geometry.split_columns(10n, word)) : Bool}:
  Equal.cong(Board.Phase, Bool, phase => Board.phase_accepts(phase),
    Board.parse_mode(10n, bucket, split, Board.start(), word),
    Geometry.parse_columns_mode(10n, bucket, split, Board.start(), Geometry.split_columns(10n, word)),
    Geometry.codec_cap_parse_split_mode_exact(10n, bucket, split, Board.start(), word))

def disjoint_words(+split: Bool, +source: Board.Bucket, +other: Board.Bucket, +word: Word(200n), +accepted: Bool,
  source_agrees: {accepted == Board.phase_accepts(Board.parse_mode(10n, source, split, Board.start(), word)) : Bool},
  clash: Clash(split, source, other)) ->
  {Bool.and(accepted, SplitPhysical.accepts(other, word)) == False{} : Bool}:
  +layout = Geometry.split_columns(10n, word)
  +other_yes = SplitPhysical.accepts(other, word)
  +left = accept_from(10n, source, split, Board.start(), layout)
  +right = accept_from(10n, other, True{}, Board.start(), layout)
  Equal.trans(Bool, Bool.and(accepted, other_yes), Bool.and(left, right), False{},
    OriginalProofs.and_agrees(accepted, other_yes, left, right,
      Equal.trans(Bool, accepted, Board.phase_accepts(Board.parse_mode(10n, source, split, Board.start(), word)),
        left, source_agrees, acceptance_in_layout(source, split, word)),
      Equal.trans(Bool, other_yes, Board.phase_accepts(Board.parse_mode(10n, other, True{}, Board.start(), word)), right,
        Split.codec_cap_split_board_acceptance_exact(10n, other, word), acceptance_in_layout(other, True{}, word))),
    conflict_at_marker(10n, split, source, other, Board.start(), Board.start(), layout, clash, {==}))

def Laws.codec_cap_original_and_split_disjoint(original, split, word):
  disjoint_words(False{}, original, split, word, Prefix.accept(Original.read_root(200n, original, word)),
    Board.codec_cap_board_acceptance_exact(10n, original, word), Unit{})

def Laws.codec_cap_split_buckets_disjoint(low, high, word, ordered):
  disjoint_words(True{}, high, low, word, SplitPhysical.accepts(high, word),
    Split.codec_cap_split_board_acceptance_exact(10n, high, word), ordered)

def read_join(+p: Nat, +n: Nat, +cursor: Prefix.Cursor, +prefix: Word(p), +tail: Word(n)) ->
  {Split.read(Nat.add(p, n), cursor, Words.join(p, n, prefix, tail)) ==
    Split.read(n, Split.read(p, cursor, prefix), tail) : Prefix.Cursor}:
  match p prefix:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit, rest}: read_join(k, n, Prefix.split_step(cursor, bit), rest, tail)

def split_joined(+p: Nat, +n: Nat, +bucket: Board.Bucket, +prefix: Word(p), +tail: Word(n)) ->
  {Prefix.accept(Laws.split_root(Nat.add(p, n), bucket, Words.join(p, n, prefix, tail))) ==
    Laws.split_suffix(n, Laws.split_root(p, bucket, prefix), tail) : Bool}:
  +start = Prefix.start(20n, Board.highest(bucket), 10n)
  Equal.cong(Prefix.Cursor, Bool, cursor => Prefix.accept(cursor),
    Split.read(Nat.add(p, n), start, Words.join(p, n, prefix, tail)), Split.read(n, Split.read(p, start, prefix), tail),
    read_join(p, n, start, prefix, tail))

def source_accepts(+p: Nat, use_split: Bool, bucket: Board.Bucket, word: Word(p)) -> Bool:
  match use_split:
    case False{}: Prefix.accept(Original.read_root(p, bucket, word))
    case True{}: Prefix.accept(Laws.split_root(p, bucket, word))

def full_pair(use_split: Bool, +source: Board.Bucket, +other: Board.Bucket, +word: Word(200n),
  clash: Clash(use_split, source, other)) ->
  {Bool.and(source_accepts(200n, use_split, source, word), Prefix.accept(Laws.split_root(200n, other, word))) == False{} : Bool}:
  match use_split:
    case False{}: Laws.codec_cap_original_and_split_disjoint(source, other, word)
    case True{}: Laws.codec_cap_split_buckets_disjoint(other, source, word, clash)

def pair_disjoint_at_width(+width: Nat, +use_split: Bool, +source: Board.Bucket, +other: Board.Bucket,
  full: {width == 200n : Nat}, clash: Clash(use_split, source, other)) ->
  @+word: Word(width) ->
    {Bool.and(source_accepts(width, use_split, source, word), Prefix.accept(Laws.split_root(width, other, word))) == False{} : Bool}:
  %Equal.sym(Nat, width, 200n, full) :
    @+word: Word(_) -> {Bool.and(source_accepts(_, use_split, source, word), Prefix.accept(Laws.split_root(_, other, word))) == False{} : Bool}
  +word => full_pair(use_split, source, other, word, clash)

def disjoint_suffix(+p: Nat, +n: Nat, +use_split: Bool, +source: Board.Bucket, +other: Board.Bucket, +prefix: Word(p), +tail: Word(n),
  width: {Nat.add(p, n) == 200n : Nat}, +left: Bool,
  agrees: {source_accepts(Nat.add(p, n), use_split, source, Words.join(p, n, prefix, tail)) == left : Bool},
  clash: Clash(use_split, source, other)) ->
  {Bool.and(left, Laws.split_suffix(n, Laws.split_root(p, other, prefix), tail)) == False{} : Bool}:
  +word = Words.join(p, n, prefix, tail)
  +a = source_accepts(Nat.add(p, n), use_split, source, word)
  +b = Prefix.accept(Laws.split_root(Nat.add(p, n), other, word))
  +right = Laws.split_suffix(n, Laws.split_root(p, other, prefix), tail)
  Equal.trans(Bool, Bool.and(left, right), Bool.and(a, b), False{},
    Equal.sym(Bool, Bool.and(a, b), Bool.and(left, right),
      OriginalProofs.and_agrees(a, b, left, right, agrees, split_joined(p, n, other, prefix, tail))),
    pair_disjoint_at_width(Nat.add(p, n), use_split, source, other, width, clash, word))

def Laws.codec_cap_original_and_split_prefix_disjoint(p, n, original, split, prefix, tail, width):
  disjoint_suffix(p, n, False{}, original, split, prefix, tail, width,
    Original.accepts_suffix(n, Original.read_root(p, original, prefix), tail),
    OriginalProofs.joined_accepts(p, n, original, prefix, tail), Unit{})

def Laws.codec_cap_split_prefix_buckets_disjoint(p, n, low, high, prefix, tail, width, ordered):
  disjoint_suffix(p, n, True{}, high, low, prefix, tail, width,
    Laws.split_suffix(n, Laws.split_root(p, high, prefix), tail), split_joined(p, n, high, prefix, tail), ordered)
