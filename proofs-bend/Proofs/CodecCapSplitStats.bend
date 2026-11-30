import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecArithmetic.bend as Counts
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapCarrier.bend as CarrierProofs
import ./CodecCapCarrierLaws.bend as Carrier
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapGeometry.bend as GeometryProofs
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapPhysical.bend as PhysicalProofs
import ./CodecCapPhysicalLaws.bend as Physical
import ./CodecCapSplit.bend as SplitProofs
import ./CodecCapSplitLaws.bend as Split
import ./CodecCapSplitColumn.bend as ColumnProofs
import ./CodecCapSplitColumnLaws.bend as SplitColumn
import ./CodecCapSplitPhysicalLaws.bend as SplitPhysical
import ./CodecCapSplitStatsLaws.bend as Laws
import ./CodecCapStats.bend as StatsProofs
import ./CodecHoleBoundLaws.bend as Bounds
import ./CodecMaskLayoutLaws.bend as Mask
import ./Merge.bend as Merge
import ./OccupancyDrop.bend as Occupancy
import ./Parity.bend as Parity

def occupied(stats: Catalog.BoardStats) -> U32:
  Catalog.Stats{_, rows, _, _} = stats
  rows

type Survey<-stats: Catalog.BoardStats, -cover: U32, -need: Bool, -odd: Bool, -holes: Nat> is Data:
  Survey{measured: StatsProofs.Envelope(stats, False{}, Bool.not(need), odd, holes),
    covered: SplitColumn.Covers(occupied(stats), cover)}

# The grammar's parity counts ordinary cells. One cap contributes an
# odd population and one hole. Each role supplies complementary rows.
def survey_roles(+bucket: Board.Bucket, roles: Gap.Roles, +ordinary_odd: Bool, +need: Bool, +stats: Catalog.BoardStats) -> Data:
  match roles:
    case Gap.NeedBoth{}: Survey<stats, 0, need, ordinary_odd, 0n>
    case Gap.NeedSolid{_}: Survey<stats, SplitColumn.required(bucket, True{}), need, Bool.not(ordinary_odd), 1n>
    case Gap.NeedGap{_}: Survey<stats, SplitColumn.required(bucket, False{}), need, Bool.not(ordinary_odd), 1n>
    case Gap.Complete{}: Survey<stats, 1048575, need, ordinary_odd, 2n>
    case Gap.Rejected{}: Unit

def survey_phase(+bucket: Board.Bucket, phase: Board.Phase, stats: Catalog.BoardStats) -> Data:
  match phase:
    case Board.Rejected{}: Unit
    case Board.Between{roles, odd, need}: survey_roles(bucket, roles, odd, need, stats)

def with_column(+stats: Catalog.BoardStats, +mask: U32) -> Catalog.BoardStats:
  Catalog.add_column(mask, Cells.column_count(mask), stats)

def union_cover(+left: U32, +right: U32, +covers_left: U32, +covers_right: U32,
  before: SplitColumn.Covers(left, covers_left), delta: SplitColumn.Covers(right, covers_right)) ->
  SplitColumn.Covers(U32.or(left, right), U32.or(covers_left, covers_right)):
  +l = U32.or(left, covers_left)
  +r = U32.or(right, covers_right)
  Equal.trans(U32, U32.or(U32.or(left, right), U32.or(covers_left, covers_right)), U32.or(l, r), U32.or(left, right),
    Occupancy.column_shuffle(left, right, covers_left, covers_right),
    Equal.trans(U32, U32.or(l, r), U32.or(left, r), U32.or(left, right),
      Equal.cong(U32, U32, rows => U32.or(rows, r), l, left, before),
      Equal.cong(U32, U32, rows => U32.or(left, rows), r, right, delta)))

def update_cover(+stats: Catalog.BoardStats, +mask: U32, +had: U32, +repairs: U32, +requires: U32,
  old: SplitColumn.Covers(occupied(stats), had), next: SplitColumn.Covers(mask, repairs),
  join: {U32.or(had, repairs) == requires : U32}) -> SplitColumn.Covers(occupied(with_column(stats, mask)), requires):
  Catalog.Stats{_, +rows, _, _} = stats
  %join : SplitColumn.Covers(U32.or(rows, mask), _)
  union_cover(rows, mask, had, repairs, old, next)

def flip_not(+odd: Bool, delta: Bool) ->
  {HoleFree.flip(Bool.not(odd), delta) == Bool.not(HoleFree.flip(odd, delta)) : Bool}:
  match delta:
    case False{}: {==}
    case True{}: {==}

def parity_at(+odd: Bool, cap_seen: Bool, +delta: Bool) ->
  {HoleFree.flip(HoleFree.flip(odd, cap_seen), delta) == HoleFree.flip(HoleFree.flip(odd, delta), cap_seen) : Bool}:
  match cap_seen:
    case False{}: {==}
    case True{}: flip_not(odd, delta)

def ordinary_update(+stats: Catalog.BoardStats, +mask: U32, +coverage: U32, +holes: Nat, +need: Bool,
  +odd: Bool, +one_cap: Bool, +delta: Bool, +vacant: Bool,
  before: Survey<stats, coverage, need, HoleFree.flip(odd, one_cap), holes>,
  measured: StatsProofs.ColumnStats<mask, False{}, vacant, delta, 0n>) ->
  Survey<with_column(stats, mask), coverage, StatsProofs.NeedAfter(need, vacant),
    HoleFree.flip(HoleFree.flip(odd, delta), one_cap), holes>:
  match before:
    case Survey{prior, covered}:
      Survey{
        %parity_at(odd, one_cap, delta) :
          StatsProofs.Envelope(with_column(stats, mask), False{}, Bool.not(StatsProofs.NeedAfter(need, vacant)), _, holes)
        StatsProofs.append_ordinary(stats, mask, False{}, need, HoleFree.flip(odd, one_cap), holes, delta, vacant, prior, measured),
        update_cover(stats, mask, coverage, 0, coverage, covered, Merge.column_zero(mask), Merge.column_zero(coverage))}

def ordinary_step(+bucket: Board.Bucket, +stats: Catalog.BoardStats, +mask: U32, roles: Gap.Roles,
  +odd: Bool, +need: Bool, +delta: Bool, +vacant: Bool,
  before: survey_roles(bucket, roles, odd, need, stats), measured: StatsProofs.ColumnStats<mask, False{}, vacant, delta, 0n>) ->
  survey_roles(bucket, Gap.empty_column(roles), HoleFree.flip(odd, delta), StatsProofs.NeedAfter(need, vacant),
    with_column(stats, mask)):
  match roles:
    case Gap.NeedBoth{}: ordinary_update(stats, mask, 0, 0n, need, odd, False{}, delta, vacant, before, measured)
    case Gap.NeedGap{_}: ordinary_update(stats, mask, SplitColumn.required(bucket, False{}), 1n, need, odd, True{}, delta, vacant, before, measured)
    case Gap.NeedSolid{_}: ordinary_update(stats, mask, SplitColumn.required(bucket, True{}), 1n, need, odd, True{}, delta, vacant, before, measured)
    case Gap.Complete{}: ordinary_update(stats, mask, 1048575, 2n, need, odd, False{}, delta, vacant, before, measured)
    case Gap.Rejected{}: Unit{}

def cap_column(+mask: U32, measured: Physical.Measure<mask, 20n, 19n>) ->
  StatsProofs.ColumnStats<mask, False{}, False{}, True{}, 1n>:
  match measured:
    case Physical.Measure{+height, +pop}:
      StatsProofs.ColumnStats{A.le_left(20n, Game.height(mask), 20n, Equal.sym(Nat, Game.height(mask), 20n, height), {==}),
        Unit{}, Unit{}, Equal.cong(Nat, Bool, A.parity, Cells.column_count(mask), 19n, pop),
        StatsProofs.debit_measured(mask, 20n, 19n, height, pop)}

def append_cap(+stats: Catalog.BoardStats, +mask: U32, +have: U32, +adds: U32, +coverage: U32, +need: Bool,
  +odd: Bool, +holes: Nat, join: {U32.or(have, adds) == coverage : U32},
  before: Survey<stats, have, need, odd, holes>, local: Physical.Measure<mask, 20n, 19n> & SplitColumn.Covers(mask, adds)) ->
  Survey<with_column(stats, mask), coverage, need, Bool.not(odd), Nat.add(holes, 1n)>:
  match before:
    case Survey{prior, covered}:
      (measured, filled) = local
      Survey{StatsProofs.append_stats(stats, mask, False{}, Bool.not(need), odd, holes, False{}, False{}, True{}, 1n,
          prior, cap_column(mask, measured)),
        update_cover(stats, mask, have, adds, coverage, covered, filled, join)}

def two_covers(bucket: Board.Bucket, filled: Bool) ->
  {U32.or(SplitColumn.required(bucket, Bool.not(filled)), SplitColumn.required(bucket, filled)) == 1048575 : U32}:
  match bucket filled:
    case Board.Hole16{} False{}: {==}
    case Board.Hole16{} True{}: {==}
    case Board.Hole17{} False{}: {==}
    case Board.Hole17{} True{}: {==}
    case Board.Hole18{} False{}: {==}
    case Board.Hole18{} True{}: {==}

def first_cap(+bucket: Board.Bucket, +stats: Catalog.BoardStats, +mask: U32, +filled: Bool, +odd: Bool, +need: Bool,
  before: Survey<stats, 0, need, odd, 0n>,
  partial: Physical.Measure<mask, 20n, 19n> & SplitColumn.Covers(mask, SplitColumn.required(bucket, filled))) ->
  Survey<with_column(stats, mask), SplitColumn.required(bucket, filled), need, Bool.not(odd), 1n>:
  +rows = SplitColumn.required(bucket, filled)
  append_cap(stats, mask, 0, rows, rows, need, odd, 0n, Occupancy.zero_left(rows), before, partial)

def second_cap(+bucket: Board.Bucket, +stats: Catalog.BoardStats, +mask: U32, +filled: Bool, +odd: Bool, +need: Bool,
  before: Survey<stats, SplitColumn.required(bucket, Bool.not(filled)), need, Bool.not(odd), 1n>,
  partial: Physical.Measure<mask, 20n, 19n> & SplitColumn.Covers(mask, SplitColumn.required(bucket, filled))) ->
  Survey<with_column(stats, mask), 1048575, need, odd, 2n>:
  %Parity.not_not(odd) : Survey<with_column(stats, mask), 1048575, need, _, 2n>
  append_cap(stats, mask, SplitColumn.required(bucket, Bool.not(filled)), SplitColumn.required(bucket, filled),
    1048575, need, Bool.not(odd), 1n, two_covers(bucket, filled), before, partial)

def picked_role(filled: Bool, roles: Gap.Roles) -> Gap.Roles:
  match filled:
    case False{}: Gap.solid_column(roles)
    case True{}: Gap.gap_column(roles)

def cap_step(+bucket: Board.Bucket, +stats: Catalog.BoardStats, +mask: U32, roles: Gap.Roles, filled: Bool,
  +odd: Bool, +need: Bool, before: survey_roles(bucket, roles, odd, need, stats),
  partial: Physical.Measure<mask, 20n, 19n> & SplitColumn.Covers(mask, SplitColumn.required(bucket, filled))) ->
  survey_roles(bucket, picked_role(filled, roles), odd, need, with_column(stats, mask)):
  match roles filled:
    case Gap.NeedBoth{} False{}: first_cap(bucket, stats, mask, False{}, odd, need, before, partial)
    case Gap.NeedBoth{} True{}: first_cap(bucket, stats, mask, True{}, odd, need, before, partial)
    case Gap.NeedSolid{False{}} False{}: second_cap(bucket, stats, mask, False{}, odd, need, before, partial)
    case Gap.NeedGap{False{}} True{}: second_cap(bucket, stats, mask, True{}, odd, need, before, partial)
    case Gap.NeedGap{_} False{}: Unit{}
    case Gap.NeedSolid{_} True{}: Unit{}
    case Gap.NeedSolid{True{}} False{}: Unit{}
    case Gap.NeedGap{True{}} True{}: Unit{}
    case Gap.Complete{} False{}: Unit{}
    case Gap.Complete{} True{}: Unit{}
    case Gap.Rejected{} False{}: Unit{}
    case Gap.Rejected{} True{}: Unit{}

def advance(+bucket: Board.Bucket, +word: Word(20n), +phase: Board.Phase, +form: Column.Form, +stats: Catalog.BoardStats,
  exact: {Board.classify_mode(bucket, True{}, word) == form : Column.Form}, before: survey_phase(bucket, phase, stats)) ->
  survey_phase(bucket, Board.apply_column(phase, form), with_column(stats, Mask.word_mask(20n, word))):
  match phase form:
    case Board.Rejected{} _: Unit{}
    case Board.Between{_, _, _} Column.Invalid{}: Unit{}
    case Board.Between{roles, odd, need} Column.Ordinary{0n}:
      +mask = Mask.word_mask(20n, word)
      +same = SplitColumn.codec_cap_split_ordinary_agrees(bucket, word, 0n, exact)
      ordinary_step(bucket, stats, mask, roles, odd, need, False{}, True{}, before,
        StatsProofs.empty_stats(Board.highest(bucket), mask, Physical.codec_ordinary_physical_mask(bucket, word, 0n, same)))
    case Board.Between{roles, odd, need} Column.Ordinary{1n+h}:
      +mask = Mask.word_mask(20n, word)
      +same = SplitColumn.codec_cap_split_ordinary_agrees(bucket, word, 1n+h, exact)
      ordinary_step(bucket, stats, mask, roles, odd, need, Counts.odd_rows(1n+h), False{}, before,
        StatsProofs.ordinary_stats(mask, 1n+h, Bounds.codec_catalog_mask_height(20n, Codec.collect(20n, [], word)),
          Physical.codec_cap_column_measure_exact(bucket, word, Column.Ordinary{1n+h}, same)))
    case Board.Between{roles, odd, need} Column.SolidCap{}:
      cap_step(bucket, stats, Mask.word_mask(20n, word), roles, False{}, odd, need, before,
        SplitColumn.codec_cap_split_column_exact(bucket, word, False{}, exact))
    case Board.Between{roles, odd, need} Column.GappedCap{}:
      cap_step(bucket, stats, Mask.word_mask(20n, word), roles, True{}, odd, need, before,
        SplitColumn.codec_cap_split_column_exact(bucket, word, True{}, exact))

def survey_layout(+columns: Nat, +bucket: Board.Bucket, +phase: Board.Phase, +layout: Geometry.Columns(columns),
  +acc: +List<U32>, before: survey_phase(bucket, phase, Catalog.measure(acc))) ->
  survey_phase(bucket, Geometry.parse_columns_mode(columns, bucket, True{}, phase, layout),
    Catalog.measure(Carrier.reverse_masks(columns, layout, acc))):
  match columns layout:
    case 0n Unit{}: before
    case 1n+k Geometry.ColumnCons{+head, +tail}:
      +form = Board.classify_mode(bucket, True{}, head)
      +mask = Mask.word_mask(20n, head)
      survey_layout(k, bucket, Board.apply_column(phase, form), tail, Con{mask, acc},
        advance(bucket, head, phase, form, Catalog.measure(acc), {==}, before))

def ready(+stats: Catalog.BoardStats, survey: Survey<stats, 1048575, False{}, False{}, 2n>) ->
  StatsProofs.Envelope(stats, True{}, True{}, False{}, 2n):
  match stats survey:
    case Catalog.Stats{_, +rows, _, _} Survey{StatsProofs.BoardStats{+bound, _, empty, parity, holes}, covers}:
      StatsProofs.BoardStats{bound, Equal.trans(U32, rows, U32.or(rows, 1048575), 1048575,
        Equal.sym(U32, U32.or(rows, 1048575), rows, covers), StatsProofs.union_solid(rows, bound)), empty, parity, holes}

def finish(+bucket: Board.Bucket, +phase: Board.Phase, +stats: Catalog.BoardStats, +extra: Nat,
  accepted: {Board.phase_accepts(phase) == True{} : Bool}, survey: survey_phase(bucket, phase, stats)) ->
  {Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}:
  match phase:
    case Board.Between{Gap.Complete{}, False{}, False{}}: StatsProofs.complete_stats(stats, extra, ready(stats, survey))
    case Board.Between{Gap.Complete{}, False{}, True{}}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))
    case Board.Between{Gap.Complete{}, True{}, _}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))
    case Board.Between{Gap.NeedBoth{}, _, _}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))
    case Board.Between{Gap.NeedSolid{_}, _, _}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))
    case Board.Between{Gap.NeedGap{_}, _, _}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))
    case Board.Between{Gap.Rejected{}, _, _}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))
    case Board.Rejected{}: Empty.absurd({Catalog.accepts_stats(10n, 2n+extra, stats) == True{} : Bool}, A.false_true(accepted))

def Laws.codec_cap_split_inside_catalog(bucket, word, extra, accepted):
  +layout = Geometry.split_columns(10n, word)
  +phase = Geometry.parse_columns_mode(10n, bucket, True{}, Board.start(), layout)
  +grammar = Board.parse_mode(10n, bucket, True{}, Board.start(), word)
  +masks = Carrier.reverse_masks(10n, layout, [])
  +actual = Catalog.columns(10n, 20n, Codec.collect(200n, [], word))
  +from_cursor = Split.codec_cap_split_board_acceptance_exact(10n, bucket, word)
  +from_parse = Geometry.codec_cap_parse_split_mode_exact(10n, bucket, True{}, Board.start(), word)
  +agrees = Equal.trans(Bool, SplitPhysical.accepts(bucket, word), Board.phase_accepts(grammar), Board.phase_accepts(phase),
    from_cursor, Equal.cong(Board.Phase, Bool, value => Board.phase_accepts(value), grammar, phase, from_parse))
  +yes = Equal.trans(Bool, Board.phase_accepts(phase), SplitPhysical.accepts(bucket, word), True{},
    Equal.sym(Bool, SplitPhysical.accepts(bucket, word), Board.phase_accepts(phase), agrees), accepted)
  %Equal.sym(+List<U32>, actual, masks, CarrierProofs.catalog_masks_for_split(word)) :
    {Catalog.accepts_stats(10n, 2n+extra, Catalog.measure(_)) == True{} : Bool}
  finish(bucket, phase, Catalog.measure(masks), extra, yes, survey_layout(10n, bucket, Board.start(), layout, [],
    Survey{StatsProofs.BoardStats{{==}, Unit{}, Unit{}, {==}, {==}}, {==}}))
