import Base
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecCapBoardLaws.bend as Laws
import ./CodecCapColumns.bend as ColumnProofs
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapLanguageLaws.bend as Language

def apply_to_boundary(columns: Nat, phase: Laws.Phase, form: Column.Form) -> Prefix.Scan:
  match phase:
    case Laws.Rejected{}: Prefix.Dead{}
    case Laws.Between{roles, odd, need}: Column.apply_form(form, Prefix.Suffix{columns, roles, odd, need})

def column_result(+columns: Nat, +phase: Laws.Phase, +form: Column.Form) ->
  {Laws.phase_scan(columns, Laws.apply_column(phase, form)) ==
    apply_to_boundary(columns, phase, form) : Prefix.Scan}:
  match phase form:
    case Laws.Rejected{} _: {==}
    case Laws.Between{_, _, _} Column.Invalid{}: {==}
    case Laws.Between{_, _, _} Column.Ordinary{0n}: {==}
    case Laws.Between{_, _, _} Column.Ordinary{1n+h}: {==}
    case Laws.Between{_, _, _} Column.SolidCap{}: {==}
    case Laws.Between{_, _, _} Column.GappedCap{}: {==}

def column_result_with(+a: Nat, +y: Nat, +split: Bool, +columns: Nat, +roles: Gap.Roles, +odd: Bool, +need: Bool,
  +word: Word(2n+Nat.add(a, y))) ->
  {Language.read_mode(2n+Nat.add(a, y), split, 2n+Nat.add(a, y), y,
      Laws.phase_scan(1n+columns, Laws.Between{roles, odd, need}), word) ==
    Laws.phase_scan(columns, Laws.apply_column(Laws.Between{roles, odd, need}, Column.classify_mode(a, y, split, word))) : Prefix.Scan}:
  +form = Column.classify_mode(a, y, split, word)
  +phase : Laws.Phase = Laws.Between{roles, odd, need}
  +spec = apply_to_boundary(columns, phase, form)
  +next = Laws.phase_scan(columns, Laws.apply_column(phase, form))
  Equal.trans(Prefix.Scan,
    Language.read_mode(2n+Nat.add(a, y), split, 2n+Nat.add(a, y), y, Laws.phase_scan(1n+columns, phase), word),
    spec, next, Column.codec_cap_column_mode_exact(a, y, split, columns, roles, odd, need, word),
    Equal.sym(Prefix.Scan, next, spec, column_result(columns, phase, form)))

def word_column_result(+columns: Nat, +bucket: Laws.Bucket, +split: Bool, +phase: Laws.Phase, +word: Word(20n)) ->
  {Language.read_mode(20n, split, 20n, Laws.highest(bucket), Laws.phase_scan(1n+columns, phase), word) ==
    Laws.phase_scan(columns, Laws.apply_word_mode(bucket, split, phase, word)) : Prefix.Scan}:
  match bucket phase:
    case _ Laws.Rejected{}: ColumnProofs.dead_mode(20n, split, 20n, Laws.highest(bucket), word)
    case Laws.Hole16{} Laws.Between{roles, odd, need}:
      column_result_with(2n, 16n, split, columns, roles, odd, need, word)
    case Laws.Hole17{} Laws.Between{roles, odd, need}:
      column_result_with(1n, 17n, split, columns, roles, odd, need, word)
    case Laws.Hole18{} Laws.Between{roles, odd, need}:
      column_result_with(0n, 18n, split, columns, roles, odd, need, word)

def split_read(+p: Nat, +n: Nat, +split: Bool, +rows: Nat, +y: Nat, +scan: Prefix.Scan, +word: Word(Nat.add(p, n))) ->
  {Language.read_mode(Nat.add(p, n), split, rows, y, scan, word) ==
    Laws.with_head(~Prefix.Scan, p, n, word,
      +head => +tail => Language.read_mode(n, split, rows, y, Language.read_mode(p, split, rows, y, scan, head), tail)) : Prefix.Scan}:
  match p word:
    case 0n _: {==}
    case 1n+k WCon{+bit, tail}:
      split_read(k, n, split, rows, y, Language.step_mode(split, rows, y, scan, bit), tail)

def with_head_agreement(~D: Data, +p: Nat, +n: Nat, word: Word(Nat.add(p, n)),
  -before: @+head: Word(p) -> @+tail: Word(n) -> D, -after: @+head: Word(p) -> @+tail: Word(n) -> D,
  pointwise: @+head: Word(p) -> @+tail: Word(n) -> {before(head, tail) == after(head, tail) : D}) ->
  {Laws.with_head(~D, p, n, word, before) == Laws.with_head(~D, p, n, word, after) : D}:
  match p word:
    case 0n rest: pointwise(WNil{}, rest)
    case 1n+k WCon{+bit, tail}:
      with_head_agreement(~D, k, n, tail, +head => +rest => before(WCon{bit, head}, rest),
        +head => +rest => after(WCon{bit, head}, rest), +head => +rest => pointwise(WCon{bit, head}, rest))

def with_head_map(~D: Data, ~E: Data, +p: Nat, +n: Nat, word: Word(Nat.add(p, n)),
  -use: @+head: Word(p) -> @+tail: Word(n) -> D, -map: D -> E) ->
  {map(Laws.with_head(~D, p, n, word, use)) ==
    Laws.with_head(~E, p, n, word, +head => +tail => map(use(head, tail))) : E}:
  match p word:
    case 0n _: {==}
    case 1n+k WCon{bit, tail}:
      with_head_map(~D, ~E, k, n, tail, +head => +rest => use(WCon{bit, head}, rest), map)

def Laws.codec_cap_board_mode_exact(columns, bucket, split, phase, word):
  match columns word:
    case 0n WNil{}: {==}
    case 1n+k _:
      +n = Nat.mul(k, 20n)
      +y = Laws.highest(bucket)
      +scan = Laws.phase_scan(1n+k, phase)
      +base = Language.read_mode(Nat.add(20n, n), split, 20n, y, scan, word)
      +expected = Laws.phase_scan(0n, Laws.parse_mode(1n+k, bucket, split, phase, word))
      +at_column = Laws.with_head(~Prefix.Scan, 20n, n, word,
        +head => +tail => Language.read_mode(n, split, 20n, y, Language.read_mode(20n, split, 20n, y, scan, head), tail))
      +by_column = Laws.with_head(~Prefix.Scan, 20n, n, word,
        +head => +tail => Laws.phase_scan(0n, Laws.parse_mode(k, bucket, split, Laws.apply_word_mode(bucket, split, phase, head), tail)))
      +read_correct = with_head_agreement(~Prefix.Scan, 20n, n, word,
        +head => +tail => Language.read_mode(n, split, 20n, y, Language.read_mode(20n, split, 20n, y, scan, head), tail),
        +head => +tail => Laws.phase_scan(0n, Laws.parse_mode(k, bucket, split, Laws.apply_word_mode(bucket, split, phase, head), tail)),
        +head => +tail =>
          Equal.trans(Prefix.Scan,
            Language.read_mode(n, split, 20n, y, Language.read_mode(20n, split, 20n, y, scan, head), tail),
            Language.read_mode(n, split, 20n, y, Laws.phase_scan(k, Laws.apply_word_mode(bucket, split, phase, head)), tail),
            Laws.phase_scan(0n, Laws.parse_mode(k, bucket, split, Laws.apply_word_mode(bucket, split, phase, head), tail)),
            Equal.cong(Prefix.Scan, Prefix.Scan,
              current => Language.read_mode(n, split, 20n, y, current, tail),
              Language.read_mode(20n, split, 20n, y, scan, head),
              Laws.phase_scan(k, Laws.apply_word_mode(bucket, split, phase, head)), word_column_result(k, bucket, split, phase, head)),
            Laws.codec_cap_board_mode_exact(k, bucket, split, Laws.apply_word_mode(bucket, split, phase, head), tail)))
      +grammar_split = with_head_map(~Laws.Phase, ~Prefix.Scan, 20n, n, word,
        +head => +tail => Laws.parse_mode(k, bucket, split, Laws.apply_word_mode(bucket, split, phase, head), tail),
        phase => Laws.phase_scan(0n, phase))
      Equal.trans(Prefix.Scan, base, at_column, expected, split_read(20n, n, split, 20n, y, scan, word),
        Equal.trans(Prefix.Scan, at_column, by_column, expected, read_correct,
          Equal.sym(Prefix.Scan, expected, by_column, grammar_split)))

def Laws.codec_cap_board_columns_exact(columns, bucket, phase, word):
  +n = Nat.mul(columns, 20n)
  +y = Laws.highest(bucket)
  +scan = Laws.phase_scan(columns, phase)
  Equal.trans(Prefix.Scan, Language.read_prefix(n, 20n, y, scan, word),
    Language.read_mode(n, False{}, 20n, y, scan, word),
    Laws.phase_scan(0n, Laws.parse(columns, bucket, phase, word)),
    ColumnProofs.standard_read(n, 20n, y, scan, word),
    Laws.codec_cap_board_mode_exact(columns, bucket, False{}, phase, word))

def start_agrees(columns: Nat, bucket: Laws.Bucket) ->
  {Language.initial_scan(20n, Laws.highest(bucket), columns) == Laws.phase_scan(columns, Laws.start()) : Prefix.Scan}:
  match bucket:
    case Laws.Hole16{}: {==}
    case Laws.Hole17{}: {==}
    case Laws.Hole18{}: {==}

def accept_phase(+y: Nat, +phase: Laws.Phase) ->
  {Prefix.accept(Prefix.Cursor{20n, y, Laws.phase_scan(0n, phase)}) == Laws.phase_accepts(phase) : Bool}:
  match phase:
    case Laws.Rejected{}: {==}
    case Laws.Between{roles, odd, need}:
      match roles odd need:
        case Gap.NeedBoth{} _ _: {==}
        case Gap.NeedSolid{_} _ _: {==}
        case Gap.NeedGap{_} _ _: {==}
        case Gap.Rejected{} _ _: {==}
        case Gap.Complete{} False{} False{}: {==}
        case Gap.Complete{} False{} True{}: {==}
        case Gap.Complete{} True{} False{}: {==}
        case Gap.Complete{} True{} True{}: {==}

def Laws.codec_cap_board_acceptance_exact(columns, bucket, word):
  +n = Nat.mul(columns, 20n)
  +y = Laws.highest(bucket)
  +initial = Language.initial_scan(20n, y, columns)
  +start = Laws.phase_scan(columns, Laws.start())
  +phase = Laws.parse(columns, bucket, Laws.start(), word)
  +stop = Laws.phase_scan(0n, phase)
  +from = Language.read_prefix(n, 20n, y, initial, word)
  +reading = Language.read_prefix(n, 20n, y, start, word)
  +finish = Equal.trans(Prefix.Scan, from, reading, stop,
    Equal.cong(Prefix.Scan, Prefix.Scan, scan => Language.read_prefix(n, 20n, y, scan, word),
      initial, start, start_agrees(columns, bucket)),
    Laws.codec_cap_board_columns_exact(columns, bucket, Laws.start(), word))
  Equal.trans(Bool, Prefix.accept(Prefix.Cursor{20n, y, from}), Prefix.accept(Prefix.Cursor{20n, y, stop}),
    Laws.board_rule(columns, bucket, word),
    Equal.cong(Prefix.Scan, Bool, scan => Prefix.accept(Prefix.Cursor{20n, y, scan}), from, stop, finish),
    accept_phase(y, phase))
