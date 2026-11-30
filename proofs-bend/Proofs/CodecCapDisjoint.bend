import Base
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./CodecCapLanguageLaws.bend as Language
import ../Tetris/CodecCapGap.bend as Gap
import ./Arithmetic.bend as A
import ../Tetris/CodecPrefix.bend as Words
import ./CodecCapBoard.bend as BoardProofs
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapColumnsLaws.bend as Column
import ./CodecCapDisjointLaws.bend as Laws

def gated_non_gap(+ok: Bool, +form: Column.Form, no_gap: {Laws.gapped(form) == False{} : Bool}) ->
  {Laws.gapped(Column.if_form(ok, form)) == False{} : Bool}:
  match ok:
    case False{}: {==}
    case True{}: no_gap

def ordinary_non_gap(+n: Nat, +y: Nat, +word: Word(n)) ->
  {Laws.gapped(Column.ordinary(n, y, word)) == False{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: ordinary_non_gap(r, y, tail)
    case 1n+r WCon{True{}, tail}:
      gated_non_gap(Bool.and(Nat.is_le(1n+r, y), Nat.is_eq(Column.holes(r, tail), 0n)),
        Column.Ordinary{1n+r}, {==})

def gap_contradiction(+form: Column.Form,
  no: {Laws.gapped(form) == False{} : Bool}, yes: {Laws.gapped(form) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, Laws.gapped(form), True{},
    Equal.sym(Bool, Laws.gapped(form), False{}, no), yes))

def rejected_higher_than_16(+word: Word(20n), gap: {Laws.gapped(Board.classify(Board.Hole16{}, word)) == True{} : Bool}) ->
  {Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form} &
  {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}:
  match word:
    case WCon{False{}, +tail}:
      Empty.absurd(
        {Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form} &
        {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form},
        gap_contradiction(Column.ordinary(19n, 16n, tail), ordinary_non_gap(19n, 16n, tail), gap))
    case WCon{True{}, WCon{False{}, _}}:
      Empty.absurd(
        {Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form} &
        {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}, A.false_true(gap))
    case WCon{True{}, WCon{True{}, WCon{False{}, _}}}:
      Empty.absurd(
        {Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form} &
        {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}, A.false_true(gap))
    case WCon{True{}, WCon{True{}, WCon{True{}, WCon{False{}, _}}}}: ({==}, {==})
    case WCon{True{}, WCon{True{}, WCon{True{}, WCon{True{}, +tail}}}}:
      +ok = Nat.is_eq(Column.holes(16n, tail), 0n)
      Empty.absurd(
        {Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form} &
        {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form},
        gap_contradiction(Column.if_form(ok, Column.SolidCap{}), gated_non_gap(ok, Column.SolidCap{}, {==}), gap))

def rejected_higher_than_17(+word: Word(20n), gap: {Laws.gapped(Board.classify(Board.Hole17{}, word)) == True{} : Bool}) ->
  {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}:
  match word:
    case WCon{False{}, +tail}:
      Empty.absurd({Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form},
        gap_contradiction(Column.ordinary(19n, 17n, tail), ordinary_non_gap(19n, 17n, tail), gap))
    case WCon{True{}, WCon{False{}, _}}:
      Empty.absurd({Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}, A.false_true(gap))
    case WCon{True{}, WCon{True{}, WCon{False{}, _}}}: {==}
    case WCon{True{}, WCon{True{}, WCon{True{}, +tail}}}:
      +ok = Nat.is_eq(Column.holes(17n, tail), 0n)
      Empty.absurd({Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form},
        gap_contradiction(Column.if_form(ok, Column.SolidCap{}), gated_non_gap(ok, Column.SolidCap{}, {==}), gap))

def Laws.codec_cap_column_conflicting_hole(low, high, word, ordered, gap):
  match low high:
    case Board.Hole16{} Board.Hole17{}:
      Pair.fst({Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form},
        {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}, rejected_higher_than_16(word, gap))
    case Board.Hole16{} Board.Hole18{}:
      Pair.snd({Board.classify(Board.Hole17{}, word) == Column.Invalid{} : Column.Form},
        {Board.classify(Board.Hole18{}, word) == Column.Invalid{} : Column.Form}, rejected_higher_than_16(word, gap))
    case Board.Hole17{} Board.Hole18{}: rejected_higher_than_17(word, gap)
    case Board.Hole16{} Board.Hole16{}: Empty.absurd({Board.classify(high, word) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole17{} Board.Hole16{}: Empty.absurd({Board.classify(high, word) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole17{} Board.Hole17{}: Empty.absurd({Board.classify(high, word) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole18{} Board.Hole16{}: Empty.absurd({Board.classify(high, word) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole18{} Board.Hole17{}: Empty.absurd({Board.classify(high, word) == Column.Invalid{} : Column.Form}, A.false_true(ordered))
    case Board.Hole18{} Board.Hole18{}: Empty.absurd({Board.classify(high, word) == Column.Invalid{} : Column.Form}, A.false_true(ordered))

def pending_role(roles: Gap.Roles) -> Bool:
  match roles:
    case Gap.NeedBoth{}: True{}
    case Gap.NeedGap{_}: True{}
    case Gap.Rejected{}: True{}
    case _: False{}

def pending(phase: Board.Phase) -> Bool:
  match phase:
    case Board.Rejected{}: True{}
    case Board.Between{roles, _, _}: pending_role(roles)

def pending_after_empty(+roles: Gap.Roles, prior: {pending_role(roles) == True{} : Bool}) ->
  {pending_role(Gap.empty_column(roles)) == True{} : Bool}:
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedGap{_}: {==}
    case Gap.Rejected{}: {==}
    case Gap.NeedSolid{_}: Empty.absurd({pending_role(Gap.empty_column(roles)) == True{} : Bool}, A.false_true(prior))
    case Gap.Complete{}: Empty.absurd({pending_role(Gap.empty_column(roles)) == True{} : Bool}, A.false_true(prior))

def pending_after_solid(+roles: Gap.Roles, prior: {pending_role(roles) == True{} : Bool}) ->
  {pending_role(Gap.solid_column(roles)) == True{} : Bool}:
  match roles:
    case Gap.NeedBoth{}: {==}
    case Gap.NeedGap{_}: {==}
    case Gap.Rejected{}: {==}
    case Gap.NeedSolid{_}: Empty.absurd({pending_role(Gap.solid_column(roles)) == True{} : Bool}, A.false_true(prior))
    case Gap.Complete{}: Empty.absurd({pending_role(Gap.solid_column(roles)) == True{} : Bool}, A.false_true(prior))

def pending_after(+phase: Board.Phase, +form: Column.Form, prior: {pending(phase) == True{} : Bool},
  no_gap: {Laws.gapped(form) == False{} : Bool}) ->
  {pending(Board.apply_column(phase, form)) == True{} : Bool}:
  match phase form:
    case Board.Rejected{} _: {==}
    case Board.Between{_, _, _} Column.Invalid{}: {==}
    case Board.Between{roles, _, _} Column.Ordinary{0n}: pending_after_empty(roles, prior)
    case Board.Between{roles, _, _} Column.Ordinary{1n+h}: pending_after_empty(roles, prior)
    case Board.Between{roles, _, _} Column.SolidCap{}: pending_after_solid(roles, prior)
    case Board.Between{_, _, _} Column.GappedCap{}:
      Empty.absurd({pending(Board.apply_column(phase, form)) == True{} : Bool},
        A.false_true(Equal.sym(Bool, True{}, False{}, no_gap)))

def pending_rejects(+phase: Board.Phase, prior: {pending(phase) == True{} : Bool}) ->
  {Board.phase_accepts(phase) == False{} : Bool}:
  match phase:
    case Board.Rejected{}: {==}
    case Board.Between{roles, odd, need}:
      match roles:
        case Gap.NeedBoth{}: {==}
        case Gap.NeedGap{_}: {==}
        case Gap.Rejected{}: {==}
        case Gap.NeedSolid{_}: {==}
        case Gap.Complete{}: Empty.absurd({Board.phase_accepts(phase) == False{} : Bool}, A.false_true(prior))

def invalid_rejects(phase: Board.Phase) ->
  {Board.apply_column(phase, Column.Invalid{}) == Board.Rejected{} : Board.Phase}:
  match phase:
    case Board.Rejected{}: {==}
    case Board.Between{_, _, _}: {==}

type StepCase<-low: Board.Phase, -high: Board.Phase> is Data:
  GapNeeded{proof: {pending(low) == True{} : Bool}}
  HighRejected{proof: {high == Board.Rejected{} : Board.Phase}}

def advance_case(+low: Board.Bucket, +high: Board.Bucket, +l: Board.Phase, +h: Board.Phase, +word: Word(20n),
  +ordered: {Laws.earlier(low, high) == True{} : Bool}, prior: {pending(l) == True{} : Bool},
  found: Bool, exact: {Laws.gapped(Board.classify(low, word)) == found : Bool}) ->
  StepCase<Board.apply_word(low, l, word), Board.apply_word(high, h, word)>:
  match found:
    case False{}: GapNeeded{pending_after(l, Board.classify(low, word), prior, exact)}
    case True{}:
      +form = Board.classify(high, word)
      HighRejected{Equal.trans(Board.Phase, Board.apply_column(h, form), Board.apply_column(h, Column.Invalid{}),
        Board.Rejected{}, Equal.cong(Column.Form, Board.Phase, choice => Board.apply_column(h, choice),
          form, Column.Invalid{}, Laws.codec_cap_column_conflicting_hole(low, high, word, ordered, exact)),
        invalid_rejects(h))}

def constant_head(~D: Data, +p: Nat, +n: Nat, word: Word(Nat.add(p, n)), +value: D) ->
  {Board.with_head(~D, p, n, word, +_ => +_ => value) == value : D}:
  match p word:
    case 0n _: {==}
    case 1n+k WCon{bit, tail}: constant_head(~D, k, n, tail, value)

def parse_rejected(+columns: Nat, +bucket: Board.Bucket, +word: Word(Nat.mul(columns, 20n))) ->
  {Board.parse(columns, bucket, Board.Rejected{}, word) == Board.Rejected{} : Board.Phase}:
  match columns:
    case 0n: {==}
    case 1n+k:
      +n = Nat.mul(k, 20n)
      +split = Board.with_head(~Board.Phase, 20n, n, word, +_ => +_ => Board.Rejected{})
      Equal.trans(Board.Phase, Board.parse(1n+k, bucket, Board.Rejected{}, word), split, Board.Rejected{},
        BoardProofs.with_head_agreement(~Board.Phase, 20n, n, word,
          +head => +tail => Board.parse(k, bucket, Board.apply_word(bucket, Board.Rejected{}, head), tail),
          +_ => +_ => Board.Rejected{}, +head => +tail => parse_rejected(k, bucket, tail)),
        constant_head(~Board.Phase, 20n, n, word, Board.Rejected{}))

def both(l: Board.Phase, h: Board.Phase) -> Bool:
  Bool.and(Board.phase_accepts(l), Board.phase_accepts(h))

def split_both(+p: Nat, +n: Nat, word: Word(Nat.add(p, n)),
  -left: @+head: Word(p) -> @+tail: Word(n) -> Board.Phase, -right: @+head: Word(p) -> @+tail: Word(n) -> Board.Phase) ->
  {both(Board.with_head(~Board.Phase, p, n, word, left), Board.with_head(~Board.Phase, p, n, word, right)) ==
    Board.with_head(~Bool, p, n, word, +head => +tail => both(left(head, tail), right(head, tail))) : Bool}:
  match p word:
    case 0n _: {==}
    case 1n+k WCon{+bit, tail}:
      split_both(k, n, tail, +head => +rest => left(WCon{bit, head}, rest), +head => +rest => right(WCon{bit, head}, rest))

def false_and_right(bit: Bool) -> {Bool.and(bit, False{}) == False{} : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def both_false_right(left: Board.Phase) -> {both(left, Board.Rejected{}) == False{} : Bool}:
  false_and_right(Board.phase_accepts(left))

def after_step(+c: Nat, +low: Board.Bucket, +high: Board.Bucket, +l: Board.Phase, +h: Board.Phase,
  +tail: Word(Nat.mul(c, 20n)), result: StepCase<l, h>,
  next: {pending(l) == True{} : Bool} -> {both(Board.parse(c, low, l, tail), Board.parse(c, high, h, tail)) == False{} : Bool}) ->
  {both(Board.parse(c, low, l, tail), Board.parse(c, high, h, tail)) == False{} : Bool}:
  match result:
    case GapNeeded{proof}: next(proof)
    case HighRejected{proof}:
      +left = Board.parse(c, low, l, tail)
      +right = Board.parse(c, high, h, tail)
      +rejected = Board.parse(c, high, Board.Rejected{}, tail)
      +gone = Equal.trans(Board.Phase, right, rejected, Board.Rejected{},
        Equal.cong(Board.Phase, Board.Phase, phase => Board.parse(c, high, phase, tail), h, Board.Rejected{}, proof),
        parse_rejected(c, high, tail))
      Equal.trans(Bool, both(left, right), both(left, Board.Rejected{}), False{},
        Equal.cong(Board.Phase, Bool, phase => both(left, phase), right, Board.Rejected{}, gone), both_false_right(left))

def before_gap(+c: Nat, +low: Board.Bucket, +high: Board.Bucket, +l: Board.Phase, +h: Board.Phase,
  +word: Word(Nat.mul(c, 20n)), +ordered: {Laws.earlier(low, high) == True{} : Bool}, prior: {pending(l) == True{} : Bool}) ->
  {both(Board.parse(c, low, l, word), Board.parse(c, high, h, word)) == False{} : Bool}:
  match c:
    case 0n:
      +ok = Board.phase_accepts(h)
      Equal.cong(Bool, Bool, bit => Bool.and(bit, ok), Board.phase_accepts(l), False{}, pending_rejects(l, prior))
    case 1n+k:
      +n = Nat.mul(k, 20n)
      +left = Board.parse(1n+k, low, l, word)
      +right = Board.parse(1n+k, high, h, word)
      +split = Board.with_head(~Bool, 20n, n, word, +head => +tail =>
        both(Board.parse(k, low, Board.apply_word(low, l, head), tail),
          Board.parse(k, high, Board.apply_word(high, h, head), tail)))
      +bad = Board.with_head(~Bool, 20n, n, word, +_ => +_ => False{})
      +agree = BoardProofs.with_head_agreement(~Bool, 20n, n, word,
        +head => +tail => both(Board.parse(k, low, Board.apply_word(low, l, head), tail),
          Board.parse(k, high, Board.apply_word(high, h, head), tail)),
        +_ => +_ => False{},
        +head => +tail => after_step(k, low, high, Board.apply_word(low, l, head), Board.apply_word(high, h, head),
          tail, advance_case(low, high, l, h, head, ordered, prior, Laws.gapped(Board.classify(low, head)), {==}),
          need => before_gap(k, low, high, Board.apply_word(low, l, head), Board.apply_word(high, h, head), tail, ordered, need)))
      Equal.trans(Bool, both(left, right), split, False{},
        split_both(20n, n, word, +head => +tail => Board.parse(k, low, Board.apply_word(low, l, head), tail),
          +head => +tail => Board.parse(k, high, Board.apply_word(high, h, head), tail)),
        Equal.trans(Bool, split, bad, False{}, agree, constant_head(~Bool, 20n, n, word, False{})))

def Laws.codec_cap_board_buckets_disjoint(columns, low, high, word, ordered):
  before_gap(columns, low, high, Board.start(), Board.start(), word, ordered, {==})

def read_join(+p: Nat, +n: Nat, +rows: Nat, +y: Nat, +scan: Prefix.Scan,
  +prefix: Word(p), +tail: Word(n)) ->
  {Language.read_prefix(Nat.add(p, n), rows, y, scan, Words.join(p, n, prefix, tail)) ==
    Language.read_prefix(n, rows, y, Language.read_prefix(p, rows, y, scan, prefix), tail) : Prefix.Scan}:
  match p prefix:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit, rest}:
      read_join(k, n, rows, y, Prefix.scan_step(rows, y, scan, bit), rest, tail)

def joined_accepts(+p: Nat, +n: Nat, +bucket: Board.Bucket, +prefix: Word(p), +tail: Word(n)) ->
  {Prefix.accept(Laws.read_root(Nat.add(p, n), bucket, Words.join(p, n, prefix, tail))) ==
    Laws.accepts_suffix(n, Laws.read_root(p, bucket, prefix), tail) : Bool}:
  +y = Board.highest(bucket)
  +initial = Language.initial_scan(20n, y, 10n)
  Equal.cong(Prefix.Scan, Bool, scan => Prefix.accept(Prefix.Cursor{20n, y, scan}),
    Language.read_prefix(Nat.add(p, n), 20n, y, initial, Words.join(p, n, prefix, tail)),
    Language.read_prefix(n, 20n, y, Language.read_prefix(p, 20n, y, initial, prefix), tail),
    read_join(p, n, 20n, y, initial, prefix, tail))

def and_agrees(+a: Bool, +b: Bool, +c: Bool, +d: Bool, ac: {a == c : Bool}, bd: {b == d : Bool}) ->
  {Bool.and(a, b) == Bool.and(c, d) : Bool}:
  Equal.trans(Bool, Bool.and(a, b), Bool.and(c, b), Bool.and(c, d),
    Equal.cong(Bool, Bool, bit => Bool.and(bit, b), a, c, ac),
    Equal.cong(Bool, Bool, bit => Bool.and(c, bit), b, d, bd))

def DisjointRoot(+n: Nat, +low: Board.Bucket, +high: Board.Bucket) -> Type:
  @+word: Word(n) -> {Bool.and(Prefix.accept(Laws.read_root(n, low, word)),
    Prefix.accept(Laws.read_root(n, high, word))) == False{} : Bool}

def root_at_width(+n: Nat, +low: Board.Bucket, +high: Board.Bucket,
  width: {n == 200n : Nat}, ordered: {Laws.earlier(low, high) == True{} : Bool}) ->
  DisjointRoot(n, low, high):
  %Equal.sym(Nat, n, 200n, width) : DisjointRoot(_, low, high)
  +word =>
    Equal.trans(Bool, Bool.and(Prefix.accept(Laws.read_root(200n, low, word)), Prefix.accept(Laws.read_root(200n, high, word))),
      Bool.and(Board.board_rule(10n, low, word), Board.board_rule(10n, high, word)), False{},
      and_agrees(Prefix.accept(Laws.read_root(200n, low, word)), Prefix.accept(Laws.read_root(200n, high, word)),
        Board.board_rule(10n, low, word), Board.board_rule(10n, high, word),
        Board.codec_cap_board_acceptance_exact(10n, low, word), Board.codec_cap_board_acceptance_exact(10n, high, word)),
      Laws.codec_cap_board_buckets_disjoint(10n, low, high, word, ordered))

def Laws.codec_cap_prefix_buckets_disjoint(p, n, low, high, prefix, tail, width, ordered):
  +length = Nat.add(p, n)
  +whole = Words.join(p, n, prefix, tail)
  +l = Prefix.accept(Laws.read_root(length, low, whole))
  +h = Prefix.accept(Laws.read_root(length, high, whole))
  +l_tail = Laws.accepts_suffix(n, Laws.read_root(p, low, prefix), tail)
  +h_tail = Laws.accepts_suffix(n, Laws.read_root(p, high, prefix), tail)
  Equal.trans(Bool, Bool.and(l_tail, h_tail), Bool.and(l, h), False{},
    Equal.sym(Bool, Bool.and(l, h), Bool.and(l_tail, h_tail),
      and_agrees(l, h, l_tail, h_tail, joined_accepts(p, n, low, prefix, tail), joined_accepts(p, n, high, prefix, tail))),
    root_at_width(length, low, high, width, ordered, whole))
