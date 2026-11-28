import Base
import ../Examples/CodecHoleFree.bend as Fixtures
import ../Examples/RunCodecHoleFree.bend as Native
import ./CodecHoleFreeLaws.bend as Laws
import ./BoardCodecLaws.bend as Rank
import ./CodecOptimizationLaws.bend as Rewrite
import ./CodecOptimization.bend as Proofs
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecHoleFree.bend as H
import ../Tetris/CodecPrefix.bend as P

def choose_counted(+n: Nat, +layer: H.Layer<n>, odd: Bool, need: Bool,
  checked: Laws.LayerChecked(n, layer)) -> Rank.Counted(n, H.choose(n, layer, odd, need)):
  match layer odd need:
    case H.Layer{dead, even, other, need_even, need_odd} False{} False{}:
      (d, reject, e, o, ne, no) = checked
      e
    case H.Layer{dead, even, other, need_even, need_odd} True{} False{}:
      (d, reject, e, o, ne, no) = checked
      o
    case H.Layer{dead, even, other, need_even, need_odd} False{} True{}:
      (d, reject, e, o, ne, no) = checked
      ne
    case H.Layer{dead, even, other, need_even, need_odd} True{} True{}:
      (d, reject, e, o, ne, no) = checked
      no

def dead_counted(+n: Nat, layer: H.Layer<n>, checked: Laws.LayerChecked(n, layer)) ->
  Rank.Counted(n, H.rejected(n, layer)):
  H.Layer{dead, even, odd, ne, no} = layer
  (count, reject, e, o, ne_count, no_count) = checked
  count

def dead_words(+n: Nat, layer: H.Layer<n>, checked: Laws.LayerChecked(n, layer)) ->
  Laws.NoWord(n, H.rejected(n, layer)):
  H.Layer{dead, even, odd, ne, no} = layer
  (count, reject, e, o, ne_count, no_count) = checked
  reject

def forced_step(+n: Nat, +pair: H.Forced<n>, checked: Laws.ForcedChecked(n, pair)) ->
  Laws.ForcedChecked(1n+n, H.add_one(n, pair)):
  H.Forced{good, dead} = pair
  (g, +d) = checked
  (({==}, d, g), ({==}, d, d))

def force_counted(+rows: Nat, +n: Nat, +good: C.Table<n>, +dead: C.Table<n>,
  ok: Rank.Counted(n, good), no: Rank.Counted(n, dead)) ->
  Laws.ForcedChecked(Nat.add(rows, n), H.force_ones(rows, n, good, dead)):
  match rows:
    case 0n: (ok, no)
    case 1n+r: forced_step(Nat.add(r, n), H.force_ones(r, n, good, dead), force_counted(r, n, good, dead, ok, no))

def forced_counted(+n: Nat, pair: H.Forced<n>, checked: Laws.ForcedChecked(n, pair)) ->
  Rank.Counted(n, H.forced(n, pair)):
  H.Forced{good, dead} = pair
  (g, d) = checked
  g

def column_counted(+rows: Nat, +n: Nat, +layer: H.Layer<n>, +odd: Bool, +need: Bool, +odd_height: Bool,
  +checked: Laws.LayerChecked(n, layer)) ->
  Rank.Counted(Nat.add(rows, n), H.column(rows, n, layer, odd, need, odd_height)):
  match rows:
    case 0n: choose_counted(n, layer, odd, False{}, checked)
    case 1n+r:
      +good = H.choose(n, layer, H.flip(odd, odd_height), need)
      +dead = H.rejected(n, layer)
      ({==}, column_counted(r, n, layer, odd, need, Bool.not(odd_height), checked),
        forced_counted(Nat.add(r, n), H.force_ones(r, n, good, dead),
          force_counted(r, n, good, dead, choose_counted(n, layer, H.flip(odd, odd_height), need, checked),
            dead_counted(n, layer, checked))))

def repeat_dead(+rows: Nat, +n: Nat, +table: C.Table<n>, empty: Laws.NoWord(n, table)) ->
  Laws.NoWord(Nat.add(rows, n), P.repeat(rows, n, table)):
  match rows:
    case 0n: empty
    case 1n+r:
      +both = repeat_dead(r, n, table, empty)
      (both, both)

def layer_step(+rows: Nat, +n: Nat, +layer: H.Layer<n>, +checked: Laws.LayerChecked(n, layer)) ->
  Laws.LayerChecked(Nat.add(rows, n), H.add_column(rows, n, layer)):
  +odd_height = H.parity(rows)
  +dead = H.rejected(n, layer)
  (Rewrite.codec_skip_counted(rows, n, dead, dead_counted(n, layer, checked)),
    repeat_dead(rows, n, dead, dead_words(n, layer, checked)),
    column_counted(rows, n, layer, False{}, False{}, odd_height, checked),
    column_counted(rows, n, layer, True{}, False{}, odd_height, checked),
    column_counted(rows, n, layer, False{}, True{}, odd_height, checked),
    column_counted(rows, n, layer, True{}, True{}, odd_height, checked))

def Laws.codec_holefree_layers_counted(columns, rows):
  match columns:
    case 0n: ({==}, {==}, {==}, {==}, {==}, {==})
    case 1n+c: layer_step(rows, Nat.mul(c, rows), H.layers(c, rows), Laws.codec_holefree_layers_counted(c, rows))

def Laws.codec_holefree_root_counted(columns, rows):
  choose_counted(Nat.mul(columns, rows), H.layers(columns, rows), False{}, True{}, Laws.codec_holefree_layers_counted(columns, rows))

# Word-language preservation for the forced and undecided column states.

def no_word(+n: Nat, +table: C.Table<n>, +word: Word(n), empty: Laws.NoWord(n, table)) ->
  {C.accepted(n, table, word) == False{} : Bool}:
  match n table word:
    case 0n C.Table{total, accepted} WNil{}: empty
    case 1n+k C.Table{total, C.Fork{zero, one}} WCon{False{}, tail}:
      (z, o) = empty
      no_word(k, zero, tail, z)
    case 1n+k C.Table{total, C.Fork{zero, one}} WCon{True{}, tail}:
      (z, o) = empty
      no_word(k, one, tail, o)

def dead_part(-n: Nat, pair: H.Forced<n>) -> C.Table<n>:
  H.Forced{good, dead} = pair
  dead

def dead_step(+n: Nat, +pair: H.Forced<n>, empty: Laws.NoWord(n, dead_part(n, pair))) ->
  Laws.NoWord(1n+n, dead_part(1n+n, H.add_one(n, pair))):
  H.Forced{good, dead} = pair
  +same = {empty : Laws.NoWord(n, dead)}
  (same, same)

def forced_dead(+rows: Nat, +n: Nat, +good: C.Table<n>, +dead: C.Table<n>,
  empty: Laws.NoWord(n, dead)) ->
  Laws.NoWord(Nat.add(rows, n), dead_part(Nat.add(rows, n), H.force_ones(rows, n, good, dead))):
  match rows:
    case 0n: empty
    case 1n+r: dead_step(Nat.add(r, n), H.force_ones(r, n, good, dead), forced_dead(r, n, good, dead, empty))

def see_forced_zero(+n: Nat, +pair: H.Forced<n>, +word: Word(n), empty: Laws.NoWord(n, dead_part(n, pair))) ->
  {C.accepted(1n+n, H.forced(1n+n, H.add_one(n, pair)), WCon{False{}, word}) == False{} : Bool}:
  H.Forced{good, dead} = pair
  no_word(n, dead, word, empty)

def see_forced_one(+n: Nat, +pair: H.Forced<n>, +word: Word(n)) ->
  {C.accepted(1n+n, H.forced(1n+n, H.add_one(n, pair)), WCon{True{}, word}) == C.accepted(n, H.forced(n, pair), word) : Bool}:
  H.Forced{good, dead} = pair
  {==}

def accept_optional(n: Nat, table: C.Table<n>, word: Maybe<&2, Word(n)>) -> Bool:
  match word:
    case None{}: False{}
    case Some{tail}: C.accepted(n, table, tail)

def force_exact(+rows: Nat, +n: Nat, +good: C.Table<n>, +dead: C.Table<n>, +word: Word(Nat.add(rows, n)),
  empty: Laws.NoWord(n, dead)) ->
  {C.accepted(Nat.add(rows, n), H.forced(Nat.add(rows, n), H.force_ones(rows, n, good, dead)), word) ==
    accept_optional(n, good, Laws.take_ones(rows, n, word)) : Bool}:
  match rows word:
    case 0n tail: {==}
    case 1n+r WCon{False{}, tail}:
      see_forced_zero(Nat.add(r, n), H.force_ones(r, n, good, dead), tail, forced_dead(r, n, good, dead, empty))
    case 1n+r WCon{True{}, +tail}:
      +width = Nat.add(r, n)
      +pair = H.force_ones(r, n, good, dead)
      Equal.trans(Bool, C.accepted(1n+width, H.forced(1n+width, H.add_one(width, pair)), WCon{True{}, tail}),
        C.accepted(width, H.forced(width, pair), tail), accept_optional(n, good, Laws.take_ones(r, n, tail)),
        see_forced_one(width, pair, tail), force_exact(r, n, good, dead, tail, empty))

def after_column(+n: Nat, layer: H.Layer<n>, odd: Bool, need: Bool, tail: Word(n)) -> Bool:
  C.accepted(n, H.choose(n, layer, odd, need), tail)

def positive_exact(+n: Nat, +layer: H.Layer<n>, +odd: Bool, +need: Bool, +height_odd: Bool, +taken: Maybe<&2, Word(n)>) ->
  {accept_optional(n, H.choose(n, layer, H.flip(odd, height_odd), need), taken) ==
    Laws.check_parsed(n, Laws.positive(n, height_odd, taken), odd, need,
      parity => unseen => tail => after_column(n, layer, parity, unseen, tail)) : Bool}:
  match taken:
    case None{}: {==}
    case Some{tail}: {==}

def column_exact(+rows: Nat, +n: Nat, +layer: H.Layer<n>, +odd: Bool, +need: Bool, +height_odd: Bool,
  +word: Word(Nat.add(rows, n)), empty: Laws.NoWord(n, H.rejected(n, layer))) ->
  {C.accepted(Nat.add(rows, n), H.column(rows, n, layer, odd, need, height_odd), word) ==
    Laws.check_parsed(n, Laws.parse(rows, n, height_odd, word), odd, need,
      parity => unseen => tail => after_column(n, layer, parity, unseen, tail)) : Bool}:
  match rows word:
    case 0n rest: {==}
    case 1n+r WCon{False{}, tail}: column_exact(r, n, layer, odd, need, Bool.not(height_odd), tail, empty)
    case 1n+r WCon{True{}, +tail}:
      +width = Nat.add(r, n)
      +good = H.choose(n, layer, H.flip(odd, height_odd), need)
      +taken = Laws.take_ones(r, n, tail)
      Equal.trans(Bool,
        C.accepted(width, H.forced(width, H.force_ones(r, n, good, H.rejected(n, layer))), tail),
        accept_optional(n, good, taken),
        Laws.check_parsed(n, Laws.positive(n, height_odd, taken), odd, need,
          parity => unseen => after => after_column(n, layer, parity, unseen, after)),
        force_exact(r, n, good, H.rejected(n, layer), tail, empty),
        positive_exact(n, layer, odd, need, height_odd, taken))

def chosen_column(+rows: Nat, +n: Nat, +layer: H.Layer<n>, odd: Bool, need: Bool) ->
  {H.choose(Nat.add(rows, n), H.add_column(rows, n, layer), odd, need) ==
    H.column(rows, n, layer, odd, need, H.parity(rows)) : C.Table<Nat.add(rows, n)>}:
  match odd need:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def check_rest(+cols: Nat, +rows: Nat, +odd: Bool, +need: Bool,
  +parsed: Maybe<&2, Laws.Parsed<Nat.mul(cols, rows)>>,
  valid: @+parity: Bool -> @+unseen: Bool -> @+tail: Word(Nat.mul(cols, rows)) ->
    {after_column(Nat.mul(cols, rows), H.layers(cols, rows), parity, unseen, tail) ==
      Laws.spec(cols, rows, parity, unseen, tail) : Bool}) ->
  {Laws.check_parsed(Nat.mul(cols, rows), parsed, odd, need,
    parity => unseen => tail => after_column(Nat.mul(cols, rows), H.layers(cols, rows), parity, unseen, tail)) ==
    Laws.check_parsed(Nat.mul(cols, rows), parsed, odd, need,
      parity => unseen => tail => Laws.spec(cols, rows, parity, unseen, tail)) : Bool}:
  match parsed:
    case None{}: {==}
    case Some{Laws.Column{column_odd, empty, tail}}:
      valid(H.flip(odd, column_odd), Laws.remaining_need(need, empty), tail)

def terminal_exact(odd: Bool, need: Bool, word: Word(0n)) ->
  {C.accepted(0n, H.choose(0n, H.terminal(), odd, need), word) == Bool.and(Bool.not(odd), Bool.not(need)) : Bool}:
  match odd need word:
    case False{} False{} WNil{}: {==}
    case False{} True{} WNil{}: {==}
    case True{} False{} WNil{}: {==}
    case True{} True{} WNil{}: {==}

def Laws.codec_holefree_language_exact(columns, rows, odd, need_empty, word):
  match columns:
    case 0n: terminal_exact(odd, need_empty, word)
    case 1n+c:
      +n = Nat.mul(c, rows)
      +width = Nat.add(rows, n)
      +suffix = H.layers(c, rows)
      +begin = H.choose(width, H.add_column(rows, n, suffix), odd, need_empty)
      +direct = H.column(rows, n, suffix, odd, need_empty, H.parity(rows))
      +parsed = Laws.parse(rows, n, H.parity(rows), word)
      +step = Laws.check_parsed(n, parsed, odd, need_empty,
        parity => unseen => tail => after_column(n, suffix, parity, unseen, tail))
      Equal.trans(Bool, C.accepted(width, begin, word), C.accepted(width, direct, word),
        Laws.spec(1n+c, rows, odd, need_empty, word),
        Equal.cong(C.Table<width>, Bool, table => C.accepted(width, table, word), begin, direct,
          chosen_column(rows, n, suffix, odd, need_empty)),
        Equal.trans(Bool, C.accepted(width, direct, word), step, Laws.spec(1n+c, rows, odd, need_empty, word),
          column_exact(rows, n, suffix, odd, need_empty, H.parity(rows), word,
            dead_words(n, suffix, Laws.codec_holefree_layers_counted(c, rows))),
          check_rest(c, rows, odd, need_empty, parsed,
            +parity => +unseen => +tail => Laws.codec_holefree_language_exact(c, rows, parity, unseen, tail))))

def Laws.codec_holefree_rank_exact(columns, rows, word):
  Rank.board_codec_rank_exact(Nat.mul(columns, rows), H.build(columns, rows), word, Laws.codec_holefree_root_counted(columns, rows))

def Laws.codec_holefree_select_exact(columns, rows, id):
  Rank.board_codec_select_exact(Nat.mul(columns, rows), H.build(columns, rows), id, Laws.codec_holefree_root_counted(columns, rows))
