import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapColumnsLaws.bend as Laws
import ./CodecCapLanguage.bend as LanguageProofs
import ./CodecCapLanguageLaws.bend as Language

def dead_mode(+n: Nat, +split: Bool, +rows: Nat, +y: Nat, word: Word(n)) ->
  {Language.read_mode(n, split, rows, y, Prefix.Dead{}, word) == Prefix.Dead{} : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{bit, tail}: dead_mode(r, split, rows, y, tail)

def when(ok: Bool, scan: Prefix.Scan) -> Prefix.Scan:
  match ok:
    case False{}: Prefix.Dead{}
    case True{}: scan

def choose_form(ok: Bool, +form: Laws.Form, +suffix: Prefix.Suffix) ->
  {when(ok, Laws.apply_form(form, suffix)) == Laws.apply_form(Laws.if_form(ok, form), suffix) : Prefix.Scan}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def solid_lower(+n: Nat, +split: Bool, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_mode(n, split, rows, y, Prefix.cap_or_close(Gap.Solid{n}, suffix), word) ==
    Laws.apply_form(Laws.if_form(Nat.is_eq(Laws.holes(n, word), 0n), Laws.SolidCap{}), suffix) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: dead_mode(r, split, rows, y, tail)
    case 1n+r WCon{True{}, tail}: solid_lower(r, split, rows, y, suffix, tail)

def still_needed(found: Bool) -> Nat:
  match found:
    case False{}: 1n
    case True{}: 0n

def gap_lower(+n: Nat, +split: Bool, +rows: Nat, +y: Nat, +found: Bool, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_mode(n, split, rows, y, Prefix.cap_or_close(Gap.Gapped{n, found}, suffix), word) ==
    Laws.apply_form(Laws.if_form(Nat.is_eq(Laws.holes(n, word), still_needed(found)), Laws.GappedCap{}), suffix) : Prefix.Scan}:
  match n found word:
    case 0n False{} WNil{}: {==}
    case 0n True{} WNil{}: {==}
    case 1n+r False{} WCon{False{}, tail}: gap_lower(r, split, rows, y, True{}, suffix, tail)
    case 1n+r False{} WCon{True{}, tail}: gap_lower(r, split, rows, y, False{}, suffix, tail)
    case 1n+r True{} WCon{False{}, tail}: dead_mode(r, split, rows, y, tail)
    case 1n+r True{} WCon{True{}, tail}: gap_lower(r, split, rows, y, True{}, suffix, tail)

def cap_read(+a: Nat, +split: Bool, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(1n+Nat.add(a, y))) ->
  {Language.read_mode(1n+Nat.add(a, y), split, rows, y, Prefix.Cap{Gap.Above{a}, suffix}, word) ==
    Laws.apply_form(Laws.cap_mode(a, y, split, word), suffix) : Prefix.Scan}:
  match a split word:
    case 0n False{} WCon{False{}, lower}: gap_lower(y, False{}, rows, y, False{}, suffix, lower)
    case 0n False{} WCon{True{}, lower}: solid_lower(y, False{}, rows, y, suffix, lower)
    case 0n True{} WCon{False{}, lower}: solid_lower(y, True{}, rows, y, suffix, lower)
    case 0n True{} WCon{True{}, lower}: gap_lower(y, True{}, rows, y, False{}, suffix, lower)
    case 1n+p _ WCon{False{}, tail}: dead_mode(1n+Nat.add(p, y), split, rows, y, tail)
    case 1n+p _ WCon{True{}, tail}: cap_read(p, split, rows, y, suffix, tail)

def filled_read(+n: Nat, +split: Bool, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_mode(n, split, rows, y, Prefix.filled_or_close(n, suffix), word) ==
    when(Nat.is_eq(Laws.holes(n, word), 0n), Prefix.Boundary{suffix}) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: dead_mode(r, split, rows, y, tail)
    case 1n+r WCon{True{}, tail}: filled_read(r, split, rows, y, suffix, tail)

def filled_ordinary_read(+n: Nat, +split: Bool, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +fits: Bool, +word: Word(n)) ->
  {Language.read_mode(n, split, rows, y, Prefix.fill_ordinary(n, suffix, fits), word) ==
    Laws.apply_form(Laws.if_form(Bool.and(fits, Nat.is_eq(Laws.holes(n, word), 0n)), Laws.Ordinary{1n+n}),
      suffix) : Prefix.Scan}:
  match suffix fits:
    case _ False{}: dead_mode(n, split, rows, y, word)
    case Prefix.Suffix{columns, roles, odd, need} True{}:
      +updated : Prefix.Suffix = Prefix.Suffix{columns, Gap.empty_column(roles),
        HoleFree.flip(odd, Arithmetic.odd_rows(1n+n)), need}
      +solid = Nat.is_eq(Laws.holes(n, word), 0n)
      Equal.trans(Prefix.Scan,
        Language.read_mode(n, split, rows, y, Prefix.fill_ordinary(n, suffix, True{}), word),
        when(solid, Prefix.Boundary{updated}),
        Laws.apply_form(Laws.if_form(solid, Laws.Ordinary{1n+n}), suffix),
        filled_read(n, split, rows, y, updated, word), choose_form(solid, Laws.Ordinary{1n+n}, suffix))

def ordinary_read(+n: Nat, +split: Bool, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_mode(n, split, rows, y, Prefix.open_or_empty(n, suffix), word) ==
    Laws.apply_form(Laws.ordinary(n, y, word), suffix) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: ordinary_read(r, split, rows, y, suffix, tail)
    case 1n+r WCon{True{}, tail}: filled_ordinary_read(r, split, rows, y, suffix, Nat.is_le(1n+r, y), tail)

def Laws.codec_cap_column_mode_exact(a, y, split, columns, roles, odd, need, word):
  match word:
    case WCon{False{}, tail}:
      ordinary_read(1n+Nat.add(a, y), split, 2n+Nat.add(a, y), y, Prefix.Suffix{columns, roles, odd, need}, tail)
    case WCon{True{}, +tail}:
      +rows : Nat = 2n+Nat.add(a, y)
      +suffix : Prefix.Suffix = Prefix.Suffix{columns, roles, odd, need}
      +above = Nat.sub(Nat.add(a, y), y)
      Equal.trans(Prefix.Scan,
        Language.read_mode(1n+Nat.add(a, y), split, rows, y, Prefix.Cap{Gap.Above{above}, suffix}, tail),
        Language.read_mode(1n+Nat.add(a, y), split, rows, y, Prefix.Cap{Gap.Above{a}, suffix}, tail),
        Laws.apply_form(Laws.cap_mode(a, y, split, tail), suffix),
        Equal.cong(Nat, Prefix.Scan,
          upper => Language.read_mode(1n+Nat.add(a, y), split, rows, y, Prefix.Cap{Gap.Above{upper}, suffix}, tail),
          above, a, A.subtract_added(a, y)),
        cap_read(a, split, rows, y, suffix, tail))

def standard_bit(at_role: Bool, +bit: Bool) ->
  {Language.role_bit(at_role, False{}, bit) == bit : Bool}:
  match at_role:
    case False{}: {==}
    case True{}: {==}

def standard_read(+n: Nat, +rows: Nat, +y: Nat, +scan: Prefix.Scan, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, scan, word) == Language.read_mode(n, False{}, rows, y, scan, word) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{+bit, +tail}:
      +plain = Prefix.scan_step(rows, y, scan, bit)
      +mode = Language.step_mode(False{}, rows, y, scan, bit)
      Equal.trans(Prefix.Scan, Language.read_prefix(k, rows, y, plain, tail),
        Language.read_mode(k, False{}, rows, y, plain, tail), Language.read_mode(k, False{}, rows, y, mode, tail),
        standard_read(k, rows, y, plain, tail),
        Equal.cong(Bool, Prefix.Scan,
          filled => Language.read_mode(k, False{}, rows, y, Prefix.scan_step(rows, y, scan, filled), tail),
          bit, Language.role_bit(Prefix.split_flip(scan), False{}, bit),
          Equal.sym(Bool, Language.role_bit(Prefix.split_flip(scan), False{}, bit), bit,
            standard_bit(Prefix.split_flip(scan), bit))))

def dead_read(+n: Nat, +rows: Nat, +y: Nat, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.Dead{}, word) == Prefix.Dead{} : Prefix.Scan}:
  Equal.trans(Prefix.Scan, Language.read_prefix(n, rows, y, Prefix.Dead{}, word),
    Language.read_mode(n, False{}, rows, y, Prefix.Dead{}, word), Prefix.Dead{},
    standard_read(n, rows, y, Prefix.Dead{}, word), dead_mode(n, False{}, rows, y, word))

def Laws.codec_cap_column_exact(a, y, columns, roles, odd, need, word):
  +rows : Nat = 2n+Nat.add(a, y)
  +suffix : Prefix.Suffix = Prefix.Suffix{columns, roles, odd, need}
  +start : Prefix.Scan = Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need}}
  Equal.trans(Prefix.Scan, Language.read_prefix(rows, rows, y, start, word),
    Language.read_mode(rows, False{}, rows, y, start, word), Laws.apply_form(Laws.classify(a, y, word), suffix),
    standard_read(rows, rows, y, start, word), Laws.codec_cap_column_mode_exact(a, y, False{}, columns, roles, odd, need, word))

def gated_non_gap(+ok: Bool, +form: Laws.Form, no_gap: {Laws.gapped(form) == False{} : Bool}) ->
  {Laws.gapped(Laws.if_form(ok, form)) == False{} : Bool}:
  match ok:
    case False{}: {==}
    case True{}: no_gap

def ordinary_non_gap(+n: Nat, +y: Nat, +word: Word(n)) ->
  {Laws.gapped(Laws.ordinary(n, y, word)) == False{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: ordinary_non_gap(r, y, tail)
    case 1n+r WCon{True{}, tail}:
      gated_non_gap(Bool.and(Nat.is_le(1n+r, y), Nat.is_eq(Laws.holes(r, tail), 0n)),
        Laws.Ordinary{1n+r}, {==})


def gap_conflict(+form: Laws.Form, no: {Laws.gapped(form) == False{} : Bool},
  yes: {Laws.gapped(form) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, Laws.gapped(form), True{},
    Equal.sym(Bool, Laws.gapped(form), False{}, no), yes))

def one_hole(+n: Nat, +word: Word(n), ok: Bool, same: {Nat.is_eq(Laws.holes(n, word), 1n) == ok : Bool},
  accepted: {Laws.gapped(Laws.if_form(ok, Laws.GappedCap{})) == True{} : Bool}) ->
  {Nat.is_eq(Laws.holes(n, word), 1n) == True{} : Bool}:
  match ok:
    case False{}: Empty.absurd({Nat.is_eq(Laws.holes(n, word), 1n) == True{} : Bool}, A.false_true(accepted))
    case True{}: same

def above_gap(+a: Nat, +y: Nat, +word: Word(1n+Nat.add(a, y)),
  shape: Laws.GapShape<a, y, word>) -> Laws.GapShape<1n+a, y, WCon{True{}, word}>:
  match shape:
    case Laws.ExactGap{+lower, same, hole}:
      +n : Nat = 1n+Nat.add(a, y)
      Laws.ExactGap{lower, Equal.cong(Word(n), Word(1n+n), tail => WCon{True{}, tail},
        word, Laws.gapped_word(a, y, lower), same), hole}

def locate_gap(+a: Nat, +y: Nat, +word: Word(1n+Nat.add(a, y)),
  accepted: {Laws.gapped(Laws.cap(a, y, word)) == True{} : Bool}) -> Laws.GapShape<a, y, word>:
  match a word:
    case 0n WCon{False{}, +lower}:
      Laws.ExactGap{lower, {==}, one_hole(y, lower, Nat.is_eq(Laws.holes(y, lower), 1n), {==}, accepted)}
    case 0n WCon{True{}, +lower}:
      +ok = Nat.is_eq(Laws.holes(y, lower), 0n)
      Empty.absurd(Laws.GapShape<a, y, word>,
        gap_conflict(Laws.if_form(ok, Laws.SolidCap{}), gated_non_gap(ok, Laws.SolidCap{}, {==}), accepted))
    case 1n+k WCon{False{}, _}: Empty.absurd(Laws.GapShape<a, y, word>, A.false_true(accepted))
    case 1n+k WCon{True{}, +tail}: above_gap(k, y, tail, locate_gap(k, y, tail, accepted))

def Laws.codec_classified_gap_shape(a, y, word, accepted):
  match word:
    case WCon{False{}, +tail}:
      +height = {1n+Nat.add(a, y) : Nat}
      Empty.absurd(Laws.GapShape<1n+a, y, word>,
        gap_conflict(Laws.ordinary(height, y, tail), ordinary_non_gap(height, y, tail), accepted))
    case WCon{True{}, +tail}: above_gap(a, y, tail, locate_gap(a, y, tail, accepted))
