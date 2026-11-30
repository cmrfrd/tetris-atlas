import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapColumnsLaws.bend as Laws
import ./CodecCapLanguage.bend as LanguageProofs
import ./CodecCapLanguageLaws.bend as Language

def dead_read(+n: Nat, +rows: Nat, +y: Nat, word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.Dead{}, word) == Prefix.Dead{} : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{bit, tail}: dead_read(r, rows, y, tail)

def when(ok: Bool, scan: Prefix.Scan) -> Prefix.Scan:
  match ok:
    case False{}: Prefix.Dead{}
    case True{}: scan

def choose_form(ok: Bool, +form: Laws.Form, +suffix: Prefix.Suffix) ->
  {when(ok, Laws.apply_form(form, suffix)) == Laws.apply_form(Laws.if_form(ok, form), suffix) : Prefix.Scan}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def solid_lower(+n: Nat, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.cap_or_close(Gap.Solid{n}, suffix), word) ==
    Laws.apply_form(Laws.if_form(Nat.is_eq(Laws.holes(n, word), 0n), Laws.SolidCap{}), suffix) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: dead_read(r, rows, y, tail)
    case 1n+r WCon{True{}, tail}: solid_lower(r, rows, y, suffix, tail)

def still_needed(found: Bool) -> Nat:
  match found:
    case False{}: 1n
    case True{}: 0n

def gap_lower(+n: Nat, +rows: Nat, +y: Nat, +found: Bool, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.cap_or_close(Gap.Gapped{n, found}, suffix), word) ==
    Laws.apply_form(Laws.if_form(Nat.is_eq(Laws.holes(n, word), still_needed(found)), Laws.GappedCap{}), suffix) : Prefix.Scan}:
  match n found word:
    case 0n False{} WNil{}: {==}
    case 0n True{} WNil{}: {==}
    case 1n+r False{} WCon{False{}, tail}: gap_lower(r, rows, y, True{}, suffix, tail)
    case 1n+r False{} WCon{True{}, tail}: gap_lower(r, rows, y, False{}, suffix, tail)
    case 1n+r True{} WCon{False{}, tail}: dead_read(r, rows, y, tail)
    case 1n+r True{} WCon{True{}, tail}: gap_lower(r, rows, y, True{}, suffix, tail)

def cap_read(+a: Nat, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(1n+Nat.add(a, y))) ->
  {Language.read_prefix(1n+Nat.add(a, y), rows, y, Prefix.Cap{Gap.Above{a}, suffix}, word) ==
    Laws.apply_form(Laws.cap(a, y, word), suffix) : Prefix.Scan}:
  match a word:
    case 0n WCon{False{}, lower}: gap_lower(y, rows, y, False{}, suffix, lower)
    case 0n WCon{True{}, lower}: solid_lower(y, rows, y, suffix, lower)
    case 1n+p WCon{False{}, tail}: dead_read(1n+Nat.add(p, y), rows, y, tail)
    case 1n+p WCon{True{}, tail}: cap_read(p, rows, y, suffix, tail)

def filled_read(+n: Nat, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.filled_or_close(n, suffix), word) ==
    when(Nat.is_eq(Laws.holes(n, word), 0n), Prefix.Boundary{suffix}) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: dead_read(r, rows, y, tail)
    case 1n+r WCon{True{}, tail}: filled_read(r, rows, y, suffix, tail)

def filled_ordinary_read(+n: Nat, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +fits: Bool, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.fill_ordinary(n, suffix, fits), word) ==
    Laws.apply_form(Laws.if_form(Bool.and(fits, Nat.is_eq(Laws.holes(n, word), 0n)), Laws.Ordinary{1n+n}),
      suffix) : Prefix.Scan}:
  match suffix fits:
    case _ False{}: dead_read(n, rows, y, word)
    case Prefix.Suffix{columns, roles, odd, need} True{}:
      +updated : Prefix.Suffix = Prefix.Suffix{columns, Gap.empty_column(roles),
        HoleFree.flip(odd, Arithmetic.odd_rows(1n+n)), need}
      +solid = Nat.is_eq(Laws.holes(n, word), 0n)
      Equal.trans(Prefix.Scan,
        Language.read_prefix(n, rows, y, Prefix.fill_ordinary(n, suffix, True{}), word),
        when(solid, Prefix.Boundary{updated}),
        Laws.apply_form(Laws.if_form(solid, Laws.Ordinary{1n+n}), suffix),
        filled_read(n, rows, y, updated, word), choose_form(solid, Laws.Ordinary{1n+n}, suffix))

def ordinary_read(+n: Nat, +rows: Nat, +y: Nat, +suffix: Prefix.Suffix, +word: Word(n)) ->
  {Language.read_prefix(n, rows, y, Prefix.open_or_empty(n, suffix), word) ==
    Laws.apply_form(Laws.ordinary(n, y, word), suffix) : Prefix.Scan}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+r WCon{False{}, tail}: ordinary_read(r, rows, y, suffix, tail)
    case 1n+r WCon{True{}, tail}: filled_ordinary_read(r, rows, y, suffix, Nat.is_le(1n+r, y), tail)

def Laws.codec_cap_column_exact(a, y, columns, roles, odd, need, word):
  match word:
    case WCon{False{}, tail}:
      ordinary_read(1n+Nat.add(a, y), 2n+Nat.add(a, y), y, Prefix.Suffix{columns, roles, odd, need}, tail)
    case WCon{True{}, +tail}:
      +rows : Nat = 2n+Nat.add(a, y)
      +suffix : Prefix.Suffix = Prefix.Suffix{columns, roles, odd, need}
      +above = Nat.sub(Nat.add(a, y), y)
      Equal.trans(Prefix.Scan,
        Language.read_prefix(1n+Nat.add(a, y), rows, y, Prefix.Cap{Gap.Above{above}, suffix}, tail),
        Language.read_prefix(1n+Nat.add(a, y), rows, y, Prefix.Cap{Gap.Above{a}, suffix}, tail),
        Laws.apply_form(Laws.cap(a, y, tail), suffix),
        Equal.cong(Nat, Prefix.Scan,
          upper => Language.read_prefix(1n+Nat.add(a, y), rows, y, Prefix.Cap{Gap.Above{upper}, suffix}, tail),
          above, a, A.subtract_added(a, y)),
        cap_read(a, rows, y, suffix, tail))
