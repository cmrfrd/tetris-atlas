import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecHoleFree.bend as HoleFree
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapLanguageLaws.bend as Laws
import ./CodecCapPrefix.bend as PrefixProofs
import ./CodecCapPrefixLaws.bend as PrefixLaws
import ./CodecQuery.bend as Query

def predecessors_equal(+a: Nat, +b: Nat, exact: {1n+a == 1n+b : Nat}) -> {a == b : Nat}:
  Equal.cong(Nat, Nat, x => A.predecessor(x), 1n+a, 1n+b, exact)

def nonzero_zero(+n: Nat, exact: {1n+n == 0n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat, Bool, a => Nat.is_eq(a, 0n), 1n+n, 0n, exact))

def restore_subtraction(+a: Nat, +b: Nat, fits: {Nat.is_le(b, a) == True{} : Bool}) ->
  {Nat.add(Nat.sub(a, b), b) == a : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({Nat.add(Nat.sub(a, b), b) == a : Nat}, A.false_true(fits))
    case 1n+j 0n: A.add_zero(1n+j)
    case 1n+j 1n+k:
      +gap = Nat.sub(j, k)
      Equal.trans(Nat, Nat.add(gap, 1n+k), 1n+Nat.add(gap, k), 1n+j, A.add_succ(gap, k),
        Equal.cong(Nat, Nat, x => 1n+x, Nat.add(gap, k), j, restore_subtraction(j, k, fits)))

def keep_open_cells(+rows: Nat, +hole: Nat, +n: Nat, +r: Nat, +suffix: Prefix.Suffix,
  exact: {Nat.add(r, Laws.suffix_cells(rows, suffix)) == n : Nat}) ->
  Laws.unread(rows, hole, n, Prefix.open_or_empty(r, suffix)):
  match r suffix:
    case 0n Prefix.Suffix{_, _, _, _}: exact
    case 1n+a _: exact

def keep_filled_cells(+rows: Nat, +hole: Nat, +n: Nat, +r: Nat, +suffix: Prefix.Suffix,
  exact: {Nat.add(r, Laws.suffix_cells(rows, suffix)) == n : Nat}) ->
  Laws.unread(rows, hole, n, Prefix.filled_or_close(r, suffix)):
  match r:
    case 0n: exact
    case 1n+a: exact

def fill_cells(+rows: Nat, +hole: Nat, +n: Nat, +r: Nat, +suffix: Prefix.Suffix, fit: Bool,
  exact: {Nat.add(r, Laws.suffix_cells(rows, suffix)) == n : Nat}) ->
  Laws.unread(rows, hole, n, Prefix.fill_ordinary(r, suffix, fit)):
  match suffix fit:
    case _ False{}: Unit{}
    case Prefix.Suffix{columns, roles, odd, need_empty} True{}:
      keep_filled_cells(rows, hole, n, r, Prefix.Suffix{columns, Gap.empty_column(roles),
        HoleFree.flip(odd, Arithmetic.odd_rows(1n+r)), need_empty}, exact)

def close_solid_cells(+rows: Nat, +hole: Nat, +n: Nat, +r: Nat, +suffix: Prefix.Suffix,
  exact: {Nat.add(r, Laws.suffix_cells(rows, suffix)) == n : Nat}) ->
  Laws.unread(rows, hole, n, Prefix.cap_or_close(Gap.Solid{r}, suffix)):
  match r suffix:
    case 0n Prefix.Suffix{_, _, _, _}: exact
    case 1n+a _: exact

def close_gapped_cells(+rows: Nat, +hole: Nat, +n: Nat, +r: Nat, +suffix: Prefix.Suffix, found: Bool,
  exact: {Nat.add(r, Laws.suffix_cells(rows, suffix)) == n : Nat}) ->
  Laws.unread(rows, hole, n, Prefix.cap_or_close(Gap.Gapped{r, found}, suffix)):
  match r suffix found:
    case 0n _ False{}: Unit{}
    case 0n Prefix.Suffix{_, _, _, _} True{}: exact
    case 1n+a _ _: exact

def boundary_step(+rows: Nat, +hole: Nat, +n: Nat, +columns: Nat, +roles: Gap.Roles,
  +odd: Bool, +need_empty: Bool, bit: Bool,
  fits: {Nat.is_le(2n+hole, rows) == True{} : Bool},
  exact: {Nat.mul(1n+columns, rows) == 1n+n : Nat}) ->
  Laws.unread(rows, hole, n, Prefix.scan_step(rows, hole,
    Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need_empty}}, bit)):
  match rows bit:
    case 0n _:
      Empty.absurd(Laws.unread(rows, hole, n, Prefix.scan_step(rows, hole,
        Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need_empty}}, bit)), A.false_true(fits))
    case 1n _:
      Empty.absurd(Laws.unread(rows, hole, n, Prefix.scan_step(rows, hole,
        Prefix.Boundary{Prefix.Suffix{1n+columns, roles, odd, need_empty}}, bit)), A.false_true(fits))
    case 2n+upper False{}:
      +rest = Nat.mul(columns, rows)
      keep_open_cells(rows, hole, n, 1n+upper, Prefix.Suffix{columns, roles, odd, need_empty},
        predecessors_equal(1n+Nat.add(upper, rest), n, exact))
    case 2n+upper True{}:
      +rest = Nat.mul(columns, rows)
      +above = Nat.sub(upper, hole)
      +total = Nat.add(above, hole)
      Equal.trans(Nat, 1n+Nat.add(total, rest), 1n+Nat.add(upper, rest), n,
        Equal.cong(Nat, Nat, a => 1n+Nat.add(a, rest), total, upper, restore_subtraction(upper, hole, fits)),
        predecessors_equal(1n+Nat.add(upper, rest), n, exact))

def Laws.codec_cap_prefix_unread_step(rows, hole, fits, n, scan, live, bit):
  match scan bit:
    case Prefix.Boundary{Prefix.Suffix{0n, _, _, _}} _: Unit{}
    case Prefix.Boundary{Prefix.Suffix{1n+c, roles, odd, need_empty}} b:
      boundary_step(rows, hole, n, c, roles, odd, need_empty, b, fits, live)
    case Prefix.OpenOrdinary{0n, _} _: Unit{}
    case Prefix.OpenOrdinary{1n+r, +suffix} False{}:
      keep_open_cells(rows, hole, n, r, suffix, predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.OpenOrdinary{1n+r, +suffix} True{}:
      fill_cells(rows, hole, n, r, suffix, Nat.is_le(1n+r, hole), predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.FilledOrdinary{0n, _} _: Unit{}
    case Prefix.FilledOrdinary{1n+r, _} False{}: Unit{}
    case Prefix.FilledOrdinary{1n+r, +suffix} True{}:
      keep_filled_cells(rows, hole, n, r, suffix, predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.Above{0n}, +suffix} False{}:
      close_gapped_cells(rows, hole, n, hole, suffix, False{}, predecessors_equal(
        Nat.add(hole, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.Above{0n}, +suffix} True{}:
      close_solid_cells(rows, hole, n, hole, suffix, predecessors_equal(
        Nat.add(hole, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.Above{1n+a}, _} False{}: Unit{}
    case Prefix.Cap{Gap.Above{1n+a}, suffix} True{}:
      predecessors_equal(1n+Nat.add(Nat.add(a, hole), Laws.suffix_cells(rows, suffix)), n, live)
    case Prefix.Cap{Gap.Solid{0n}, _} _: Unit{}
    case Prefix.Cap{Gap.Solid{1n+r}, _} False{}: Unit{}
    case Prefix.Cap{Gap.Solid{1n+r}, +suffix} True{}:
      close_solid_cells(rows, hole, n, r, suffix, predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.Gapped{0n, _}, _} _: Unit{}
    case Prefix.Cap{Gap.Gapped{1n+r, True{}}, _} False{}: Unit{}
    case Prefix.Cap{Gap.Gapped{1n+r, False{}}, +suffix} False{}:
      close_gapped_cells(rows, hole, n, r, suffix, True{}, predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.Gapped{1n+r, False{}}, +suffix} True{}:
      close_gapped_cells(rows, hole, n, r, suffix, False{}, predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.Gapped{1n+r, True{}}, +suffix} True{}:
      close_gapped_cells(rows, hole, n, r, suffix, True{}, predecessors_equal(
        Nat.add(r, Laws.suffix_cells(rows, suffix)), n, live))
    case Prefix.Cap{Gap.CapDead{}, _} _: Unit{}
    case Prefix.Dead{} _: Unit{}

def Leaf(+rows: Nat, +hole: Nat, +scan: Prefix.Scan) -> Type:
  {Prefix.scan_mass(hole, scan) == Codec.size(Prefix.accept(Prefix.Cursor{rows, hole, scan})) : Nat}

def positive_width(+rows: Nat, +hole: Nat, +columns: Nat,
  fits: {Nat.is_le(2n+hole, rows) == True{} : Bool},
  exact: {Nat.mul(1n+columns, rows) == 0n : Nat}) -> Empty:
  match rows:
    case 0n: A.false_true(fits)
    case 1n: A.false_true(fits)
    case 2n+r: nonzero_zero(1n+Nat.add(r, Nat.mul(columns, rows)), exact)

def last_cell(+rows: Nat, +hole: Nat, +scan: Prefix.Scan,
  fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}, live: Laws.unread(rows, hole, 0n, scan)) ->
  Leaf(rows, hole, scan):
  match scan:
    case Prefix.Boundary{Prefix.Suffix{0n, _, _, _}}:
      PrefixLaws.codec_cap_prefix_terminal_exact(Prefix.Cursor{rows, hole, scan}, {==})
    case Prefix.Boundary{Prefix.Suffix{1n+c, _, _, _}}:
      Empty.absurd(Leaf(rows, hole, scan), positive_width(rows, hole, c, fits, live))
    case Prefix.OpenOrdinary{0n, _}: Empty.absurd(Leaf(rows, hole, scan), live)
    case Prefix.OpenOrdinary{1n+r, suffix}:
      Empty.absurd(Leaf(rows, hole, scan), nonzero_zero(Nat.add(r, Laws.suffix_cells(rows, suffix)), live))
    case Prefix.FilledOrdinary{0n, _}: Empty.absurd(Leaf(rows, hole, scan), live)
    case Prefix.FilledOrdinary{1n+r, suffix}:
      Empty.absurd(Leaf(rows, hole, scan), nonzero_zero(Nat.add(r, Laws.suffix_cells(rows, suffix)), live))
    case Prefix.Cap{Gap.Above{a}, suffix}:
      Empty.absurd(Leaf(rows, hole, scan), nonzero_zero(Nat.add(Nat.add(a, hole), Laws.suffix_cells(rows, suffix)), live))
    case Prefix.Cap{Gap.Solid{0n}, _}: Empty.absurd(Leaf(rows, hole, scan), live)
    case Prefix.Cap{Gap.Solid{1n+r}, suffix}:
      Empty.absurd(Leaf(rows, hole, scan), nonzero_zero(Nat.add(r, Laws.suffix_cells(rows, suffix)), live))
    case Prefix.Cap{Gap.Gapped{0n, _}, _}: Empty.absurd(Leaf(rows, hole, scan), live)
    case Prefix.Cap{Gap.Gapped{1n+r, _}, suffix}:
      Empty.absurd(Leaf(rows, hole, scan), nonzero_zero(Nat.add(r, Laws.suffix_cells(rows, suffix)), live))
    case Prefix.Cap{Gap.CapDead{}, _}: Empty.absurd(Leaf(rows, hole, scan), live)
    case Prefix.Dead{}: {==}

def partition_cell(+rows: Nat, +hole: Nat, +n: Nat, +scan: Prefix.Scan,
  fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}, live: Laws.unread(rows, hole, 1n+n, scan)) ->
  PrefixLaws.Partition(rows, hole, scan):
  match scan:
    case Prefix.Boundary{Prefix.Suffix{0n, _, _, _}}:
      Empty.absurd(PrefixLaws.Partition(rows, hole, scan),
        nonzero_zero(n, Equal.sym(Nat, 0n, 1n+n, live)))
    case Prefix.Boundary{Prefix.Suffix{1n+c, roles, odd, need_empty}}:
      PrefixLaws.codec_cap_prefix_boundary_partition(rows, hole, fits, c, roles, odd, need_empty)
    case Prefix.OpenOrdinary{0n, _}: Empty.absurd(PrefixLaws.Partition(rows, hole, scan), live)
    case Prefix.OpenOrdinary{1n+r, suffix}: PrefixLaws.codec_cap_prefix_ordinary_partition(rows, hole, r, suffix)
    case Prefix.FilledOrdinary{0n, _}: Empty.absurd(PrefixLaws.Partition(rows, hole, scan), live)
    case Prefix.FilledOrdinary{1n+r, suffix}: PrefixLaws.codec_cap_prefix_filled_partition(rows, hole, r, suffix)
    case Prefix.Cap{Gap.Above{a}, suffix}: PrefixLaws.codec_cap_prefix_cap_partition(rows, hole, Gap.Above{a}, suffix, {==})
    case Prefix.Cap{Gap.Solid{0n}, _}: Empty.absurd(PrefixLaws.Partition(rows, hole, scan), live)
    case Prefix.Cap{Gap.Solid{1n+r}, suffix}: PrefixLaws.codec_cap_prefix_cap_partition(rows, hole, Gap.Solid{1n+r}, suffix, {==})
    case Prefix.Cap{Gap.Gapped{0n, _}, _}: Empty.absurd(PrefixLaws.Partition(rows, hole, scan), live)
    case Prefix.Cap{Gap.Gapped{1n+r, found}, suffix}:
      PrefixLaws.codec_cap_prefix_cap_partition(rows, hole, Gap.Gapped{1n+r, found}, suffix, {==})
    case Prefix.Cap{Gap.CapDead{}, _}: Empty.absurd(PrefixLaws.Partition(rows, hole, scan), live)
    case Prefix.Dead{}: {==}

def Laws.codec_cap_prefix_count_exact(rows, hole, n, scan, fits, live):
  match n:
    case 0n: last_cell(rows, hole, scan, fits, live)
    case 1n+k:
      +z = Prefix.scan_step(rows, hole, scan, False{})
      +o = Prefix.scan_step(rows, hole, scan, True{})
      +zm = Prefix.scan_mass(hole, z)
      +om = Prefix.scan_mass(hole, o)
      +zc = Codec.count(k, Laws.tree(k, Prefix.Cursor{rows, hole, z}))
      +oc = Codec.count(k, Laws.tree(k, Prefix.Cursor{rows, hole, o}))
      Equal.trans(Nat, Prefix.scan_mass(hole, scan), Nat.add(zm, om), Nat.add(zc, oc),
        partition_cell(rows, hole, k, scan, fits, live),
        Query.sum_exact(zm, om, zc, oc,
          Laws.codec_cap_prefix_count_exact(rows, hole, k, z, fits,
            Laws.codec_cap_prefix_unread_step(rows, hole, fits, k, scan, live, False{})),
          Laws.codec_cap_prefix_count_exact(rows, hole, k, o, fits,
            Laws.codec_cap_prefix_unread_step(rows, hole, fits, k, scan, live, True{}))))

def checked_prefix(+rows: Nat, +hole: Nat, +p: Nat, +n: Nat, +scan: Prefix.Scan, word: Word(p),
  +fits: {Nat.is_le(2n+hole, rows) == True{} : Bool},
  live: Laws.unread(rows, hole, Nat.add(p, n), scan)) ->
  Laws.unread(rows, hole, n, Laws.read_prefix(p, rows, hole, scan, word)):
  match p word:
    case 0n WNil{}: live
    case 1n+k WCon{+bit, tail}:
      checked_prefix(rows, hole, k, n, Prefix.scan_step(rows, hole, scan, bit), tail, fits,
        Laws.codec_cap_prefix_unread_step(rows, hole, fits, Nat.add(k, n), scan, live, bit))

def start_scan_agrees(+rows: Nat, +hole: Nat, +columns: Nat, +n: Nat,
  fits: Bool, width: {Nat.mul(columns, rows) == n : Nat}) ->
  Laws.unread(rows, hole, n, Laws.scan_of(Prefix.start_if(rows, hole, columns, fits))):
  match fits:
    case False{}: Unit{}
    case True{}: width

def Laws.codec_cap_prefix_root_prefix_count_exact(rows, hole, columns, p, n, word, fits, width):
  +initial = Laws.initial_scan(rows, hole, columns)
  +after = Laws.read_prefix(p, rows, hole, initial, word)
  +live = start_scan_agrees(rows, hole, columns, Nat.add(p, n), Nat.is_le(2n+hole, rows), width)
  Laws.codec_cap_prefix_count_exact(rows, hole, n, after, fits,
    checked_prefix(rows, hole, p, n, initial, word, fits, live))
