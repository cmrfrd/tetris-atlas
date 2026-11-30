import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./Arithmetic.bend as A
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub
import ./CodecWideRoute.bend as RouteProofs
import ./CodecWideRouteLaws.bend as Route
import ./CodecWideSelectLaws.bend as Laws

def weight_at(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat,
  +n: Nat, +cursor: Sweep.Cursor, +table: Codec.Table<n>, ready: Laws.Ready(~weight, base, fuel, n, cursor, table)) ->
  Laws.Weight(base, fuel, weight(n, cursor), Codec.count(n, table)):
  match n table:
    case 0n Codec.Table{_, _}:
      (bound, _) = ready
      bound
    case 1n+k Codec.Table{_, Codec.Fork{_, _}}:
      (bound, _) = ready
      bound

def positive_leaf(+accept: Bool, +value: Nat, positive: {Nat.is_le(1n, value) == True{} : Bool}) ->
  {None{} == Codec.leaf_select(accept, value) : Maybe<&2, Word(0n)>}:
  match accept value:
    case False{} _: {==}
    case True{} 0n: Empty.absurd({None{} == Codec.leaf_select(True{}, 0n) : Maybe<&2, Word(0n)>}, A.false_true(positive))
    case True{} 1n+k: {==}

def leaf(+quota: Nat, +fuel: Nat, +accept: Bool, +id: Digits.Number, id_ok: Sub.Valid(1n+quota, fuel, id)) ->
  {Wide.leaf_select(Bool.and(Digits.is_zero(id), accept)) == Codec.leaf_select(accept, Values.value(1n+quota, id)) : Maybe<&2, Word(0n)>}:
  match accept id:
    case False{} Digits.NumberZero{}: {==}
    case True{} Digits.NumberZero{}: {==}
    case valid Digits.NumberDigit{+low, +high}:
      +n = Values.value(1n+quota, Digits.NumberDigit{low, high})
      positive_leaf(valid, n, DigitProofs.digits_positive(quota, fuel, low, high, id_ok))

def choose(~weight: Nat -> Sweep.Cursor -> Digits.Number, +quota: Nat, +fuel: Nat, +n: Nat,
  +zero: Sweep.Cursor, +one: Sweep.Cursor, +z_table: Codec.Table<n>, +o_table: Codec.Table<n>, +id: Digits.Number,
  id_ok: Sub.Valid(1n+quota, fuel, id),
  left_ok: Laws.Weight(1n+quota, fuel, weight(n, zero), Codec.count(n, z_table)),
  zero_exact: @+index: Digits.Number -> Sub.Valid(1n+quota, fuel, index) ->
    {Wide.select_at(~weight, 1n+quota, n, zero, index) == Codec.select(n, z_table, Values.value(1n+quota, index)) : Maybe<&2, Word(n)>},
  one_exact: @+index: Digits.Number -> Sub.Valid(1n+quota, fuel, index) ->
    {Wide.select_at(~weight, 1n+quota, n, one, index) == Codec.select(n, o_table, Values.value(1n+quota, index)) : Maybe<&2, Word(n)>}) ->
  {Wide.choose_at(n, 1n+quota, id, weight(n, zero),
      i => Wide.select_at(~weight, 1n+quota, n, zero, i), i => Wide.select_at(~weight, 1n+quota, n, one, i)) ==
    Codec.select(1n+n, Codec.fork(n, z_table, o_table), Values.value(1n+quota, id)) : Maybe<&2, Word(1n+n)>}:
  (exact, valid) = left_ok
  +i = Values.value(1n+quota, id)
  %exact : {Wide.choose_at(n, 1n+quota, id, weight(n, zero),
      j => Wide.select_at(~weight, 1n+quota, n, zero, j), j => Wide.select_at(~weight, 1n+quota, n, one, j)) ==
    Codec.select_branch(n, Codec.route(_, i), j => Codec.select(n, z_table, j), j => Codec.select(n, o_table, j)) : Maybe<&2, Word(1n+n)>}
  Route.codec_wide_select_branch_exact(n, quota, fuel, id, weight(n, zero), id_ok, valid,
    j => Wide.select_at(~weight, 1n+quota, n, zero, j), j => Wide.select_at(~weight, 1n+quota, n, one, j),
    j => Codec.select(n, z_table, j), j => Codec.select(n, o_table, j), zero_exact, one_exact)

def Laws.codec_wide_select_exact(weight, quota, fuel, n, cursor, table, id, ready, id_ok):
  match n table:
    case 0n Codec.Table{_, +accept}:
      (_, agrees) = ready
      %Equal.sym(Bool, Sweep.accepts(cursor), accept, agrees) :
        {Wide.leaf_select(Bool.and(Digits.is_zero(id), _)) == Codec.leaf_select(accept, Values.value(1n+quota, id)) : Maybe<&2, Word(0n)>}
      leaf(quota, fuel, accept, id, id_ok)
    case 1n++k Codec.Table{_, Codec.Fork{+z_table, +o_table}}:
      (_, +z_ready, o_ready) = ready
      +zero = Sweep.step(k, cursor, False{})
      +one = Sweep.step(k, cursor, True{})
      choose(~weight, quota, fuel, k, zero, one, z_table, o_table, id, id_ok, weight_at(~weight, 1n+quota, fuel, k, zero, z_table, z_ready),
        +i => ok => Laws.codec_wide_select_exact(~weight, quota, fuel, k, zero, z_table, i, z_ready, ok),
        +i => ok => Laws.codec_wide_select_exact(~weight, quota, fuel, k, one, o_table, i, o_ready, ok))
