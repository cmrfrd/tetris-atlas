import Base
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A

def four_lanes(+a: Bool, +b: Bool, +c: Bool, +d: Bool) ->
  {C.row_at_most_one_run([a, b, c, d]) == C.contiguous_row4(a, b, c, d) : Bool}:
  match a b c d:
    case False{} False{} False{} False{}: {==}
    case False{} False{} False{} True{}: {==}
    case False{} False{} True{} False{}: {==}
    case False{} False{} True{} True{}: {==}
    case False{} True{} False{} False{}: {==}
    case False{} True{} False{} True{}: {==}
    case False{} True{} True{} False{}: {==}
    case False{} True{} True{} True{}: {==}
    case True{} False{} False{} False{}: {==}
    case True{} False{} False{} True{}: {==}
    case True{} False{} True{} False{}: {==}
    case True{} False{} True{} True{}: {==}
    case True{} True{} False{} False{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}: {==}

def all_false_append_false(+bits: +List<Bool>) ->
  {C.row_all_false(C.bool_append(bits, [False{}])) == C.row_all_false(bits) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      match head:
        case False{}: all_false_append_false(tail)
        case True{}: {==}

def run_suffix_append_false(+bits: +List<Bool>) ->
  {C.row_run_suffix(C.bool_append(bits, [False{}])) == C.row_run_suffix(bits) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      match head:
        case True{}: run_suffix_append_false(tail)
        case False{}: all_false_append_false(tail)

def one_run_append_false(+bits: +List<Bool>) ->
  {C.row_at_most_one_run(C.bool_append(bits, [False{}])) == C.row_at_most_one_run(bits) : Bool}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      match head:
        case False{}: one_run_append_false(tail)
        case True{}: run_suffix_append_false(tail)

def bool_append_assoc(+left: +List<Bool>, +middle: +List<Bool>, +right: +List<Bool>) ->
  {C.bool_append(C.bool_append(left, middle), right) ==
   C.bool_append(left, C.bool_append(middle, right)) : +List<Bool>}:
  match left:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.cong(+List<Bool>, +List<Bool>, rest => Con{head, rest},
        C.bool_append(C.bool_append(tail, middle), right),
        C.bool_append(tail, C.bool_append(middle, right)),
        bool_append_assoc(tail, middle, right))

def bool_append_nil(+bits: +List<Bool>) -> {C.bool_append(bits, []) == bits : +List<Bool>}:
  match bits:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.cong(+List<Bool>, +List<Bool>, rest => Con{head, rest},
        C.bool_append(tail, []), tail, bool_append_nil(tail))

def false_cons_zeros(+count: Nat) ->
  {C.bool_append([False{}], C.bool_zeros(count)) == C.bool_zeros(1n+count) : +List<Bool>}:
  {==}

def one_run_zero_prefix(+bits: +List<Bool>, +count: Nat) ->
  {C.row_at_most_one_run(C.row_zero_prefix(count, bits)) == C.row_at_most_one_run(bits) : Bool}:
  match count:
    case 0n: {==}
    case 1n+p: one_run_zero_prefix(bits, p)

def one_run_zero_suffix(+count: Nat, +bits: +List<Bool>) ->
  {C.row_at_most_one_run(C.row_zero_suffix(count, bits)) == C.row_at_most_one_run(bits) : Bool}:
  match count:
    case 0n:
      Equal.cong(+List<Bool>, Bool, row => C.row_at_most_one_run(row),
        C.bool_append(bits, []), bits, bool_append_nil(bits))
    case 1n+p:
      +assoc = bool_append_assoc(bits, [False{}], C.bool_zeros(p))
      +singleton = false_cons_zeros(p)
      +append_form = Equal.trans(+List<Bool>,
        C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p)),
        C.bool_append(bits, C.bool_append([False{}], C.bool_zeros(p))),
        C.row_zero_suffix(1n+p, bits),
        assoc,
        Equal.cong(+List<Bool>, +List<Bool>, suffix => C.bool_append(bits, suffix),
          C.bool_append([False{}], C.bool_zeros(p)), C.bool_zeros(1n+p), singleton))
      +append_run = Equal.cong(+List<Bool>, Bool, row => C.row_at_most_one_run(row),
        C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p)),
        C.row_zero_suffix(1n+p, bits), append_form)
      Equal.trans(Bool,
        C.row_at_most_one_run(C.row_zero_suffix(1n+p, bits)),
        C.row_at_most_one_run(C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p))),
        C.row_at_most_one_run(bits),
        Equal.sym(Bool,
          C.row_at_most_one_run(C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p))),
          C.row_at_most_one_run(C.row_zero_suffix(1n+p, bits)), append_run),
        Equal.trans(Bool,
          C.row_at_most_one_run(C.bool_append(C.bool_append(bits, [False{}]), C.bool_zeros(p))),
          C.row_at_most_one_run(C.bool_append(bits, [False{}])),
          C.row_at_most_one_run(bits),
          one_run_zero_suffix(p, C.bool_append(bits, [False{}])),
          one_run_append_false(bits)))

def all_false_take(+count: Nat, +bits: +List<Bool>,
  no_true: {C.row_all_false(bits) == True{} : Bool}) ->
  {C.row_all_false(C.row_take(count, bits)) == True{} : Bool}:
  match count bits:
    case 0n _: {==}
    case 1n+p Nil{}: {==}
    case 1n+p Con{False{}, tail}: all_false_take(p, tail, no_true)
    case 1n+p Con{True{}, tail}:
      Empty.absurd({C.row_all_false(C.row_take(1n+p, Con{True{}, tail})) == True{} : Bool},
        A.false_true(no_true))

def run_suffix_take(+count: Nat, +bits: +List<Bool>,
  run: {C.row_run_suffix(bits) == True{} : Bool}) ->
  {C.row_run_suffix(C.row_take(count, bits)) == True{} : Bool}:
  match count bits:
    case 0n _: {==}
    case 1n+p Nil{}: {==}
    case 1n+p Con{True{}, tail}: run_suffix_take(p, tail, run)
    case 1n+p Con{False{}, tail}: all_false_take(p, tail, run)

def one_run_take(+count: Nat, +bits: +List<Bool>,
  run: {C.row_at_most_one_run(bits) == True{} : Bool}) ->
  {C.row_at_most_one_run(C.row_take(count, bits)) == True{} : Bool}:
  match count bits:
    case 0n _: {==}
    case 1n+p Nil{}: {==}
    case 1n+p Con{False{}, tail}: one_run_take(p, tail, run)
    case 1n+p Con{True{}, tail}: run_suffix_take(p, tail, run)
