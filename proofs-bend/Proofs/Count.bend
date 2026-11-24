import Base
import ./Bits.bend as Bits
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./Collapse.bend as Collapse

def count_pad(+n: Nat, +word: Word(n)) ->
  {C.count(1n+n, Word.shr.pad(n, word)) == C.count(n, word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}: count_pad(p, tail)
        case WCon{True{}, tail}:
          Equal.cong(Nat, Nat, value => 1n+value,
            C.count(1n+p, Word.shr.pad(p, tail)), C.count(p, tail), count_pad(p, tail))

def filter_count(+n: Nat, +word: Word(n), +mask: Word(n)) ->
  {Nat.add(C.count(n, C.filter(n, word, mask)), C.count(n, Word.and(n, word, mask))) == C.count(n, word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word mask:
        case WCon{False{}, tail} WCon{False{}, rest}:
          filter_count(p, tail, rest)
        case WCon{True{}, +tail} WCon{False{}, +rest}:
          Equal.cong(Nat, Nat, value => 1n+value,
            Nat.add(C.count(p, C.filter(p, tail, rest)), C.count(p, Word.and(p, tail, rest))),
            C.count(p, tail), filter_count(p, tail, rest))
        case WCon{False{}, +tail} WCon{True{}, +rest}:
          +kept = C.filter(p, tail, rest)
          %Equal.sym(Nat, C.count(1n+p, Word.shr.pad(p, kept)), C.count(p, kept), count_pad(p, kept)) :
            {Nat.add(_, C.count(p, Word.and(p, tail, rest))) == C.count(p, tail) : Nat}
          filter_count(p, tail, rest)
        case WCon{True{}, +tail} WCon{True{}, +rest}:
          +kept = C.filter(p, tail, rest)
          +removed = C.count(p, Word.and(p, tail, rest))
          %Equal.sym(Nat, C.count(1n+p, Word.shr.pad(p, kept)), C.count(p, kept), count_pad(p, kept)) :
            {Nat.add(_, 1n+removed) == 1n+C.count(p, tail) : Nat}
          %Equal.sym(Nat, Nat.add(C.count(p, kept), 1n+removed),
            1n+Nat.add(C.count(p, kept), removed), A.add_succ(C.count(p, kept), removed)) :
            {_ == 1n+C.count(p, tail) : Nat}
          Equal.cong(Nat, Nat, value => 1n+value, Nat.add(C.count(p, kept), removed),
            C.count(p, tail), filter_count(p, tail, rest))

def filter_column_count(+column: U32, +mask: U32) ->
  {Nat.add(C.column_count(C.filter_column(column, mask)),
    C.column_count(U32.and(column, mask))) == C.column_count(column) : Nat}:
  match column mask:
    case U32{word} U32{rows}:
      filter_count(32n, word, rows)

def erase_count(+n: Nat, +word: Word(n), +row: Nat) ->
  {Nat.add(C.count(n, C.erase(n, word, row)), C.weight(C.bit(n, word, row))) == C.count(n, word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word row:
        case WCon{False{}, tail} 0n:
          %Equal.sym(Nat, C.count(1n+p, Word.shr.pad(p, tail)), C.count(p, tail), count_pad(p, tail)) :
            {Nat.add(_, 0n) == C.count(p, tail) : Nat}
          A.add_zero(C.count(p, tail))
        case WCon{True{}, tail} 0n:
          %Equal.sym(Nat, C.count(1n+p, Word.shr.pad(p, tail)), C.count(p, tail), count_pad(p, tail)) :
            {Nat.add(_, 1n) == 1n+C.count(p, tail) : Nat}
          %Equal.sym(Nat, Nat.add(C.count(p, tail), 1n), 1n+Nat.add(C.count(p, tail), 0n), A.add_succ(C.count(p, tail), 0n)) :
            {_ == 1n+C.count(p, tail) : Nat}
          Equal.cong(Nat, Nat, value => 1n+value,
            Nat.add(C.count(p, tail), 0n), C.count(p, tail), A.add_zero(C.count(p, tail)))
        case WCon{False{}, tail} 1n+r: erase_count(p, tail, r)
        case WCon{True{}, tail} 1n+r:
          Equal.cong(Nat, Nat, value => 1n+value,
            Nat.add(C.count(p, C.erase(p, tail, r)), C.weight(C.bit(p, tail, r))),
            C.count(p, tail), erase_count(p, tail, r))

def column_count(+column: U32, +row: Nat) ->
  {Nat.add(C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1))), C.weight(C.cell(column, row))) == C.column_count(column) : Nat}:
  match column:
    case U32{+word}:
      %Equal.sym(U32, G.collapse_col(U32{word}, U32.sub(U32.shln(1, row), 1)), C.erase_column(U32{word}, row), Collapse.column_exact(U32{word}, row)) :
        {Nat.add(C.column_count(_), C.weight(C.cell(U32{word}, row))) == C.column_count(U32{word}) : Nat}
      erase_count(32n, word, row)


def column_full(+column: U32, +row: Nat, full: {C.cell(column, row) == True{} : Bool}) ->
  {Nat.add(C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1))), 1n) == C.column_count(column) : Nat}:
  %full :
    {Nat.add(C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1))), C.weight(_)) == C.column_count(column) : Nat}
  column_count(column, row)

def column_full_succ(+column: U32, +row: Nat, full: {C.cell(column, row) == True{} : Bool}) ->
  {1n+C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1))) == C.column_count(column) : Nat}:
  Equal.trans(Nat, 1n+C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1))),
    Nat.add(C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1))), 1n), C.column_count(column),
    A.add_comm(1n, C.column_count(G.collapse_col(column, U32.sub(U32.shln(1, row), 1)))), column_full(column, row, full))

def size(values: +List<Nat>) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{head, tail}: 1n+size(tail)

def sum(values: +List<Nat>) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{head, tail}: Nat.add(head, sum(tail))

def incremented_sum(values: +List<Nat>) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{head, tail}: Nat.add(1n+head, incremented_sum(tail))

def incremented_sum_exact(+values: +List<Nat>) ->
  {incremented_sum(values) == Nat.add(size(values), sum(values)) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.trans(Nat, 1n+Nat.add(head, incremented_sum(tail)),
        1n+Nat.add(head, Nat.add(size(tail), sum(tail))),
        1n+Nat.add(size(tail), Nat.add(head, sum(tail))),
        Equal.cong(Nat, Nat, value => 1n+Nat.add(head, value), incremented_sum(tail),
          Nat.add(size(tail), sum(tail)), incremented_sum_exact(tail)),
        Equal.cong(Nat, Nat, value => 1n+value, Nat.add(head, Nat.add(size(tail), sum(tail))),
          Nat.add(size(tail), Nat.add(head, sum(tail))), A.add_swap(head, size(tail), sum(tail))))

def sum_plus_count(+values: +List<Nat>) ->
  {Nat.add(sum(values), size(values)) == incremented_sum(values) : Nat}:
  Equal.trans(Nat, Nat.add(sum(values), size(values)), Nat.add(size(values), sum(values)), incremented_sum(values),
    A.add_comm(sum(values), size(values)),
    Equal.sym(Nat, incremented_sum(values), Nat.add(size(values), sum(values)), incremented_sum_exact(values)))

def AllTrue(a: Bool, b: Bool, c: Bool, d: Bool, e: Bool, f: Bool, g: Bool, h: Bool, i: Bool, j: Bool) -> Type:
  {a == True{} : Bool} & {b == True{} : Bool} & {c == True{} : Bool} & {d == True{} : Bool} & {e == True{} : Bool} & {f == True{} : Bool} & {g == True{} : Bool} & {h == True{} : Bool} & {i == True{} : Bool} & {j == True{} : Bool}

def all_true(+a: Bool, +b: Bool, +c: Bool, +d: Bool, +e: Bool, +f: Bool, +g: Bool, +h: Bool, +i: Bool, +j: Bool, full: {Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(Bool.and(a, b), c), d), e), f), g), h), i), j) == True{} : Bool}) -> AllTrue(a, b, c, d, e, f, g, h, i, j):
  match a b c d e f g h i j:
    case False{} b c d e f g h i j:
      Empty.absurd(AllTrue(False{}, b, c, d, e, f, g, h, i, j), A.false_true(full))
    case True{} False{} c d e f g h i j:
      Empty.absurd(AllTrue(True{}, False{}, c, d, e, f, g, h, i, j), A.false_true(full))
    case True{} True{} False{} d e f g h i j:
      Empty.absurd(AllTrue(True{}, True{}, False{}, d, e, f, g, h, i, j), A.false_true(full))
    case True{} True{} True{} False{} e f g h i j:
      Empty.absurd(AllTrue(True{}, True{}, True{}, False{}, e, f, g, h, i, j), A.false_true(full))
    case True{} True{} True{} True{} False{} f g h i j:
      Empty.absurd(AllTrue(True{}, True{}, True{}, True{}, False{}, f, g, h, i, j), A.false_true(full))
    case True{} True{} True{} True{} True{} False{} g h i j:
      Empty.absurd(AllTrue(True{}, True{}, True{}, True{}, True{}, False{}, g, h, i, j), A.false_true(full))
    case True{} True{} True{} True{} True{} True{} False{} h i j:
      Empty.absurd(AllTrue(True{}, True{}, True{}, True{}, True{}, True{}, False{}, h, i, j), A.false_true(full))
    case True{} True{} True{} True{} True{} True{} True{} False{} i j:
      Empty.absurd(AllTrue(True{}, True{}, True{}, True{}, True{}, True{}, True{}, False{}, i, j), A.false_true(full))
    case True{} True{} True{} True{} True{} True{} True{} True{} False{} j:
      Empty.absurd(AllTrue(True{}, True{}, True{}, True{}, True{}, True{}, True{}, True{}, False{}, j), A.false_true(full))
    case True{} True{} True{} True{} True{} True{} True{} True{} True{} False{}:
      Empty.absurd(AllTrue(True{}, True{}, True{}, True{}, True{}, True{}, True{}, True{}, True{}, False{}), A.false_true(full))
    case True{} True{} True{} True{} True{} True{} True{} True{} True{} True{}: ({==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==}, {==})

def FullBits(board: G.Board, +row: Nat) -> Type:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  AllTrue(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row), C.cell(e, row), C.cell(f, row), C.cell(g, row), C.cell(h, row), C.cell(i, row), C.cell(j, row))

def board_from_bits(+board: G.Board, +row: Nat, bits: FullBits(board, row)) ->
  {Nat.add(C.total(G.collapse(board, U32.sub(U32.shln(1, row), 1))), 10n) == C.total(board) : Nat}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      match bits:
        case (pa, pb, pc, pd, pe, pf, pg, ph, pi, pj):
          %column_full_succ(a, row, pa) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(_, Nat.add(C.column_count(b), Nat.add(C.column_count(c), Nat.add(C.column_count(d), Nat.add(C.column_count(e), Nat.add(C.column_count(f), Nat.add(C.column_count(g), Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(b, row, pb) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(c), Nat.add(C.column_count(d), Nat.add(C.column_count(e), Nat.add(C.column_count(f), Nat.add(C.column_count(g), Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(c, row, pc) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(d), Nat.add(C.column_count(e), Nat.add(C.column_count(f), Nat.add(C.column_count(g), Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(d, row, pd) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(e), Nat.add(C.column_count(f), Nat.add(C.column_count(g), Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(e, row, pe) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(f), Nat.add(C.column_count(g), Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(f, row, pf) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(e, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(g), Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(g, row, pg) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(e, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(f, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(h), Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(h, row, ph) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(e, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(f, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(g, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(i), Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(i, row, pi) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(e, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(f, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(g, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(h, U32.sub(U32.shln(1, row), 1))), Nat.add(_, Nat.add(C.column_count(j), 0n)))))))))) : Nat}
          %column_full_succ(j, row, pj) :
            {Nat.add(C.total(G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1))), 10n) == Nat.add(1n+C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(e, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(f, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(g, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(h, U32.sub(U32.shln(1, row), 1))), Nat.add(1n+C.column_count(G.collapse_col(i, U32.sub(U32.shln(1, row), 1))), Nat.add(_, 0n)))))))))) : Nat}
          sum_plus_count([C.column_count(G.collapse_col(a, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(b, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(c, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(d, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(e, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(f, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(g, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(h, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(i, U32.sub(U32.shln(1, row), 1))), C.column_count(G.collapse_col(j, U32.sub(U32.shln(1, row), 1)))])

def board_full(+board: G.Board, +row: Nat, full: {C.full_at(board, row) == True{} : Bool}) ->
  {Nat.add(C.total(G.collapse(board, U32.sub(U32.shln(1, row), 1))), 10n) == C.total(board) : Nat}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      board_from_bits(G.Board{a, b, c, d, e, f, g, h, i, j}, row, all_true(C.cell(a, row), C.cell(b, row), C.cell(c, row), C.cell(d, row), C.cell(e, row), C.cell(f, row), C.cell(g, row), C.cell(h, row), C.cell(i, row), C.cell(j, row), full))

# Selecting bits cannot exceed the number of bits in the selector.
def and_le(+n: Nat, +word: Word(n), +mask: Word(n)) ->
  {Nat.is_le(C.count(n, Word.and(n, word, mask)), C.count(n, mask)) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word mask:
        case WCon{False{}, tail} WCon{False{}, rest}: and_le(p, tail, rest)
        case WCon{True{}, tail} WCon{False{}, rest}: and_le(p, tail, rest)
        case WCon{False{}, +tail} WCon{True{}, +rest}:
          A.le_step(C.count(p, Word.and(p, tail, rest)), C.count(p, rest), and_le(p, tail, rest))
        case WCon{True{}, tail} WCon{True{}, rest}: and_le(p, tail, rest)

def nonzero_count(+n: Nat, +word: Word(n), present: {Bits.nonzero(n, word) == True{} : Bool}) ->
  {Nat.is_le(1n, C.count(n, word)) == True{} : Bool}:
  match n:
    case 0n: Empty.absurd({False{} == True{} : Bool}, A.false_true(present))
    case 1n+p:
      match word:
        case WCon{False{}, tail}: nonzero_count(p, tail, present)
        case WCon{True{}, tail}: A.zero_le(C.count(p, tail))

# A mask and its complement partition the occupied bits of any word.
def partition(+n: Nat, +word: Word(n), +mask: Word(n)) ->
  {Nat.add(C.count(n, Word.and(n, word, mask)), C.count(n, Word.and(n, word, Word.not(n, mask)))) == C.count(n, word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word mask:
        case WCon{False{}, tail} WCon{False{}, rest}: partition(p, tail, rest)
        case WCon{False{}, tail} WCon{True{}, rest}: partition(p, tail, rest)
        case WCon{True{}, +tail} WCon{False{}, +rest}:
          %Equal.sym(Nat,
            Nat.add(C.count(p, Word.and(p, tail, rest)), 1n+C.count(p, Word.and(p, tail, Word.not(p, rest)))),
            1n+Nat.add(C.count(p, Word.and(p, tail, rest)), C.count(p, Word.and(p, tail, Word.not(p, rest)))),
            A.add_succ(C.count(p, Word.and(p, tail, rest)), C.count(p, Word.and(p, tail, Word.not(p, rest))))) :
            {_ == 1n+C.count(p, tail) : Nat}
          Equal.cong(Nat, Nat, value => 1n+value,
            Nat.add(C.count(p, Word.and(p, tail, rest)), C.count(p, Word.and(p, tail, Word.not(p, rest)))),
            C.count(p, tail), partition(p, tail, rest))
        case WCon{True{}, +tail} WCon{True{}, +rest}:
          Equal.cong(Nat, Nat, value => 1n+value,
            Nat.add(C.count(p, Word.and(p, tail, rest)), C.count(p, Word.and(p, tail, Word.not(p, rest)))),
            C.count(p, tail), partition(p, tail, rest))

def and_single_bound(+n: Nat, +word: Word(n), +mask: Word(n), single: {C.count(n, mask) == 1n : Nat}) ->
  {Nat.is_le(C.count(n, Word.and(n, word, mask)), 1n) == True{} : Bool}:
  %single : {Nat.is_le(C.count(n, Word.and(n, word, mask)), _) == True{} : Bool}
  and_le(n, word, mask)

# Removing a present singleton clears exactly one bit, at any word width.
def remove_single(+n: Nat, +word: Word(n), +mask: Word(n), single: {C.count(n, mask) == 1n : Nat},
  present: {Bits.nonzero(n, Word.and(n, word, mask)) == True{} : Bool}) ->
  {1n+C.count(n, Word.and(n, word, Word.not(n, mask))) == C.count(n, word) : Nat}:
  %A.le_antisymm(C.count(n, Word.and(n, word, mask)), 1n,
    and_single_bound(n, word, mask, single), nonzero_count(n, Word.and(n, word, mask), present)) :
    {Nat.add(_, C.count(n, Word.and(n, word, Word.not(n, mask)))) == C.count(n, word) : Nat}
  partition(n, word, mask)

def remove_single_column(+word: U32, +mask: U32, single: {C.column_count(mask) == 1n : Nat},
  present: {U32.is_ne(U32.and(word, mask), 0) == True{} : Bool}) ->
  {1n+C.column_count(U32.and(word, U32.not(mask))) == C.column_count(word) : Nat}:
  match word mask:
    case U32{+bits} U32{+selected}:
      remove_single(32n, bits, selected, single,
        Equal.trans(Bool, Bits.nonzero(32n, Word.and(32n, bits, selected)),
          U32.is_ne(U32{Word.and(32n, bits, selected)}, 0), True{},
          Equal.sym(Bool, U32.is_ne(U32{Word.and(32n, bits, selected)}, 0),
            Bits.nonzero(32n, Word.and(32n, bits, selected)), Bits.u32_nonzero(Word.and(32n, bits, selected))), present))
