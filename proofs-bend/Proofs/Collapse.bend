import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C

def select(n: Nat, mask: Word(n), a: Word(n), b: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match mask a b:
        case WCon{m, mt} WCon{ah, at} WCon{bh, bt}:
          WCon{Bool.pick(Bool, m, ah, bh), select(p, mt, at, bt)}

def mix(+n: Nat, a: Word(n), b: Word(n), +mask: Word(n)) -> Word(n):
  Word.or(n, Word.and(n, a, mask), Word.and(n, b, Word.not(n, mask)))

def bool_select(+m: Bool, +a: Bool, +b: Bool) ->
  {Bool.or(Bool.and(a, m), Bool.and(b, Bool.not(m))) == Bool.pick(Bool, m, a, b) : Bool}:
  match m a b:
    case False{} False{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def mix_select(+n: Nat, +a: Word(n), +b: Word(n), +mask: Word(n)) ->
  {mix(n, a, b, mask) == select(n, mask, a, b) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b mask:
        case WCon{ah, at} WCon{bh, bt} WCon{mh, mt}:
          %Equal.sym(Bool, Bool.or(Bool.and(ah, mh), Bool.and(bh, Bool.not(mh))),
            Bool.pick(Bool, mh, ah, bh), bool_select(mh, ah, bh)) :
            {WCon{_, mix(p, at, bt, mt)} == WCon{Bool.pick(Bool, mh, ah, bh), select(p, mt, at, bt)} : Word(1n+p)}
          %Equal.sym(Word(p), mix(p, at, bt, mt), select(p, mt, at, bt), mix_select(p, at, bt, mt)) :
            {WCon{Bool.pick(Bool, mh, ah, bh), _} ==
              WCon{Bool.pick(Bool, mh, ah, bh), select(p, mt, at, bt)} : Word(1n+p)}
          {==}

def select_zero(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {select(n, Word.zero(n), a, b) == b : Word(n)}:
  match n:
    case 0n:
      match b:
        case WNil{}: {==}
    case 1n+p:
      match a b:
        case WCon{ah, at} WCon{bh, bt}:
          %select_zero(p, at, bt) : {WCon{bh, select(p, Word.zero(p), at, bt)} == WCon{bh, _} : Word(1n+p)}
          {==}

def erase_step(+n: Nat, +head: Bool, +tail: Word(n), +row: Nat,
  ih: {select(n, C.low_mask(n, row), tail, Word.shr(n, tail)) == C.erase(n, tail, row) : Word(n)}) ->
  {select(1n+n, C.low_mask(1n+n, 1n+row), WCon{head, tail}, Word.shr(1n+n, WCon{head, tail})) ==
    C.erase(1n+n, WCon{head, tail}, 1n+row) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match tail:
        case WCon{next, rest}:
          Equal.cong(Word(1n+p), Word(2n+p), value => WCon{head, value},
            select(1n+p, C.low_mask(1n+p, row), WCon{next, rest}, Word.shr(1n+p, WCon{next, rest})),
            C.erase(1n+p, WCon{next, rest}, row), ih)

def erase_select(+n: Nat, +word: Word(n), +row: Nat) ->
  {select(n, C.low_mask(n, row), word, Word.shr(n, word)) == C.erase(n, word, row) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word row:
        case WCon{head, tail} 0n:
          select_zero(1n+p, WCon{head, tail}, Word.shr(1n+p, WCon{head, tail}))
        case WCon{head, tail} 1n+r:
          erase_step(p, head, tail, r, erase_select(p, tail, r))

def word_exact(+n: Nat, +word: Word(n), +row: Nat) ->
  {mix(n, word, Word.shr(n, word), C.low_mask(n, row)) == C.erase(n, word, row) : Word(n)}:
  Equal.trans(Word(n), mix(n, word, Word.shr(n, word), C.low_mask(n, row)),
    select(n, C.low_mask(n, row), word, Word.shr(n, word)), C.erase(n, word, row),
    mix_select(n, word, Word.shr(n, word), C.low_mask(n, row)), erase_select(n, word, row))

def shift_overflow(n: Nat) -> {U32.shln(1, 32n+n) == 0 : U32}:
  match n:
    case 0n: {==}
    case 1n+p:
      %shift_overflow(p) : {U32.shl(U32.shln(1, 32n+p)) == U32.shl(_) : U32}
      {==}

def mask_exact(+row: Nat) -> {U32.sub(U32.shln(1, row), 1) == U32{C.low_mask(32n, row)} : U32}:
  match row:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n: {==}
    case 22n: {==}
    case 23n: {==}
    case 24n: {==}
    case 25n: {==}
    case 26n: {==}
    case 27n: {==}
    case 28n: {==}
    case 29n: {==}
    case 30n: {==}
    case 31n: {==}
    case 32n+p:
      %Equal.sym(U32, U32.shln(1, 32n+p), 0, shift_overflow(p)) :
        {U32.sub(_, 1) == U32{C.low_mask(32n, 32n+p)} : U32}
      {==}

def column_exact(+column: U32, +row: Nat) ->
  {G.collapse_col(column, U32.sub(U32.shln(1, row), 1)) == C.erase_column(column, row) : U32}:
  match column:
    case U32{+word}:
      %Equal.sym(U32, U32.sub(U32.shln(1, row), 1), U32{C.low_mask(32n, row)}, mask_exact(row)) :
        {G.collapse_col(U32{word}, _) == C.erase_column(U32{word}, row) : U32}
      Equal.cong(Word(32n), U32, result => U32{result},
        mix(32n, word, Word.shr(32n, word), C.low_mask(32n, row)), C.erase(32n, word, row), word_exact(32n, word, row))

def board_exact(board: G.Board, +row: Nat) ->
  {G.collapse(board, U32.sub(U32.shln(1, row), 1)) == C.erase_row(board, row) : G.Board}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %column_exact(a, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{_, C.erase_column(b, row), C.erase_column(c, row), C.erase_column(d, row), C.erase_column(e, row), C.erase_column(f, row), C.erase_column(g, row), C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(b, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(c, row), C.erase_column(d, row), C.erase_column(e, row), C.erase_column(f, row), C.erase_column(g, row), C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(c, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(d, row), C.erase_column(e, row), C.erase_column(f, row), C.erase_column(g, row), C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(d, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(e, row), C.erase_column(f, row), C.erase_column(g, row), C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(e, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), G.collapse_col(d, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(f, row), C.erase_column(g, row), C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(f, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), G.collapse_col(d, U32.sub(U32.shln(1, row), 1)), G.collapse_col(e, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(g, row), C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(g, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), G.collapse_col(d, U32.sub(U32.shln(1, row), 1)), G.collapse_col(e, U32.sub(U32.shln(1, row), 1)), G.collapse_col(f, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(h, row), C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(h, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), G.collapse_col(d, U32.sub(U32.shln(1, row), 1)), G.collapse_col(e, U32.sub(U32.shln(1, row), 1)), G.collapse_col(f, U32.sub(U32.shln(1, row), 1)), G.collapse_col(g, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(i, row), C.erase_column(j, row)} : G.Board}
      %column_exact(i, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), G.collapse_col(d, U32.sub(U32.shln(1, row), 1)), G.collapse_col(e, U32.sub(U32.shln(1, row), 1)), G.collapse_col(f, U32.sub(U32.shln(1, row), 1)), G.collapse_col(g, U32.sub(U32.shln(1, row), 1)), G.collapse_col(h, U32.sub(U32.shln(1, row), 1)), _, C.erase_column(j, row)} : G.Board}
      %column_exact(j, row) :
        {G.collapse(G.Board{a, b, c, d, e, f, g, h, i, j}, U32.sub(U32.shln(1, row), 1)) == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, row), 1)), G.collapse_col(b, U32.sub(U32.shln(1, row), 1)), G.collapse_col(c, U32.sub(U32.shln(1, row), 1)), G.collapse_col(d, U32.sub(U32.shln(1, row), 1)), G.collapse_col(e, U32.sub(U32.shln(1, row), 1)), G.collapse_col(f, U32.sub(U32.shln(1, row), 1)), G.collapse_col(g, U32.sub(U32.shln(1, row), 1)), G.collapse_col(h, U32.sub(U32.shln(1, row), 1)), G.collapse_col(i, U32.sub(U32.shln(1, row), 1)), _} : G.Board}
      {==}
