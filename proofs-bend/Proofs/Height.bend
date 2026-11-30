import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A

# Inspect the highest bits first, keeping the case tree linear.
def on_bits(+b31: Bool, +b30: Bool, +b29: Bool, +b28: Bool, +b27: Bool, +b26: Bool, +b25: Bool, +b24: Bool, +b23: Bool, +b22: Bool, +b21: Bool, +b20: Bool, +b19: Bool, +b18: Bool, +b17: Bool, +b16: Bool, +b15: Bool, +b14: Bool, +b13: Bool, +b12: Bool, +b11: Bool, +b10: Bool, +b9: Bool, +b8: Bool, +b7: Bool, +b6: Bool, +b5: Bool, +b4: Bool, +b3: Bool, +b2: Bool, +b1: Bool, +b0: Bool) ->
  {G.height(U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}) == C.column_height(U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}) : Nat}:
  match b31 b30 b29 b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0:
    case True{} b30 b29 b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} True{} b29 b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} True{} b28 b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} True{} b27 b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} True{} b26 b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} True{} b25 b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} True{} b24 b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} True{} b23 b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} True{} b22 b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b21 b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b20 b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b19 b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b18 b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b17 b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b16 b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b15 b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b14 b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b13 b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b12 b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b11 b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b10 b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b9 b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b8 b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b7 b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b6 b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b5 b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b4 b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b3 b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b2 b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b1 b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{} b0: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} True{}: {==}
    case False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{} False{}: {==}

def exact(+column: U32) -> {G.height(column) == C.column_height(column) : Nat}:
  match column:
    case U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}:
      on_bits(b31, b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def padded_height(+n: Nat, +word: Word(n)) ->
  {C.height(1n+n, Word.shr.pad(n, word)) == C.height(n, word) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head, +tail}:
      Equal.cong(Nat, Nat, h => C.height_cons(head, h),
        C.height(1n+k, Word.shr.pad(k, tail)), C.height(k, tail), padded_height(k, tail))

def pred_cons(+head: Bool, +height: Nat) ->
  {Nat.sub(C.height_cons(head, height), 1n) == height : Nat}:
  match head height:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case bit 1n+k: {==}

def shr_word(+n: Nat, +word: Word(n)) ->
  {C.height(n, Word.shr(n, word)) == Nat.sub(C.height(n, word), 1n) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{+head, +tail}:
      Equal.trans(Nat, C.height(1n+k, Word.shr.pad(k, tail)), C.height(k, tail),
        Nat.sub(C.height_cons(head, C.height(k, tail)), 1n), padded_height(k, tail),
        Equal.sym(Nat, Nat.sub(C.height_cons(head, C.height(k, tail)), 1n), C.height(k, tail),
          pred_cons(head, C.height(k, tail))))

def shr_one(+column: U32) -> {G.height(U32.shr(column)) == Nat.sub(G.height(column), 1n) : Nat}:
  match column:
    case U32{+word}:
      Equal.trans(Nat, G.height(U32.shr(column)), C.column_height(U32.shr(column)),
        Nat.sub(G.height(column), 1n), exact(U32.shr(column)),
        Equal.trans(Nat, C.height(32n, Word.shr(32n, word)), Nat.sub(C.height(32n, word), 1n),
          Nat.sub(G.height(column), 1n), shr_word(32n, word),
          Equal.cong(Nat, Nat, n => Nat.sub(n, 1n), C.column_height(column), G.height(column),
            Equal.sym(Nat, G.height(column), C.column_height(column), exact(column)))))

def sub_next(+a: Nat, +b: Nat) -> {Nat.sub(Nat.sub(a, b), 1n) == Nat.sub(a, 1n+b) : Nat}:
  match a b:
    case 0n _: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: sub_next(k, j)

def shrn(+shift: Nat, +column: U32) -> {G.height(U32.shrn(column, shift)) == Nat.sub(G.height(column), shift) : Nat}:
  match shift:
    case 0n: Equal.sym(Nat, Nat.sub(G.height(column), 0n), G.height(column), A.sub_zero(G.height(column)))
    case 1n+k:
      +after = U32.shrn(column, k)
      %Equal.sym(Nat, G.height(U32.shr(after)), Nat.sub(G.height(after), 1n), shr_one(after)) :
        {_ == Nat.sub(G.height(column), 1n+k) : Nat}
      %Equal.sym(Nat, G.height(after), Nat.sub(G.height(column), k), shrn(k, column)) :
        {Nat.sub(_, 1n) == Nat.sub(G.height(column), 1n+k) : Nat}
      sub_next(G.height(column), k)
