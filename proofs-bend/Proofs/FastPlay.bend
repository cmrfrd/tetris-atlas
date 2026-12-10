import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A

# 08. Online policies and entry
#
# `Fast.play` gives the same outcome as `G.play` on every turn, rotation and
# column: out-of-range columns, top-outs and line clears included. The
# proof compares the two step by step:
#
#   column height      height_same      bit scan  = 1 + U32.log2
#   shifted cells      shifted_*        table     = U32.shrn(cells, shift)
#   empty column       put_same         untouched = or(bits, shrn(0, shift))
#   loss test          lost_same        bits 20..31 = shrn(columns, 20) != 0
#   row clear          fast_clear_same  bit walk  = G.clear (keep = 2^ctz - 1)
#
# and then the window (`window_same`), the placement and clear
# (`fit_same`), and the shape table (`kinds_same`). Word facts that depend
# on every bit of an abstract column split the word into its 32 bits and
# decide one bit at a time, from the top down. The bit chains and shift
# tables are written out by the ignored generator artifacts/w3/s2/gen.py
# in the worker-3 worktree. The row clear is proven by induction on words
# of any length, except `popcount_low`, which splits a mask from its lowest
# bit up into 33 concrete cases.

# A word from its 32 bits, lowest first.
def word(b0: Bool, b1: Bool, b2: Bool, b3: Bool, b4: Bool, b5: Bool, b6: Bool, b7: Bool, b8: Bool, b9: Bool, b10: Bool, b11: Bool, b12: Bool, b13: Bool, b14: Bool, b15: Bool, b16: Bool, b17: Bool, b18: Bool, b19: Bool, b20: Bool, b21: Bool, b22: Bool, b23: Bool, b24: Bool, b25: Bool, b26: Bool, b27: Bool, b28: Bool, b29: Bool, b30: Bool, b31: Bool) -> U32:
  U32{WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}

# Column height: the bit scan equals 1 + U32.log2.

def height_0(b0: Bool) ->
  {Fast.height(word(b0, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b0:
    case True{}: {==}
    case False{}: {==}

def height_1(b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b1:
    case True{}: {==}
    case False{}: height_0(b0)

def height_2(b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b2:
    case True{}: {==}
    case False{}: height_1(b1, b0)

def height_3(b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b3:
    case True{}: {==}
    case False{}: height_2(b2, b1, b0)

def height_4(b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b4:
    case True{}: {==}
    case False{}: height_3(b3, b2, b1, b0)

def height_5(b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b5:
    case True{}: {==}
    case False{}: height_4(b4, b3, b2, b1, b0)

def height_6(b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b6:
    case True{}: {==}
    case False{}: height_5(b5, b4, b3, b2, b1, b0)

def height_7(b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b7:
    case True{}: {==}
    case False{}: height_6(b6, b5, b4, b3, b2, b1, b0)

def height_8(b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b8:
    case True{}: {==}
    case False{}: height_7(b7, b6, b5, b4, b3, b2, b1, b0)

def height_9(b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b9:
    case True{}: {==}
    case False{}: height_8(b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_10(b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b10:
    case True{}: {==}
    case False{}: height_9(b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_11(b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b11:
    case True{}: {==}
    case False{}: height_10(b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_12(b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b12:
    case True{}: {==}
    case False{}: height_11(b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_13(b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b13:
    case True{}: {==}
    case False{}: height_12(b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_14(b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b14:
    case True{}: {==}
    case False{}: height_13(b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_15(b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b15:
    case True{}: {==}
    case False{}: height_14(b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_16(b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b16:
    case True{}: {==}
    case False{}: height_15(b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_17(b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b17:
    case True{}: {==}
    case False{}: height_16(b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_18(b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b18:
    case True{}: {==}
    case False{}: height_17(b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_19(b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b19:
    case True{}: {==}
    case False{}: height_18(b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_20(b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b20:
    case True{}: {==}
    case False{}: height_19(b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_21(b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b21:
    case True{}: {==}
    case False{}: height_20(b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_22(b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b22:
    case True{}: {==}
    case False{}: height_21(b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_23(b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b23:
    case True{}: {==}
    case False{}: height_22(b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_24(b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, False{}, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b24:
    case True{}: {==}
    case False{}: height_23(b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_25(b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, False{}, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, False{}, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b25:
    case True{}: {==}
    case False{}: height_24(b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_26(b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, False{}, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, False{}, False{}, False{}, False{}, False{})) : Nat}:
  match b26:
    case True{}: {==}
    case False{}: height_25(b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_27(b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, False{}, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, False{}, False{}, False{}, False{})) : Nat}:
  match b27:
    case True{}: {==}
    case False{}: height_26(b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_28(b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, False{}, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, False{}, False{}, False{})) : Nat}:
  match b28:
    case True{}: {==}
    case False{}: height_27(b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_29(b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, False{}, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, False{}, False{})) : Nat}:
  match b29:
    case True{}: {==}
    case False{}: height_28(b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_30(b30: Bool, b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, False{})) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, False{})) : Nat}:
  match b30:
    case True{}: {==}
    case False{}: height_29(b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def height_31(b31: Bool, b30: Bool, b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31)) == G.height(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31)) : Nat}:
  match b31:
    case True{}: {==}
    case False{}: height_30(b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

# Guarantees: the bit-scan column height equals `G.height` on every 32-bit word.
# Why it matters: `Fast.play` measures columns without `U32.log2`.
law height_same:
  for bits: U32
  {Fast.height(bits) == G.height(bits) : Nat}

def height_same(bits):
  match bits:
    case U32{w0}:
      match w0:
        case WCon{b0, w1}:
          match w1:
            case WCon{b1, w2}:
              match w2:
                case WCon{b2, w3}:
                  match w3:
                    case WCon{b3, w4}:
                      match w4:
                        case WCon{b4, w5}:
                          match w5:
                            case WCon{b5, w6}:
                              match w6:
                                case WCon{b6, w7}:
                                  match w7:
                                    case WCon{b7, w8}:
                                      match w8:
                                        case WCon{b8, w9}:
                                          match w9:
                                            case WCon{b9, w10}:
                                              match w10:
                                                case WCon{b10, w11}:
                                                  match w11:
                                                    case WCon{b11, w12}:
                                                      match w12:
                                                        case WCon{b12, w13}:
                                                          match w13:
                                                            case WCon{b13, w14}:
                                                              match w14:
                                                                case WCon{b14, w15}:
                                                                  match w15:
                                                                    case WCon{b15, w16}:
                                                                      match w16:
                                                                        case WCon{b16, w17}:
                                                                          match w17:
                                                                            case WCon{b17, w18}:
                                                                              match w18:
                                                                                case WCon{b18, w19}:
                                                                                  match w19:
                                                                                    case WCon{b19, w20}:
                                                                                      match w20:
                                                                                        case WCon{b20, w21}:
                                                                                          match w21:
                                                                                            case WCon{b21, w22}:
                                                                                              match w22:
                                                                                                case WCon{b22, w23}:
                                                                                                  match w23:
                                                                                                    case WCon{b23, w24}:
                                                                                                      match w24:
                                                                                                        case WCon{b24, w25}:
                                                                                                          match w25:
                                                                                                            case WCon{b25, w26}:
                                                                                                              match w26:
                                                                                                                case WCon{b26, w27}:
                                                                                                                  match w27:
                                                                                                                    case WCon{b27, w28}:
                                                                                                                      match w28:
                                                                                                                        case WCon{b28, w29}:
                                                                                                                          match w29:
                                                                                                                            case WCon{b29, w30}:
                                                                                                                              match w30:
                                                                                                                                case WCon{b30, w31}:
                                                                                                                                  match w31:
                                                                                                                                    case WCon{b31, w32}:
                                                                                                                                      match w32:
                                                                                                                                        case WNil{}: height_31(b31, b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

# Loss test: any of bits 20..31 equals a nonzero shift by 20.

def lost_20(b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b20:
    case True{}: {==}
    case False{}: {==}

def lost_21(b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b21:
    case True{}: {==}
    case False{}: lost_20(b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_22(b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b22:
    case True{}: {==}
    case False{}: lost_21(b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_23(b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b23:
    case True{}: {==}
    case False{}: lost_22(b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_24(b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b24:
    case True{}: {==}
    case False{}: lost_23(b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_25(b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, False{}, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b25:
    case True{}: {==}
    case False{}: lost_24(b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_26(b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, False{}, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, False{}, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b26:
    case True{}: {==}
    case False{}: lost_25(b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_27(b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, False{}, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, False{}, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b27:
    case True{}: {==}
    case False{}: lost_26(b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_28(b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, False{}, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, False{}, False{}, False{}), 20n), 0) : Bool}:
  match b28:
    case True{}: {==}
    case False{}: lost_27(b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_29(b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, False{}, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, False{}, False{}), 20n), 0) : Bool}:
  match b29:
    case True{}: {==}
    case False{}: lost_28(b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_30(b30: Bool, b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, False{})) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, False{}), 20n), 0) : Bool}:
  match b30:
    case True{}: {==}
    case False{}: lost_29(b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_31(b31: Bool, b30: Bool, b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.high(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31)) == U32.is_ne(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31), 20n), 0) : Bool}:
  match b31:
    case True{}: {==}
    case False{}: lost_30(b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def lost_word(bits: U32) -> {Fast.high(bits) == U32.is_ne(U32.shrn(bits, 20n), 0) : Bool}:
  match bits:
    case U32{w0}:
      match w0:
        case WCon{b0, w1}:
          match w1:
            case WCon{b1, w2}:
              match w2:
                case WCon{b2, w3}:
                  match w3:
                    case WCon{b3, w4}:
                      match w4:
                        case WCon{b4, w5}:
                          match w5:
                            case WCon{b5, w6}:
                              match w6:
                                case WCon{b6, w7}:
                                  match w7:
                                    case WCon{b7, w8}:
                                      match w8:
                                        case WCon{b8, w9}:
                                          match w9:
                                            case WCon{b9, w10}:
                                              match w10:
                                                case WCon{b10, w11}:
                                                  match w11:
                                                    case WCon{b11, w12}:
                                                      match w12:
                                                        case WCon{b12, w13}:
                                                          match w13:
                                                            case WCon{b13, w14}:
                                                              match w14:
                                                                case WCon{b14, w15}:
                                                                  match w15:
                                                                    case WCon{b15, w16}:
                                                                      match w16:
                                                                        case WCon{b16, w17}:
                                                                          match w17:
                                                                            case WCon{b17, w18}:
                                                                              match w18:
                                                                                case WCon{b18, w19}:
                                                                                  match w19:
                                                                                    case WCon{b19, w20}:
                                                                                      match w20:
                                                                                        case WCon{b20, w21}:
                                                                                          match w21:
                                                                                            case WCon{b21, w22}:
                                                                                              match w22:
                                                                                                case WCon{b22, w23}:
                                                                                                  match w23:
                                                                                                    case WCon{b23, w24}:
                                                                                                      match w24:
                                                                                                        case WCon{b24, w25}:
                                                                                                          match w25:
                                                                                                            case WCon{b25, w26}:
                                                                                                              match w26:
                                                                                                                case WCon{b26, w27}:
                                                                                                                  match w27:
                                                                                                                    case WCon{b27, w28}:
                                                                                                                      match w28:
                                                                                                                        case WCon{b28, w29}:
                                                                                                                          match w29:
                                                                                                                            case WCon{b29, w30}:
                                                                                                                              match w30:
                                                                                                                                case WCon{b30, w31}:
                                                                                                                                  match w31:
                                                                                                                                    case WCon{b31, w32}:
                                                                                                                                      match w32:
                                                                                                                                        case WNil{}: lost_31(b31, b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

# Guarantees: the bit-level loss test equals `G.is_lost` on every board, including boards with cells in the hidden rows 20..31.
# Why it matters: `Fast.play` decides top-out without a 20-step shift.
law lost_same:
  for board: G.Board
  {Fast.is_lost(board) == G.is_lost(board) : Bool}

def lost_same(board):
  match board:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      lost_word(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a, b), c), d), e), f), g), h), i), j))

# Shifts

def shr_all(bits: U32) -> {U32.shrn(bits, 32n) == 0 : U32}:
  match bits:
    case U32{w0}:
      match w0:
        case WCon{b0, w1}:
          match w1:
            case WCon{b1, w2}:
              match w2:
                case WCon{b2, w3}:
                  match w3:
                    case WCon{b3, w4}:
                      match w4:
                        case WCon{b4, w5}:
                          match w5:
                            case WCon{b5, w6}:
                              match w6:
                                case WCon{b6, w7}:
                                  match w7:
                                    case WCon{b7, w8}:
                                      match w8:
                                        case WCon{b8, w9}:
                                          match w9:
                                            case WCon{b9, w10}:
                                              match w10:
                                                case WCon{b10, w11}:
                                                  match w11:
                                                    case WCon{b11, w12}:
                                                      match w12:
                                                        case WCon{b12, w13}:
                                                          match w13:
                                                            case WCon{b13, w14}:
                                                              match w14:
                                                                case WCon{b14, w15}:
                                                                  match w15:
                                                                    case WCon{b15, w16}:
                                                                      match w16:
                                                                        case WCon{b16, w17}:
                                                                          match w17:
                                                                            case WCon{b17, w18}:
                                                                              match w18:
                                                                                case WCon{b18, w19}:
                                                                                  match w19:
                                                                                    case WCon{b19, w20}:
                                                                                      match w20:
                                                                                        case WCon{b20, w21}:
                                                                                          match w21:
                                                                                            case WCon{b21, w22}:
                                                                                              match w22:
                                                                                                case WCon{b22, w23}:
                                                                                                  match w23:
                                                                                                    case WCon{b23, w24}:
                                                                                                      match w24:
                                                                                                        case WCon{b24, w25}:
                                                                                                          match w25:
                                                                                                            case WCon{b25, w26}:
                                                                                                              match w26:
                                                                                                                case WCon{b26, w27}:
                                                                                                                  match w27:
                                                                                                                    case WCon{b27, w28}:
                                                                                                                      match w28:
                                                                                                                        case WCon{b28, w29}:
                                                                                                                          match w29:
                                                                                                                            case WCon{b29, w30}:
                                                                                                                              match w30:
                                                                                                                                case WCon{b30, w31}:
                                                                                                                                  match w31:
                                                                                                                                    case WCon{b31, w32}:
                                                                                                                                      match w32:
                                                                                                                                        case WNil{}: {==}

def shrn_zero(shift: Nat) -> {U32.shrn(0, shift) == 0 : U32}:
  match shift:
    case 0n: {==}
    case 1n+ +s:
      %Equal.sym(U32, U32.shrn(0, s), 0, shrn_zero(s)) : {U32.shr(_) == 0 : U32}
      {==}

def or_zero_word(n: Nat, +w: Word(n)) -> {Word.or(n, w, Word.zero(n)) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %or_zero_word(p, t) : {WCon{True{}, Word.or(p, t, Word.zero(p))} == WCon{True{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %or_zero_word(p, t) : {WCon{False{}, Word.or(p, t, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
              {==}

def or_zero(+bits: U32) -> {U32.or(bits, 0) == bits : U32}:
  match bits:
    case U32{+w}:
      %or_zero_word(32n, w) : {U32{Word.or(32n, w, Word.zero(32n))} == U32{_} : U32}
      {==}

def and_zero(n: Nat, +w: Word(n)) -> {Word.and(n, w, Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %and_zero(p, t) : {WCon{False{}, Word.and(p, t, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %and_zero(p, t) : {WCon{False{}, Word.and(p, t, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
              {==}

def and_ones(n: Nat, +w: Word(n)) -> {Word.and(n, w, Word.not(n, Word.zero(n))) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %and_ones(p, t) : {WCon{True{}, Word.and(p, t, Word.not(p, Word.zero(p)))} == WCon{True{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %and_ones(p, t) : {WCon{False{}, Word.and(p, t, Word.not(p, Word.zero(p)))} == WCon{False{}, _} : Word(1n+p)}
              {==}

def shifted_1000(shift: Nat) -> {Fast.p1000(shift) == U32.shrn(G.packed_cells(G.col_1000()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_1000()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_1000()), s)))

def shifted_1100(shift: Nat) -> {Fast.p1100(shift) == U32.shrn(G.packed_cells(G.col_1100()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_1100()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_1100()), s)))

def shifted_0100(shift: Nat) -> {Fast.p0100(shift) == U32.shrn(G.packed_cells(G.col_0100()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_0100()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_0100()), s)))

def shifted_1111(shift: Nat) -> {Fast.p1111(shift) == U32.shrn(G.packed_cells(G.col_1111()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_1111()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_1111()), s)))

def shifted_0110(shift: Nat) -> {Fast.p0110(shift) == U32.shrn(G.packed_cells(G.col_0110()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_0110()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_0110()), s)))

def shifted_1110(shift: Nat) -> {Fast.p1110(shift) == U32.shrn(G.packed_cells(G.col_1110()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_1110()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_1110()), s)))

def shifted_0010(shift: Nat) -> {Fast.p0010(shift) == U32.shrn(G.packed_cells(G.col_0010()), shift) : U32}:
  match shift:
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
    case 32n+ +s:
      Equal.sym(U32, U32.shrn(U32.shrn(G.packed_cells(G.col_0010()), s), 32n), 0,
        shr_all(U32.shrn(G.packed_cells(G.col_0010()), s)))

# Columns and windows

def dist_same(kind: Fast.Col, +bits: U32) -> {Fast.dist(kind, bits) == G.distance(Fast.col(kind), bits) : Nat}:
  match kind:
    case Fast.Blank{}: {==}
    case Fast.C1000{}:
      %height_same(bits) : {Nat.sub(31n, Fast.height(bits)) == Nat.sub(31n, _) : Nat}
      {==}
    case Fast.C1100{}:
      %height_same(bits) : {Nat.sub(30n, Fast.height(bits)) == Nat.sub(30n, _) : Nat}
      {==}
    case Fast.C0100{}:
      %height_same(bits) : {Nat.sub(30n, Fast.height(bits)) == Nat.sub(30n, _) : Nat}
      {==}
    case Fast.C1111{}:
      %height_same(bits) : {Nat.sub(28n, Fast.height(bits)) == Nat.sub(28n, _) : Nat}
      {==}
    case Fast.C0110{}:
      %height_same(bits) : {Nat.sub(29n, Fast.height(bits)) == Nat.sub(29n, _) : Nat}
      {==}
    case Fast.C1110{}:
      %height_same(bits) : {Nat.sub(29n, Fast.height(bits)) == Nat.sub(29n, _) : Nat}
      {==}
    case Fast.C0010{}:
      %height_same(bits) : {Nat.sub(29n, Fast.height(bits)) == Nat.sub(29n, _) : Nat}
      {==}

def put_same(kind: Fast.Col, +bits: U32, +shift: Nat) ->
  {Fast.put(kind, bits, shift) == U32.or(bits, U32.shrn(G.packed_cells(Fast.col(kind)), shift)) : U32}:
  match kind:
    case Fast.Blank{}:
      %Equal.sym(U32, U32.shrn(0, shift), 0, shrn_zero(shift)) : {bits == U32.or(bits, _) : U32}
      Equal.sym(U32, U32.or(bits, 0), bits, or_zero(bits))
    case Fast.C1000{}:
      %shifted_1000(shift) : {U32.or(bits, Fast.p1000(shift)) == U32.or(bits, _) : U32}
      {==}
    case Fast.C1100{}:
      %shifted_1100(shift) : {U32.or(bits, Fast.p1100(shift)) == U32.or(bits, _) : U32}
      {==}
    case Fast.C0100{}:
      %shifted_0100(shift) : {U32.or(bits, Fast.p0100(shift)) == U32.or(bits, _) : U32}
      {==}
    case Fast.C1111{}:
      %shifted_1111(shift) : {U32.or(bits, Fast.p1111(shift)) == U32.or(bits, _) : U32}
      {==}
    case Fast.C0110{}:
      %shifted_0110(shift) : {U32.or(bits, Fast.p0110(shift)) == U32.or(bits, _) : U32}
      {==}
    case Fast.C1110{}:
      %shifted_1110(shift) : {U32.or(bits, Fast.p1110(shift)) == U32.or(bits, _) : U32}
      {==}
    case Fast.C0010{}:
      %shifted_0010(shift) : {U32.or(bits, Fast.p0010(shift)) == U32.or(bits, _) : U32}
      {==}

def shift_same(+a: U32, +b: U32, +c: U32, +d: U32, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col) ->
  {Nat.min(Nat.min(Fast.dist(p, a), Fast.dist(q, b)), Nat.min(Fast.dist(r, c), Fast.dist(s, d))) == Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))) : Nat}:
  %Equal.sym(Nat, Fast.dist(p, a), G.distance(Fast.col(p), a), dist_same(p, a)) :
    {Nat.min(Nat.min(_, Fast.dist(q, b)), Nat.min(Fast.dist(r, c), Fast.dist(s, d))) == Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))) : Nat}
  %Equal.sym(Nat, Fast.dist(q, b), G.distance(Fast.col(q), b), dist_same(q, b)) :
    {Nat.min(Nat.min(G.distance(Fast.col(p), a), _), Nat.min(Fast.dist(r, c), Fast.dist(s, d))) == Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))) : Nat}
  %Equal.sym(Nat, Fast.dist(r, c), G.distance(Fast.col(r), c), dist_same(r, c)) :
    {Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(_, Fast.dist(s, d))) == Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))) : Nat}
  %Equal.sym(Nat, Fast.dist(s, d), G.distance(Fast.col(s), d), dist_same(s, d)) :
    {Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), _)) == Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))) : Nat}
  {==}

def window_at(+a: U32, +b: U32, +c: U32, +d: U32, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, width: Nat) ->
  {Fast.place(G.Window4{a, b, c, d}, p, q, r, s) == G.place_window(G.Window4{a, b, c, d}, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}:
  %Equal.sym(Nat, Nat.min(Nat.min(Fast.dist(p, a), Fast.dist(q, b)), Nat.min(Fast.dist(r, c), Fast.dist(s, d))), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))), shift_same(a, b, c, d, p, q, r, s)) :
    {G.Window4{Fast.put(p, a, _), Fast.put(q, b, _), Fast.put(r, c, _), Fast.put(s, d, _)} == G.place_window(G.Window4{a, b, c, d}, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}
  %Equal.sym(U32, Fast.put(p, a, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), U32.or(a, U32.shrn(G.packed_cells(Fast.col(p)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), put_same(p, a, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))) :
    {G.Window4{_, Fast.put(q, b, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), Fast.put(r, c, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), Fast.put(s, d, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))} == G.place_window(G.Window4{a, b, c, d}, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}
  %Equal.sym(U32, Fast.put(q, b, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), U32.or(b, U32.shrn(G.packed_cells(Fast.col(q)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), put_same(q, b, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))) :
    {G.Window4{U32.or(a, U32.shrn(G.packed_cells(Fast.col(p)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), _, Fast.put(r, c, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), Fast.put(s, d, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))} == G.place_window(G.Window4{a, b, c, d}, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}
  %Equal.sym(U32, Fast.put(r, c, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), U32.or(c, U32.shrn(G.packed_cells(Fast.col(r)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), put_same(r, c, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))) :
    {G.Window4{U32.or(a, U32.shrn(G.packed_cells(Fast.col(p)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), U32.or(b, U32.shrn(G.packed_cells(Fast.col(q)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), _, Fast.put(s, d, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))} == G.place_window(G.Window4{a, b, c, d}, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}
  %Equal.sym(U32, Fast.put(s, d, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d)))), U32.or(d, U32.shrn(G.packed_cells(Fast.col(s)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), put_same(s, d, Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))) :
    {G.Window4{U32.or(a, U32.shrn(G.packed_cells(Fast.col(p)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), U32.or(b, U32.shrn(G.packed_cells(Fast.col(q)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), U32.or(c, U32.shrn(G.packed_cells(Fast.col(r)), Nat.min(Nat.min(G.distance(Fast.col(p), a), G.distance(Fast.col(q), b)), Nat.min(G.distance(Fast.col(r), c), G.distance(Fast.col(s), d))))), _} == G.place_window(G.Window4{a, b, c, d}, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}
  {==}

def window_same(window: G.Window4, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col, width: Nat) ->
  {Fast.place(window, p, q, r, s) == G.place_window(window, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}) : G.Window4}:
  match window:
    case G.Window4{+a, +b, +c, +d}: window_at(a, b, c, d, p, q, r, s, width)

# Row clearing
#
# `G.clear` keeps the rows below the mask's lowest set bit through
# keep = 2^ctz(mask) - 1 and collapses each column through keep. On every
# mask word w, with lowest set bit k (or none):
#
#   U32.sub(w, 1)              borrow_bits(w)   k ones, a zero, then w's bits above k
#   not(w) and (w - 1)         low_bits(w)      k ones, then zeros (32 ones for w = 0)
#   2^popcount(low_bits) - 1   low_bits(w)      one concrete case per k (popcount_low)
#   collapse through low_bits  Fast.drop_bits   induction on the word (collapse_bits)
#
# so the ctz keep is `low` (keep_same) and each step of `G.clear` is one
# `Fast.drop_col` per column and for the mask (fast_clear_same).

# Subtracting nothing with no borrow leaves a word unchanged.
def sub_tail(n: Nat, +w: Word(n)) -> {Word.adc(n, w, Word.zero(n), True{}, True{}) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %sub_tail(p, t) : {WCon{True{}, Word.adc(p, t, Word.zero(p), True{}, True{})} == WCon{True{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %sub_tail(p, t) : {WCon{False{}, Word.adc(p, t, Word.zero(p), True{}, True{})} == WCon{False{}, _} : Word(1n+p)}
              {==}

# w - 1 as a borrow walk: ones up to the lowest set bit, a zero there, the rest of w above.
def borrow_bits(n: Nat, m: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match m:
        case WCon{True{}, t}: WCon{False{}, t}
        case WCon{False{}, t}: WCon{True{}, borrow_bits(p, t)}

# A pending borrow walks up to the lowest set bit.
def borrow(n: Nat, +w: Word(n)) -> {Word.adc(n, w, Word.zero(n), True{}, False{}) == borrow_bits(n, w) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %sub_tail(p, t) : {WCon{False{}, Word.adc(p, t, Word.zero(p), True{}, True{})} == WCon{False{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %borrow(p, t) : {WCon{True{}, Word.adc(p, t, Word.zero(p), True{}, False{})} == WCon{True{}, _} : Word(1n+p)}
              {==}

# U32.sub(w, 1) is the borrow walk.
def sub_one(+w: Word(32n)) -> {U32.sub(U32{w}, 1) == U32{borrow_bits(32n, w)} : U32}:
  match w:
    case WCon{b, +t}:
      match b:
        case True{}:
          %sub_tail(31n, t) : {U32{WCon{False{}, Word.adc(31n, t, Word.zero(31n), True{}, True{})}} == U32{WCon{False{}, _}} : U32}
          {==}
        case False{}:
          %borrow(31n, t) : {U32{WCon{True{}, Word.adc(31n, t, Word.zero(31n), True{}, False{})}} == U32{WCon{True{}, _}} : U32}
          {==}

# A word and its complement share no bit.
def not_and(n: Nat, +w: Word(n)) -> {Word.and(n, Word.not(n, w), w) == Word.zero(n) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %not_and(p, t) : {WCon{False{}, Word.and(p, Word.not(p, t), t)} == WCon{False{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %not_and(p, t) : {WCon{False{}, Word.and(p, Word.not(p, t), t)} == WCon{False{}, _} : Word(1n+p)}
              {==}

# The ones below the lowest set bit; every bit when none is set.
def low_bits(n: Nat, m: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match m:
        case WCon{True{}, t}: WCon{False{}, Word.zero(p)}
        case WCon{False{}, t}: WCon{True{}, low_bits(p, t)}

def low_and(n: Nat, +w: Word(n)) -> {Word.and(n, Word.not(n, w), borrow_bits(n, w)) == low_bits(n, w) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %not_and(p, t) : {WCon{False{}, Word.and(p, Word.not(p, t), t)} == WCon{False{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %low_and(p, t) : {WCon{True{}, Word.and(p, Word.not(p, t), borrow_bits(p, t))} == WCon{True{}, _} : Word(1n+p)}
              {==}

def or_zero_left(n: Nat, +w: Word(n)) -> {Word.or(n, Word.zero(n), w) == w : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match w:
        case WCon{b, +t}:
          match b:
            case True{}:
              %or_zero_left(p, t) : {WCon{True{}, Word.or(p, Word.zero(p), t)} == WCon{True{}, _} : Word(1n+p)}
              {==}
            case False{}:
              %or_zero_left(p, t) : {WCon{False{}, Word.or(p, Word.zero(p), t)} == WCon{False{}, _} : Word(1n+p)}
              {==}

# One bit of a collapse below the cleared row: the column bit stays.
def bit_keep(a: Bool, b: Bool) -> {Bool.or(Bool.and(a, True{}), Bool.and(b, False{})) == a : Bool}:
  match a b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# Collapsing through `low_bits` removes the row of the lowest set bit.
def collapse_bits(n: Nat, +m: Word(n), +x: Word(n)) ->
  {Word.or(n, Word.and(n, x, low_bits(n, m)), Word.and(n, Word.shr(n, x), Word.not(n, low_bits(n, m)))) == Fast.drop_bits(n, m, x) : Word(n)}:
  match n:
    case 0n:
      match m x:
        case WNil{} WNil{}: {==}
    case 1n+p:
      match p:
        case 0n:
          match m x:
            case WCon{True{}, mt} WCon{xb, xt}:
              match xb xt:
                case True{} WNil{}: {==}
                case False{} WNil{}: {==}
            case WCon{False{}, mt} WCon{xb, xt}:
              match xb xt:
                case True{} WNil{}: {==}
                case False{} WNil{}: {==}
        case 1n+ +q:
          match m x:
            case WCon{True{}, mt} WCon{+xb, +xt}:
              %Equal.sym(Word(2n+q), Word.and(2n+q, WCon{xb, xt}, Word.zero(2n+q)), Word.zero(2n+q), and_zero(2n+q, WCon{xb, xt})) :
                {Word.or(2n+q, _, Word.and(2n+q, Word.shr.pad(1n+q, xt), Word.not(2n+q, Word.zero(2n+q)))) == Word.shr.pad(1n+q, xt) : Word(2n+q)}
              %Equal.sym(Word(2n+q), Word.and(2n+q, Word.shr.pad(1n+q, xt), Word.not(2n+q, Word.zero(2n+q))), Word.shr.pad(1n+q, xt), and_ones(2n+q, Word.shr.pad(1n+q, xt))) :
                {Word.or(2n+q, Word.zero(2n+q), _) == Word.shr.pad(1n+q, xt) : Word(2n+q)}
              or_zero_left(2n+q, Word.shr.pad(1n+q, xt))
            case WCon{False{}, +mt} WCon{+xb, xt}:
              match xt:
                case WCon{+y, +yt}:
                  %collapse_bits(1n+q, mt, WCon{y, yt}) :
                    {WCon{Bool.or(Bool.and(xb, True{}), Bool.and(y, False{})), Word.or(1n+q, Word.and(1n+q, WCon{y, yt}, low_bits(1n+q, mt)), Word.and(1n+q, Word.shr(1n+q, WCon{y, yt}), Word.not(1n+q, low_bits(1n+q, mt))))} ==
                      WCon{xb, _} : Word(2n+q)}
                  %bit_keep(xb, y) :
                    {WCon{Bool.or(Bool.and(xb, True{}), Bool.and(y, False{})), Word.or(1n+q, Word.and(1n+q, WCon{y, yt}, low_bits(1n+q, mt)), Word.and(1n+q, Word.shr(1n+q, WCon{y, yt}), Word.not(1n+q, low_bits(1n+q, mt))))} ==
                      WCon{_, Word.or(1n+q, Word.and(1n+q, WCon{y, yt}, low_bits(1n+q, mt)), Word.and(1n+q, Word.shr(1n+q, WCon{y, yt}), Word.not(1n+q, low_bits(1n+q, mt))))} : Word(2n+q)}
                  {==}
# 2^popcount(low_bits(w)) - 1 = low_bits(w): one concrete case per lowest set bit.
def popcount_low(w0: Word(32n)) ->
  {U32.sub(U32.shln(1, U32.popcount(U32{low_bits(32n, w0)})), 1) == U32{low_bits(32n, w0)} : U32}:
  match w0:
    case WCon{True{}, w1}: {==}
    case WCon{False{}, w1}:
      match w1:
        case WCon{True{}, w2}: {==}
        case WCon{False{}, w2}:
          match w2:
            case WCon{True{}, w3}: {==}
            case WCon{False{}, w3}:
              match w3:
                case WCon{True{}, w4}: {==}
                case WCon{False{}, w4}:
                  match w4:
                    case WCon{True{}, w5}: {==}
                    case WCon{False{}, w5}:
                      match w5:
                        case WCon{True{}, w6}: {==}
                        case WCon{False{}, w6}:
                          match w6:
                            case WCon{True{}, w7}: {==}
                            case WCon{False{}, w7}:
                              match w7:
                                case WCon{True{}, w8}: {==}
                                case WCon{False{}, w8}:
                                  match w8:
                                    case WCon{True{}, w9}: {==}
                                    case WCon{False{}, w9}:
                                      match w9:
                                        case WCon{True{}, w10}: {==}
                                        case WCon{False{}, w10}:
                                          match w10:
                                            case WCon{True{}, w11}: {==}
                                            case WCon{False{}, w11}:
                                              match w11:
                                                case WCon{True{}, w12}: {==}
                                                case WCon{False{}, w12}:
                                                  match w12:
                                                    case WCon{True{}, w13}: {==}
                                                    case WCon{False{}, w13}:
                                                      match w13:
                                                        case WCon{True{}, w14}: {==}
                                                        case WCon{False{}, w14}:
                                                          match w14:
                                                            case WCon{True{}, w15}: {==}
                                                            case WCon{False{}, w15}:
                                                              match w15:
                                                                case WCon{True{}, w16}: {==}
                                                                case WCon{False{}, w16}:
                                                                  match w16:
                                                                    case WCon{True{}, w17}: {==}
                                                                    case WCon{False{}, w17}:
                                                                      match w17:
                                                                        case WCon{True{}, w18}: {==}
                                                                        case WCon{False{}, w18}:
                                                                          match w18:
                                                                            case WCon{True{}, w19}: {==}
                                                                            case WCon{False{}, w19}:
                                                                              match w19:
                                                                                case WCon{True{}, w20}: {==}
                                                                                case WCon{False{}, w20}:
                                                                                  match w20:
                                                                                    case WCon{True{}, w21}: {==}
                                                                                    case WCon{False{}, w21}:
                                                                                      match w21:
                                                                                        case WCon{True{}, w22}: {==}
                                                                                        case WCon{False{}, w22}:
                                                                                          match w22:
                                                                                            case WCon{True{}, w23}: {==}
                                                                                            case WCon{False{}, w23}:
                                                                                              match w23:
                                                                                                case WCon{True{}, w24}: {==}
                                                                                                case WCon{False{}, w24}:
                                                                                                  match w24:
                                                                                                    case WCon{True{}, w25}: {==}
                                                                                                    case WCon{False{}, w25}:
                                                                                                      match w25:
                                                                                                        case WCon{True{}, w26}: {==}
                                                                                                        case WCon{False{}, w26}:
                                                                                                          match w26:
                                                                                                            case WCon{True{}, w27}: {==}
                                                                                                            case WCon{False{}, w27}:
                                                                                                              match w27:
                                                                                                                case WCon{True{}, w28}: {==}
                                                                                                                case WCon{False{}, w28}:
                                                                                                                  match w28:
                                                                                                                    case WCon{True{}, w29}: {==}
                                                                                                                    case WCon{False{}, w29}:
                                                                                                                      match w29:
                                                                                                                        case WCon{True{}, w30}: {==}
                                                                                                                        case WCon{False{}, w30}:
                                                                                                                          match w30:
                                                                                                                            case WCon{True{}, w31}: {==}
                                                                                                                            case WCon{False{}, w31}:
                                                                                                                              match w31:
                                                                                                                                case WCon{True{}, w32}: {==}
                                                                                                                                case WCon{False{}, w32}:
                                                                                                                                  {==}

def low(m: U32) -> U32:
  match m:
    case U32{w}: U32{low_bits(32n, w)}

# Guarantees: `G.clear`'s keep word 2^ctz(mask) - 1 is the run of ones below the mask's lowest set bit, on every 32-bit mask, including 0.
# Why it matters: the clear step can be stated without `ctz`, whose popcount multiplies and gets stuck on unknown bits.
law keep_same:
  for mask: U32
  {U32.sub(U32.shln(1, U32.ctz(mask)), 1) == low(mask) : U32}

def keep_same(mask):
  match mask:
    case U32{+w}:
      %Equal.sym(U32, U32.sub(U32{w}, 1), U32{borrow_bits(32n, w)}, sub_one(w)) :
        {U32.sub(U32.shln(1, U32.popcount(U32.and(U32.not(U32{w}), _))), 1) == U32{low_bits(32n, w)} : U32}
      %Equal.sym(Word(32n), Word.and(32n, Word.not(32n, w), borrow_bits(32n, w)), low_bits(32n, w), low_and(32n, w)) :
        {U32.sub(U32.shln(1, U32.popcount(U32{_})), 1) == U32{low_bits(32n, w)} : U32}
      popcount_low(w)

def col_low(+m: U32, x: U32) -> {G.collapse_col(x, low(m)) == Fast.drop_col(m, x) : U32}:
  match m x:
    case U32{+mw} U32{+xw}:
      Equal.cong(Word(32n), U32, w => U32{w},
        Word.or(32n, Word.and(32n, xw, low_bits(32n, mw)), Word.and(32n, Word.shr(32n, xw), Word.not(32n, low_bits(32n, mw)))),
        Fast.drop_bits(32n, mw, xw), collapse_bits(32n, mw, xw))

# One column of a `G.clear` step is one bit walk.
def col_same(+m: U32, +x: U32) -> {G.collapse_col(x, U32.sub(U32.shln(1, U32.ctz(m)), 1)) == Fast.drop_col(m, x) : U32}:
  %Equal.sym(U32, U32.sub(U32.shln(1, U32.ctz(m)), 1), low(m), keep_same(m)) :
    {G.collapse_col(x, _) == Fast.drop_col(m, x) : U32}
  col_low(m, x)

def rows_same(+m: U32, board: G.Board) -> {G.collapse(board, U32.sub(U32.shln(1, U32.ctz(m)), 1)) == Fast.drop_rows(m, board) : G.Board}:
  match board:
    case G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}:
      %col_same(m, a) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{_, Fast.drop_col(m, b), Fast.drop_col(m, c), Fast.drop_col(m, d), Fast.drop_col(m, e), Fast.drop_col(m, f), Fast.drop_col(m, g), Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, b) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, c), Fast.drop_col(m, d), Fast.drop_col(m, e), Fast.drop_col(m, f), Fast.drop_col(m, g), Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, c) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, d), Fast.drop_col(m, e), Fast.drop_col(m, f), Fast.drop_col(m, g), Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, d) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, e), Fast.drop_col(m, f), Fast.drop_col(m, g), Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, e) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, f), Fast.drop_col(m, g), Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, f) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, g), Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, g) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, h), Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, h) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, i), Fast.drop_col(m, j)} : G.Board}
      %col_same(m, i) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _, Fast.drop_col(m, j)} : G.Board}
      %col_same(m, j) :
        {G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(j, U32.sub(U32.shln(1, U32.ctz(m)), 1))} == G.Board{G.collapse_col(a, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(b, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(c, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(d, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(e, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(f, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(g, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(h, U32.sub(U32.shln(1, U32.ctz(m)), 1)), G.collapse_col(i, U32.sub(U32.shln(1, U32.ctz(m)), 1)), _} : G.Board}
      {==}

# Guarantees: the bit-walk `Fast.clear` returns exactly `G.clear`'s board and line count for every fuel, mask, board, count and stop flag.
# Why it matters: `Fast.play` clears rows without `ctz`, a shift by up to 31 and a subtraction per cleared row, at no cost to `fast_play_same`.
law fast_clear_same:
  for fuel: Nat
  for +mask: U32
  for +board: G.Board
  for +count: Nat
  for +done: Bool
  {Fast.clear(fuel, mask, board, count, done) == G.clear(fuel, mask, board, count, done) : G.Board & Nat}

def fast_clear_same(fuel, mask, board, count, done):
  match fuel done:
    case 0n _: {==}
    case 1n+p True{}: {==}
    case 1n+p False{}:
      %col_same(mask, mask) :
        {Fast.clear(p, _, Fast.drop_rows(mask, board), 1n+count, U32.is_zero(_)) ==
          G.clear(p, G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), G.collapse(board, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), 1n+count, U32.is_zero(G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)))) : G.Board & Nat}
      %rows_same(mask, board) :
        {Fast.clear(p, G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), _, 1n+count, U32.is_zero(G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)))) ==
          G.clear(p, G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), G.collapse(board, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), 1n+count, U32.is_zero(G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)))) : G.Board & Nat}
      fast_clear_same(p, G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), G.collapse(board, U32.sub(U32.shln(1, U32.ctz(mask)), 1)), 1n+count, U32.is_zero(G.collapse_col(mask, U32.sub(U32.shln(1, U32.ctz(mask)), 1))))

# Placement, clear and outcome

def finish_same(+remaining: U32, cleared: G.Board & Nat) ->
  {Fast.finish(remaining, cleared) == G.finish(remaining, cleared) : G.Outcome}:
  (+board, +count) = cleared
  %lost_same(board) :
    {G.finish_if(board, remaining, count, Fast.is_lost(board)) == G.finish_if(board, remaining, count, _) : G.Outcome}
  {==}

def settle_same(+remaining: U32, +placed: G.Board) ->
  {Fast.settle(remaining, placed) ==
    G.finish(remaining, G.clear(4n, G.full_rows(placed), placed, 0n, U32.is_zero(G.full_rows(placed)))) : G.Outcome}:
  %Equal.sym(G.Board & Nat, Fast.clear(4n, G.full_rows(placed), placed, 0n, U32.is_zero(G.full_rows(placed))),
      G.clear(4n, G.full_rows(placed), placed, 0n, U32.is_zero(G.full_rows(placed))),
      fast_clear_same(4n, G.full_rows(placed), placed, 0n, U32.is_zero(G.full_rows(placed)))) :
    {Fast.finish(remaining, _) == G.finish(remaining, G.clear(4n, G.full_rows(placed), placed, 0n, U32.is_zero(G.full_rows(placed)))) : G.Outcome}
  finish_same(remaining, G.clear(4n, G.full_rows(placed), placed, 0n, U32.is_zero(G.full_rows(placed))))

def fit_same(+board: G.Board, +remaining: U32, +column: Nat, +p: Fast.Col, +q: Fast.Col, +r: Fast.Col, +s: Fast.Col,
  +width: Nat, valid: Bool) ->
  {Fast.fit(board, remaining, column, p, q, r, s, valid) ==
    G.play_if(board, remaining, G.Shape{Fast.col(p), Fast.col(q), Fast.col(r), Fast.col(s), width}, column, valid) : G.Outcome}:
  match valid:
    case False{}: {==}
    case True{}:
      %window_same(G.read_window(column, board), p, q, r, s, width) :
        {Fast.settle(remaining, G.put_window(column, board, Fast.place(G.read_window(column, board), p, q, r, s))) ==
          G.finish(remaining, G.clear(4n, G.full_rows(G.put_window(column, board, _)), G.put_window(column, board, _), 0n,
            U32.is_zero(G.full_rows(G.put_window(column, board, _))))) : G.Outcome}
      settle_same(remaining, G.put_window(column, board, Fast.place(G.read_window(column, board), p, q, r, s)))

def kinds_play(+board: G.Board, +remaining: U32, kinds: Fast.Kinds, +column: Nat) ->
  {Fast.play_kinds(board, remaining, kinds, column) == G.play_shape(board, remaining, Fast.shape_of(kinds), column) : G.Outcome}:
  match kinds:
    case Fast.Kinds{+p, +q, +r, +s, +width}:
      fit_same(board, remaining, column, p, q, r, s, width, Nat.is_le(column, Nat.sub(10n, width)))

def kinds_same(piece: G.Piece, rotation: G.Rotation) ->
  {Fast.shape_of(Fast.kinds(piece, rotation)) == G.shape(piece, rotation) : G.Shape}:
  match piece rotation:
    case G.O{} _: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def play_at(turn: G.Turn, +rotation: G.Rotation, +column: Nat) ->
  {Fast.play(turn, rotation, column) == G.play(turn, rotation, column) : G.Outcome}:
  match turn:
    case G.Turn{+board, +remaining, +current}:
      %kinds_same(current, rotation) :
        {Fast.play_kinds(board, remaining, Fast.kinds(current, rotation), column) == G.play_shape(board, remaining, _, column) : G.Outcome}
      kinds_play(board, remaining, Fast.kinds(current, rotation), column)

# Guarantees: `Fast.play` returns exactly the outcome of `G.play` for every turn, rotation and column, including invalid columns, top-outs and line clears.
# Why it matters: a table check may play its edges with `Fast.play` and keep every law stated with `G.play`.
law fast_play_same:
  for turn: G.Turn
  for rotation: G.Rotation
  for column: Nat
  {Fast.play(turn, rotation, column) == G.play(turn, rotation, column) : G.Outcome}

def fast_play_same(turn, rotation, column):
  play_at(turn, rotation, column)


# Draws: a bit read and a bit clear match G.draw's mask arithmetic.

def single(n: Nat, k: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match k:
        case 0n: WCon{True{}, Word.zero(p)}
        case 1n+j: WCon{False{}, single(p, j)}

# A clear bit masks to the zero word.
def clear_word(n: Nat, k: Nat, +w: Word(n), unset: {Fast.bit(n, k, w) == False{} : Bool}) ->
  {Word.and(n, w, single(n, k)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match k:
        case 0n:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  Empty.absurd({Word.and(1n+p, WCon{True{}, t}, single(1n+p, 0n)) == Word.zero(1n+p) : Word(1n+p)},
                    A.false_true(Equal.sym(Bool, True{}, False{}, unset)))
                case False{}:
                  %and_zero(p, t) : {WCon{False{}, Word.and(p, t, Word.zero(p))} == WCon{False{}, _} : Word(1n+p)}
                  {==}
        case 1n+ +j:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %clear_word(p, j, t, unset) : {WCon{False{}, Word.and(p, t, single(p, j))} == WCon{False{}, _} : Word(1n+p)}
                  {==}
                case False{}:
                  %clear_word(p, j, t, unset) : {WCon{False{}, Word.and(p, t, single(p, j))} == WCon{False{}, _} : Word(1n+p)}
                  {==}

# A set bit masks to the single-bit word.
def keep_word(n: Nat, k: Nat, +w: Word(n), set: {Fast.bit(n, k, w) == True{} : Bool}) ->
  {Word.and(n, w, single(n, k)) == single(n, k) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match k:
        case 0n:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %and_zero(p, t) : {WCon{True{}, Word.and(p, t, Word.zero(p))} == WCon{True{}, _} : Word(1n+p)}
                  {==}
                case False{}:
                  Empty.absurd({Word.and(1n+p, WCon{False{}, t}, single(1n+p, 0n)) == single(1n+p, 0n) : Word(1n+p)},
                    A.false_true(set))
        case 1n+ +j:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %keep_word(p, j, t, set) : {WCon{False{}, Word.and(p, t, single(p, j))} == WCon{False{}, _} : Word(1n+p)}
                  {==}
                case False{}:
                  %keep_word(p, j, t, set) : {WCon{False{}, Word.and(p, t, single(p, j))} == WCon{False{}, _} : Word(1n+p)}
                  {==}

# Clearing bit k is masking with the complement of the single-bit word.
def clear_same(n: Nat, k: Nat, +w: Word(n)) ->
  {Fast.clear_bit(n, k, w) == Word.and(n, w, Word.not(n, single(n, k))) : Word(n)}:
  match n:
    case 0n:
      match w:
        case WNil{}: {==}
    case 1n+p:
      match k:
        case 0n:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %and_ones(p, t) : {WCon{False{}, _} == WCon{False{}, Word.and(p, t, Word.not(p, Word.zero(p)))} : Word(1n+p)}
                  {==}
                case False{}:
                  %and_ones(p, t) : {WCon{False{}, _} == WCon{False{}, Word.and(p, t, Word.not(p, Word.zero(p)))} : Word(1n+p)}
                  {==}
        case 1n+ +j:
          match w:
            case WCon{b, +t}:
              match b:
                case True{}:
                  %clear_same(p, j, t) : {WCon{True{}, Fast.clear_bit(p, j, t)} == WCon{True{}, _} : Word(1n+p)}
                  {==}
                case False{}:
                  %clear_same(p, j, t) : {WCon{False{}, Fast.clear_bit(p, j, t)} == WCon{False{}, _} : Word(1n+p)}
                  {==}

def u32_clear(+w: Word(32n), +k: Nat) ->
  {U32{Fast.clear_bit(32n, k, w)} == U32{Word.and(32n, w, Word.not(32n, single(32n, k)))} : U32}:
  %clear_same(32n, k, w) : {U32{Fast.clear_bit(32n, k, w)} == U32{_} : U32}
  {==}

def allowed_split(+w: Word(32n), +k: Nat, b: Bool, +aligned: {Fast.bit(32n, k, w) == b : Bool},
  nonzero: {U32.is_ne(U32{single(32n, k)}, 0) == True{} : Bool}) ->
  {b == U32.is_ne(U32{Word.and(32n, w, single(32n, k))}, 0) : Bool}:
  match b:
    case True{}:
      %Equal.sym(Word(32n), Word.and(32n, w, single(32n, k)), single(32n, k), keep_word(32n, k, w, aligned)) :
        {True{} == U32.is_ne(U32{_}, 0) : Bool}
      Equal.sym(Bool, U32.is_ne(U32{single(32n, k)}, 0), True{}, nonzero)
    case False{}:
      %Equal.sym(Word(32n), Word.and(32n, w, single(32n, k)), Word.zero(32n), clear_word(32n, k, w, aligned)) :
        {False{} == U32.is_ne(U32{_}, 0) : Bool}
      {==}

# Bit k decides availability: the masked word is nonzero exactly when the bit is set.
def allowed_same(+w: Word(32n), +k: Nat, nonzero: {U32.is_ne(U32{single(32n, k)}, 0) == True{} : Bool}) ->
  {Fast.bit(32n, k, w) == U32.is_ne(U32{Word.and(32n, w, single(32n, k))}, 0) : Bool}:
  allowed_split(w, k, Fast.bit(32n, k, w), {==}, nonzero)

def draw_if_same(+board: G.Board, +w: Word(32n), +piece: G.Piece, allowed: Bool) ->
  {Fast.draw_if(board, U32.and(U32{w}, U32.not(G.piece_mask(piece))), piece, allowed) == G.draw_if(board, U32{w}, piece, allowed) : Maybe<&2, G.Turn>}:
  match allowed:
    case False{}: {==}
    case True{}: {==}

def draw_rest(+board: G.Board, +w: Word(32n), +piece: G.Piece, +rest: U32, allowed: Bool,
  same: {rest == U32.and(U32{w}, U32.not(G.piece_mask(piece))) : U32}) ->
  {Fast.draw_if(board, rest, piece, allowed) == G.draw_if(board, U32{w}, piece, allowed) : Maybe<&2, G.Turn>}:
  %Equal.sym(U32, rest, U32.and(U32{w}, U32.not(G.piece_mask(piece))), same) : {Fast.draw_if(board, _, piece, allowed) == G.draw_if(board, U32{w}, piece, allowed) : Maybe<&2, G.Turn>}
  draw_if_same(board, w, piece, allowed)

def draw_word(+board: G.Board, +mask: U32, piece: G.Piece) ->
  {Fast.draw(board, mask, piece) == G.draw_if(board, mask, piece, U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0)) : Maybe<&2, G.Turn>}:
  match mask:
    case U32{+w}:
      match piece:
        case G.O{}:
          %allowed_same(w, 0n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 0n, w)}, G.O{}, Fast.bit(32n, 0n, w)) == G.draw_if(board, U32{w}, G.O{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.O{}, U32{Fast.clear_bit(32n, 0n, w)}, Fast.bit(32n, 0n, w), u32_clear(w, 0n))
        case G.I{}:
          %allowed_same(w, 1n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 1n, w)}, G.I{}, Fast.bit(32n, 1n, w)) == G.draw_if(board, U32{w}, G.I{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.I{}, U32{Fast.clear_bit(32n, 1n, w)}, Fast.bit(32n, 1n, w), u32_clear(w, 1n))
        case G.S{}:
          %allowed_same(w, 2n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 2n, w)}, G.S{}, Fast.bit(32n, 2n, w)) == G.draw_if(board, U32{w}, G.S{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.S{}, U32{Fast.clear_bit(32n, 2n, w)}, Fast.bit(32n, 2n, w), u32_clear(w, 2n))
        case G.Z{}:
          %allowed_same(w, 3n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 3n, w)}, G.Z{}, Fast.bit(32n, 3n, w)) == G.draw_if(board, U32{w}, G.Z{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.Z{}, U32{Fast.clear_bit(32n, 3n, w)}, Fast.bit(32n, 3n, w), u32_clear(w, 3n))
        case G.T{}:
          %allowed_same(w, 4n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 4n, w)}, G.T{}, Fast.bit(32n, 4n, w)) == G.draw_if(board, U32{w}, G.T{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.T{}, U32{Fast.clear_bit(32n, 4n, w)}, Fast.bit(32n, 4n, w), u32_clear(w, 4n))
        case G.L{}:
          %allowed_same(w, 5n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 5n, w)}, G.L{}, Fast.bit(32n, 5n, w)) == G.draw_if(board, U32{w}, G.L{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.L{}, U32{Fast.clear_bit(32n, 5n, w)}, Fast.bit(32n, 5n, w), u32_clear(w, 5n))
        case G.J{}:
          %allowed_same(w, 6n, {==}) :
            {Fast.draw_if(board, U32{Fast.clear_bit(32n, 6n, w)}, G.J{}, Fast.bit(32n, 6n, w)) == G.draw_if(board, U32{w}, G.J{}, _) : Maybe<&2, G.Turn>}
          draw_rest(board, w, G.J{}, U32{Fast.clear_bit(32n, 6n, w)}, Fast.bit(32n, 6n, w), u32_clear(w, 6n))

# A refilled mask is not zero, so `G.available` reads it without refilling again.
def draw_full(+board: G.Board, +mask: U32, +piece: G.Piece, +full: {U32.is_zero(mask) == False{} : Bool}) ->
  {Fast.draw(board, mask, piece) == G.draw_if(board, mask, piece, G.available(mask, piece)) : Maybe<&2, G.Turn>}:
  %Equal.sym(Bool, U32.is_zero(mask), False{}, full) :
    {Fast.draw(board, mask, piece) == G.draw_if(board, mask, piece, U32.is_ne(U32.and(G.refill(mask, _), G.piece_mask(piece)), 0)) : Maybe<&2, G.Turn>}
  draw_word(board, mask, piece)

def draw_at(+board: G.Board, +remaining: U32, +piece: G.Piece, zero: Bool, +aligned: {U32.is_zero(remaining) == zero : Bool}) ->
  {Fast.draw(board, G.refill(remaining, U32.is_zero(remaining)), piece) == G.draw(G.State{board, remaining}, piece) : Maybe<&2, G.Turn>}:
  match zero:
    case True{}:
      %Equal.sym(Bool, U32.is_zero(remaining), True{}, aligned) :
        {Fast.draw(board, G.refill(remaining, _), piece) ==
          G.draw_if(board, G.refill(remaining, _), piece, G.available(G.refill(remaining, _), piece)) : Maybe<&2, G.Turn>}
      draw_full(board, 127, piece, {==})
    case False{}:
      %Equal.sym(Bool, U32.is_zero(remaining), False{}, aligned) :
        {Fast.draw(board, G.refill(remaining, _), piece) ==
          G.draw_if(board, G.refill(remaining, _), piece, G.available(G.refill(remaining, _), piece)) : Maybe<&2, G.Turn>}
      draw_full(board, remaining, piece, aligned)

def draw_from(+board: G.Board, +remaining: U32, +piece: G.Piece) ->
  {Fast.draw(board, G.refill(remaining, U32.is_zero(remaining)), piece) == G.draw(G.State{board, remaining}, piece) : Maybe<&2, G.Turn>}:
  draw_at(board, remaining, piece, U32.is_zero(remaining), {==})

# Guarantees: drawing a piece from a state's refilled bag mask by its bit gives exactly `G.draw` of that state, for every board, mask and piece.
# Why it matters: the table check reads each piece's availability as one bit and clears it, without U32 masking per draw.
law draw_same:
  for board: G.Board
  for remaining: U32
  for piece: G.Piece
  {Fast.draw(board, G.refill(remaining, U32.is_zero(remaining)), piece) == G.draw(G.State{board, remaining}, piece) : Maybe<&2, G.Turn>}

def draw_same(board, remaining, piece):
  draw_from(board, remaining, piece)

# Validity: the bag test reads bits 7..31.

def small_7(b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b7:
    case True{}: {==}
    case False{}: {==}

def small_8(b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b8:
    case True{}: {==}
    case False{}: small_7(b7, b6, b5, b4, b3, b2, b1, b0)

def small_9(b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b9:
    case True{}: {==}
    case False{}: small_8(b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_10(b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b10:
    case True{}: {==}
    case False{}: small_9(b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_11(b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b11:
    case True{}: {==}
    case False{}: small_10(b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_12(b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b12:
    case True{}: {==}
    case False{}: small_11(b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_13(b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b13:
    case True{}: {==}
    case False{}: small_12(b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_14(b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b14:
    case True{}: {==}
    case False{}: small_13(b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_15(b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b15:
    case True{}: {==}
    case False{}: small_14(b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_16(b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b16:
    case True{}: {==}
    case False{}: small_15(b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_17(b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b17:
    case True{}: {==}
    case False{}: small_16(b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_18(b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b18:
    case True{}: {==}
    case False{}: small_17(b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_19(b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b19:
    case True{}: {==}
    case False{}: small_18(b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_20(b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b20:
    case True{}: {==}
    case False{}: small_19(b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_21(b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b21:
    case True{}: {==}
    case False{}: small_20(b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_22(b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b22:
    case True{}: {==}
    case False{}: small_21(b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_23(b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, False{}, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b23:
    case True{}: {==}
    case False{}: small_22(b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_24(b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, False{}, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, False{}, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b24:
    case True{}: {==}
    case False{}: small_23(b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_25(b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, False{}, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, False{}, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b25:
    case True{}: {==}
    case False{}: small_24(b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_26(b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, False{}, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, False{}, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b26:
    case True{}: {==}
    case False{}: small_25(b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_27(b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, False{}, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, False{}, False{}, False{}, False{}), 7n)) : Bool}:
  match b27:
    case True{}: {==}
    case False{}: small_26(b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_28(b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, False{}, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, False{}, False{}, False{}), 7n)) : Bool}:
  match b28:
    case True{}: {==}
    case False{}: small_27(b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_29(b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, False{}, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, False{}, False{}), 7n)) : Bool}:
  match b29:
    case True{}: {==}
    case False{}: small_28(b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_30(b30: Bool, b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, False{})) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, False{}), 7n)) : Bool}:
  match b30:
    case True{}: {==}
    case False{}: small_29(b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_31(b31: Bool, b30: Bool, b29: Bool, b28: Bool, b27: Bool, b26: Bool, b25: Bool, b24: Bool, b23: Bool, b22: Bool, b21: Bool, b20: Bool, b19: Bool, b18: Bool, b17: Bool, b16: Bool, b15: Bool, b14: Bool, b13: Bool, b12: Bool, b11: Bool, b10: Bool, b9: Bool, b8: Bool, b7: Bool, b6: Bool, b5: Bool, b4: Bool, b3: Bool, b2: Bool, b1: Bool, b0: Bool) ->
  {Fast.small(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31)) == U32.is_zero(U32.shrn(word(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24, b25, b26, b27, b28, b29, b30, b31), 7n)) : Bool}:
  match b31:
    case True{}: {==}
    case False{}: small_30(b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def small_word(bits: U32) -> {Fast.small(bits) == U32.is_zero(U32.shrn(bits, 7n)) : Bool}:
  match bits:
    case U32{w0}:
      match w0:
        case WCon{b0, w1}:
          match w1:
            case WCon{b1, w2}:
              match w2:
                case WCon{b2, w3}:
                  match w3:
                    case WCon{b3, w4}:
                      match w4:
                        case WCon{b4, w5}:
                          match w5:
                            case WCon{b5, w6}:
                              match w6:
                                case WCon{b6, w7}:
                                  match w7:
                                    case WCon{b7, w8}:
                                      match w8:
                                        case WCon{b8, w9}:
                                          match w9:
                                            case WCon{b9, w10}:
                                              match w10:
                                                case WCon{b10, w11}:
                                                  match w11:
                                                    case WCon{b11, w12}:
                                                      match w12:
                                                        case WCon{b12, w13}:
                                                          match w13:
                                                            case WCon{b13, w14}:
                                                              match w14:
                                                                case WCon{b14, w15}:
                                                                  match w15:
                                                                    case WCon{b15, w16}:
                                                                      match w16:
                                                                        case WCon{b16, w17}:
                                                                          match w17:
                                                                            case WCon{b17, w18}:
                                                                              match w18:
                                                                                case WCon{b18, w19}:
                                                                                  match w19:
                                                                                    case WCon{b19, w20}:
                                                                                      match w20:
                                                                                        case WCon{b20, w21}:
                                                                                          match w21:
                                                                                            case WCon{b21, w22}:
                                                                                              match w22:
                                                                                                case WCon{b22, w23}:
                                                                                                  match w23:
                                                                                                    case WCon{b23, w24}:
                                                                                                      match w24:
                                                                                                        case WCon{b24, w25}:
                                                                                                          match w25:
                                                                                                            case WCon{b25, w26}:
                                                                                                              match w26:
                                                                                                                case WCon{b26, w27}:
                                                                                                                  match w27:
                                                                                                                    case WCon{b27, w28}:
                                                                                                                      match w28:
                                                                                                                        case WCon{b28, w29}:
                                                                                                                          match w29:
                                                                                                                            case WCon{b29, w30}:
                                                                                                                              match w30:
                                                                                                                                case WCon{b30, w31}:
                                                                                                                                  match w31:
                                                                                                                                    case WCon{b31, w32}:
                                                                                                                                      match w32:
                                                                                                                                        case WNil{}: small_31(b31, b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20, b19, b18, b17, b16, b15, b14, b13, b12, b11, b10, b9, b8, b7, b6, b5, b4, b3, b2, b1, b0)

def valid_at(+board: G.Board, +remaining: U32) -> {Fast.valid(G.State{board, remaining}) == P.node_valid(G.State{board, remaining}) : Bool}:
  %lost_same(board) :
    {Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(Fast.is_lost(board)), Fast.small(remaining))) ==
      Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(_), U32.is_zero(U32.shrn(remaining, 7n)))) : Bool}
  %small_word(remaining) :
    {Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(Fast.is_lost(board)), Fast.small(remaining))) ==
      Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(Fast.is_lost(board)), _)) : Bool}
  {==}

# Guarantees: the bit-level validity test equals `P.node_valid` on every state.
# Why it matters: the table check tests each stored key's validity without a 20-step and a 7-step shift.
law valid_same:
  for state: G.State
  {Fast.valid(state) == P.node_valid(state) : Bool}

def valid_same(state):
  match state:
    case G.State{+board, +remaining}: valid_at(board, remaining)
