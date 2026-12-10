import Base
import ../Tetris/Game.bend as G
import ./BagSubsetLaws.bend as Laws
import ./Bag.bend as Bag
import ./Bits.bend as B
import ./Algebra.bend as Algebra
import ./Reflection.bend as Word
import ./FullClear.bend as Clear
import ./Arithmetic.bend as A

def masked_reorder(+a: U32, +b: U32, +c: U32) ->
  {U32.and(U32.and(a, b), c) == U32.and(U32.and(a, c), b) : U32}:
  +ab = U32.and(a, b)
  +ac = U32.and(a, c)
  +bc = U32.and(b, c)
  +cb = U32.and(c, b)
  Equal.trans(U32, U32.and(ab, c), U32.and(a, bc), U32.and(ac, b), B.u32_and_assoc(a, b, c),
    Equal.trans(U32, U32.and(a, bc), U32.and(a, cb), U32.and(ac, b),
      Equal.cong(U32, U32, bits => U32.and(a, bits), bc, cb, Word.u32_and_comm(b, c)),
      Equal.sym(U32, U32.and(ac, b), U32.and(a, cb), B.u32_and_assoc(a, c, b))))

def word_idempotent(n: Nat, +word: Word(n)) -> {Word.and(n, word, word) == word : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+rest WCon{False{}, +tail}:
      Equal.cong(Word(rest), Word(1n+rest), w => WCon{False{}, w}, Word.and(rest, tail, tail), tail, word_idempotent(rest, tail))
    case 1n+rest WCon{True{}, +tail}:
      Equal.cong(Word(rest), Word(1n+rest), w => WCon{True{}, w}, Word.and(rest, tail, tail), tail, word_idempotent(rest, tail))

def idempotent(+value: U32) -> {U32.and(value, value) == value : U32}:
  match value:
    case U32{+word}: Equal.cong(Word(32n), U32, bits => U32{bits}, Word.and(32n, word, word), word, word_idempotent(32n, word))

def remain_included(+small: U32, +large: U32, +keep: U32, subset: Laws.Included(small, large)) ->
  Laws.Included(U32.and(small, keep), U32.and(large, keep)):
  +right = U32.and(large, keep)
  +left = U32.and(small, keep)
  +join = U32.and(small, right)
  +both = U32.and(U32.and(small, large), keep)
  +move_mask = masked_reorder(small, keep, right)
  +ungroup = Equal.sym(U32, both, join, B.u32_and_assoc(small, large, keep))
  +clean = Equal.cong(U32, U32, v => U32.and(v, keep), U32.and(small, large), small, subset)
  +aligned = Equal.trans(U32, join, both, left, ungroup, clean)
  Equal.trans(U32, U32.and(left, right), U32.and(join, keep), left, move_mask,
    Equal.trans(U32, U32.and(join, keep), U32.and(left, keep), left,
      Equal.cong(U32, U32, v => U32.and(v, keep), join, left, aligned),
      Equal.trans(U32, U32.and(left, keep), U32.and(small, U32.and(keep, keep)), left,
        B.u32_and_assoc(small, keep, keep),
        Equal.cong(U32, U32, v => U32.and(small, v), U32.and(keep, keep), keep, idempotent(keep)))))

def draw_nonempty(+mask: U32, +piece: G.Piece, yes: {Laws.present(mask, piece) == True{} : Bool},
  zero: Bool, same: {U32.is_zero(mask) == zero : Bool}) -> {zero == False{} : Bool}:
  match zero:
    case False{}: {==}
    case True{}:
      +bits = U32.and(mask, G.piece_mask(piece))
      +clear = Equal.trans(U32, bits, U32.and(0, G.piece_mask(piece)), 0,
        Equal.cong(U32, U32, m => U32.and(m, G.piece_mask(piece)), mask, 0, Clear.zero_true(mask, same)),
        Algebra.u32_and_zero(G.piece_mask(piece)))
      Equal.sym(Bool, False{}, True{}, Equal.trans(Bool, False{}, Laws.present(mask, piece), True{},
        Equal.cong(U32, Bool, m => U32.is_ne(m, 0), 0, bits, Equal.sym(U32, bits, 0, clear)), yes))

def invert_zero(bit: Bool, no: {Bool.not(bit) == False{} : Bool}) -> {bit == True{} : Bool}:
  match bit:
    case True{}: {==}
    case False{}: Empty.absurd({False{} == True{} : Bool}, A.false_true(Equal.sym(Bool, True{}, False{}, no)))

def zero_flag(+bits: U32, absent: {U32.is_ne(bits, 0) == False{} : Bool}) ->
  {U32.is_zero(bits) == True{} : Bool}:
  invert_zero(U32.is_zero(bits), absent)

def zero_word(+bits: U32, absent: {U32.is_ne(bits, 0) == False{} : Bool}) -> {bits == 0 : U32}:
  Clear.zero_true(bits, zero_flag(bits, absent))

def remaining_selected(+small: U32, +large: U32, +piece: G.Piece,
  subset: Laws.Included(small, large), yes: {Laws.present(small, piece) == True{} : Bool},
  available: Bool, aligned: {Laws.present(large, piece) == available : Bool}) ->
  {Laws.present(large, piece) == True{} : Bool}:
  match available:
    case True{}: aligned
    case False{}:
      +part = U32.and(large, G.piece_mask(piece))
      +bits = U32.and(small, G.piece_mask(piece))
      +absent = Clear.zero_true(part, zero_flag(part, aligned))
      +join = Equal.trans(U32, bits, U32.and(U32.and(small, large), G.piece_mask(piece)), U32.and(small, part),
        Equal.sym(U32, U32.and(U32.and(small, large), G.piece_mask(piece)), bits,
          Equal.cong(U32, U32, m => U32.and(m, G.piece_mask(piece)), U32.and(small, large), small, subset)),
        B.u32_and_assoc(small, large, G.piece_mask(piece)))
      +clear = Equal.trans(U32, bits, U32.and(small, part), 0, join,
        Equal.trans(U32, U32.and(small, part), U32.and(small, 0), 0,
          Equal.cong(U32, U32, m => U32.and(small, m), part, 0, absent),
          Equal.trans(U32, U32.and(small, 0), U32.and(0, small), 0, Word.u32_and_comm(small, 0), Algebra.u32_and_zero(small))))
      Empty.absurd({Laws.present(large, piece) == True{} : Bool}, A.false_true(Equal.trans(Bool, False{}, Laws.present(small, piece), True{},
        Equal.cong(U32, Bool, m => U32.is_ne(m, 0), 0, bits, Equal.sym(U32, bits, 0, clear)), yes)))

def Laws.bag_subset_draw(board, small, large, piece, subset, selected):
  +yes = remaining_selected(small, large, piece, subset, selected, Laws.present(large, piece), {==})
  (Bag.accept_present(board, small, piece, draw_nonempty(small, piece, selected, U32.is_zero(small), {==}), selected),
    Bag.accept_present(board, large, piece, draw_nonempty(large, piece, yes, U32.is_zero(large), {==}), yes),
    remain_included(small, large, U32.not(G.piece_mask(piece)), subset))

def Laws.bag_subset_prefix(pieces, small, large, subset, legal):
  match pieces:
    case Nil{}: Unit{}
    case Con{+piece, +rest}:
      (+selected, later) = legal
      (remaining_selected(small, large, piece, subset, selected, Laws.present(large, piece), {==}),
        Laws.bag_subset_prefix(rest, Laws.consume(small, piece), Laws.consume(large, piece),
          remain_included(small, large, U32.not(G.piece_mask(piece)), subset), later))

def Laws.bag_subset_available(small, large, piece, subset, selected):
  remaining_selected(small, large, piece, subset, selected, Laws.present(large, piece), {==})
