import Base
import ./Game.bend as G

# A cheaper formulation of `G.play` for the checker, equal to it on every
# input (`fast_play_same` in Proofs/FastPlay.bend). The checker evaluates U32
# words bit by bit, so `G.play` pays for `U32.log2` in each column height,
# for shifts by up to 28 single steps and for a 20-step shift in the loss
# test. This version computes the same values another way:
#
#   G.play                            Fast.play
#   G.height: U32.log2                height: one scan over the bits
#   U32.shrn(cells, shift)            a table of the shifted cells per shift
#   is_lost: shrn(columns, 20) != 0   any of bits 20..31 of the columns
#   G.clear: keep = 2^ctz(mask) - 1   clear: one walk to the mask's lowest bit
#
# A shape column is named by its kind (`Col`), so one window lemma covers
# every piece and rotation. The full-row mask is the original
# `G.full_rows`, and `clear` keeps `G.clear`'s fuel and stop test; `G.read_window`,
# `G.put_window` and the column-range test are shared too. The shift tables
# are written out by the ignored generator artifacts/w3/s2/gen.py in the
# worker-3 worktree.

type Col is Data:
  Blank{}
  C1000{}
  C1100{}
  C0100{}
  C1111{}
  C0110{}
  C1110{}
  C0010{}

type Kinds is Data:
  Kinds{p: Col, q: Col, r: Col, s: Col, width: Nat}

def col(kind: Col) -> U32:
  match kind:
    case Blank{}: 0
    case C1000{}: G.col_1000()
    case C1100{}: G.col_1100()
    case C0100{}: G.col_0100()
    case C1111{}: G.col_1111()
    case C0110{}: G.col_0110()
    case C1110{}: G.col_1110()
    case C0010{}: G.col_0010()

# The column kinds of `G.shape(piece, rotation)`, in the same order.
def kinds(piece: G.Piece, rotation: G.Rotation) -> Kinds:
  match piece rotation:
    case G.O{} _: Kinds{C1100{}, C1100{}, Blank{}, Blank{}, 2n}
    case G.I{} G.R0{}: Kinds{C1000{}, C1000{}, C1000{}, C1000{}, 4n}
    case G.I{} G.R90{}: Kinds{C1111{}, Blank{}, Blank{}, Blank{}, 1n}
    case G.I{} G.R180{}: Kinds{C1000{}, C1000{}, C1000{}, C1000{}, 4n}
    case G.I{} G.R270{}: Kinds{C1111{}, Blank{}, Blank{}, Blank{}, 1n}
    case G.S{} G.R0{}: Kinds{C0100{}, C1100{}, C1000{}, Blank{}, 3n}
    case G.S{} G.R90{}: Kinds{C1100{}, C0110{}, Blank{}, Blank{}, 2n}
    case G.S{} G.R180{}: Kinds{C0100{}, C1100{}, C1000{}, Blank{}, 3n}
    case G.S{} G.R270{}: Kinds{C1100{}, C0110{}, Blank{}, Blank{}, 2n}
    case G.Z{} G.R0{}: Kinds{C1000{}, C1100{}, C0100{}, Blank{}, 3n}
    case G.Z{} G.R90{}: Kinds{C0110{}, C1100{}, Blank{}, Blank{}, 2n}
    case G.Z{} G.R180{}: Kinds{C1000{}, C1100{}, C0100{}, Blank{}, 3n}
    case G.Z{} G.R270{}: Kinds{C0110{}, C1100{}, Blank{}, Blank{}, 2n}
    case G.T{} G.R0{}: Kinds{C1000{}, C1100{}, C1000{}, Blank{}, 3n}
    case G.T{} G.R90{}: Kinds{C0100{}, C1110{}, Blank{}, Blank{}, 2n}
    case G.T{} G.R180{}: Kinds{C0100{}, C1100{}, C0100{}, Blank{}, 3n}
    case G.T{} G.R270{}: Kinds{C1110{}, C0100{}, Blank{}, Blank{}, 2n}
    case G.L{} G.R0{}: Kinds{C0100{}, C0100{}, C1100{}, Blank{}, 3n}
    case G.L{} G.R90{}: Kinds{C1110{}, C0010{}, Blank{}, Blank{}, 2n}
    case G.L{} G.R180{}: Kinds{C1100{}, C1000{}, C1000{}, Blank{}, 3n}
    case G.L{} G.R270{}: Kinds{C1000{}, C1110{}, Blank{}, Blank{}, 2n}
    case G.J{} G.R0{}: Kinds{C1100{}, C0100{}, C0100{}, Blank{}, 3n}
    case G.J{} G.R90{}: Kinds{C0010{}, C1110{}, Blank{}, Blank{}, 2n}
    case G.J{} G.R180{}: Kinds{C1000{}, C1000{}, C1100{}, Blank{}, 3n}
    case G.J{} G.R270{}: Kinds{C1110{}, C1000{}, Blank{}, Blank{}, 2n}

def shape_of(kinds: Kinds) -> G.Shape:
  Kinds{p, q, r, s, width} = kinds
  G.Shape{col(p), col(q), col(r), col(s), width}

# Column height by a bit scan: one past the highest set bit, 0 for an empty column.

def hstep(upper: Nat, b: Bool) -> Nat:
  match upper b:
    case 0n True{}: 1n
    case 0n False{}: 0n
    case 1n+q _: 2n+q

def hfold(n: Nat, w: Word(n)) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p:
      match w:
        case WCon{b, t}: hstep(hfold(p, t), b)

def height(bits: U32) -> Nat:
  match bits:
    case U32{w}: hfold(32n, w)

# A shape column's cells shifted down by `shift` rows: U32.shrn(G.packed_cells(col), shift).

def p1000(shift: Nat) -> U32:
  match shift:
    case 0n: 2147483648
    case 1n: 1073741824
    case 2n: 536870912
    case 3n: 268435456
    case 4n: 134217728
    case 5n: 67108864
    case 6n: 33554432
    case 7n: 16777216
    case 8n: 8388608
    case 9n: 4194304
    case 10n: 2097152
    case 11n: 1048576
    case 12n: 524288
    case 13n: 262144
    case 14n: 131072
    case 15n: 65536
    case 16n: 32768
    case 17n: 16384
    case 18n: 8192
    case 19n: 4096
    case 20n: 2048
    case 21n: 1024
    case 22n: 512
    case 23n: 256
    case 24n: 128
    case 25n: 64
    case 26n: 32
    case 27n: 16
    case 28n: 8
    case 29n: 4
    case 30n: 2
    case 31n: 1
    case _: 0

def p1100(shift: Nat) -> U32:
  match shift:
    case 0n: 3221225472
    case 1n: 1610612736
    case 2n: 805306368
    case 3n: 402653184
    case 4n: 201326592
    case 5n: 100663296
    case 6n: 50331648
    case 7n: 25165824
    case 8n: 12582912
    case 9n: 6291456
    case 10n: 3145728
    case 11n: 1572864
    case 12n: 786432
    case 13n: 393216
    case 14n: 196608
    case 15n: 98304
    case 16n: 49152
    case 17n: 24576
    case 18n: 12288
    case 19n: 6144
    case 20n: 3072
    case 21n: 1536
    case 22n: 768
    case 23n: 384
    case 24n: 192
    case 25n: 96
    case 26n: 48
    case 27n: 24
    case 28n: 12
    case 29n: 6
    case 30n: 3
    case 31n: 1
    case _: 0

def p0100(shift: Nat) -> U32:
  match shift:
    case 0n: 1073741824
    case 1n: 536870912
    case 2n: 268435456
    case 3n: 134217728
    case 4n: 67108864
    case 5n: 33554432
    case 6n: 16777216
    case 7n: 8388608
    case 8n: 4194304
    case 9n: 2097152
    case 10n: 1048576
    case 11n: 524288
    case 12n: 262144
    case 13n: 131072
    case 14n: 65536
    case 15n: 32768
    case 16n: 16384
    case 17n: 8192
    case 18n: 4096
    case 19n: 2048
    case 20n: 1024
    case 21n: 512
    case 22n: 256
    case 23n: 128
    case 24n: 64
    case 25n: 32
    case 26n: 16
    case 27n: 8
    case 28n: 4
    case 29n: 2
    case 30n: 1
    case 31n: 0
    case _: 0

def p1111(shift: Nat) -> U32:
  match shift:
    case 0n: 4026531840
    case 1n: 2013265920
    case 2n: 1006632960
    case 3n: 503316480
    case 4n: 251658240
    case 5n: 125829120
    case 6n: 62914560
    case 7n: 31457280
    case 8n: 15728640
    case 9n: 7864320
    case 10n: 3932160
    case 11n: 1966080
    case 12n: 983040
    case 13n: 491520
    case 14n: 245760
    case 15n: 122880
    case 16n: 61440
    case 17n: 30720
    case 18n: 15360
    case 19n: 7680
    case 20n: 3840
    case 21n: 1920
    case 22n: 960
    case 23n: 480
    case 24n: 240
    case 25n: 120
    case 26n: 60
    case 27n: 30
    case 28n: 15
    case 29n: 7
    case 30n: 3
    case 31n: 1
    case _: 0

def p0110(shift: Nat) -> U32:
  match shift:
    case 0n: 1610612736
    case 1n: 805306368
    case 2n: 402653184
    case 3n: 201326592
    case 4n: 100663296
    case 5n: 50331648
    case 6n: 25165824
    case 7n: 12582912
    case 8n: 6291456
    case 9n: 3145728
    case 10n: 1572864
    case 11n: 786432
    case 12n: 393216
    case 13n: 196608
    case 14n: 98304
    case 15n: 49152
    case 16n: 24576
    case 17n: 12288
    case 18n: 6144
    case 19n: 3072
    case 20n: 1536
    case 21n: 768
    case 22n: 384
    case 23n: 192
    case 24n: 96
    case 25n: 48
    case 26n: 24
    case 27n: 12
    case 28n: 6
    case 29n: 3
    case 30n: 1
    case 31n: 0
    case _: 0

def p1110(shift: Nat) -> U32:
  match shift:
    case 0n: 3758096384
    case 1n: 1879048192
    case 2n: 939524096
    case 3n: 469762048
    case 4n: 234881024
    case 5n: 117440512
    case 6n: 58720256
    case 7n: 29360128
    case 8n: 14680064
    case 9n: 7340032
    case 10n: 3670016
    case 11n: 1835008
    case 12n: 917504
    case 13n: 458752
    case 14n: 229376
    case 15n: 114688
    case 16n: 57344
    case 17n: 28672
    case 18n: 14336
    case 19n: 7168
    case 20n: 3584
    case 21n: 1792
    case 22n: 896
    case 23n: 448
    case 24n: 224
    case 25n: 112
    case 26n: 56
    case 27n: 28
    case 28n: 14
    case 29n: 7
    case 30n: 3
    case 31n: 1
    case _: 0

def p0010(shift: Nat) -> U32:
  match shift:
    case 0n: 536870912
    case 1n: 268435456
    case 2n: 134217728
    case 3n: 67108864
    case 4n: 33554432
    case 5n: 16777216
    case 6n: 8388608
    case 7n: 4194304
    case 8n: 2097152
    case 9n: 1048576
    case 10n: 524288
    case 11n: 262144
    case 12n: 131072
    case 13n: 65536
    case 14n: 32768
    case 15n: 16384
    case 16n: 8192
    case 17n: 4096
    case 18n: 2048
    case 19n: 1024
    case 20n: 512
    case 21n: 256
    case 22n: 128
    case 23n: 64
    case 24n: 32
    case 25n: 16
    case 26n: 8
    case 27n: 4
    case 28n: 2
    case 29n: 1
    case 30n: 0
    case 31n: 0
    case _: 0

# Rows a shape column can fall onto this board column: G.distance(col(kind), bits).
def dist(kind: Col, bits: U32) -> Nat:
  match kind:
    case Blank{}: 32n
    case C1000{}: Nat.sub(31n, height(bits))
    case C1100{}: Nat.sub(30n, height(bits))
    case C0100{}: Nat.sub(30n, height(bits))
    case C1111{}: Nat.sub(28n, height(bits))
    case C0110{}: Nat.sub(29n, height(bits))
    case C1110{}: Nat.sub(29n, height(bits))
    case C0010{}: Nat.sub(29n, height(bits))

# A board column with the shape column dropped `shift` rows onto it.
def put(kind: Col, bits: U32, shift: Nat) -> U32:
  match kind:
    case Blank{}: bits
    case C1000{}: U32.or(bits, p1000(shift))
    case C1100{}: U32.or(bits, p1100(shift))
    case C0100{}: U32.or(bits, p0100(shift))
    case C1111{}: U32.or(bits, p1111(shift))
    case C0110{}: U32.or(bits, p0110(shift))
    case C1110{}: U32.or(bits, p1110(shift))
    case C0010{}: U32.or(bits, p0010(shift))

def place(window: G.Window4, +p: Col, +q: Col, +r: Col, +s: Col) -> G.Window4:
  match window:
    case G.Window4{+a, +b, +c, +d}:
      +shift = Nat.min(Nat.min(dist(p, a), dist(q, b)), Nat.min(dist(r, c), dist(s, d)))
      G.Window4{put(p, a, shift), put(q, b, shift), put(r, c, shift), put(s, d, shift)}

# A board is lost when any column has a cell in rows 20..31.
def high_bits(w: Word(32n)) -> Bool:
  match w:
    case WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}:
      Bool.or(b31, Bool.or(b30, Bool.or(b29, Bool.or(b28, Bool.or(b27, Bool.or(b26,
        Bool.or(b25, Bool.or(b24, Bool.or(b23, Bool.or(b22, Bool.or(b21, b20)))))))))))

def high(bits: U32) -> Bool:
  match bits:
    case U32{w}: high_bits(w)

def is_lost(board: G.Board) -> Bool:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(a, b), c), d), e), f), g), h), i), j))

def finish(remaining: U32, cleared: G.Board & Nat) -> G.Outcome:
  (+board, count) = cleared
  G.finish_if(board, remaining, count, is_lost(board))

# Row clearing by a bit walk. `G.clear` removes the mask's lowest full row
# with keep = 2^ctz(mask) - 1 and a collapse of every column through keep;
# `ctz` is a popcount with a 32-bit multiplication. Here one walk per word
# goes up the mask to its lowest set bit, keeps the column bits below it,
# drops the bit there and moves the rest down one row:
#
#   mask    0 0 1 m..        column  a b c d..
#   result  a b d.. 0        (the top row refills empty)
#
# `fast_clear_same` in Proofs/FastPlay.bend proves `clear` equal to `G.clear`
# on every fuel, mask and board.

def drop_bits(n: Nat, m: Word(n), w: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match m w:
        case WCon{True{}, mt} WCon{b, t}: Word.shr.pad(p, t)
        case WCon{False{}, mt} WCon{b, t}: WCon{b, drop_bits(p, mt, t)}

# A column with the row of the mask's lowest set bit removed.
def drop_col(m: U32, x: U32) -> U32:
  match m x:
    case U32{mw} U32{xw}: U32{drop_bits(32n, mw, xw)}

def drop_rows(+m: U32, board: G.Board) -> G.Board:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  G.Board{drop_col(m, a), drop_col(m, b), drop_col(m, c), drop_col(m, d), drop_col(m, e), drop_col(m, f), drop_col(m, g), drop_col(m, h), drop_col(m, i), drop_col(m, j)}

# `G.clear` with each step done by `drop_col`: the same fuel, count and stop test.
def clear(fuel: Nat, +mask: U32, board: G.Board, count: Nat, done: Bool) -> G.Board & Nat:
  match fuel done:
    case 0n _: (board, count)
    case 1n+p True{}: (board, count)
    case 1n+p False{}:
      +next = drop_col(mask, mask)
      clear(p, next, drop_rows(mask, board), 1n+count, U32.is_zero(next))

# Rows clear with the original `G.full_rows` and the bit-walk `clear`.
def settle(remaining: U32, +placed: G.Board) -> G.Outcome:
  +mask = G.full_rows(placed)
  finish(remaining, clear(4n, mask, placed, 0n, U32.is_zero(mask)))

def fit(+board: G.Board, remaining: U32, +column: Nat, p: Col, q: Col, r: Col, s: Col, valid: Bool) -> G.Outcome:
  match valid:
    case False{}: G.Invalid{}
    case True{}: settle(remaining, G.put_window(column, board, place(G.read_window(column, board), p, q, r, s)))

def play_kinds(board: G.Board, remaining: U32, kinds: Kinds, +column: Nat) -> G.Outcome:
  Kinds{p, q, r, s, +width} = kinds
  fit(board, remaining, column, p, q, r, s, Nat.is_le(column, Nat.sub(10n, width)))

# Same interface and outcome as `G.play`.
def play(turn: G.Turn, rotation: G.Rotation, column: Nat) -> G.Outcome:
  G.Turn{board, remaining, current} = turn
  play_kinds(board, remaining, kinds(current, rotation), column)


# Draws and validity at bit level, as the table check uses them.

# A word's bit k, lowest first; False past the word's end.
def bit(n: Nat, k: Nat, w: Word(n)) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p:
      match k:
        case 0n:
          match w:
            case WCon{b, t}: b
        case 1n+j:
          match w:
            case WCon{b, t}: bit(p, j, t)

# The word with bit k cleared.
def clear_bit(n: Nat, k: Nat, w: Word(n)) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match k:
        case 0n:
          match w:
            case WCon{b, t}: WCon{False{}, t}
        case 1n+j:
          match w:
            case WCon{b, t}: WCon{b, clear_bit(p, j, t)}

def piece_bit(piece: G.Piece) -> Nat:
  match piece:
    case G.O{}: 0n
    case G.I{}: 1n
    case G.S{}: 2n
    case G.Z{}: 3n
    case G.T{}: 4n
    case G.L{}: 5n
    case G.J{}: 6n

def draw_if(board: G.Board, rest: U32, piece: G.Piece, allowed: Bool) -> Maybe<&2, G.Turn>:
  match allowed:
    case False{}: None{}
    case True{}: Some{G.Turn{board, rest, piece}}

# `G.draw` from a state's refilled bag mask: the piece's bit decides, and
# clearing it gives the bag left (`draw_same`).
def draw(board: G.Board, mask: U32, +piece: G.Piece) -> Maybe<&2, G.Turn>:
  match mask:
    case U32{+w}:
      +k = piece_bit(piece)
      draw_if(board, U32{clear_bit(32n, k, w)}, piece, bit(32n, k, w))

# No bag bit above the seven piece bits.
def small_bits(w: Word(32n)) -> Bool:
  match w:
    case WCon{b0, WCon{b1, WCon{b2, WCon{b3, WCon{b4, WCon{b5, WCon{b6, WCon{b7, WCon{b8, WCon{b9, WCon{b10, WCon{b11, WCon{b12, WCon{b13, WCon{b14, WCon{b15, WCon{b16, WCon{b17, WCon{b18, WCon{b19, WCon{b20, WCon{b21, WCon{b22, WCon{b23, WCon{b24, WCon{b25, WCon{b26, WCon{b27, WCon{b28, WCon{b29, WCon{b30, WCon{b31, WNil{}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}}:
      Bool.not(Bool.or(b31, Bool.or(b30, Bool.or(b29, Bool.or(b28, Bool.or(b27, Bool.or(b26, Bool.or(b25, Bool.or(b24, Bool.or(b23, Bool.or(b22, Bool.or(b21, Bool.or(b20, Bool.or(b19, Bool.or(b18, Bool.or(b17, Bool.or(b16, Bool.or(b15, Bool.or(b14, Bool.or(b13, Bool.or(b12, Bool.or(b11, Bool.or(b10, Bool.or(b9, Bool.or(b8, b7)))))))))))))))))))))))))

def small(bits: U32) -> Bool:
  match bits:
    case U32{w}: small_bits(w)

# `P.node_valid` with the bit-level loss and bag tests (`valid_same`).
def valid(state: G.State) -> Bool:
  G.State{+board, remaining} = state
  Bool.and(U32.is_zero(G.full_rows(board)), Bool.and(Bool.not(is_lost(board)), small(remaining)))
