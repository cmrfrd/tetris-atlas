import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapBoard.bend as BoardProofs
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapLanguage.bend as NormalProofs
import ./CodecCapLanguageLaws.bend as Normal
import ./CodecCapSplitLaws.bend as Laws
import ./CodecQuery.bend as Query

def normal_count(+n: Nat, cursor: Prefix.Cursor) -> Nat:
  Codec.count(n, Normal.tree(n, cursor))

def split_count(+n: Nat, cursor: Prefix.Cursor) -> Nat:
  Codec.count(n, Laws.tree(n, cursor))

def ordered(+n: Nat, +cursor: Prefix.Cursor, flipped: Bool) ->
  {Nat.add(normal_count(n, Prefix.step(cursor, Prefix.split_bit(flipped, False{}))),
      normal_count(n, Prefix.step(cursor, Prefix.split_bit(flipped, True{})))) ==
    Nat.add(normal_count(n, Prefix.step(cursor, False{})), normal_count(n, Prefix.step(cursor, True{}))) : Nat}:
  match flipped:
    case False{}: {==}
    case True{}:
      A.add_comm(normal_count(n, Prefix.step(cursor, True{})), normal_count(n, Prefix.step(cursor, False{})))

def Laws.codec_cap_split_count_equal(n, cursor):
  match n cursor:
    case 0n _: {==}
    case 1n++k Prefix.Cursor{_, _, +scan}:
      +z = Prefix.split_step(cursor, False{})
      +o = Prefix.split_step(cursor, True{})
      Equal.trans(Nat, Nat.add(split_count(k, z), split_count(k, o)),
        Nat.add(normal_count(k, z), normal_count(k, o)), normal_count(1n+k, cursor),
        Query.sum_exact(split_count(k, z), split_count(k, o), normal_count(k, z), normal_count(k, o),
          Laws.codec_cap_split_count_equal(k, z), Laws.codec_cap_split_count_equal(k, o)),
        ordered(k, cursor, Prefix.split_flip(scan)))

def Aligned(+n: Nat, cursor: Prefix.Cursor) -> Data:
  Prefix.Cursor{rows, hole, scan} = cursor
  Normal.unread(rows, hole, n, scan)

def Fits(cursor: Prefix.Cursor) -> Data:
  Prefix.Cursor{rows, hole, _} = cursor
  {Nat.is_le(2n+hole, rows) == True{} : Bool}

def step_aligned(+n: Nat, +cursor: Prefix.Cursor, bit: Bool, fits: Fits(cursor), before: Aligned(1n+n, cursor)) ->
  Aligned(n, Prefix.split_step(cursor, bit)):
  Prefix.Cursor{+rows, +hole, +scan} = cursor
  Normal.codec_cap_prefix_unread_step(rows, hole, fits, n, scan, before, Prefix.split_bit(Prefix.split_flip(scan), bit))

def step_fits(+cursor: Prefix.Cursor, bit: Bool, fits: Fits(cursor)) -> Fits(Prefix.split_step(cursor, bit)):
  Prefix.Cursor{_, _, _} = cursor
  fits

def read_fits(+p: Nat, +cursor: Prefix.Cursor, word: Word(p), fits: Fits(cursor)) -> Fits(Laws.read(p, cursor, word)):
  match p word:
    case 0n WNil{}: fits
    case 1n+k WCon{+bit, tail}: read_fits(k, Prefix.split_step(cursor, bit), tail, step_fits(cursor, bit, fits))

def read_aligned(+p: Nat, +n: Nat, +cursor: Prefix.Cursor, word: Word(p), +fits: Fits(cursor),
  before: Aligned(Nat.add(p, n), cursor)) -> Aligned(n, Laws.read(p, cursor, word)):
  match p word:
    case 0n WNil{}: before
    case 1n+k WCon{+bit, tail}:
      read_aligned(k, n, Prefix.split_step(cursor, bit), tail, step_fits(cursor, bit, fits),
        step_aligned(Nat.add(k, n), cursor, bit, fits, before))

def start_fits(+rows: Nat, +hole: Nat, +columns: Nat, +flag: Bool, fits: {Nat.is_le(2n+hole, rows) == True{} : Bool}) ->
  Fits(Prefix.start_if(rows, hole, columns, flag)):
  match flag:
    case False{}: fits
    case True{}: fits

def start_aligned(+rows: Nat, +hole: Nat, +columns: Nat, +n: Nat, flag: Bool, width: {Nat.mul(columns, rows) == n : Nat}) ->
  Aligned(n, Prefix.start_if(rows, hole, columns, flag)):
  match flag:
    case False{}: Unit{}
    case True{}: width

def aligned_count(+n: Nat, +cursor: Prefix.Cursor, fits: Fits(cursor), live: Aligned(n, cursor)) ->
  {Prefix.mass(cursor) == split_count(n, cursor) : Nat}:
  Prefix.Cursor{+rows, +hole, +scan} = cursor
  Equal.trans(Nat, Prefix.mass(cursor), normal_count(n, cursor), split_count(n, cursor),
    Normal.codec_cap_prefix_count_exact(rows, hole, n, scan, fits, live),
    Equal.sym(Nat, split_count(n, cursor), normal_count(n, cursor), Laws.codec_cap_split_count_equal(n, cursor)))

def Laws.codec_cap_split_prefix_count_exact(rows, hole, columns, p, n, word, fits, width):
  +start = Prefix.start(rows, hole, columns)
  +geom = start_fits(rows, hole, columns, Nat.is_le(2n+hole, rows), fits)
  aligned_count(n, Laws.read(p, start, word), read_fits(p, start, word, geom),
    read_aligned(p, n, start, word, geom,
      start_aligned(rows, hole, columns, Nat.add(p, n), Nat.is_le(2n+hole, rows), width)))

def split_bit_agrees(at_role: Bool, +bit: Bool) ->
  {Prefix.split_bit(at_role, bit) == Normal.role_bit(at_role, True{}, bit) : Bool}:
  match at_role:
    case False{}: {==}
    case True{}: {==}

def read_split_mode(+p: Nat, +rows: Nat, +y: Nat, +scan: Prefix.Scan, +word: Word(p)) ->
  {Laws.read(p, Prefix.Cursor{rows, y, scan}, word) ==
    Prefix.Cursor{rows, y, Normal.read_mode(p, True{}, rows, y, scan, word)} : Prefix.Cursor}:
  match p word:
    case 0n WNil{}: {==}
    case 1n+k WCon{+bit, +tail}:
      +role = Prefix.split_flip(scan)
      +physical = Prefix.split_bit(role, bit)
      +actual = Prefix.scan_step(rows, y, scan, physical)
      +mode = Normal.step_mode(True{}, rows, y, scan, bit)
      Equal.trans(Prefix.Cursor, Laws.read(k, Prefix.Cursor{rows, y, actual}, tail),
        Prefix.Cursor{rows, y, Normal.read_mode(k, True{}, rows, y, actual, tail)},
        Prefix.Cursor{rows, y, Normal.read_mode(k, True{}, rows, y, mode, tail)},
        read_split_mode(k, rows, y, actual, tail),
        Equal.cong(Bool, Prefix.Cursor,
          filled => Prefix.Cursor{rows, y, Normal.read_mode(k, True{}, rows, y, Prefix.scan_step(rows, y, scan, filled), tail)},
          physical, Normal.role_bit(role, True{}, bit), split_bit_agrees(role, bit)))

def split_start(columns: Nat, +bucket: Board.Bucket) ->
  {Prefix.start(20n, Board.highest(bucket), columns) ==
    Prefix.Cursor{20n, Board.highest(bucket), Board.phase_scan(columns, Board.start())} : Prefix.Cursor}:
  match bucket:
    case Board.Hole16{}: {==}
    case Board.Hole17{}: {==}
    case Board.Hole18{}: {==}

def Laws.codec_cap_split_board_acceptance_exact(columns, bucket, word):
  +n = Nat.mul(columns, 20n)
  +y = Board.highest(bucket)
  +start = Board.phase_scan(columns, Board.start())
  +actual = Laws.read(n, Prefix.start(20n, y, columns), word)
  +root = Laws.read(n, Prefix.Cursor{20n, y, start}, word)
  +mode = Normal.read_mode(n, True{}, 20n, y, start, word)
  +phase = Board.parse_mode(columns, bucket, True{}, Board.start(), word)
  +final = Board.phase_scan(0n, phase)
  Equal.trans(Bool, Prefix.accept(actual), Prefix.accept(Prefix.Cursor{20n, y, mode}), Board.phase_accepts(phase),
    Equal.cong(Prefix.Cursor, Bool, cursor => Prefix.accept(cursor), actual, Prefix.Cursor{20n, y, mode},
      Equal.trans(Prefix.Cursor, actual, root, Prefix.Cursor{20n, y, mode},
        Equal.cong(Prefix.Cursor, Prefix.Cursor, cursor => Laws.read(n, cursor, word),
          Prefix.start(20n, y, columns), Prefix.Cursor{20n, y, start}, split_start(columns, bucket)),
        read_split_mode(n, 20n, y, start, word))),
    Equal.trans(Bool, Prefix.accept(Prefix.Cursor{20n, y, mode}), Prefix.accept(Prefix.Cursor{20n, y, final}),
      Board.phase_accepts(phase),
      Equal.cong(Prefix.Scan, Bool, current => Prefix.accept(Prefix.Cursor{20n, y, current}), mode, final,
        Board.codec_cap_board_mode_exact(columns, bucket, True{}, Board.start(), word)),
      BoardProofs.accept_phase(y, phase)))
