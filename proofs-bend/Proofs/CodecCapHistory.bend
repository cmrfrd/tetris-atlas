import Base
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./CapFamily.bend as Caps
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapDisjointLaws.bend as Disjoint
import ./CodecCapGeometry.bend as GeometryProofs
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapHistoryLaws.bend as Laws
import ./CodecCapUnion.bend as UnionProofs
import ./CodecCapUnionLaws.bend as Union
import ./CodecReachability.bend as ReachProofs
import ./CodecReachabilityLaws.bend as Reach

def accepted_by(+bucket: Board.Bucket, +word: Word(200n)) -> Bool:
  Prefix.accept(Disjoint.read_root(200n, bucket, word))

type AcceptedBucket<-word: Word(200n)> is Data:
  AcceptedBucket{bucket: Board.Bucket, evidence: {accepted_by(bucket, word) == True{} : Bool}}

def find_bucket(+word: Word(200n), +a: Bool, +b: Bool, +c: Bool,
  at16: {accepted_by(Board.Hole16{}, word) == a : Bool},
  at17: {accepted_by(Board.Hole17{}, word) == b : Bool},
  at18: {accepted_by(Board.Hole18{}, word) == c : Bool},
  any: {Bool.or(a, Bool.or(b, c)) == True{} : Bool}) -> AcceptedBucket<word>:
  match a b c:
    case True{} _ _: AcceptedBucket{Board.Hole16{}, at16}
    case False{} True{} _: AcceptedBucket{Board.Hole17{}, at17}
    case False{} False{} True{}: AcceptedBucket{Board.Hole18{}, at18}
    case False{} False{} False{}: Empty.absurd(AcceptedBucket<word>, A.false_true(any))

def locate_bucket(+word: Word(200n), yes: {Union.accepts_family(Union.read_family(200n, Filter.family_start(), word)) == True{} : Bool}) ->
  AcceptedBucket<word>:
  +cursor = Union.read_family(200n, Filter.family_start(), word)
  +parts = UnionProofs.after(200n, word)
  +same = UnionProofs.projection(200n, Prefix.start(20n, 16n, 10n), Prefix.start(20n, 17n, 10n), Prefix.start(20n, 18n, 10n), word)
  +hit = Equal.trans(Bool, Union.accepts_family(parts), Union.accepts_family(cursor), True{},
    Equal.cong(Filter.BucketCursor, Bool, current => Union.accepts_family(current),
      parts, cursor, Equal.sym(Filter.BucketCursor, cursor, parts, same)), yes)
  find_bucket(word, accepted_by(Board.Hole16{}, word), accepted_by(Board.Hole17{}, word),
    accepted_by(Board.Hole18{}, word), {==}, {==}, {==}, hit)

def cannot_match(+board: Game.Board, +records: +List<History.PlayRecord>, +end: Game.State,
  decoded: {board == State.state_board(end) : Game.Board},
  history: History.GameHistory(records, Game.init(), end), member: Geometry.PhysicalMember<board>) -> Empty:
  match member:
    case Geometry.PhysicalMember{+pattern, witness}:
      +present = Caps.member(pattern, State.state_board(end))
      +absent = Reach.codec_two_cap_geometry_unreachable(pattern, records, end, history)
      +impossible = Equal.trans(Bool, False{}, present, True{}, Equal.sym(Bool, present, False{}, absent),
        Equal.trans(Bool, present, Caps.member(pattern, board), True{},
          Equal.cong(Game.Board, Bool, b => Caps.member(pattern, b), State.state_board(end), board,
            Equal.sym(Game.Board, board, State.state_board(end), decoded)), witness))
      A.false_true(impossible)

def contradicted_bucket(+word: Word(200n), +records: +List<History.PlayRecord>, +end: Game.State,
  decoded: {Geometry.decode_board(word) == State.state_board(end) : Game.Board},
  history: History.GameHistory(records, Game.init(), end), chosen: AcceptedBucket<word>) -> Empty:
  match chosen:
    case AcceptedBucket{bucket, evidence}:
      cannot_match(Geometry.decode_board(word), records, end, decoded, history, Geometry.codec_cap_word_physical_member(bucket, word, evidence))

def acceptance(+word: Word(200n)) -> Bool:
  Union.accepts_family(Union.read_family(200n, Filter.family_start(), word))

def exclude_if(+word: Word(200n), +records: +List<History.PlayRecord>, +end: Game.State,
  decoded: {Geometry.decode_board(word) == State.state_board(end) : Game.Board},
  history: History.GameHistory(records, Game.init(), end), hit: Bool, actual: {acceptance(word) == hit : Bool}) ->
  {acceptance(word) == False{} : Bool}:
  match hit:
    case False{}: actual
    case True{}: Empty.absurd({acceptance(word) == False{} : Bool},
      contradicted_bucket(word, records, end, decoded, history, locate_bucket(word, actual)))

def Laws.codec_two_cap_filter_avoids_game_history(word, records, end, decoded, history):
  exclude_if(word, records, end, decoded, history, acceptance(word), {==})
