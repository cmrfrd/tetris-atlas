import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapEarlierLaws.bend as Earlier
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapHistory.bend as HistoryProofs
import ./CodecCapHistoryLaws.bend as OriginalHistory
import ./CodecCapMixed.bend as MixedProofs
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapMixedSafetyLaws.bend as Laws
import ./CodecCapSplitPhysical.bend as SplitProofs
import ./CodecCapSplitPhysicalLaws.bend as Split
import ./CodecCapSplitStats.bend as SplitStatsProofs
import ./CodecCapSplitStatsLaws.bend as SplitStats
import ./CodecCapStats.bend as OriginalStatsProofs
import ./CodecCapStatsLaws.bend as Stats
import ./CodecCapUnionLaws.bend as Union

type Dropped<-word: Word(200n)> is Data:
  Original{accepted: {Union.accepts_family(Earlier.at(200n, word)) == True{} : Bool}}
  Split{bucket: Board.Bucket, accepted: {Split.accepts(bucket, word) == True{} : Bool}}

def pick_split(+word: Word(200n), +a: Bool, +b: Bool, +c: Bool,
  at16: {Split.accepts(Board.Hole16{}, word) == a : Bool},
  at17: {Split.accepts(Board.Hole17{}, word) == b : Bool},
  at18: {Split.accepts(Board.Hole18{}, word) == c : Bool},
  accepted: {Bool.or(a, Bool.or(b, c)) == True{} : Bool}) -> Dropped<word>:
  match a b c:
    case True{} _ _: Split{Board.Hole16{}, at16}
    case False{} True{} _: Split{Board.Hole17{}, at17}
    case False{} False{} True{}: Split{Board.Hole18{}, at18}
    case False{} False{} False{}: Empty.absurd(Dropped<word>, A.false_true(accepted))

def choose(+word: Word(200n), original: Bool,
  flag: {Union.accepts_family(Earlier.at(200n, word)) == original : Bool},
  accepted: {Bool.or(original, Union.accepts_family(MixedProofs.split_root(200n, word))) == True{} : Bool}) -> Dropped<word>:
  match original:
    case True{}: Original{flag}
    case False{}: pick_split(word, Split.accepts(Board.Hole16{}, word), Split.accepts(Board.Hole17{}, word),
      Split.accepts(Board.Hole18{}, word), {==}, {==}, {==}, accepted)

def locate(+word: Word(200n), accepted: {Mixed.accepts(Mixed.at(200n, word)) == True{} : Bool}) -> Dropped<word>:
  +cursor = Mixed.at(200n, word)
  +parts = MixedProofs.normalized(200n, word)
  +same = MixedProofs.at_components(200n, word)
  +projection = Equal.cong(Filter.MixedCursor, Bool, Mixed.accepts, parts, cursor,
    Equal.sym(Filter.MixedCursor, cursor, parts, same))
  choose(word, Union.accepts_family(Earlier.at(200n, word)), {==},
    Equal.trans(Bool, Mixed.accepts(parts), Mixed.accepts(cursor), True{}, projection, accepted))

def inside(+word: Word(200n), +extra: Nat, dropped: Dropped<word>) ->
  {Catalog.structural(Stats.carrier_key(2n+extra), Codec.collect(200n, [], word)) == True{} : Bool}:
  match dropped:
    case Original{accepted}: Stats.codec_two_cap_filter_inside_catalog(word, extra, accepted)
    case Split{bucket, accepted}: SplitStats.codec_cap_split_inside_catalog(bucket, word, extra, accepted)

def Laws.codec_cap_mixed_inside_catalog(word, extra, accepted):
  inside(word, extra, locate(word, accepted))

def opposite(+a: Bool, no: {a == False{} : Bool}, yes: {a == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, a, True{}, Equal.sym(Bool, a, False{}, no), yes))

def excludes_reached(+word: Word(200n), +records: +List<History.PlayRecord>, +end: Game.State,
  same: {Geometry.decode_board(word) == State.state_board(end) : Game.Board},
  history: History.GameHistory(records, Game.init(), end), dropped: Dropped<word>) -> Empty:
  match dropped:
    case Original{accepted}: opposite(Union.accepts_family(Earlier.at(200n, word)),
      OriginalHistory.codec_two_cap_filter_avoids_game_history(word, records, end, same, history), accepted)
    case Split{+bucket, accepted}: opposite(Split.accepts(bucket, word),
      Split.codec_cap_split_filter_avoids_game_history(bucket, word, records, end, same, history), accepted)

def reject_history(+word: Word(200n), +records: +List<History.PlayRecord>, +end: Game.State,
  same: {Geometry.decode_board(word) == State.state_board(end) : Game.Board},
  history: History.GameHistory(records, Game.init(), end), accepted: Bool,
  exact: {Mixed.accepts(Mixed.at(200n, word)) == accepted : Bool}) ->
  {Mixed.accepts(Mixed.at(200n, word)) == False{} : Bool}:
  match accepted:
    case False{}: exact
    case True{}: Empty.absurd({Mixed.accepts(Mixed.at(200n, word)) == False{} : Bool},
      excludes_reached(word, records, end, same, history, locate(word, exact)))

def Laws.codec_cap_mixed_avoids_game_history(word, records, end, decoded, history):
  reject_history(word, records, end, decoded, history, Mixed.accepts(Mixed.at(200n, word)), {==})
