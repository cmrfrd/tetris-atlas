import Base
import ../Tetris/CodecCapPrefix.bend as Prefix
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State
import ./CodecCapBoardLaws.bend as Board
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapSplitLaws.bend as Split

# 75. Physical geometry of split-hole exclusions

def accepts(+bucket: Board.Bucket, word: Word(200n)) -> Bool:
  Prefix.accept(Split.read(200n, Prefix.start(20n, Board.highest(bucket), 10n), word))

# Guarantees: a split-hole word accepted by any full-height bucket decodes to the backward-closed two-cap geometry.
# Why it matters: the geometry concerns cells on the actual decoded board.
law codec_cap_split_word_physical_member:
  for +bucket: Board.Bucket
  for +word: Word(200n)
  for accepted: {accepts(bucket, word) == True{} : Bool}
  Geometry.PhysicalMember<Geometry.decode_board(word)>

# Guarantees: no decoded board reached from empty can be accepted by a split-hole bucket.
# Why it matters: filtering by the split-hole scanner preserves every reachable board, even for plays through the full height.
law codec_cap_split_filter_avoids_game_history:
  for +bucket: Board.Bucket
  for +word: Word(200n)
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for decoded: {Geometry.decode_board(word) == State.state_board(end) : Game.Board}
  for history: History.GameHistory(records, Game.init(), end)
  {accepts(bucket, word) == False{} : Bool}
