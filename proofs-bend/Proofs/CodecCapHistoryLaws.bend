import Base
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapUnionLaws.bend as Union

# 61. Full-height unreachability of filtered words

# Guarantees: the production three-bucket filter rejects every word whose decoded board occurs in a successful game history from empty.
# Why it matters: every accepted exclusion is unreachable under full-height game semantics, including paths through taller intermediate boards.
law codec_two_cap_filter_avoids_game_history:
  for +word: Word(200n)
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for decoded: {Geometry.decode_board(word) == State.state_board(end) : Game.Board}
  for history: History.GameHistory(records, Game.init(), end)
  {Union.accepts_family(Union.read_family(200n, Filter.family_start(), word)) == False{} : Bool}
