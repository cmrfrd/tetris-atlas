import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Game.bend as Game
import ../Tetris/History.bend as History
import ../Tetris/State.bend as State
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecCapMixedLaws.bend as Mixed
import ./CodecCapStatsLaws.bend as Stats

# 80. Preservation of reachable boards by the mixed codec

# Guarantees: every accepted mixed exclusion is a structural catalog entry for every applicable hole budget.
# Why it matters: exact prefix counts of the mixed union can be subtracted from the catalog counts.
law codec_cap_mixed_inside_catalog:
  for +word: Word(200n)
  for +extra: Nat
  for accepted: {Mixed.accepts(Mixed.at(200n, word)) == True{} : Bool}
  {Catalog.structural(Stats.carrier_key(2n+extra), Codec.collect(200n, [], word)) == True{} : Bool}

# Guarantees: the mixed cursor rejects every word whose board is reached by a successful game history from empty.
# Why it matters: an original or split bucket cannot discard a board reachable under the full-height rules.
law codec_cap_mixed_avoids_game_history:
  for +word: Word(200n)
  for +records: +List<History.PlayRecord>
  for +end: Game.State
  for decoded: {Geometry.decode_board(word) == State.state_board(end) : Game.Board}
  for history: History.GameHistory(records, Game.init(), end)
  {Mixed.accepts(Mixed.at(200n, word)) == False{} : Bool}
