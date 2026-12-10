import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/StrategyTable.bend as T
import ./StrategyTable.bend as Table
import ./FamilyEntry.bend as Entry
import ./ReturnBranches.bend as Branches

# 08. Online policies and entry
#
# The table form of the two-obligation reduction. The family is the board
# set `rest` with the empty board inserted; its test is `Boards.has` on that
# set and its member list is `Boards.boards` of it. A strategy table that
# passes the flat check against that test and stores the exhausted-bag state
# of every member closes the family, and `closed_family_plays_forever`
# derives entry from the empty board's membership.
#
#   T.check(has, table) ─┐
#                        ├─ table_closed ─> F.closed(moves, has, boards)
#   T.roots(table, ...) ─┘                         │ closed_family_plays_forever
#                                                  v
#                                             InfinitePlay
#
# The proof only composes laws: no equation between `F.closed`, `F.wins` or
# `T.check` terms is computed, so each concrete instance stays cheap.

# Guarantees: a strategy table that passes the flat check against a board set holding the empty board, and stores the exhausted-bag state of every board in that set, plays forever under every legal draw sequence from the new game.
# Why it matters: the open theorem reduces to one flat table check and one Boolean root test, with no separate entry or start premise.
law table_closed_family_plays_forever:
  for ~table: T.Table
  for ~rest: Boards.BoardSet
  for +checked: {T.check(~(board => Boards.has(Boards.insert(rest, G.empty()), board)), table) == True{} : Bool}
  for rooted: {T.roots(table, Boards.boards(Boards.insert(rest, G.empty()))) == True{} : Bool}
  Branches.InfinitePlay()

def table_closed_family_plays_forever(table, rest, checked, rooted):
  Entry.closed_family_plays_forever(~T.moves(table), ~rest,
    Table.table_closed(~table, ~(board => Boards.has(Boards.insert(rest, G.empty()), board)),
      Boards.boards(Boards.insert(rest, G.empty())), checked, rooted))
