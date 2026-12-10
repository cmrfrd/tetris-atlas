import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/StrategyTable.bend as T
import ../Tetris/Chain.bend as Chain
import ./ChainLink0Table.bend as Link0
import ./StrategyTable.bend as Table
import ./EveryMove.bend as Every

# 08. Online policies and entry
#
# Link 0 of the chain: the empty board hands off into layer 1 against
# every order of the first bag. The strategy is the literal table of
# Proofs/ChainLink0Table.bend, written by scripts/gen-strategy-table.py
# from the native table search (run-family-search.sh table, guided by the
# five-lane opening plan); the checker re-decides it with `T.check`.
#
#   T.check(in layer 1, table0) ─┐
#                                ├─ table_closed ─> F.closed(T.moves(table0), in layer 1, [empty])
#   T.roots(table0, [empty]) ────┘                          │ closed_every_move
#                                                           v
#                                  F.closed(every_move, in layer 1, [empty])
#                                                           │ handoff_intro
#                                                           v
#                                  L.handoff(every_move, in layer 1, layer 0)
#
# The only computed equations are the table facts (the check in short runs). The lift to
# `F.every_move` and the fold into `L.handoff` work on abstract arguments,
# so no `F.closed` term is normalised.

# The proven kernel reduces each def's equations under a fixed fuel, and
# the whole check of table0 exceeds it. The check is therefore proven in
# runs of 4 entries: rest k is the entry list after k runs, run k checks
# its first 4 entries and tail k checks all of rest k. Each equation is a
# short run; `check_take_drop` and `check_split` join them into `T.check`.
#
#   run 0 ─┐          run k ─┐
#          ├─ T.check        ├─ tail k        tail 39: {==}
#   tail 1 ┘          tail k+1 ┘

def table0_rest0() -> +List<T.Entry>:
  T.entries(Link0.table0())

def table0_rest1() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest0(), 4n)

def table0_rest2() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest1(), 4n)

def table0_rest3() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest2(), 4n)

def table0_rest4() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest3(), 4n)

def table0_rest5() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest4(), 4n)

def table0_rest6() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest5(), 4n)

def table0_rest7() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest6(), 4n)

def table0_rest8() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest7(), 4n)

def table0_rest9() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest8(), 4n)

def table0_rest10() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest9(), 4n)

def table0_rest11() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest10(), 4n)

def table0_rest12() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest11(), 4n)

def table0_rest13() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest12(), 4n)

def table0_rest14() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest13(), 4n)

def table0_rest15() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest14(), 4n)

def table0_rest16() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest15(), 4n)

def table0_rest17() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest16(), 4n)

def table0_rest18() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest17(), 4n)

def table0_rest19() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest18(), 4n)

def table0_rest20() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest19(), 4n)

def table0_rest21() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest20(), 4n)

def table0_rest22() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest21(), 4n)

def table0_rest23() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest22(), 4n)

def table0_rest24() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest23(), 4n)

def table0_rest25() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest24(), 4n)

def table0_rest26() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest25(), 4n)

def table0_rest27() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest26(), 4n)

def table0_rest28() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest27(), 4n)

def table0_rest29() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest28(), 4n)

def table0_rest30() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest29(), 4n)

def table0_rest31() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest30(), 4n)

def table0_rest32() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest31(), 4n)

def table0_rest33() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest32(), 4n)

def table0_rest34() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest33(), 4n)

def table0_rest35() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest34(), 4n)

def table0_rest36() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest35(), 4n)

def table0_rest37() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest36(), 4n)

def table0_rest38() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest37(), 4n)

def table0_rest39() -> +List<T.Entry>:
  List.drop(&2, T.Entry, table0_rest38(), 4n)

def table0_run0() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest0(), 4n)) == True{} : Bool}:
  {==}

def table0_run1() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest1(), 4n)) == True{} : Bool}:
  {==}

def table0_run2() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest2(), 4n)) == True{} : Bool}:
  {==}

def table0_run3() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest3(), 4n)) == True{} : Bool}:
  {==}

def table0_run4() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest4(), 4n)) == True{} : Bool}:
  {==}

def table0_run5() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest5(), 4n)) == True{} : Bool}:
  {==}

def table0_run6() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest6(), 4n)) == True{} : Bool}:
  {==}

def table0_run7() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest7(), 4n)) == True{} : Bool}:
  {==}

def table0_run8() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest8(), 4n)) == True{} : Bool}:
  {==}

def table0_run9() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest9(), 4n)) == True{} : Bool}:
  {==}

def table0_run10() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest10(), 4n)) == True{} : Bool}:
  {==}

def table0_run11() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest11(), 4n)) == True{} : Bool}:
  {==}

def table0_run12() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest12(), 4n)) == True{} : Bool}:
  {==}

def table0_run13() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest13(), 4n)) == True{} : Bool}:
  {==}

def table0_run14() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest14(), 4n)) == True{} : Bool}:
  {==}

def table0_run15() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest15(), 4n)) == True{} : Bool}:
  {==}

def table0_run16() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest16(), 4n)) == True{} : Bool}:
  {==}

def table0_run17() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest17(), 4n)) == True{} : Bool}:
  {==}

def table0_run18() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest18(), 4n)) == True{} : Bool}:
  {==}

def table0_run19() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest19(), 4n)) == True{} : Bool}:
  {==}

def table0_run20() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest20(), 4n)) == True{} : Bool}:
  {==}

def table0_run21() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest21(), 4n)) == True{} : Bool}:
  {==}

def table0_run22() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest22(), 4n)) == True{} : Bool}:
  {==}

def table0_run23() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest23(), 4n)) == True{} : Bool}:
  {==}

def table0_run24() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest24(), 4n)) == True{} : Bool}:
  {==}

def table0_run25() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest25(), 4n)) == True{} : Bool}:
  {==}

def table0_run26() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest26(), 4n)) == True{} : Bool}:
  {==}

def table0_run27() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest27(), 4n)) == True{} : Bool}:
  {==}

def table0_run28() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest28(), 4n)) == True{} : Bool}:
  {==}

def table0_run29() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest29(), 4n)) == True{} : Bool}:
  {==}

def table0_run30() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest30(), 4n)) == True{} : Bool}:
  {==}

def table0_run31() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest31(), 4n)) == True{} : Bool}:
  {==}

def table0_run32() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest32(), 4n)) == True{} : Bool}:
  {==}

def table0_run33() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest33(), 4n)) == True{} : Bool}:
  {==}

def table0_run34() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest34(), 4n)) == True{} : Bool}:
  {==}

def table0_run35() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest35(), 4n)) == True{} : Bool}:
  {==}

def table0_run36() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest36(), 4n)) == True{} : Bool}:
  {==}

def table0_run37() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest37(), 4n)) == True{} : Bool}:
  {==}

def table0_run38() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest38(), 4n)) == True{} : Bool}:
  {==}

def table0_tail39() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest39()) == True{} : Bool}:
  {==}

def table0_tail38() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest38()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest38(), 4n, table0_rest39(), {==},
    table0_run38(), table0_tail39())

def table0_tail37() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest37()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest37(), 4n, table0_rest38(), {==},
    table0_run37(), table0_tail38())

def table0_tail36() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest36()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest36(), 4n, table0_rest37(), {==},
    table0_run36(), table0_tail37())

def table0_tail35() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest35()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest35(), 4n, table0_rest36(), {==},
    table0_run35(), table0_tail36())

def table0_tail34() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest34()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest34(), 4n, table0_rest35(), {==},
    table0_run34(), table0_tail35())

def table0_tail33() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest33()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest33(), 4n, table0_rest34(), {==},
    table0_run33(), table0_tail34())

def table0_tail32() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest32()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest32(), 4n, table0_rest33(), {==},
    table0_run32(), table0_tail33())

def table0_tail31() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest31()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest31(), 4n, table0_rest32(), {==},
    table0_run31(), table0_tail32())

def table0_tail30() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest30()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest30(), 4n, table0_rest31(), {==},
    table0_run30(), table0_tail31())

def table0_tail29() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest29()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest29(), 4n, table0_rest30(), {==},
    table0_run29(), table0_tail30())

def table0_tail28() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest28()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest28(), 4n, table0_rest29(), {==},
    table0_run28(), table0_tail29())

def table0_tail27() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest27()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest27(), 4n, table0_rest28(), {==},
    table0_run27(), table0_tail28())

def table0_tail26() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest26()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest26(), 4n, table0_rest27(), {==},
    table0_run26(), table0_tail27())

def table0_tail25() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest25()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest25(), 4n, table0_rest26(), {==},
    table0_run25(), table0_tail26())

def table0_tail24() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest24()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest24(), 4n, table0_rest25(), {==},
    table0_run24(), table0_tail25())

def table0_tail23() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest23()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest23(), 4n, table0_rest24(), {==},
    table0_run23(), table0_tail24())

def table0_tail22() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest22()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest22(), 4n, table0_rest23(), {==},
    table0_run22(), table0_tail23())

def table0_tail21() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest21()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest21(), 4n, table0_rest22(), {==},
    table0_run21(), table0_tail22())

def table0_tail20() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest20()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest20(), 4n, table0_rest21(), {==},
    table0_run20(), table0_tail21())

def table0_tail19() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest19()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest19(), 4n, table0_rest20(), {==},
    table0_run19(), table0_tail20())

def table0_tail18() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest18()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest18(), 4n, table0_rest19(), {==},
    table0_run18(), table0_tail19())

def table0_tail17() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest17()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest17(), 4n, table0_rest18(), {==},
    table0_run17(), table0_tail18())

def table0_tail16() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest16()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest16(), 4n, table0_rest17(), {==},
    table0_run16(), table0_tail17())

def table0_tail15() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest15()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest15(), 4n, table0_rest16(), {==},
    table0_run15(), table0_tail16())

def table0_tail14() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest14()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest14(), 4n, table0_rest15(), {==},
    table0_run14(), table0_tail15())

def table0_tail13() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest13()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest13(), 4n, table0_rest14(), {==},
    table0_run13(), table0_tail14())

def table0_tail12() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest12()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest12(), 4n, table0_rest13(), {==},
    table0_run12(), table0_tail13())

def table0_tail11() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest11()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest11(), 4n, table0_rest12(), {==},
    table0_run11(), table0_tail12())

def table0_tail10() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest10()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest10(), 4n, table0_rest11(), {==},
    table0_run10(), table0_tail11())

def table0_tail9() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest9()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest9(), 4n, table0_rest10(), {==},
    table0_run9(), table0_tail10())

def table0_tail8() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest8()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest8(), 4n, table0_rest9(), {==},
    table0_run8(), table0_tail9())

def table0_tail7() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest7()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest7(), 4n, table0_rest8(), {==},
    table0_run7(), table0_tail8())

def table0_tail6() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest6()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest6(), 4n, table0_rest7(), {==},
    table0_run6(), table0_tail7())

def table0_tail5() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest5()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest5(), 4n, table0_rest6(), {==},
    table0_run5(), table0_tail6())

def table0_tail4() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest4()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest4(), 4n, table0_rest5(), {==},
    table0_run4(), table0_tail5())

def table0_tail3() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest3()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest3(), 4n, table0_rest4(), {==},
    table0_run3(), table0_tail4())

def table0_tail2() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest2()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest2(), 4n, table0_rest3(), {==},
    table0_run2(), table0_tail3())

def table0_tail1() -> {T.check_entries(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest1()) == True{} : Bool}:
  Table.check_take_drop(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), table0_rest1(), 4n, table0_rest2(), {==},
    table0_run1(), table0_tail2())

def table0_checked() -> {T.check(~(board => Boards.has(Chain.layer1(), board)), Link0.table0()) == True{} : Bool}:
  Table.check_split(~(board => Boards.has(Chain.layer1(), board)), Link0.table0(), List.take(&2, T.Entry, table0_rest0(), 4n), table0_rest1(), {==},
    table0_run0(), table0_tail1())

def table0_rooted() -> {T.roots(Link0.table0(), Boards.boards(Chain.layer0())) == True{} : Bool}:
  {==}

# The proven kernel reads a template instance at the normal form of its `~`
# arguments, so `table_closed` at `~Link0.table0()` states its premises about
# the literal table, while the two facts above name `Link0.table0()`. Matching
# them by unfolding would evaluate the whole check under one fuel budget.
# These transports rewrite along the cheap equation between the name and the
# literal instead; in bend2 both sides are the same term.
def checked_at(~table: T.Table, ~mem: G.Board -> Bool, same: {Link0.table0() == table : T.Table},
  checked: {T.check(~mem, Link0.table0()) == True{} : Bool}) -> {T.check(~mem, table) == True{} : Bool}:
  %same : {T.check(~mem, _) == True{} : Bool}
  checked

def rooted_at(~table: T.Table, same: {Link0.table0() == table : T.Table},
  rooted: {T.roots(Link0.table0(), Boards.boards(Chain.layer0())) == True{} : Bool}) ->
  {T.roots(table, Boards.boards(Chain.layer0())) == True{} : Bool}:
  %same : {T.roots(_, Boards.boards(Chain.layer0())) == True{} : Bool}
  rooted

# Guarantees: from the empty board with a full bag ahead, the stored table answers every order of the bag and every end board is in layer 1.
# Why it matters: this is link 0 under the table's own candidates, the input to the lift below.
law link0_table:
  {F.closed(~T.moves(Link0.table0()), ~(board => Boards.has(Chain.layer1(), board)), Boards.boards(Chain.layer0())) == True{} : Bool}
def link0_table():
  Table.table_closed(~Link0.table0(), ~(board => Boards.has(Chain.layer1(), board)), Boards.boards(Chain.layer0()),
    checked_at(~Link0.table0(), ~(board => Boards.has(Chain.layer1(), board)), {==}, table0_checked()),
    rooted_at(~Link0.table0(), {==}, table0_rooted()))

# Guarantees: a closed list of a layer's boards is a handoff of that layer, for any candidates and landing test.
# Why it matters: unfolds `L.handoff` with the layer abstract, so a concrete link never normalises `F.closed`.
law handoff_intro:
  for ~cands: G.Turn -> +List<P.AtlasMove>
  for ~into: G.Board -> Bool
  for from: Boards.BoardSet
  for closed: {F.closed(~cands, ~into, Boards.boards(from)) == True{} : Bool}
  {L.handoff(~cands, ~into, from) == True{} : Bool}
def handoff_intro(cands, into, from, closed):
  closed

# Guarantees: the empty board, with a full bag ahead, wins that bag against every order under every rotation at every column, and every end board is in layer 1.
# Why it matters: link 0 of the chain, the first certified bag from the new game into a listed layer.
law link0:
  {L.handoff(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)), Chain.layer0()) == True{} : Bool}
def link0():
  handoff_intro(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)), Chain.layer0(),
    Every.closed_every_move(~T.moves(Link0.table0()), ~(board => Boards.has(Chain.layer1(), board)),
      Boards.boards(Chain.layer0()), link0_table()))
