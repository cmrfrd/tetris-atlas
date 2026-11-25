import Base
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/ReturnSearch.bend as S
import ./Equality.bend as E
import ./Return.bend as ReturnProof

def rest(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) ->
  {Bool.and(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state)))) == True{} : Bool}:
  E.and_right(S.within(state), Bool.and(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state)))), accepted)

def root_height(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) -> {S.within(state) == True{} : Bool}:
  E.and_left(S.within(state), Bool.and(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state)))), accepted)

def edge_height(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) -> {S.edges_within(tree) == True{} : Bool}:
  E.and_left(S.edges_within(tree), Bool.and(D.nonempty(tree),
    Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
    rest(tree, state, accepted))

def progress(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) -> {D.nonempty(tree) == True{} : Bool}:
  E.and_left(D.nonempty(tree), Bool.and(D.bounded(tree, S.placement_cap()),
    R.check(tree, R.Boundary{1n}, state)),
    E.and_right(S.edges_within(tree), Bool.and(D.nonempty(tree),
      Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
      rest(tree, state, accepted)))

def limit(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) ->
  {D.bounded(tree, S.placement_cap()) == True{} : Bool}:
  E.and_left(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state),
    E.and_right(D.nonempty(tree), Bool.and(D.bounded(tree, S.placement_cap()),
      R.check(tree, R.Boundary{1n}, state)),
      E.and_right(S.edges_within(tree), Bool.and(D.nonempty(tree),
        Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
        rest(tree, state, accepted))))

def replay(+tree: R.ReturnTree, +state: G.State,
  accepted: {S.accept(tree, state) == True{} : Bool}) ->
  R.Meaning(tree, R.Boundary{1n}, state):
  ReturnProof.sound(tree, R.Boundary{1n}, state,
    E.and_right(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state),
      E.and_right(D.nonempty(tree), Bool.and(D.bounded(tree, S.placement_cap()),
        R.check(tree, R.Boundary{1n}, state)),
        E.and_right(S.edges_within(tree), Bool.and(D.nonempty(tree),
          Bool.and(D.bounded(tree, S.placement_cap()), R.check(tree, R.Boundary{1n}, state))),
          rest(tree, state, accepted)))))

def checked_entry(+roots: +List<S.RootWitness>,
  checked: {S.verified(S.Candidate{roots}) == True{} : Bool}) -> {S.entry(roots) == True{} : Bool}:
  E.and_left(S.entry(roots), Bool.and(S.check_roots(roots, S.root_boards(roots)),
    S.consistent(S.all_choices(roots, []))), checked)

def checked_roots(+roots: +List<S.RootWitness>,
  checked: {S.verified(S.Candidate{roots}) == True{} : Bool}) ->
  {S.check_roots(roots, S.root_boards(roots)) == True{} : Bool}:
  E.and_left(S.check_roots(roots, S.root_boards(roots)), S.consistent(S.all_choices(roots, [])),
    E.and_right(S.entry(roots), Bool.and(S.check_roots(roots, S.root_boards(roots)),
      S.consistent(S.all_choices(roots, []))), checked))

def checked_choices(+roots: +List<S.RootWitness>,
  checked: {S.verified(S.Candidate{roots}) == True{} : Bool}) ->
  {S.consistent(S.all_choices(roots, [])) == True{} : Bool}:
  E.and_right(S.check_roots(roots, S.root_boards(roots)), S.consistent(S.all_choices(roots, [])),
    E.and_right(S.entry(roots), Bool.and(S.check_roots(roots, S.root_boards(roots)),
      S.consistent(S.all_choices(roots, []))), checked))
