import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/PhaseSearch.bend as Q

# 17. Markov state and positional safety

def Subset(+smaller: +List<G.State>, +larger: +List<G.State>) -> Data:
  match smaller:
    case Nil{}: Unit
    case Con{state, rest}: Sigma<&2, &2, {P.member(state, larger) == True{} : Bool}, _ => Subset(rest, larger)>

def ReturnsTo(~D: Data, ~admit: D -> G.State -> Bool, +period: Nat, +ctx: D, +target: +List<G.State>,
  sources: +List<G.State>) -> Data:
  match sources:
    case Nil{}: Unit
    case Con{state, rest}:
      Sigma<&2, &2, {Q.returns(~D, ~admit, period, ctx, target, state) == True{} : Bool},
        _ => ReturnsTo(~D, ~admit, period, ctx, target, rest)>

# Guarantees: no closed subfamily of the starting catalog is lost during elimination.
law phase_search_preserves_closed:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +period: Nat
  for +ctx: D
  for +fuel: Nat
  for +family: +List<G.State>
  for +catalog: +List<G.State>
  for +closed: ReturnsTo(~D, ~admit, period, ctx, family, family)
  for +included: Subset(family, catalog)
  Subset(family, Q.states(Q.iterate(~D, ~admit, fuel, period, ctx, catalog)))

# Guarantees: a pass that keeps the same number of entries kept every source and proved its return.
law phase_search_equal_length_closed:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +period: Nat
  for +ctx: D
  for +catalog: +List<G.State>
  for unchanged: {Nat.is_eq(Q.length(catalog), Q.length(Q.shrink(~D, ~admit, period, ctx, catalog))) == True{} : Bool}
  ReturnsTo(~D, ~admit, period, ctx, catalog, catalog)

def StableFamily(~D: Data, ~admit: D -> G.State -> Bool, period: Nat, ctx: D, result: Q.Search) -> Data:
  match result:
    case Q.Stable{+states}: ReturnsTo(~D, ~admit, period, ctx, states, states)
    case Q.Pending{states}: Empty

# Guarantees: a catalog of N entries stabilizes by pass N plus one and its answer is closed.
law phase_search_stabilizes:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +period: Nat
  for +ctx: D
  for +catalog: +List<G.State>
  StableFamily(~D, ~admit, period, ctx, Q.solve(~D, ~admit, period, ctx, catalog))

# Guarantees: the result never contains a state missing from the starting catalog.
law phase_search_stays_in_catalog:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +period: Nat
  for +ctx: D
  for +fuel: Nat
  for +catalog: +List<G.State>
  Subset(Q.states(Q.iterate(~D, ~admit, fuel, period, ctx, catalog)), catalog)

# Guarantees: an empty solved catalog rules out every inhabited closed subfamily.
law phase_search_empty_excludes:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +period: Nat
  for +ctx: D
  for +head: G.State
  for +rest: +List<G.State>
  for +catalog: +List<G.State>
  for closed: ReturnsTo(~D, ~admit, period, ctx, Con{head, rest}, Con{head, rest})
  for included: Subset(Con{head, rest}, catalog)
  for empty: {Q.solve(~D, ~admit, period, ctx, catalog) == Q.Stable{[]} : Q.Search}
  Empty

# Guarantees: failure to enter the solved family at a given deadline excludes entry into every closed subfamily by that same exact deadline.
law phase_search_entry_refutation:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +period: Nat
  for +ctx: D
  for +deadline: Nat
  for +start: G.State
  for +family: +List<G.State>
  for +catalog: +List<G.State>
  for closed: ReturnsTo(~D, ~admit, period, ctx, family, family)
  for included: Subset(family, catalog)
  for no: {Q.returns(~D, ~admit, deadline, ctx, Q.states(Q.solve(~D, ~admit, period, ctx, catalog)), start) == False{} : Bool}
  {Q.returns(~D, ~admit, deadline, ctx, family, start) == False{} : Bool}

# Guarantees: if one source cannot force entry into a target, it also fails for every subset at the same horizon and under the same admission rule.
# Why it matters: refuting each one-board deletion proves that a successful handoff has no successful proper subset.
law handoff_subset_refutation:
  for ~D: Data
  for ~admit: D -> G.State -> Bool
  for +steps: Nat
  for +ctx: D
  for +source: G.State
  for +smaller: +List<G.State>
  for +larger: +List<G.State>
  for included: Subset(smaller, larger)
  for failed: {Q.returns(~D, ~admit, steps, ctx, larger, source) == False{} : Bool}
  {Q.returns(~D, ~admit, steps, ctx, smaller, source) == False{} : Bool}
