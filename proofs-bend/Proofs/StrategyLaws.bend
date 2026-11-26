import Base
import ../Tetris/InversePartition.bend as InversePartition
import ../Tetris/InverseState.bend as InverseState
import ../Tetris/Game.bend as Game
import ../Tetris/Reflection.bend as Reflection
import ../Tetris/ReflectionPolicy.bend as ReflectionPolicy
import ../Tetris/PolicyShards.bend as PolicyShards
import ../Tetris/PolicyEntry.bend as PolicyEntry
import ../Tetris/State.bend as State
import ../Tetris/Cells.bend as Cells
import ../Tetris/Placement.bend as Placement
import ../Tetris/History.bend as History
import ../Tetris/Equality.bend as EqualitySpec
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/FiveBag.bend as FiveBagSpec
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnDag.bend as ReturnDag
import ../Tetris/ReturnBank.bend as ReturnBank
import ../Tetris/ReturnCursor.bend as ReturnCursor
import ../Tetris/ReturnGraphBank.bend as ReturnGraphBank
import ../Tetris/SharedReturnGraph.bend as SharedReturnGraph
import ../Tetris/BoundedReturnDag.bend as BoundedReturnDag
import ../Tetris/Solid.bend as Solid
import ../Tetris/Potential.bend as Potential
import ./RegionalBudget.bend as RegionalBudget
import ./FloorBarrier.bend as FloorBarrier
import ../Tetris/BoundaryKey.bend as BoundaryKey
import ../Tetris/Occupancy.bend as Occupancy
import ../Tetris/RowRestore.bend as RowRestore
import ../Tetris/ParentRestore.bend as ParentRestore
import ../Tetris/Submasks.bend as Submasks
import ../Tetris/InverseGrid.bend as Inverse

# 08. Online policies and entry

# Guarantees: a successful response chosen on a reflected turn plays on the physical board.
# Why it matters: one stored response can cover either orientation without future-piece input.
law reflection_policy_reply:
  for +state: Game.State
  for +piece: Game.Piece
  for +proxy: Game.Turn
  for +choice: Policy.AtlasMove
  for +next: Game.State
  for +lines: Nat
  for drawn: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>}
  for played: {Policy.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome}
  {ReflectionPolicy.replay(state, piece, choice) == Some{Game.Played{Reflection.state(next), lines}} : Maybe<&2, Game.Outcome>}

# Guarantees: a successful reflected reply inherits orbit membership of the representative successor.
# Why it matters: checking successors needs one stored state per mirrored pair.
law reflection_policy_orbit_step:
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for +proxy: Game.Turn
  for +choice: Policy.AtlasMove
  for +next: Game.State
  for +lines: Nat
  for drawn: {Game.draw(Reflection.state(state), Reflection.piece(piece)) == Some{proxy} : Maybe<&2, Game.Turn>}
  for played: {Policy.play_move(proxy, choice) == Game.Played{next, lines} : Game.Outcome}
  for member: {ReflectionPolicy.orbit_member(next, representatives) == True{} : Bool}
  ReflectionPolicy.OrbitStep(representatives, ReflectionPolicy.replay(state, piece, choice))

# A checked representative policy covers the physical step after every legal draw.
law reflection_policy_closed_step:
  for +policy: +List<Policy.AtlasRule>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {ReflectionPolicy.closed(policy, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  ReflectionPolicy.OrbitContinuation(representatives, ReflectionPolicy.advance(policy, representatives, state, piece))

# Every finite legal prefix stays safe from any state in the checked orbits.
law reflection_policy_closed_prefix:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +checked: {ReflectionPolicy.closed(policy, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  {ReflectionPolicy.run(pieces, policy, representatives)(state) == True{} : Bool}

# New-game safety uses the actual empty board and full bag.
law reflection_policy_closed_new_game:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +representatives: +List<Game.State>
  for +checked: {ReflectionPolicy.closed(policy, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(Game.init(), representatives) == True{} : Bool}
  {ReflectionPolicy.run(pieces, policy, representatives)(Game.init()) == True{} : Bool}

# Check results from one policy shard and the remaining shards combine over the same universe.
# Why it matters: a coordinator can combine independently checked local obligations.
law policy_shards_join:
  for +local: +List<Game.State>
  for +policy: +List<Policy.AtlasRule>
  for +rest: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for head: {ReflectionPolicy.check_entries(local, policy, representatives) == True{} : Bool}
  for tail: {PolicyShards.check_shards(rest, representatives) == True{} : Bool}
  {PolicyShards.check_shards(Con{PolicyShards.Shard{local, policy}, rest}, representatives) == True{} : Bool}

# Each legal draw from a covered orbit plays safely using a checked local shard.
# Why it matters: reply tables can be checked separately against the same global set.
law policy_shards_closed_step:
  for +shards: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {PolicyShards.closed(shards, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  ReflectionPolicy.OrbitContinuation(representatives, PolicyShards.advance(shards, state, piece))

# Every finite legal prefix from an included orbit stays safe across shard changes.
# Why it matters: local policy proofs compose for arbitrary sequences of bags.
law policy_shards_closed_prefix:
  for +pieces: +List<Game.Piece>
  for +shards: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for +state: Game.State
  for +checked: {PolicyShards.closed(shards, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, representatives) == True{} : Bool}
  {PolicyShards.run(pieces, shards)(state) == True{} : Bool}

# A checked partitioned policy covers the actual empty board when its orbit is included.
# Why it matters: the opening needs the canonical full bag.
law policy_shards_closed_new_game:
  for +pieces: +List<Game.Piece>
  for +shards: +List<PolicyShards.Shard>
  for +representatives: +List<Game.State>
  for +checked: {PolicyShards.closed(shards, representatives) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(Game.init(), representatives) == True{} : Bool}
  {PolicyShards.run(pieces, shards)(Game.init()) == True{} : Bool}

# A checked entry plan reaches the target orbit set after enough legal draws.
# A shorter prefix may wait. A rejected draw must come from the actual bag.
law policy_entry_arrival:
  for +plan: PolicyEntry.Plan
  for +pieces: +List<Game.Piece>
  for +safe: +List<Game.State>
  for +state: Game.State
  for +checked: {PolicyEntry.checked(plan, safe) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(state, PolicyEntry.start(plan, safe)) == True{} : Bool}
  PolicyEntry.Entered(safe, PolicyEntry.enough(plan, pieces), PolicyEntry.enter(plan, pieces)(state))

# An entry plan and a closed policy together cover every legal prefix from a new game.
# Why it matters: the empty board can be outside the recurring set.
law policy_entry_new_game:
  for +plan: PolicyEntry.Plan
  for +pieces: +List<Game.Piece>
  for +safe: +List<Game.State>
  for +shards: +List<PolicyShards.Shard>
  for checked: {PolicyEntry.checked(plan, safe) == True{} : Bool}
  for member: {ReflectionPolicy.orbit_member(Game.init(), PolicyEntry.start(plan, safe)) == True{} : Bool}
  for closed: {PolicyShards.closed(shards, safe) == True{} : Bool}
  {PolicyEntry.survives(PolicyEntry.enter(plan, pieces)(Game.init()), shards) == True{} : Bool}

# A stored exact state is found anywhere in the policy's representative list.
law policy_member_complete:
  for +nodes: +List<Game.State>
  for +state: Game.State
  for found: Policy.Member(state, nodes)
  {Policy.member(state, nodes) == True{} : Bool}

# The head response takes priority whenever it matches the current visible turn.
law policy_choose_first_match:
  for +turn: Game.Turn
  for +key: Game.Turn
  for +move: Policy.AtlasMove
  for +rest: +List<Policy.AtlasRule>
  for same: {Policy.turn_same(turn, key) == True{} : Bool}
  {Policy.choose(Con{Policy.AtlasRule{key, move}, rest}, turn) == move : Policy.AtlasMove}

# Guarantees: the finite-certificate state comparator accepts exactly equal boards and remaining masks, across all stored bits.
# Why it matters: finite membership and policy closure must not silently identify distinct physical or bag states.
law state_equality_exact:
  for +left: Game.State
  for +right: Game.State
  ({EqualitySpec.state_same(left, right) == True{} : Bool} -> {left == right : Game.State}) &
  ({left == right : Game.State} -> {EqualitySpec.state_same(left, right) == True{} : Bool})

# Guarantees: The selected-policy predecessor Boolean is equivalent to successful in-set responses for all seven current-piece cases.
# Why it matters: A policy table fixes each response from the visible turn, before any later draw; this checks that witness policy, not existence over all possible policies.
law policy_predecessor_exact:
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  ({Policy.predecessor(policy, nodes, state) == True{} : Bool} -> Policy.Local(policy, nodes, state)) &
  (Policy.Local(policy, nodes, state) -> {Policy.predecessor(policy, nodes, state) == True{} : Bool})

# Guarantees: Every member of an accepted finite certificate has a live normalized board and a seven-bit bag subset.
# Why it matters: Malformed or terminal bag encodings must not pass by rejecting every draw.
law closed_policy_admitted:
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  for checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for membership: {Policy.member(state, nodes) == True{} : Bool}
  Policy.Admitted(state)

# Guarantees: Every available current draw from a member of an accepted certificate receives a successful policy move returning a member.
# Why it matters: This is actual executable online closure, including bag consumption/refill and complete successor state.
law closed_policy_response:
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  for +piece: Game.Piece
  for checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for membership: {Policy.member(state, nodes) == True{} : Bool}
  Policy.GoodDraw(policy, nodes, Game.draw(state, piece))

# Guarantees: One fixed accepted lookup policy survives every finite legal draw prefix from every member.
# Why it matters: Induction uses the same table at every step; illegal draw prefixes impose no future obligation.
law closed_policy_all_prefixes:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +state: Game.State
  for +checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for membership: {Policy.member(state, nodes) == True{} : Bool}
  {Policy.run(pieces, policy)(state) == True{} : Bool}

# Guarantees: An accepted certificate containing init protects every finite legal prefix from the actual new game under one fixed policy.
# Why it matters: This is conditional certificate soundness; an actual nonempty accepting certificate and initial membership still must be supplied.
law closed_policy_new_game:
  for +pieces: +List<Game.Piece>
  for +policy: +List<Policy.AtlasRule>
  for +nodes: +List<Game.State>
  for +checked: {Policy.closed_check(policy, nodes) == True{} : Bool}
  for initial: {Policy.member(Game.init(), nodes) == True{} : Bool}
  {Policy.run(pieces, policy)(Game.init()) == True{} : Bool}

# Guarantees: The existential predecessor accepts exactly when each available current piece has a successful in-set response among the 40 candidate actions.
# Why it matters: The environment chooses the current piece before a move is chosen; unavailable draws are excluded and no later draw enters the check.
law controllable_predecessor_exact:
  for +nodes: +List<Game.State>
  for +state: Game.State
  ({Predecessor.cpre(nodes, state) == True{} : Bool} -> Predecessor.Meaning(nodes, state)) &
  (Predecessor.Meaning(nodes, state) -> {Predecessor.cpre(nodes, state) == True{} : Bool})

# 09. Return certificates

# Guarantees: Accepting a finite return tree gives admitted states, successful actual responses for every legal next piece, and a target at every reached leaf.
# Why it matters: Parallel producers must supply one online branching strategy; separate plans chosen with knowledge of future bag orders cannot satisfy this contract. Target closure is a separate obligation.
law return_tree_sound:
  for +tree: Return.ReturnTree
  for +goal: Return.ReturnTarget
  for +state: Game.State
  for checked: {Return.check(tree, goal, state) == True{} : Bool}
  Return.Meaning(tree, goal, state)

# Guarantees: For any board and target, a nonempty Respond program has the same checker result from an exhausted mask as from a full bag, with identical edges and descendants.
# Why it matters: A reusable return program must take its next draw through the actual refill transition. This equality does not assert acceptance, and does not apply to an immediately finishing program.
law return_tree_refills:
  for +board: Game.Board
  for +goal: Return.ReturnTarget
  for +o: Return.ReturnEdge
  for +i: Return.ReturnEdge
  for +s: Return.ReturnEdge
  for +z: Return.ReturnEdge
  for +t: Return.ReturnEdge
  for +l: Return.ReturnEdge
  for +j: Return.ReturnEdge
  {Return.check(Return.Respond{o, i, s, z, t, l, j}, goal, Game.State{board, 0}) ==
   Return.check(Return.Respond{o, i, s, z, t, l, j}, goal, Game.State{board, 127}) : Bool}

# Guarantees: Every accepted postorder graph supplies a nonempty checked online return tree from the exact requested state, with structural response depth at most the supplied bound.
# Why it matters: Shared finite certificates must justify real online play and finite progress before their target can be used in a continuing strategy; target closure is still separate.
law return_graph_sound:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  for checked: {ReturnDag.accepts(nodes, goal, root, state, depth) == True{} : Bool}
  ReturnDag.Program(goal, state, depth)

# Guarantees: Checking a postorder graph supplies a separate nonempty finite return program for every listed row, including rows unreachable from another selected root. An empty list supplies Unit and no root.
# Why it matters: A suffix bank may expose many independent roots; checking only one root must not leave the other stored policies unjustified. Initial reachability and target closure remain separate.
law return_graph_all_rows:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for checked: {ReturnDag.check(nodes, goal) == True{} : Bool}
  ReturnDag.Programs(nodes, goal)

# A checked entry tree and a closed bank of nonempty return programs cover every legal prefix.
# Why it matters: verified finite programs can be reused after reaching any bank state.
law return_bank_prefix:
  for +pieces: +List<Game.Piece>
  for +rows: +List<ReturnBank.Row>
  for +entry: Return.ReturnTree
  for +state: Game.State
  for closed: {ReturnBank.closed(rows) == True{} : Bool}
  for accepted: {Return.check(entry, Return.Atlas{ReturnBank.starts(rows)}, state) == True{} : Bool}
  {ReturnBank.run(pieces, rows, entry)(state) == True{} : Bool}

# A checked entry from actual init can use the bank once it reaches a bank state.
law return_bank_new_game:
  for +pieces: +List<Game.Piece>
  for +rows: +List<ReturnBank.Row>
  for +entry: Return.ReturnTree
  for closed: {ReturnBank.closed(rows) == True{} : Bool}
  for accepted: {Return.check(entry, Return.Atlas{ReturnBank.starts(rows)}, Game.init()) == True{} : Bool}
  {ReturnBank.run(pieces, rows, entry)(Game.init()) == True{} : Bool}

# An accepted graph exposes a checked cursor at the requested physical state and rank.
law return_cursor_root:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +id: Nat
  for +state: Game.State
  for +depth: Nat
  for accepted: {ReturnDag.accepts(nodes, goal, id, state, depth) == True{} : Bool}
  ReturnCursor.Selected(ReturnCursor.find(nodes, id), goal, state, depth)

# An actual reply at a checked cursor either reaches the target at rank one or follows a checked lower-rank row.
# Why it matters: replay follows shared rows without expanding their descendants into a tree.
law return_cursor_step:
  for +cursor: ReturnCursor.Cursor
  for +piece: Game.Piece
  for +goal: Return.ReturnTarget
  for checked: {ReturnCursor.valid(cursor, goal) == True{} : Bool}
  ReturnCursor.Good(ReturnCursor.advance(cursor, piece), goal, ReturnDag.rank(ReturnCursor.node(cursor)))

# Completing a graph in a closed bank opens another checked cursor at the exact successor.
law return_graph_bank_restart:
  for +bank: +List<ReturnGraphBank.Program>
  for +state: Game.State
  for closed: {ReturnGraphBank.closed(bank) == True{} : Bool}
  for arrived: {Return.check(Return.Finish{}, Return.Atlas{ReturnGraphBank.starts(bank)}, state) == True{} : Bool}
  ReturnGraphBank.Ready(ReturnGraphBank.lookup(bank, state), state, Return.Atlas{ReturnGraphBank.starts(bank)})

# Accepted entry and closure cover every legal prefix using shared graph rows.
law return_graph_bank_prefix:
  for +pieces: +List<Game.Piece>
  for +bank: +List<ReturnGraphBank.Program>
  for +graph: +List<ReturnDag.DagNode>
  for +root: Nat
  for +depth: Nat
  for +state: Game.State
  for closed: {ReturnGraphBank.closed(bank) == True{} : Bool}
  for accepted: {ReturnDag.accepts(graph, Return.Atlas{ReturnGraphBank.starts(bank)}, root, state, depth) == True{} : Bool}
  {ReturnGraphBank.run(pieces, bank, ReturnCursor.find(graph, root)) == True{} : Bool}

# An accepted graph from actual init gives a new-game strategy when paired with a closed graph bank.
law return_graph_bank_new_game:
  for +pieces: +List<Game.Piece>
  for +bank: +List<ReturnGraphBank.Program>
  for +graph: +List<ReturnDag.DagNode>
  for +root: Nat
  for +depth: Nat
  for closed: {ReturnGraphBank.closed(bank) == True{} : Bool}
  for accepted: {ReturnDag.accepts(graph, Return.Atlas{ReturnGraphBank.starts(bank)}, root, Game.init(), depth) == True{} : Bool}
  {ReturnGraphBank.run(pieces, bank, ReturnCursor.find(graph, root)) == True{} : Bool}

# A checked block of newest rows and its checked suffix compose over the exact original row table.
law return_graph_prefix_join:
  for +count: Nat
  for +rows: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +head: {SharedReturnGraph.check_prefix(count, rows, goal) == True{} : Bool}
  for tail: {ReturnDag.check(SharedReturnGraph.suffix(count, rows), goal) == True{} : Bool}
  {ReturnDag.check(rows, goal) == True{} : Bool}

# A single shared row check and checked roots prove bank closure.
law shared_return_graph_closed:
  for +roots: +List<SharedReturnGraph.Root>
  for +graph: +List<ReturnDag.DagNode>
  for +checked: {SharedReturnGraph.closed(graph, roots) == True{} : Bool}
  {ReturnGraphBank.closed(SharedReturnGraph.attach(roots, graph)) == True{} : Bool}

# The shared-row closure checker and an accepted actual entry cover every legal prefix.
law shared_return_graph_new_game:
  for +pieces: +List<Game.Piece>
  for +roots: +List<SharedReturnGraph.Root>
  for +graph: +List<ReturnDag.DagNode>
  for +entry: +List<ReturnDag.DagNode>
  for +id: Nat
  for +depth: Nat
  for closed: {SharedReturnGraph.closed(graph, roots) == True{} : Bool}
  for accepted: {ReturnDag.accepts(entry, Return.Atlas{SharedReturnGraph.starts(roots)}, id, Game.init(), depth) == True{} : Bool}
  {ReturnGraphBank.run(pieces, SharedReturnGraph.attach(roots, graph), ReturnCursor.find(entry, id)) == True{} : Bool}

# For a checked table with N rows, a positive ID in range selects the same cursor
# as slot N minus ID in the newest-first proof list, including the exact older suffix.
law return_graph_row_address:
  for +newer: Nat
  for +rows: +List<ReturnDag.DagNode>
  for +zero_based_id: Nat
  for +goal: Return.ReturnTarget
  for checked: {ReturnDag.check(rows, goal) == True{} : Bool}
  for sized: {ReturnCursor.length(rows) == Nat.add(newer, 1n+zero_based_id) : Nat}
  {ReturnCursor.find(rows, 1n+zero_based_id) ==
    ReturnCursor.at(Nat.sub(ReturnCursor.length(rows), 1n+zero_based_id), rows) : Maybe<&2, ReturnCursor.Cursor>}

# Guarantees: Every accepted bounded graph yields a nonempty checked online return tree from the exact requested state, with structural depth at most the supplied bound.
# Why it matters: Early admitted target leaves may save work; existence of a finite return still does not establish safe-family closure.
law bounded_graph_sound:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  for checked: {BoundedReturnDag.accepts(nodes,goal,root,state,depth) == True{} : Bool}
  ReturnDag.Program(goal,state,depth)

# Guarantees: Every exact-checker success is accepted by the bounded checker with the same graph, target, root, state and depth.
# Why it matters: The additional lane preserves all existing exact certificates; the converse is intentionally not claimed.
law bounded_graph_refines_exact:
  for +nodes: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  for checked: {ReturnDag.accepts(nodes,goal,root,state,depth) == True{} : Bool}
  {BoundedReturnDag.accepts(nodes,goal,root,state,depth) == True{} : Bool}

# Guarantees: No empty node list is accepted, even if the requested state already satisfies the target.
# Why it matters: A return certificate must make at least one successful response before terminating.
law bounded_graph_rejects_empty:
  for +goal: Return.ReturnTarget
  for +root: Nat
  for +state: Game.State
  for +depth: Nat
  {BoundedReturnDag.accepts([],goal,root,state,depth) == False{} : Bool}

# Guarantees: A zero reference at every positive continuation rank equals the admitted Finish check at the actual successor.
# Why it matters: Ending before the budget runs out still requires both state admission and the complete target predicate.
law bounded_terminal_exact:
  for +depth: Nat
  for +state: Game.State
  for +older: +List<ReturnDag.DagNode>
  for +goal: Return.ReturnTarget
  {BoundedReturnDag.continuation(1n+depth,0n,state,older,goal) == Return.check(Return.Finish{},goal,state) : Bool}

# 10. Potential and budgets

# Guarantees: The arithmetic overhang mask retains exactly the occupied cells above a column's first empty bit, for every raw U32.
# Why it matters: A return-search cost must identify the intended rows, including increment wrap, rather than merely detect some non-prefix columns.
law potential_overhang_exact:
  for +column: U32
  {Potential.overhang(column) == Potential.overhang_spec(column) : U32}

# Guarantees: Removing an occupied row from a raw column commutes with extracting its overhang cells.
# Why it matters: A full-row clear cannot change which surviving old cells lie above gaps; no playable-height assumption is needed for this scalar fact.
law potential_overhang_full_row:
  for +column: U32
  for +row: Nat
  for full: {Cells.cell(column,row) == True{} : Bool}
  {Potential.overhang(Game.collapse_col(column,U32.sub(U32.shln(1,row),1))) ==
    Game.collapse_col(Potential.overhang(column),U32.sub(U32.shln(1,row),1)) : U32}

# Guarantees: The potential is exactly the physical number of empty cells at rows containing any structurally specified overhang, across all ten raw columns.
# Why it matters: A zero or incomplete cost implementation must not satisfy only preservation and zero-on-target claims; the row-mask and counting interpretation are fixed separately.
law potential_exact:
  for +board: Game.Board
  {Potential.value(board) == Potential.value_spec(board) : Nat}

# Guarantees: Deleting a row that is occupied in all ten raw columns preserves the potential exactly.
# Why it matters: The search cost cannot be discharged for free by a genuine full-row clear; deleting a nonfull row is deliberately outside the premise.
law potential_full_row:
  for +board: Game.Board
  for +row: Nat
  for full: {Cells.full_at(board,row) == True{} : Bool}
  {Potential.value(Game.collapse(board,U32.sub(U32.shln(1,row),1))) == Potential.value(board) : Nat}

# Guarantees: Actual clearing from the board's true full-row mask preserves potential for every fuel limit and initial line count, even if clearing stops early.
# Why it matters: A later per-placement cost bound can reason through the real engine clear loop without assuming a complete clear or a supplied mask's correctness.
law potential_clear:
  for +fuel: Nat
  for +board: Game.Board
  for +count: Nat
  {Potential.cleared_value(Game.clear(fuel,Game.full_rows(board),board,count,U32.is_zero(Game.full_rows(board)))) ==
    Potential.value(board) : Nat}

# Guarantees: Every raw board whose columns are contiguous floor prefixes has zero potential; no converse or validity claim is made.
# Why it matters: Solid return targets are a zero-cost endpoint for the proposed necessary-work bound, while full-row boards still require separate admission checks.
law potential_solid_zero:
  for +board: Game.Board
  for solid: {Solid.columns(board) == True{} : Bool}
  {Potential.value(board) == 0n : Nat}

# Guarantees: From any normalized live starting board, an actual successful Game.play decreases potential by at most four; invalid and losing outcomes assert no bound.
# Why it matters: A return-search cutoff needs the real hard-drop geometry as well as four-cell addition and clearing invariance; this law does not promise a safe move.
law potential_play_bound:
  for +turn: Game.Turn
  for +rotation: Game.Rotation
  for +column: Nat
  for valid: State.BoardValid(State.turn_board(turn))
  Potential.PlayBound(State.turn_board(turn),Game.play(turn,rotation,column))

# Guarantees: Every actual successful history from a valid board to solid columns has initial potential at most four times its number of placements.
# Why it matters: Reaching a solid target in a finite placement horizon requires enough new cells; the theorem neither constructs a history nor proves an online survival strategy.
law potential_history_bound:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for valid: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records,start,end)
  for solid: {Solid.columns(State.state_board(end)) == True{} : Bool}
  {Nat.is_le(Potential.value(State.state_board(start)),Nat.mul(History.plays(records),4n)) == True{} : Bool}

# Guarantees: Every actual successful history from a valid board to solid columns within the placement-depth limit has prunable(start,depth) equal to false.
# Why it matters: A true cutoff excludes this finite solid-return goal; it does not classify the board as losing in general or guarantee that an unpruned board has a return.
law potential_pruning_sound:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for +depth: Nat
  for valid: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records,start,end)
  for solid: {Solid.columns(State.state_board(end)) == True{} : Bool}
  for within: {Nat.is_le(History.plays(records),depth) == True{} : Bool}
  {Potential.prunable(State.state_board(start),depth) == False{} : Bool}

# Guarantees: For every raw board and natural depth, pruning is exactly the strict comparison of four times depth against the independently specified physical potential.
# Why it matters: An always-false filter or an off-by-one cutoff must not satisfy only the no-false-rejection theorem; equality at the placement budget remains unpruned.
law potential_pruning_exact:
  for +board: Game.Board
  for +depth: Nat
  {Potential.prunable(board,depth) == Nat.is_lt(Nat.mul(depth,4n),Potential.value_spec(board)) : Bool}

# Guarantees: Every successful history from a valid starting board, ending with potential at most cap and using at most depth placements, is not pruned by the endpoint-budget filter.
# Why it matters: First-bag searches may finish at admitted hole-containing bridge roots; their allowed terminal potential cannot be silently replaced by zero.
law return_budget_sound:
  for +records: +List<History.PlayRecord>
  for +start: Game.State
  for +end: Game.State
  for +depth: Nat
  for +cap: Nat
  for valid: State.BoardValid(State.state_board(start))
  for history: History.GameHistory(records,start,end)
  for terminal: {Nat.is_le(Potential.value(State.state_board(end)),cap) == True{} : Bool}
  for within: {Nat.is_le(History.plays(records),depth) == True{} : Bool}
  {Potential.prunable_to(State.state_board(start),depth,cap) == False{} : Bool}

# Guarantees: On every raw board and natural depth/cap, the filter is exactly cap plus four times depth strictly below the physical potential specification.
# Why it matters: Equality remains unpruned, and an always-false filter must not satisfy only the no-false-rejection claim.
law return_budget_exact:
  for +board: Game.Board
  for +depth: Nat
  for +cap: Nat
  {Potential.prunable_to(board,depth,cap) == Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),Potential.value_spec(board)) : Bool}

# Guarantees: At terminal cap zero the new filter equals the existing solid-return potential cutoff on every raw board and depth.
# Why it matters: The generalized interface preserves the earlier proved pruning contract.
law return_budget_zero:
  for +board: Game.Board
  for +depth: Nat
  {Potential.prunable_to(board,depth,0n) == Potential.prunable(board,depth) : Bool}

# Guarantees: Every natural-number local height/cell/deficit tuple satisfying the density equation and caps 40/48 has height at most seventeen.
# Why it matters: This establishes the numeric local bound; deriving that contract from a regional controller and embedding it in Game remain separate obligations.
law regional_local_height:
  for +height: Nat
  for +cells: Nat
  for +deficit: Nat
  for budget: RegionalBudget.LocalBudget(height,cells,deficit)
  {Nat.is_le(height,17n) == True{} : Bool}

# Guarantees: Every natural-number raised-region tuple satisfying the explicit local budget, other-cell cap, piece-imbalance bound and conservation equation has height plus offset at most twenty.
# Why it matters: The proposed two-region strategy needs this arithmetic bound, but this claim supplies neither a closed controller nor the actual Game refinement establishing its hypotheses.
law regional_raised_height:
  for +height: Nat
  for +offset: Nat
  for +cells: Nat
  for +other: Nat
  for +deficit: Nat
  for +played: Nat
  for +other_played: Nat
  for budget: RegionalBudget.RaisedBudget(height,offset,cells,other,deficit,played,other_played)
  {Nat.is_le(Nat.add(height,offset),20n) == True{} : Bool}

# Guarantees: On every live board, every catalog piece/rotation and drop column preserve a selected column's empty bottom cell and occupied next cell during the actual pre-clear merge.
# Why it matters: Hard drops cannot fill underneath this cover; this concerns merge before row clearing, not the complete play transition.
law floor_barrier_merge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +index: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for blocked: FloorBarrier.Blocked(FloorBarrier.at(board,index))
  FloorBarrier.Blocked(FloorBarrier.at(Game.merge(board,Game.shape(piece,rotation),column),index))

# Guarantees: On every raw board with a selected column's low bits equal to binary ten, a bottom-prefix full-row mask must be zero.
# Why it matters: Together with merge preservation, this identifies the obstruction in the experimental prefix-only restriction; canonical Tetris permits other row masks.
law floor_barrier_prefix:
  for +board: Game.Board
  for +index: Nat
  for blocked: FloorBarrier.Blocked(FloorBarrier.at(board,index))
  for prefix: FloorBarrier.Prefix(Game.full_rows(board))
  {Game.full_rows(board) == 0 : U32}

# 11. Inverse transitions and partitions

# Guarantees: filtering selected one bits from any raw U32 column and restoring ones in those original row positions recovers it exactly.
# Why it matters: inverse row reconstruction must retain every original cell, including overflow and column holes.
law restore_filtered_column:
  for +column: U32
  for +removed: U32
  for covered: {U32.and(column,removed) == removed : U32}
  {RowRestore.column(Cells.filter_column(column,removed),removed) == column : U32}

# Guarantees: deleting any subset of a raw board's full rows and restoring them recovers all ten original columns.
# Why it matters: an inverse candidate may reconstruct an entire predecessor without assuming packedness or liveness.
law restore_filtered_board:
  for +board: Game.Board
  for +removed: U32
  for covered: {U32.and(Game.full_rows(board),removed) == removed : U32}
  {RowRestore.board(Cells.filter_board(board,removed),removed) == board : Game.Board}

# Guarantees: actual clearing with enough fuel and its canonical initial mask/done/count can be reversed using the original full-row mask.
# Why it matters: inverse row reconstruction must describe the executable clearing operation, not just a separate filter.
law restore_actual_clear:
  for +fuel: Nat
  for +board: Game.Board
  for enough: {Nat.is_le(Cells.column_count(Game.full_rows(board)),fuel) == True{} : Bool}
  {RowRestore.board(Occupancy.result(Game.clear(fuel,Game.full_rows(board),board,0n,U32.is_zero(Game.full_rows(board)))),Game.full_rows(board)) == board : Game.Board}

# Guarantees: cellwise OR cannot change full-row status outside the overlay's actual occupied rows.
# Why it matters: the inverse support argument must preserve untouched rows even on raw overflow boards.
law overlay_full_rows_frame:
  for +board: Game.Board
  for +sprite: Game.Board
  {U32.and(Game.full_rows(Placement.or_board(board,sprite)),U32.not(Occupancy.rows(sprite))) ==
    U32.and(Game.full_rows(board),U32.not(Occupancy.rows(sprite))) : U32}

# Guarantees: on a board without full rows, every merged full row lies in the landed sprite's actual occupied-row mask.
# Why it matters: inverse clear masks can be restricted to actual sprite rows rather than a four-row envelope.
law merge_rows_touch_sprite:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  {U32.and(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    U32.not(Occupancy.rows(Placement.sprite(board,Game.shape(piece,rotation),column)))) == 0 : U32}

# Guarantees: every full pre-clear merged row on a normalized board contains a cell from the actual landed sprite.
# Why it matters: the mask inclusion also agrees with independent per-cell row observations.
law merge_full_row_touched:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +row: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  for full: {Cells.full_at(Game.merge(board,Game.shape(piece,rotation),column),row) == True{} : Bool}
  {Occupancy.at(Placement.sprite(board,Game.shape(piece,rotation),column),row) == True{} : Bool}

# Guarantees: correctly initialized four-fuel clearing after a normalized merge reports no more lines than the sprite occupies distinct rows.
# Why it matters: orientation-sensitive bounds count rows before compaction rather than tetromino cells.
law clear_sprite_row_bound:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +normalized: {Game.full_rows(board) == 0 : U32}
  {Nat.is_le(State.lines(Game.clear(4n,Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    Game.merge(board,Game.shape(piece,rotation),column),0n,
    U32.is_zero(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column))))),
    Cells.column_count(Occupancy.rows(Placement.sprite(board,Game.shape(piece,rotation),column)))) == True{} : Bool}

# Guarantees: erasing a disjoint sprite from a raw cellwise OR overlay recovers the exact original board.
# Why it matters: inverse placement must remove only added cells while preserving every old cell.
law erase_disjoint_overlay:
  for +board: Game.Board
  for +sprite: Game.Board
  for disjoint: Placement.BoardDisjoint(board,sprite)
  {ParentRestore.erase(Placement.or_board(board,sprite),sprite) == board : Game.Board}

# Guarantees: erasing the actual landed sprite after a canonical merge recovers every live parent board.
# Why it matters: the inverse merge bridge must account for actual landing and raw window clipping.
law erase_actual_merge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  {ParentRestore.erase(Game.merge(board,Game.shape(piece,rotation),column),
    Placement.sprite(board,Game.shape(piece,rotation),column)) == board : Game.Board}

# Guarantees: on a live normalized parent, restoring the actual four-fuel clear using its original full mask and landed sprite recovers that parent.
# Why it matters: inverse search must insert deleted full rows before removing the placed piece.
law restore_parent_after_clear:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for normalized: {Game.full_rows(board) == 0 : U32}
  {ParentRestore.restore(Occupancy.result(Game.clear(4n,Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    Game.merge(board,Game.shape(piece,rotation),column),0n,U32.is_zero(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column))))),
    Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),Placement.sprite(board,Game.shape(piece,rotation),column)) == board : Game.Board}

# Guarantees: an actual successful play from a live normalized parent can be reversed to that board using its original merged full mask and sprite.
# Why it matters: actual Played successor boards must agree with the conditional inverse geometry.
law restore_parent_after_play:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for normalized: {Game.full_rows(board) == 0 : U32}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  {ParentRestore.restore(State.state_board(next),Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),
    Placement.sprite(board,Game.shape(piece,rotation),column)) == board : Game.Board}

# Guarantees: every mask using only allowed row bits occurs in the structural enumeration.
# Why it matters: finite inverse masks must not omit a supported clear pattern.
law submask_enumeration_complete:
  for +allowed: U32
  for +mask: U32
  for included: {U32.and(mask,U32.not(allowed)) == 0 : U32}
  Submasks.Member(mask,Submasks.masks(allowed))

# Guarantees: every structural member uses only allowed row bits.
# Why it matters: enumeration must not invent rows outside its supplied support.
law submask_enumeration_sound:
  for +allowed: U32
  for +mask: U32
  for member: Submasks.Member(mask,Submasks.masks(allowed))
  {U32.and(mask,U32.not(allowed)) == 0 : U32}

# Guarantees: the general enumeration has exactly two to the structural set-bit count entries.
# Why it matters: output size must be explicit before a general enumerator is used in bounded search.
law submask_enumeration_size:
  for +allowed: U32
  {List.length(&2,U32,Submasks.masks(allowed)) == Nat.pow(2n,Cells.column_count(allowed)) : Nat}

# Guarantees: on a normalized board the actual merged full-row mask occurs in the sprite/band intersection enumeration.
# Why it matters: the finite candidate carrier must retain the actual clear mask in original coordinates.
law actual_clear_mask_enumerated:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}
  Submasks.Member(Game.full_rows(Game.merge(board,Game.shape(piece,rotation),column)),Submasks.actual(board,Game.shape(piece,rotation),column))

# Guarantees: the actual placement-mask list has at most sixteen entries on every raw board and Nat column.
# Why it matters: inverse mask work per fixed placement must have a board-independent bound.
law actual_clear_mask_candidates_bound:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  {Nat.is_le(List.length(&2,U32,Submasks.actual(board,Game.shape(piece,rotation),column)),16n) == True{} : Bool}

# Guarantees: any specified actual successful play uses a rotation and column in the forty-action catalog.
# Why it matters: finite inverse action traversal must include every accepted move.
law successful_action_in_catalog:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  Predecessor.ActionMember(Policy.AtlasMove{rotation,column},Inverse.actions())

# Guarantees: every live canonical landing shift occurs in the explicit eight-through-thirty-one grid.
# Why it matters: inverse vertical placement traversal must include the actual live drop.
law live_landing_shift_in_grid:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  Inverse.ShiftMember(Placement.landing_shift(Game.read_window(column,board),Game.shape(piece,rotation)),Inverse.shifts())

# Guarantees: the parent-independent mask list at the actual landing shift equals the established actual mask list.
# Why it matters: static shift buckets must agree with actual placement metadata including list contents.
law inverse_mask_grid_bridge:
  for +board: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  {Inverse.masks(piece,Policy.AtlasMove{rotation,column},Placement.landing_shift(Game.read_window(column,board),Game.shape(piece,rotation))) ==
    Submasks.actual(board,Game.shape(piece,rotation),column) : +List<U32>}

# A response into a merged target supplies a response into one chunk and the same guard for the other draws.
law inverse_partition_split:
  for +turn: Game.Turn
  for +chunks: +List<+List<Game.State>>
  for +other_draws: Bool
  for checked: InversePartition.Guarded(turn, InversePartition.merged(chunks), other_draws)
  InversePartition.PartReply(turn, chunks, other_draws)

# A chunk response and the other-draw guard supply a response into the full target.
law inverse_partition_join:
  for +turn: Game.Turn
  for +chunks: +List<+List<Game.State>>
  for +other_draws: Bool
  for checked: InversePartition.PartReply(turn, chunks, other_draws)
  InversePartition.Guarded(turn, InversePartition.merged(chunks), other_draws)

# An expanded predecessor was already covered or can answer one draw into an added layer.
law inverse_incremental_split:
  for +draws: +List<InversePartition.DrawLayer>
  for replies: InversePartition.ExpandedReplies(draws)
  InversePartition.ReusedReplies(draws)

# An old predecessor or a guarded added response is a predecessor of the expanded layers.
law inverse_incremental_join:
  for +draws: +List<InversePartition.DrawLayer>
  for replies: InversePartition.ReusedReplies(draws)
  InversePartition.ExpandedReplies(draws)

# Guarantees: every child and static piece/move/shift bucket produces at most sixteen parent entries.
# Why it matters: inverse work can be scheduled one small bucket at a time.
law inverse_parent_bucket_bound:
  for +child: Game.Board
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +shift: Nat
  {Nat.is_le(List.length(&2,Game.Board,Inverse.parents(child,piece,Policy.AtlasMove{rotation,column},shift)),16n) == True{} : Bool}

# Guarantees: every actual successful move from a live normalized parent has its action, shift and exact parent represented in the factored grid.
# Why it matters: complete geometric board-predecessor coverage must precede exhaustive inverse claims.
law geometric_predecessor_covered:
  for +board: Game.Board
  for +remaining: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +next: Game.State
  for +lines: Nat
  for live: {Game.is_lost(board) == False{} : Bool}
  for normalized: {Game.full_rows(board) == 0 : U32}
  for accepted: {Game.play(Game.Turn{board,remaining,piece},rotation,column) == Game.Played{next,lines} : Game.Outcome}
  Inverse.Covered(State.state_board(next),piece,board,Policy.AtlasMove{rotation,column},Placement.landing_shift(Game.read_window(column,board),Game.shape(piece,rotation)))

# Guarantees: every successful draw restores its exact previous bag from zero or the child mask with the piece bit restored.
# Why it matters: inverse traversal must retain both exhausted-bag refill and nonempty-bag cases.
law inverse_draw_bag_covered:
  for +before: U32
  for +piece: Game.Piece
  for +after: U32
  for drawn: {Game.draw(Game.State{Game.empty(),before},piece) == Some{Game.Turn{Game.empty(),after,piece}} : Maybe<&2,Game.Turn>}
  InverseState.BagMember(before,InverseState.bags(after,piece))

# Guarantees: an accepted inverse edge has a valid parent and an exact actual draw/play result equal to the whole child state.
# Why it matters: an inverse search must reject invalid parents and incorrect board or bag successors.
law inverse_replay_sound:
  for +child: Game.State
  for +parent: Game.State
  for +piece: Game.Piece
  for +move: Policy.AtlasMove
  for checked: {InverseState.accept(child,parent,piece,move) == True{} : Bool}
  InverseState.Edge(child,parent,piece,move)

# Guarantees: every actual successful draw/play edge from a valid parent passes the replay gate.
# Why it matters: a sound inverse filter must also retain every admitted actual predecessor.
law inverse_replay_complete:
  for +child: Game.State
  for +parent: Game.State
  for +piece: Game.Piece
  for +move: Policy.AtlasMove
  for +lines: Nat
  for valid: State.StateValid(parent)
  for accepted: {InverseState.replay(parent,piece,move) == Game.Played{child,lines} : Game.Outcome}
  {InverseState.accept(child,parent,piece,move) == True{} : Bool}

# Guarantees: every raw child, supplied previous bag and static placement bucket contains at most sixteen states.
# Why it matters: complete-state traversal can retain one bounded bucket at a time.
law inverse_state_bucket_bound:
  for +child: Game.State
  for +before: U32
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +shift: Nat
  {Nat.is_le(List.length(&2,Game.State,InverseState.bucket(child,before,piece,Policy.AtlasMove{rotation,column},shift)),16n) == True{} : Bool}

# Guarantees: every actual successful draw/play from a valid parent occurs in the action, shift, bag and exact-state carrier and passes replay.
# Why it matters: complete inverse reference traversal must contain every admitted predecessor without knowing it in advance.
law inverse_state_predecessor_covered:
  for +parent: Game.State
  for +piece: Game.Piece
  for +rotation: Game.Rotation
  for +column: Nat
  for +child: Game.State
  for +lines: Nat
  for valid: State.StateValid(parent)
  for accepted: {InverseState.replay(parent,piece,Policy.AtlasMove{rotation,column}) == Game.Played{child,lines} : Game.Outcome}
  InverseState.Covered(child,piece,parent,Policy.AtlasMove{rotation,column},Placement.landing_shift(Game.read_window(column,State.state_board(parent)),Game.shape(piece,rotation)))

# 12. Boundary-key encoding

# Guarantees: Narrowing and widening any raw U32 keeps exactly its low eight cell bits.
# Why it matters: The artifact byte cannot shift the floor, retain overflow or alter a low cell.
law boundary_key_byte_exact:
  for +column: U32
  {BoundaryKey.widen_byte(BoundaryKey.narrow_byte(column)) == U32.and(column,255) : U32}

# Guarantees: Encoding places the low byte of each actual column in its corresponding a through j key field, independent of the bag.
# Why it matters: The wire adapter stores columns in physical order rather than an unproved permutation.
law boundary_key_column_order:
  for +a: U32
  for +b: U32
  for +c: U32
  for +d: U32
  for +e: U32
  for +f: U32
  for +g: U32
  for +h: U32
  for +i: U32
  for +j: U32
  for remaining: U32
  {BoundaryKey.encode(Game.State{Game.Board{a,b,c,d,e,f,g,h,i,j},remaining}) ==
    BoundaryKey.BoardKey{BoundaryKey.narrow_byte(a),BoundaryKey.narrow_byte(b),BoundaryKey.narrow_byte(c),
      BoundaryKey.narrow_byte(d),BoundaryKey.narrow_byte(e),BoundaryKey.narrow_byte(f),
      BoundaryKey.narrow_byte(g),BoundaryKey.narrow_byte(h),BoundaryKey.narrow_byte(i),BoundaryKey.narrow_byte(j)} : BoundaryKey.BoardKey}

# Guarantees: Every raw key is recovered exactly by decoding it and encoding the resulting complete state.
# Why it matters: No unused key bits or alternative encodings silently duplicate a represented boundary board.
law boundary_key_reencode:
  for +key: BoundaryKey.BoardKey
  {BoundaryKey.encode(BoundaryKey.decode(key)) == key : BoundaryKey.BoardKey}

# Guarantees: Every decoded key has an exhausted bag and actual maximum board height at most eight.
# Why it matters: Compact keys describe the recorded boundary domain, without asserting normalization, reachability or safety.
law boundary_key_range:
  for +key: BoundaryKey.BoardKey
  {Return.boundary(8n,BoundaryKey.decode(key)) == True{} : Bool}

# Guarantees: Encoding and decoding preserves every raw complete state whose bag is zero and whose actual maximum height is at most eight.
# Why it matters: Deduplication must preserve the exact board and bag at the researched frontier without truncation collisions.
law boundary_key_round_trip:
  for +state: Game.State
  for exhausted: {State.state_bag(state) == 0 : U32}
  for within: {Nat.is_le(Return.board_height(State.state_board(state)),8n) == True{} : Bool}
  {BoundaryKey.decode(BoundaryKey.encode(state)) == state : Game.State}

# Guarantees: For every raw state, packing rejects exactly an out-of-domain bag or height; every accepted key decodes to that exact state and satisfies the boundary domain.
# Why it matters: The artifact interface cannot silently erase a nonzero bag or an occupied cell above row seven; it does not replace Game admission.
law boundary_key_pack_exact:
  for +state: Game.State
  BoundaryKey.Packed(state,BoundaryKey.pack(state))

# 13. Finite witnesses and fixed streams

# Guarantees: There is an actual legal 35-piece successful new-game trace returning to an empty exhausted board with 14 line clears.
# Why it matters: This supplies a concrete five-bag return witness and makes the necessary counting bound attainable for a fixed ordering, not every ordering.
law five_bag_return_exists:
  exs records: +List<History.PlayRecord>
  History.GameHistory(records, Game.init(), Game.State{Game.empty(), 0}) &
  {History.plays(records) == 35n : Nat} & {History.cleared(records) == 14n : Nat}

# Guarantees: The 70-state seed family from two five-bag return traces fails the existential predecessor test at init.
# Why it matters: Successful fixed-order cycles do not automatically give an all-order online closed family; this concrete candidate is insufficient.
law five_phase_seed_not_controllable:
  {Predecessor.cpre(FiveBagSpec.trace_nodes(), Game.init()) == False{} : Bool}

# Guarantees: one fixed visible-turn lookup plays any number of repetitions of either fixed five-bag order, with actual successful execution, 35n pieces and 14n lines.
# Why it matters: this is unbounded constructive play for two fixed periodic environments; the chosen order stays fixed for the whole run, and arbitrary bag permutations remain outside this theorem.
law fixed_order_unbounded_play:
  for +reverse: Bool
  for +repetitions: Nat
  Policy.Follows(FiveBagSpec.repeat_records(repetitions, FiveBagSpec.records(reverse)),
    FiveBagSpec.trace_policy(), Game.init(), FiveBagSpec.end_state(repetitions)) &
  {History.plays(FiveBagSpec.repeat_records(repetitions, FiveBagSpec.records(reverse))) == Nat.mul(repetitions, 35n) : Nat} &
  {History.cleared(FiveBagSpec.repeat_records(repetitions, FiveBagSpec.records(reverse))) == Nat.mul(repetitions, 14n) : Nat}
