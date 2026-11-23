#!/usr/bin/env python3
"""Require checked rule contracts to reject isolated, well-typed core defects."""
from pathlib import Path
import shutil
import subprocess
import tempfile

project = Path(__file__).resolve().parents[1]
scratch = Path(tempfile.mkdtemp(prefix="bend-mutations-", dir=project.parent / "artifacts"))
source = (project / "Tetris" / "Game.bend").read_text()
full_rows_body = source.split("def full_rows(board: Board) -> U32:\n", 1)[1].splitlines()[1]
capacity_prefix = """law normalized_occupancy_capacity:
  for +board: Game.Board
  for +height: Nat
  for normalized: {Game.full_rows(board) == 0 : U32}"""
key_round_prefix = """law boundary_key_round_trip:
  for +state: Game.State
  for exhausted: {Rules.state_bag(state) == 0 : U32}"""
mutations = [
    ('restore-trim-zeroes-low-bit', 'WCon{head,trim(p,tail)}', 'WCon{False{},trim(p,tail)}', 'trim_pad', 'Proofs/RowRestore.bend', 'Rules/RowRestore.bend'),
    ('restore-fills-zero', 'WCon{True{},restore(p,rest,trim(p,whole))}', 'WCon{False{},restore(p,rest,trim(p,whole))}', 'word', 'Proofs/RowRestore.bend', 'Rules/RowRestore.bend'),
    ('restore-consumes-child-bit', 'trim(p,whole)', 'Word.shr(p,trim(p,whole))', 'word', 'Proofs/RowRestore.bend', 'Rules/RowRestore.bend'),
    ('restore-swaps-columns', 'G.Board{column(a,removed),column(b,removed),column(c,removed),', 'G.Board{column(b,removed),column(a,removed),column(c,removed),', 'board', 'Proofs/RowRestore.bend', 'Rules/RowRestore.bend'),
    ('restore-column-without-covered', 'law restore_filtered_column:\n  for +column: U32\n  for +removed: U32\n  for covered: {U32.and(column,removed) == removed : U32}', 'law restore_filtered_column:\n  for +column: U32\n  for +removed: U32\n  for covered: {column == column : U32}', 'restore_filtered_column', 'PROOF.bend', 'LAWS.bend'),
    ('restore-board-without-covered', 'law restore_filtered_board:\n  for +board: Game.Board\n  for +removed: U32\n  for covered: {U32.and(Game.full_rows(board),removed) == removed : U32}', 'law restore_filtered_board:\n  for +board: Game.Board\n  for +removed: U32\n  for covered: {board == board : Game.Board}', 'restore_filtered_board', 'PROOF.bend', 'LAWS.bend'),
    ('restore-clear-without-fuel', 'law restore_actual_clear:\n  for +fuel: Nat\n  for +board: Game.Board\n  for enough: {Nat.is_le(Cells.column_count(Game.full_rows(board)),fuel) == True{} : Bool}', 'law restore_actual_clear:\n  for +fuel: Nat\n  for +board: Game.Board\n  for enough: {fuel == fuel : Nat}', 'restore_actual_clear', 'PROOF.bend', 'LAWS.bend'),
    ('envelope-minimum-is-maximum', 'Nat.is_le(a,b)', 'Nat.is_le(b,a)', 'minimum_exact', 'Proofs/HeightEnvelope.bend', 'Rules/HeightEnvelope.bend'),
    ('merge-height-without-packed', 'law successful_merge_height:\n  for +board: Game.Board\n  for +remaining: U32\n  for +piece: Game.Piece\n  for +rotation: Game.Rotation\n  for +column: Nat\n  for +next: Game.State\n  for +lines: Nat\n  for live: {Game.is_lost(board) == False{} : Bool}\n  for packed: {Occupancy.packed(board) == True{} : Bool}', 'law successful_merge_height:\n  for +board: Game.Board\n  for +remaining: U32\n  for +piece: Game.Piece\n  for +rotation: Game.Rotation\n  for +column: Nat\n  for +next: Game.State\n  for +lines: Nat\n  for live: {Game.is_lost(board) == False{} : Bool}\n  for packed: {board == board : Game.Board}', 'successful_merge_height', 'PROOF.bend', 'LAWS.bend'),
    ('history-height-three', 'Nat.is_le(Return.board_height(Rules.state_board(end)),Nat.add(Return.board_height(Rules.state_board(start)),Nat.mul(4n,History.plays(records))))', 'Nat.is_le(Return.board_height(Rules.state_board(end)),Nat.add(Return.board_height(Rules.state_board(start)),Nat.mul(3n,History.plays(records))))', 'history_height_bounds', 'PROOF.bend', 'LAWS.bend'),
    ('parent-backward-used', 'def parent(+start_cap: Nat, +end_cap: Nat, +used: Nat, +remaining: Nat) -> Nat:\n  minimum(20n,minimum(Nat.add(start_cap,Nat.mul(4n,used)),Nat.add(end_cap,Nat.mul(4n,remaining))))', 'def parent(+start_cap: Nat, +end_cap: Nat, +used: Nat, +remaining: Nat) -> Nat:\n  minimum(20n,minimum(Nat.add(start_cap,Nat.mul(4n,used)),Nat.add(end_cap,Nat.mul(4n,used))))', 'parent_after_suffix', 'Proofs/HeightEnvelope.bend', 'Rules/HeightEnvelope.bend'),
    ('temporary-without-current', 'Nat.mul(4n,1n+used)', 'Nat.mul(4n,used)', 'temporary_after_step', 'Proofs/HeightEnvelope.bend', 'Rules/HeightEnvelope.bend'),
    ('temporary-remaining-without-current', 'HeightEnvelope.temporary(start_cap,end_cap,History.plays(prefix),1n+History.plays(suffix))', 'HeightEnvelope.temporary(start_cap,end_cap,History.plays(prefix),History.plays(suffix))', 'history_temporary_envelope', 'PROOF.bend', 'LAWS.bend'),
    ('height-count-without-prefix', 'for packed: {Solid.column_prefix(column) == True{} : Bool}', 'for packed: {column == column : U32}', 'packed_height_count', 'PROOF.bend', 'LAWS.bend'),
    ('height-collapse-without-full-row', 'law packed_full_row_height:\n  for +board: Game.Board\n  for +row: Nat\n  for packed: {Occupancy.packed(board) == True{} : Bool}\n  for full: {Cells.full_at(board,row) == True{} : Bool}', 'law packed_full_row_height:\n  for +board: Game.Board\n  for +row: Nat\n  for packed: {Occupancy.packed(board) == True{} : Bool}\n  for full: {Cells.full_at(board,row) == Cells.full_at(board,row) : Bool}', 'packed_full_row_height', 'PROOF.bend', 'LAWS.bend'),
    ('height-clear-without-packed', 'law packed_clear_height:\n  for +fuel: Nat\n  for +board: Game.Board\n  for packed: {Occupancy.packed(board) == True{} : Bool}', 'law packed_clear_height:\n  for +fuel: Nat\n  for +board: Game.Board\n  for packed: {board == board : Game.Board}', 'packed_clear_height', 'PROOF.bend', 'LAWS.bend'),
    ('height-growth-three', 'Nat.is_le(Return.board_height(Game.merge(board,Game.shape(piece,rotation),column)),Nat.add(Return.board_height(board),4n))', 'Nat.is_le(Return.board_height(Game.merge(board,Game.shape(piece,rotation),column)),Nat.add(Return.board_height(board),3n))', 'hard_drop_height_bounds', 'PROOF.bend', 'LAWS.bend'),
    ('height-success-without-lines', 'Nat.is_le(Return.board_height(board),Nat.add(Return.board_height(Rules.state_board(next)),lines))', 'Nat.is_le(Return.board_height(board),Return.board_height(Rules.state_board(next)))', 'successful_height_bounds', 'PROOF.bend', 'LAWS.bend'),
    ('packed-drop-height-three', 'case G.T{} G.R0{}: span_2(shift,upper)', 'case G.T{} G.R0{}: span_3(shift,upper)', 'canonical_span', 'Proofs/OccupancyDrop.bend', 'Proofs/OccupancyDrop.bend'),
    ('packed-drop-without-fit', 'for packed: {Occupancy.packed(board) == True{} : Bool}\n  for fits: {Nat.is_le(column,Nat.sub(10n,Placement.shape_width(Game.shape(piece,rotation)))) == True{} : Bool}', 'for packed: {Occupancy.packed(board) == True{} : Bool}\n  for fits: {column == column : Nat}', 'packed_rows_merge', 'PROOF.bend', 'LAWS.bend'),
    ('packed-history-without-init', 'for history: History.GameHistory(records,Game.init(),end)', 'for history: History.GameHistory(records,end,end)', 'packed_rows_history', 'PROOF.bend', 'LAWS.bend'),
    ('occupied-omit-j', '),i),j)', '),i),0)', 'exact', 'Proofs/Occupancy.bend', 'Rules/Occupancy.bend'),
    ('occupied-observe-next-row', 'C.cell(j,row)', 'C.cell(j,1n+row)', 'exact', 'Proofs/Occupancy.bend', 'Rules/Occupancy.bend'),
    ('occupied-collapse-next-row', 'Game.collapse_col(Occupancy.rows(board),U32.sub(U32.shln(1,row),1)) : U32}', 'Game.collapse_col(Occupancy.rows(board),U32.sub(U32.shln(1,1n+row),1)) : U32}', 'occupied_rows_collapse', 'PROOF.bend', 'LAWS.bend'),
    ('packed-result-invent-gap', '(board,count) = cleared\n  board', '(board,count) = cleared\n  G.Board{2,0,0,0,0,0,0,0,0,0}', 'packed_clear', 'Proofs/Occupancy.bend', 'Rules/Occupancy.bend'),
    ('t24-leaf-j-prefix', 'H.PlayRecord{G.J{},G.R90{},2n,', 'H.PlayRecord{G.J{},G.R90{},3n,', 't24_leaf_j_response', 'Examples/T24LeafJReturn.bend', 'Examples/T24LeafJReturn.bend'),
    ('t24-leaf-j-target-bag', '[G.State{G.Board{0,0,0,3,1,3,3,3,7,15},0}]', '[G.State{G.Board{0,0,0,3,1,3,3,3,7,15},127}]', 'leaf_1', 'Examples/T24LeafJReturn.bend', 'Examples/T24LeafJReturn.bend'),
    ('t24-leaf-j-o-response', '62,G.O{}},5n,target(),5n,', '62,G.O{}},6n,target(),5n,', 'program_63', 'Examples/T24LeafJReturn.bend', 'Examples/T24LeafJReturn.bend'),
    ('t24-prefix-first-drop', 'H.PlayRecord{G.T{},G.R180{},4n,', 'H.PlayRecord{G.T{},G.R180{},5n,', 't24_prefix_reaches', 'Examples/T24Return.bend', 'Examples/T24Return.bend'),
    ('t24-target-leaf', '[G.State{G.Board{0,0,0,0,3,7,7,7,15,7},0},', '[G.State{G.Board{0,0,0,0,2,7,7,7,15,7},0},', 'leaf_1', 'Examples/T24Return.bend', 'Examples/T24Return.bend'),
    ('t24-first-o-response', '110,G.O{}},7n,target(),5n,', '110,G.O{}},8n,target(),5n,', 'program_362', 'Examples/T24Return.bend', 'Examples/T24Return.bend'),
    ('j-suffix-first-response', 'D.DagEdge{4n,3n}', 'D.DagEdge{5n,3n}', 'captured_j_suffix_accepted', 'Examples/JReturn.bend', 'Examples/JReturn.bend'),
    ('j-suffix-target-leaf', 'G.Board{7,1,3,3,1,1,7,7,3,0}', 'G.Board{6,1,3,3,1,1,7,7,3,0}', 'captured_j_suffix_accepted', 'Examples/JReturn.bend', 'Examples/JReturn.bend'),
    ('j-prefix-first-drop', 'H.PlayRecord{G.J{},G.R0{},4n,', 'H.PlayRecord{G.J{},G.R0{},5n,', 'captured_j_prefix_reaches', 'Examples/JReturn.bend', 'Examples/JReturn.bend'),
    ('key-byte-mask-511', 'BoundaryKey.widen_byte(BoundaryKey.narrow_byte(column)) == U32.and(column,255)', 'BoundaryKey.widen_byte(BoundaryKey.narrow_byte(column)) == U32.and(column,511)', 'boundary_key_byte_exact', 'PROOF.bend', 'LAWS.bend'),
    ('key-column-order', 'BoundaryKey.BoardKey{BoundaryKey.narrow_byte(a),BoundaryKey.narrow_byte(b),', 'BoundaryKey.BoardKey{BoundaryKey.narrow_byte(b),BoundaryKey.narrow_byte(a),', 'boundary_key_column_order', 'PROOF.bend', 'LAWS.bend'),
    ('key-reencode-zero', '{BoundaryKey.encode(BoundaryKey.decode(key)) == key : BoundaryKey.BoardKey}', '{BoundaryKey.encode(BoundaryKey.decode(key)) == BoundaryKey.encode(Game.init()) : BoundaryKey.BoardKey}', 'boundary_key_reencode', 'PROOF.bend', 'LAWS.bend'),
    ('key-range-seven', '{Return.boundary(8n,BoundaryKey.decode(key)) == True{} : Bool}', '{Return.boundary(7n,BoundaryKey.decode(key)) == True{} : Bool}', 'boundary_key_range', 'PROOF.bend', 'LAWS.bend'),
    ('key-height-nine', 'for within: {Nat.is_le(Return.board_height(Rules.state_board(state)),8n) == True{} : Bool}', 'for within: {Nat.is_le(Return.board_height(Rules.state_board(state)),9n) == True{} : Bool}', 'boundary_key_round_trip', 'PROOF.bend', 'LAWS.bend'),
    ('key-pack-all', 'BoundaryKey.Packed(state,BoundaryKey.pack(state))', 'BoundaryKey.Packed(state,Some{BoundaryKey.encode(state)})', 'boundary_key_pack_exact', 'PROOF.bend', 'LAWS.bend'),
    ('key-shift-byte', 'low(8n,24n,word)', 'low(8n,24n,Word.shr(32n,word))', 'byte_exact', 'Proofs/BoundaryKey.bend', 'Rules/BoundaryKey.bend'),
    ('key-swap-core', 'BoardKey{narrow_byte(a),narrow_byte(b)', 'BoardKey{narrow_byte(b),narrow_byte(a)', 'board_round_bounds', 'Proofs/BoundaryKey.bend', 'Rules/BoundaryKey.bend'),
    ('key-refill-core', 'widen_byte(j)},0}', 'widen_byte(j)},127}', 'round_trip', 'Proofs/BoundaryKey.bend', 'Rules/BoundaryKey.bend'),
    ('key-omit-bag', key_round_prefix, key_round_prefix.replace('Rules.state_bag(state) == 0', 'Rules.state_bag(state) == Rules.state_bag(state)'), 'boundary_key_round_trip', 'PROOF.bend', 'LAWS.bend'),
    ('capacity-eight-per-row', 'Nat.is_le(Cells.total(board),Nat.mul(9n,height))', 'Nat.is_le(Cells.total(board),Nat.mul(8n,height))', 'normalized_occupancy_capacity', 'PROOF.bend', 'LAWS.bend'),
    ('capacity-allow-full-rows', capacity_prefix, capacity_prefix.replace('Game.full_rows(board) == 0', 'Game.full_rows(board) == Game.full_rows(board)'), 'normalized_occupancy_capacity', 'PROOF.bend', 'LAWS.bend'),
    ('capacity-reverse-height', 'for within: {Nat.is_le(Return.board_height(board),height) == True{} : Bool}', 'for within: {Nat.is_le(height,Return.board_height(board)) == True{} : Bool}', 'normalized_occupancy_capacity', 'PROOF.bend', 'LAWS.bend'),
    ('floor-observe-next-column', 'G.Board{a,b,c,d,e,f,g,h,i,j} 0n: a', 'G.Board{a,b,c,d,e,f,g,h,i,j} 0n: b', 'at_order', 'Proofs/FloorBarrier.bend', 'Rules/FloorBarrier.bend'),
    ('floor-bottom-row-one', 'C.cell(column,0n) == False{}', 'C.cell(column,1n) == False{}', 'scalar', 'Proofs/FloorBarrier.bend', 'Rules/FloorBarrier.bend'),
    ('floor-cover-row-two', 'C.cell(column,1n) == True{}', 'C.cell(column,2n) == True{}', 'scalar', 'Proofs/FloorBarrier.bend', 'Rules/FloorBarrier.bend'),
    ('floor-prefix-decrement', 'U32.inc(mask)', 'U32.sub(mask,1)', 'prefix_zero', 'Proofs/FloorBarrier.bend', 'Rules/FloorBarrier.bend'),
    ('regional-width-four', 'Nat.mul(height,5n)', 'Nat.mul(height,4n)', 'local', 'Proofs/RegionalBudget.bend', 'Rules/RegionalBudget.bend'),
    ('regional-cell-cap45', 'Nat.is_le(cells,40n)', 'Nat.is_le(cells,45n)', 'local', 'Proofs/RegionalBudget.bend', 'Rules/RegionalBudget.bend'),
    ('regional-deficit-cap49', 'Nat.is_le(deficit,48n)', 'Nat.is_le(deficit,49n)', 'local', 'Proofs/RegionalBudget.bend', 'Rules/RegionalBudget.bend'),
    ('regional-imbalance-five', 'Nat.is_le(played,Nat.add(other_played,4n))', 'Nat.is_le(played,Nat.add(other_played,5n))', 'raised', 'Proofs/RegionalBudget.bend', 'Rules/RegionalBudget.bend'),
    ('regional-area-five', 'Nat.add(Nat.mul(offset,5n),Nat.add(cells,Nat.mul(other_played,4n))) == Nat.add(Nat.mul(played,4n),other)', 'Nat.add(Nat.mul(offset,5n),Nat.add(cells,Nat.mul(other_played,5n))) == Nat.add(Nat.mul(played,5n),other)', 'raised', 'Proofs/RegionalBudget.bend', 'Rules/RegionalBudget.bend'),
    ('return-budget-ignore-cap', 'Nat.add(cap,Nat.mul(depth,4n))', 'Nat.mul(depth,4n)', 'tight_nonzero_endpoint', 'Examples/ReturnBudget.bend', 'Rules/ReturnBudget.bend'),
    ('return-budget-three', 'Nat.mul(depth,4n)', 'Nat.mul(depth,3n)', 'tight_nonzero_endpoint', 'Examples/ReturnBudget.bend', 'Rules/ReturnBudget.bend'),
    ('return-budget-nonstrict', 'Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),P.value(board))', 'Nat.is_le(Nat.add(cap,Nat.mul(depth,4n)),P.value(board))', 'tight_nonzero_endpoint', 'Examples/ReturnBudget.bend', 'Rules/ReturnBudget.bend'),
    ('return-budget-never', 'Nat.is_lt(Nat.add(cap,Nat.mul(depth,4n)),P.value(board))', 'False{}', 'tight_nonzero_endpoint', 'Examples/ReturnBudget.bend', 'Rules/ReturnBudget.bend'),
    ('bounded-ignore-terminal-target', 'case 1n+p 0n: R.check(R.Finish{},goal,state)', 'case 1n+p 0n: True{}', 'continuation', 'Proofs/BoundedReturnDag.bend', 'Rules/BoundedReturnDag.bend'),
    ('bounded-accept-top-out', 'case G.TopOut{}: False{}', 'case G.TopOut{}: True{}', 'outcome', 'Proofs/BoundedReturnDag.bend', 'Rules/BoundedReturnDag.bend'),
    ('bounded-omit-J', 'edge(depth,j,older,goal,G.draw(state,G.J{}))', 'True{}', 'node', 'Proofs/BoundedReturnDag.bend', 'Rules/BoundedReturnDag.bend'),
    ('bounded-forget-root', 'D.root_matches(state,depth,D.lookup(root,nodes))', 'True{}', 'sound', 'Proofs/BoundedReturnDag.bend', 'Rules/BoundedReturnDag.bend'),
    ('bounded-reject-reference', 'D.referenced(1n+p,state,D.lookup(1n+r,older))', 'False{}', 'two_piece_early', 'Examples/BoundedReturnDag.bend', 'Rules/BoundedReturnDag.bend'),
    ('potential-step-budget-three', 'Nat.add(value(after), 4n)', 'Nat.add(value(after), 3n)', 'finish_if', 'Proofs/PotentialStep.bend', 'Rules/Potential.bend'),
    ('potential-cut-budget-three', 'Nat.mul(depth,4n)', 'Nat.mul(depth,3n)', 'tight_one_step', 'Examples/Potential.bend', 'Rules/Potential.bend'),
    ('potential-cut-nonstrict', 'Nat.is_lt(Nat.mul(depth,4n),value(board))', 'Nat.is_le(Nat.mul(depth,4n),value(board))', 'tight_one_step', 'Examples/Potential.bend', 'Rules/Potential.bend'),
    ('potential-cut-never', 'Nat.is_lt(Nat.mul(depth,4n),value(board))', 'False{}', 'exact', 'Proofs/PotentialPruning.bend', 'Rules/Potential.bend'),
    ('potential-wrong-increment', 'U32.inc(column)', 'U32.shl(column)', 'overhang', 'Proofs/Potential.bend', 'Rules/Potential.bend'),
    ('potential-omit-tenth-column', '[a,b,c,d,e,f,g,h,i,j]', '[a,b,c,d,e,f,g,h,i]', 'full_from_bits', 'Proofs/Potential.bend', 'Rules/Potential.bend'),
    ('potential-count-occupied', 'C.column_count(U32.and(mask, U32.not(column)))', 'C.column_count(U32.and(mask, column))', 'missing_erase_column', 'Proofs/Potential.bend', 'Rules/Potential.bend'),
    ('potential-zero-cost', 'cost(columns(board), marked(columns(board)))', '0n', 'full_row', 'Proofs/Potential.bend', 'Rules/Potential.bend'),
    ('solid-wrong-increment', 'U32.inc(column)', 'U32.shl(column)', 'column', 'Proofs/Solid.bend', 'Rules/Solid.bend'),
    ('solid-omit-tenth-column', 'Bool.and(column(i),column(j))', 'Bool.and(column(i),True{})', 'columns', 'Proofs/Solid.bend', 'Rules/Solid.bend'),
    ('solid-target-forget-prefix', 'Bool.and(boundary(height, state), S.columns(state_board(state)))', 'boundary(height, state)', 'boundary', 'Proofs/Solid.bend', 'Rules/Return.bend'),
    ('solid-target-forget-boundary', 'Bool.and(boundary(height, state), S.columns(state_board(state)))', 'S.columns(state_board(state))', 'boundary', 'Proofs/Solid.bend', 'Rules/Return.bend'),
    ('dag-accept-top-out', 'case G.TopOut{}: False{}', 'case G.TopOut{}: True{}', 'outcome', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-forget-successor', 'E.state_same(origin(node), state)', 'True{}', 'referenced', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-forget-rank', 'Nat.is_eq(rank(node), depth)', 'True{}', 'referenced', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-ignore-target', 'case 1n 0n: R.check(R.Finish{}, goal, state)', 'case 1n 0n: P.node_valid(state)', 'continuation', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-omit-J', 'edge(depth, j, older, goal, G.draw(state, G.J{}))', 'True{}', 'node', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-skip-older', 'Bool.and(local(head, older, goal), check(older, goal))', 'local(head, older, goal)', 'programs', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-accept-missing-reference', 'case None{}: False{}\n    case Some{+node}: Bool.and(Nat.is_eq(rank(node), depth), E.state_same(origin(node), state))', 'case None{}: True{}\n    case Some{+node}: Bool.and(Nat.is_eq(rank(node), depth), E.state_same(origin(node), state))', 'referenced', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-forget-root-state', 'E.state_same(state, origin(node))', 'True{}', 'root', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ('dag-forget-root-depth', 'Nat.is_eq(depth, rank(node))', 'True{}', 'root', 'Proofs/ReturnDag.bend', 'Rules/ReturnDag.bend'),
    ("return-skip-refill", "case True{}: 127", "case True{}: 0", "refills", "Proofs/Return.bend"),
    ("return-accept-top-out", "case G.TopOut{}: False{}", "case G.TopOut{}: True{}",
     "outcome_sound", "Proofs/Return.bend", "Rules/Return.bend"),
    ("return-forget-successor", "Bool.and(E.state_same(state, next), child)", "child",
     "outcome_sound", "Proofs/Return.bend", "Rules/Return.bend"),
    ("return-forget-continuation", "Bool.and(E.state_same(state, next), child)", "E.state_same(state, next)",
     "outcome_sound", "Proofs/Return.bend", "Rules/Return.bend"),
    ("return-omit-J", "edge(jm, jn, G.draw(state, G.J{}), check(jt, goal, jn))", "True{}",
     "sound", "Proofs/Return.bend", "Rules/Return.bend"),
    ("return-ignore-target", "case Finish{}: Bool.and(P.node_valid(state), target(goal, state))", "case Finish{}: P.node_valid(state)",
     "sound", "Proofs/Return.bend", "Rules/Return.bend"),
    ("partition-forget-partial-mask", "G.refill(mask, U32.is_zero(mask))", "127",
     "refill_false", "Proofs/BagPartition.bend", "Rules/BagPartition.bend"),
    ("five-bag-wrong-policy", "P.AtlasRule{G.Turn{G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 126, G.O{}}, P.AtlasMove{G.R0{}, 0n}}", "P.AtlasRule{G.Turn{G.Board{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 126, G.O{}}, P.AtlasMove{G.R0{}, 1n}}",
     "canonical_certificate", "Proofs/FiveBag.bend", "Rules/FiveBag.bend"),
    ("five-bag-drop-repetition", "case 1n+p: append_records(records, repeat_records(p, records))", "case 1n+p: records",
     "repeat_cycle", "Proofs/FiveBag.bend", "Rules/FiveBag.bend"),
    ("five-bag-unavailable-step", "advance(policy, start, piece) == Some{G.Played{next, lines}}", "advance(policy, start, piece) == None{}",
     "canonical_certificate", "Proofs/FiveBag.bend", "Rules/Policy.bend"),
    ("five-bag-forged-move", "H.PlayRecord{G.O{}, G.R0{}, 0n, G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, 0n}", "H.PlayRecord{G.O{}, G.R0{}, 1n, G.State{G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}, 126}, 0n}",
     "canonical_return", "Examples/FiveBag.bend", "Rules/FiveBag.bend"),
    ("play-extra-consumption", "case False{}: Played{State{board, remaining}, count}",
     "case False{}: Played{State{board, U32.and(remaining, U32.not(1))}, count}", "finish_if", "Proofs/MaskHistory.bend"),
    ("bag-history-merge-names", "U32.is_eq(G.piece_mask(left), G.piece_mask(right))", "True{}",
     "transition", "Proofs/BagHistory.bend", "Rules/BagHistory.bend"),
    ("contact-two-step-floor", "C.column_count(U32.shrn(G.packed_cells(packed), 1n+shift))",
     "C.column_count(U32.shrn(G.packed_cells(packed), 2n+shift))", "bits1100", "Proofs/ContactColumns.bend", "Rules/Contact.bend"),
    ("predecessor-empty-choice", "case Nil{}: False{}", "case Nil{}: True{}",
     "moves_sound", "Proofs/Predecessor.bend", "Rules/Predecessor.bend"),
    ("predecessor-omit-J", "Bool.and(draw_check(nodes, G.draw(state, G.J{})), True{})", "True{}",
     "sound", "Proofs/Predecessor.bend", "Rules/Predecessor.bend"),
    ("predecessor-drop-column", ",\n   P.AtlasMove{G.R270{}, 9n}]", "]",
     "catalog_contains", "Proofs/Predecessor.bend", "Rules/Predecessor.bend"),
    ("certificate-accept-invalid", "case G.Invalid{}: False{}", "case G.Invalid{}: True{}",
     "outcome_sound", "Proofs/Policy.bend", "Rules/Policy.bend"),
    ("certificate-forget-membership", "case G.Played{state, lines}: member(state, nodes)", "case G.Played{state, lines}: True{}",
     "outcome_sound", "Proofs/Policy.bend", "Rules/Policy.bend"),
    ("certificate-skip-bag-check", "U32.is_zero(U32.shrn(remaining, 7n))", "True{}",
     "node_valid_sound", "Proofs/Policy.bend", "Rules/Policy.bend"),
    ("certificate-omit-J", "Bool.and(good_draw(policy, nodes, G.draw(state, G.J{})), True{})", "True{}",
     "local_sound", "Proofs/Policy.bend", "Rules/Policy.bend"),
    ("certificate-ignore-state-bag", "Bool.and(board_same(a, b), column_same(am, bm))", "board_same(a, b)",
     "state_sound", "Proofs/Policy.bend", "Rules/Equality.bend"),
    ("collision-bottom", "  1073741826\n", "  1073741827\n", "col_0100", "Proofs/Collision.bend"),
    ("draw-extra-consumption", "Some{Turn{board, U32.and(mask, U32.not(piece_mask(piece))), piece}}",
     "Some{Turn{board, U32.and(U32.and(mask, U32.not(piece_mask(piece))), U32.not(1)), piece}}", "draw_if", "Proofs/BagCount.bend"),
    ("draw-high-bag-bit", "Some{Turn{board, U32.and(mask, U32.not(piece_mask(piece))), piece}}",
     "Some{Turn{board, U32.or(128, U32.and(mask, U32.not(piece_mask(piece)))), piece}}", "draw_if", "Proofs/BagValid.bend"),
    ("play-high-bag-bit", "case False{}: Played{State{board, remaining}, count}",
     "case False{}: Played{State{board, U32.or(128, remaining)}, count}", "finish_if", "Proofs/BagValid.bend"),
    ("right-edge-clip", "Board{a, b, c, d, e, f, g, p, q, r}",
     "Board{a, b, c, d, e, f, g, p, q, 0}", "sparse_count", "Proofs/Horizontal.bend"),
    ("sprite-floor-offset", "  3221225474\n", "  3221225475\n", "count_window", "Proofs/Sprite.bend"),
    ("shift-choice", "+shift = Nat.min(Nat.min(distance(p, a), distance(q, b)),",
     "+shift = Nat.max(Nat.min(distance(p, a), distance(q, b)),", "mapped", "Proofs/Shift.bend"),
    ("distance-arithmetic", "Nat.sub(28n+bottom(shape), height(bits))", "Nat.add(28n+bottom(shape), height(bits))",
     "distance_upper_if", "Proofs/Shift.bend"),
    ("distance-empty", "case True{}: 32n", "case True{}: 0n", "distance_lower_if", "Proofs/Shift.bend"),
    ("loss-last-column", ", i), j), 20n), 0)", ", i), 0), 20n), 0)", "ceiling", "Proofs/Limits.bend"),
    ("height-empty", "case True{}: 0n", "case True{}: 1n", "on_bits", "Proofs/Height.bend"),
    ("height-top", "1n+U32.log2(bits)", "U32.log2(bits)", "on_bits", "Proofs/Height.bend"),
    ("play-fuel", "clear(4n, mask, placed, 0n, U32.is_zero(mask))", "clear(3n, mask, placed, 0n, U32.is_zero(mask))",
     "play_if_model", "Proofs/Order.bend"),
    ("packed-band", "U32.and(column, 4026531840)", "U32.or(column, 4026531840)",
     "placed_frame", "Proofs/Band.bend"),
    ("placement-band", "U32.shrn(packed_cells(p), shift)", "U32.shrn(packed_cells(p), 1n+shift)",
     "window_frame", "Proofs/Band.bend"),
    ("clear-selection", "U32.shln(1, U32.ctz(mask))", "U32.shln(1, 1n+U32.ctz(mask))",
     "complete", "Proofs/FullClear.bend"),
    ("clear-cached-mask", "+next = collapse_col(mask, keep)", "+next = mask",
     "complete", "Proofs/FullClear.bend"),
    ("clear-counter", "collapse(board, keep), 1n+count", "collapse(board, keep), 2n+count",
     "complete", "Proofs/FullClear.bend"),
    ("collapse-shift", "U32.and(U32.shr(bits), U32.not(keep))",
     "U32.and(U32.shr(U32.shr(bits)), U32.not(keep))", "column_exact", "Proofs/Collapse.bend"),
    ("collapse-columns", "collapse_col(i, keep), collapse_col(j, keep)",
     "collapse_col(j, keep), collapse_col(i, keep)",
     "board_exact", "Proofs/Collapse.bend"),
    ("full-row", full_rows_body, full_rows_body.replace("U32.and(", "U32.or(", 1),
     "exact", "Proofs/Rows.bend"),
    ("cells", "  3221225474\n", "  2147483650\n", "cells_1100", "Proofs/Sprite.bend"),
    ("offset", "  2147483651\n", "  2147483650\n", "col_1000", "Proofs/Collision.bend"),
    ("width", "Shape{col_1100(), col_1100(), 0, 0, 2n}",
     "Shape{col_1100(), col_1100(), 0, 0, 1n}", "exact", "Proofs/Geometry.bend"),
    ("window", "Board{a, p, q, r, s, f, g, h, i, j}",
     "Board{a, p, q, r, s, g, f, h, i, j}", "round_trip", "Proofs/Window.bend"),
    ("bounds", "Nat.is_le(column, Nat.sub(10n, width))",
     "Nat.is_le(column, 10n)", "play_shape_model", "Proofs/Order.bend"),
    ("geometry", "case S{} R0{}:\n      Shape{col_0100(), col_1100(), col_1000(), 0, 3n}",
     "case S{} R0{}:\n      Shape{col_1000(), col_1100(), col_0100(), 0, 3n}",
     "exact", "Proofs/Geometry.bend"),
    ("consumption", "U32.and(mask, U32.not(piece_mask(piece)))", "mask",
     "draw_effect_if", "Proofs/Bag.bend"),
    ("absent", "draw_if(board, mask, piece, available(mask, piece))",
     "draw_if(board, mask, piece, True{})", "absent_piece_rejected", "Control.bend"),
    ("no-full-clear", "case 1n+p True{}: (board, count)",
     "case 1n+p True{}: (board, 1n+count)", "no_full_clear", "Proofs/Clearing.bend"),
    ("ceiling", "), j), 20n), 0)", "), j), 19n), 0)", "ceiling", "Proofs/Loss.bend"),
    ("clear-before-loss", "finish(remaining, clear(4n, mask, placed, 0n, U32.is_zero(mask)))",
     "finish_if(placed, remaining, 0n, is_lost(placed))", "play_if_model", "Proofs/Order.bend"),
]
absent_control = """import Base
import ./Tetris/Game.bend as G
law absent_piece_rejected:
  {G.draw(G.State{G.empty(), 1}, G.I{}) == None{} : Maybe<&2, G.Turn>}
def absent_piece_rejected():
  {==}
"""


def check(case, entry):
    return subprocess.run(["python3", str(project / "scripts" / "check.py"),
                           str(case / entry), "--check-only"],
                          capture_output=True, text=True, check=False)


# Resolve every selector before running a proof, so a shared premise introduced
# by a later law cannot waste a partially completed suite or silently retarget it.
target_sources = {}
for name, old, new, law, entry, *changed_file in mutations:
    relative = changed_file[0] if changed_file else "Tetris/Game.bend"
    if relative not in target_sources:
        target_sources[relative] = (project / relative).read_text()
    if target_sources[relative].count(old) != 1:
        raise RuntimeError(f"Mutation {name} needs one matching site; update it for the final core.")

for name, old, new, law, entry, *changed_file in mutations:
    relative = changed_file[0] if changed_file else "Tetris/Game.bend"
    target_source = target_sources[relative]
    case = scratch / name
    (case / "Tetris").mkdir(parents=True)
    game = case / "Tetris" / "Game.bend"
    game.write_text(source)
    for file in ("LAWS.bend", "PROOF.bend"):
        shutil.copyfile(project / file, case / file)
    for directory in ("Rules", "Proofs", "Examples"):
        shutil.copytree(project / directory, case / directory)
    (case / "Control.bend").write_text(absent_control)
    # Check the same entry before mutation: missing imports or a broken harness
    # must not masquerade as rejection of the defect.
    got = check(case, entry)
    if got.returncode != 0 or "ALL PROOFS CHECK" not in got.stdout + got.stderr:
        raise RuntimeError(f"Positive control {name} failed:\n{got.stdout}{got.stderr}")
    (case / relative).write_text(target_source.replace(old, new, 1))
    got = check(case, entry)
    text = got.stdout + got.stderr
    (case / "rejection.log").write_text(text)
    if got.returncode == 0 or "SOME PROOFS FAIL" not in text or law not in text:
        raise RuntimeError(f"Mutation {name} was not rejected by {law}:\n{text}")
    kind = "certificate" if changed_file else "core"
    print(f"Rejected {kind} mutation {name}: {law}")
