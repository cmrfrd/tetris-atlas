#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"

scratch=$(mktemp -d "$REPO_DIR/artifacts/bend-negative.XXXXXX")
# Retain the exact rejected inputs and diagnostics under ignored artifacts/.
cat > "$scratch/false.bend" <<'BEND'
import Base
law false_equality:
  {0n == 1n : Nat}
def false_equality():
  {==}
BEND
cat > "$scratch/open.bend" <<'BEND'
import Base
law open_claim:
  {0n == 0n : Nat}
BEND
cat > "$scratch/unsafe.bend" <<'BEND'
import Base
@unsafe def loop(n: Nat) -> Nat:
  loop(n)
BEND
cat > "$scratch/fuel.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
def board_of(pair: G.Board & Nat) -> G.Board:
  (board, count) = pair
  board
law insufficient_fuel:
  {G.full_rows(board_of(G.clear(4n, 31, G.Board{31,31,31,31,31,31,31,31,31,31}, 0n, False{}))) == 0 : U32}
def insufficient_fuel():
  {==}
BEND
cat > "$scratch/bag-repeat.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/History.bend as H
law repeated_bag_piece:
  H.Epoch(127, [H.BagDraw{G.O{}, 126}, H.BagDraw{G.O{}, 126}], 126)
def repeated_bag_piece():
  ({==}, {==}, ({==}, {==}, {==}))
BEND
cat > "$scratch/forged-history.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/History.bend as H
law forged_line_count:
  H.GameHistory([H.PlayRecord{G.O{}, G.R0{}, 0n, G.State{G.Board{3,3,0,0,0,0,0,0,0,0},126}, 1n}],
    G.init(), G.State{G.Board{3,3,0,0,0,0,0,0,0,0},126})
def forged_line_count():
  ({==}, {==})
BEND
cat > "$scratch/not-closed-policy.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Examples/Policy.bend as E
law opening_is_closed:
  {P.closed_check(E.opening_policy(), E.opening_nodes()) == True{} : Bool}
def opening_is_closed():
  {==}
BEND
cat > "$scratch/early-contact.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Proofs/ContactColumns.bend as C
law premature_floor_contact:
  C.Column(0, G.col_1000(), 0n)
def premature_floor_contact():
  Inl{({==}, {==})}
BEND
cat > "$scratch/fixed-order-is-universal.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/FiveBag.bend as F
law fixed_order_is_universal:
  {P.closed_check(F.trace_policy(), F.trace_nodes()) == True{} : Bool}
def fixed_order_is_universal():
  {==}
BEND
cat > "$scratch/finish-refill.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
law finish_also_refills:
  {R.check(R.Finish{}, R.Boundary{0n}, G.State{G.empty(), 0}) == R.check(R.Finish{}, R.Boundary{0n}, G.init()) : Bool}
def finish_also_refills():
  {==}
BEND
cat > "$scratch/empty-graph.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
import ../../proofs-bend/Tetris/ReturnDag.bend as D
law empty_graph_progresses:
  {D.accepts([],R.Boundary{0n},0n,G.State{G.empty(),0},0n) == True{} : Bool}
def empty_graph_progresses():
  {==}
BEND
cat > "$scratch/graph-zero-bound.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/ReturnDag.bend as D
import ../../proofs-bend/Examples/Return.bend as E
law response_has_zero_depth:
  {D.bounded(E.opening_tree(),0n) == True{} : Bool}
def response_has_zero_depth():
  {==}
BEND
cat > "$scratch/potential-nonfull-row.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Potential.bend as P
law nonfull_row_preserves_potential:
  {P.value(G.collapse(G.Board{1,3,2,0,0,0,0,0,0,0},1)) == 8n : Nat}
def nonfull_row_preserves_potential():
  {==}
BEND
cat > "$scratch/potential-zero-converse.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Potential.bend as P
import ../../proofs-bend/Tetris/Solid.bend as S
law zero_always_means_solid:
  {P.value(G.Board{2,2,2,2,2,2,2,2,2,2}) == 0n : Nat} &
  {S.columns(G.Board{2,2,2,2,2,2,2,2,2,2}) == True{} : Bool}
def zero_always_means_solid():
  ({==},{==})
BEND
cat > "$scratch/potential-inserted-below.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/State.bend as R
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/Potential.bend as P
law arbitrary_four_cell_insertion_has_bound:
  R.BoardValid(G.Board{1,3,2,0,0,0,0,0,0,0}) &
  {C.total(G.Board{0,0,1,1,1,1,0,0,0,0}) == 4n : Nat} &
  {P.value(G.Board{1,3,2,0,0,0,0,0,0,0}) == 8n : Nat} &
  {P.value(G.Board{1,3,3,1,1,1,0,0,0,0}) == 0n : Nat} &
  {Nat.is_le(P.value(G.Board{1,3,2,0,0,0,0,0,0,0}),Nat.add(P.value(G.Board{1,3,3,1,1,1,0,0,0,0}),4n)) == True{} : Bool}
def arbitrary_four_cell_insertion_has_bound():
  (({==},{==}),{==},{==},{==},{==})
BEND
cat > "$scratch/bounded-empty.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
import ../../proofs-bend/Tetris/BoundedReturnDag.bend as B
law bounded_target_already_suffices:
  {B.accepts([],R.Boundary{0n},0n,G.State{G.empty(),0},7n) == True{} : Bool}
def bounded_target_already_suffices():
  {==}
BEND
cat > "$scratch/bounded-is-exact.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
import ../../proofs-bend/Tetris/ReturnDag.bend as D
import ../../proofs-bend/Tetris/BoundedReturnDag.bend as B
import ../../proofs-bend/Examples/ReturnDag.bend as E
import ../../proofs-bend/Examples/BoundedReturnDag.bend as F
law bounded_success_implies_exact:
  {B.accepts(F.boost(E.one_piece()),R.Boundary{2n},1n,G.State{G.empty(),1},2n) ==
   D.accepts(F.boost(E.one_piece()),R.Boundary{2n},1n,G.State{G.empty(),1},2n) : Bool}
def bounded_success_implies_exact():
  {==}
BEND
cat > "$scratch/return-budget-without-cap.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/State.bend as S
import ../../proofs-bend/Tetris/History.bend as H
import ../../proofs-bend/Tetris/ReturnBudget.bend as B
import ../../proofs-bend/Examples/ReturnBudget.bend as E
law omit_terminal_cap:
  S.BoardValid(S.state_board(E.start())) &
  H.GameHistory(E.records(),E.start(),E.end()) &
  {B.prunable(S.state_board(E.start()),1n,1n) == False{} : Bool}
def omit_terminal_cap():
  (({==},{==}),({==},{==}),{==})
BEND
cat > "$scratch/regional-without-balance.bend" <<'BEND'
import Base
import ../../proofs-bend/Proofs/RegionalBudget.bend as R
law omit_piece_balance:
  R.LocalBudget(16n,32n,48n) &
  {Nat.is_le(37n,40n) == True{} : Bool} &
  {Nat.add(Nat.mul(5n,5n),Nat.add(32n,Nat.mul(0n,4n))) == Nat.add(Nat.mul(5n,4n),37n) : Nat} &
  {Nat.is_le(Nat.add(16n,5n),20n) == True{} : Bool}
def omit_piece_balance():
  (({==},{==},{==}),{==},{==},{==})
BEND
cat > "$scratch/regional-without-conservation.bend" <<'BEND'
import Base
import ../../proofs-bend/Proofs/RegionalBudget.bend as R
law omit_base_conservation:
  R.LocalBudget(17n,40n,45n) &
  {Nat.is_le(40n,40n) == True{} : Bool} &
  {Nat.is_le(0n,Nat.add(0n,4n)) == True{} : Bool} &
  {Nat.is_le(Nat.add(17n,4n),20n) == True{} : Bool}
def omit_base_conservation():
  (({==},{==},{==}),{==},{==},{==})
BEND
cat > "$scratch/floor-without-prefix.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
law omit_prefix:
  {G.full_rows(G.Board{2,2,2,2,2,2,2,2,2,2}) == 0 : U32}
def omit_prefix():
  {==}
BEND
cat > "$scratch/floor-through-clear.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Proofs/FloorBarrier.bend as F
def outcome_board(outcome: G.Outcome) -> G.Board:
  match outcome:
    case G.Played{state,lines}:
      G.State{board,remaining} = state
      board
    case G.Invalid{}: G.empty()
    case G.TopOut{}: G.empty()
law complete_play_preserves_barrier:
  F.Blocked(F.at(outcome_board(G.play(G.Turn{G.Board{2,2,2,2,2,2,2,2,0,0},0,G.O{}},G.R0{},8n)),0n))
def complete_play_preserves_barrier():
  ({==},{==})
BEND
cat > "$scratch/capacity-without-normalization.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Cells.bend as C
law omit_normalization:
  {Nat.is_le(C.total(G.Board{255,255,255,255,255,255,255,255,255,255}),72n) == True{} : Bool}
def omit_normalization():
  {==}
BEND
cat > "$scratch/capacity-without-height.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Cells.bend as C
law omit_height_bound:
  {Nat.is_le(C.total(G.Board{511,511,511,511,511,511,511,511,511,0}),72n) == True{} : Bool}
def omit_height_bound():
  {==}
BEND
cat > "$scratch/key-without-bag.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/BoundaryKey.bend as K
law omit_codec_bag:
  {K.decode(K.encode(G.init())) == G.init() : G.State}
def omit_codec_bag():
  {==}
BEND
cat > "$scratch/key-without-height.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/BoundaryKey.bend as K
law omit_codec_height:
  {K.decode(K.encode(G.State{G.Board{256,0,0,0,0,0,0,0,0,0},0})) ==
    G.State{G.Board{256,0,0,0,0,0,0,0,0,0},0} : G.State}
def omit_codec_height():
  {==}
BEND
cat > "$scratch/packed-without-fit.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Occupancy.bend as O
def clipped_z_is_gapped() -> {O.packed(G.merge(G.empty(),G.shape(G.Z{},G.R0{}),9n)) == False{} : Bool}:
  {==}
law omit_packed_fit:
  {O.packed(G.merge(G.empty(),G.shape(G.Z{},G.R0{}),9n)) == True{} : Bool}
def omit_packed_fit():
  {==}
BEND
cat > "$scratch/height-without-packed.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Occupancy.bend as O
import ../../proofs-bend/Tetris/Return.bend as R
import ../../proofs-bend/Tetris/State.bend as S
def floating() -> G.Board:
  G.Board{32,32,32,32,32,32,32,32,32,32}
law omit_height_packed:
  {Nat.add(R.board_height(O.result(G.clear(4n,32,floating(),0n,False{}))),S.lines(G.clear(4n,32,floating(),0n,False{}))) == R.board_height(floating()) : Nat}
def omit_height_packed():
  {==}
BEND
cat > "$scratch/height-growth-three.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
law omit_fourth_row:
  {Nat.is_le(R.board_height(G.merge(G.empty(),G.shape(G.I{},G.R90{}),9n)),3n) == True{} : Bool}
def omit_fourth_row():
  {==}
BEND
cat > "$scratch/height-ignore-lines.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
def response() -> G.Outcome:
  G.play(G.Turn{G.Board{15,15,15,15,15,15,15,15,15,0},125,G.I{}},G.R90{},9n)
def actual_four_clear() -> {response() == G.Played{G.State{G.empty(),125},4n} : G.Outcome}:
  {==}
def no_height_drop(outcome: G.Outcome) -> Bool:
  match outcome:
    case G.Played{G.State{board,remaining},lines}: Nat.is_le(4n,R.board_height(board))
    case G.Invalid{}: False{}
    case G.TopOut{}: False{}
law omit_height_lines:
  {no_height_drop(response()) == True{} : Bool}
def omit_height_lines():
  {==}
BEND
cat > "$scratch/merge-height-without-packed.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Return.bend as R
import ../../proofs-bend/Tetris/Occupancy.bend as O
def before() -> G.Board:
  G.Board{32,32,32,32,96,96,96,96,96,96}
def actual_two_clear() -> {G.play(G.Turn{before(),125,G.I{}},G.R0{},0n) == G.Played{G.State{G.empty(),125},2n} : G.Outcome}:
  {==}
def missing_packed() -> {O.packed(before()) == False{} : Bool}:
  {==}
law omit_merge_height_packed:
  {R.board_height(G.merge(before(),G.shape(G.I{},G.R0{}),0n)) == Nat.add(R.board_height(G.empty()),2n) : Nat}
def omit_merge_height_packed():
  {==}
BEND
cat > "$scratch/history-height-three.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/State.bend as S
import ../../proofs-bend/Tetris/History.bend as H
import ../../proofs-bend/Tetris/Return.bend as R
def after() -> G.State:
  G.State{G.Board{0,0,0,0,0,0,0,0,0,15},125}
def actual_history() -> H.GameHistory([H.PlayRecord{G.I{},G.R90{},9n,after(),0n}],G.init(),after()):
  ({==},{==})
law omit_history_fourth_row:
  {Nat.is_le(R.board_height(S.state_board(after())),Nat.mul(3n,1n)) == True{} : Bool}
def omit_history_fourth_row():
  {==}
BEND
cat > "$scratch/restore-column-without-covered.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/RowRestore.bend as R
law omit_restore_covered:
  {R.column(C.filter_column(0,1),1) == 0 : U32}
def omit_restore_covered(): {==}
BEND
cat > "$scratch/restore-board-without-covered.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/RowRestore.bend as R
def partial() -> G.Board: G.Board{1,1,1,1,1,1,1,1,1,0}
law omit_restore_full_row:
  {R.board(C.filter_board(partial(),1),1) == partial() : G.Board}
def omit_restore_full_row(): {==}
BEND
cat > "$scratch/restore-clear-without-fuel.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Occupancy.bend as O
import ../../proofs-bend/Tetris/RowRestore.bend as R
def full() -> G.Board: G.Board{1,1,1,1,1,1,1,1,1,1}
law omit_restore_fuel:
  {R.board(O.result(G.clear(0n,1,full(),0n,False{})),1) == full() : G.Board}
def omit_restore_fuel(): {==}
BEND
cat > "$scratch/restore-arbitrary-child.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/RowRestore.bend as R
law omit_restore_child_capacity:
  {C.filter_column(R.column(2147483648,1),1) == 2147483648 : U32}
def omit_restore_child_capacity(): {==}
BEND
cat > "$scratch/sprite-without-normalization.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/Occupancy.bend as O
import ../../proofs-bend/Tetris/RowSupport.bend as R
import ../../proofs-bend/Tetris/State.bend as S
def parent() -> G.Board: G.Board{1,1,1,1,1,1,1,1,1,1}
law omit_sprite_normalization:
  {U32.and(G.full_rows(G.merge(parent(),G.shape(G.O{},G.R0{}),0n)),U32.not(O.rows(R.sprite(parent(),G.shape(G.O{},G.R0{}),0n)))) == 0 : U32}
def omit_sprite_normalization(): {==}
BEND
cat > "$scratch/sprite-without-full-row.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/Occupancy.bend as O
import ../../proofs-bend/Tetris/RowSupport.bend as R
import ../../proofs-bend/Tetris/State.bend as S
law omit_sprite_full_row:
  {O.at(R.sprite(G.empty(),G.shape(G.O{},G.R0{}),0n),2n) == True{} : Bool}
def omit_sprite_full_row(): {==}
BEND
cat > "$scratch/sprite-clear-without-normalization.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Cells.bend as C
import ../../proofs-bend/Tetris/Occupancy.bend as O
import ../../proofs-bend/Tetris/RowSupport.bend as R
import ../../proofs-bend/Tetris/State.bend as S
def parent() -> G.Board: G.Board{31,31,31,31,31,31,31,31,31,31}
def merged() -> G.Board: G.merge(parent(),G.shape(G.O{},G.R0{}),0n)
law omit_sprite_clear_normalization:
  {Nat.is_le(S.lines(G.clear(4n,G.full_rows(merged()),merged(),0n,U32.is_zero(G.full_rows(merged())))),C.column_count(O.rows(R.sprite(parent(),G.shape(G.O{},G.R0{}),0n)))) == True{} : Bool}
def omit_sprite_clear_normalization(): {==}
BEND
cat > "$scratch/parent-overlapping-overlay.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/ParentRestore.bend as R
import ../../proofs-bend/Tetris/RowSupport.bend as Support
import ../../proofs-bend/Tetris/Occupancy.bend as O
law omit_parent_disjointness:
  {R.erase(G.Board{1,0,0,0,0,0,0,0,0,0},G.Board{1,0,0,0,0,0,0,0,0,0}) == G.Board{1,0,0,0,0,0,0,0,0,0} : G.Board}
def omit_parent_disjointness(): {==}
BEND
cat > "$scratch/parent-merge-without-live.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/ParentRestore.bend as R
import ../../proofs-bend/Tetris/RowSupport.bend as Support
import ../../proofs-bend/Tetris/Occupancy.bend as O
def parent() -> G.Board: G.Board{2147483648,0,0,0,2147483648,2147483648,2147483648,2147483648,2147483648,2147483648}
law omit_parent_merge_live:
  {R.erase(G.merge(parent(),G.shape(G.I{},G.R0{}),0n),Support.sprite(parent(),G.shape(G.I{},G.R0{}),0n)) == parent() : G.Board}
def omit_parent_merge_live(): {==}
BEND
cat > "$scratch/parent-play-without-live.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/ParentRestore.bend as R
import ../../proofs-bend/Tetris/RowSupport.bend as Support
import ../../proofs-bend/Tetris/Occupancy.bend as O
def parent() -> G.Board: G.Board{2147483648,0,0,0,2147483648,2147483648,2147483648,2147483648,2147483648,2147483648}
law omit_parent_play_live:
  {R.restore(G.empty(),2147483648,Support.sprite(parent(),G.shape(G.I{},G.R0{}),0n)) == parent() : G.Board}
def omit_parent_play_live(): {==}
BEND
cat > "$scratch/parent-clear-without-normalization.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/ParentRestore.bend as R
import ../../proofs-bend/Tetris/RowSupport.bend as Support
import ../../proofs-bend/Tetris/Occupancy.bend as O
def parent() -> G.Board: G.Board{31,31,31,31,31,31,31,31,31,31}
def merged() -> G.Board: G.merge(parent(),G.shape(G.O{},G.R0{}),0n)
law omit_parent_clear_normalization:
  {R.restore(O.result(G.clear(4n,G.full_rows(merged()),merged(),0n,U32.is_zero(G.full_rows(merged())))),G.full_rows(merged()),Support.sprite(parent(),G.shape(G.O{},G.R0{}),0n)) == parent() : G.Board}
def omit_parent_clear_normalization(): {==}
BEND
cat > "$scratch/parent-play-without-acceptance.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/ParentRestore.bend as R
import ../../proofs-bend/Tetris/RowSupport.bend as Support
import ../../proofs-bend/Tetris/Occupancy.bend as O
def parent() -> G.Board: G.Board{15,15,15,15,16,16,16,16,16,16}
law omit_parent_accepted_result:
  {R.restore(G.empty(),16,Support.sprite(parent(),G.shape(G.I{},G.R0{}),0n)) == parent() : G.Board}
def omit_parent_accepted_result(): {==}
BEND
cat > "$scratch/submask-unsupported.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Submasks.bend as S
law omit_submask_inclusion:
  S.Member(2,S.masks(1))
def omit_submask_inclusion(): Inr{Inl{{==}}}
BEND
cat > "$scratch/submask-forget-zero.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Submasks.bend as S
law omit_submask_zero:
  {S.masks(0) == [] : +List<U32>}
def omit_submask_zero(): {==}
BEND
cat > "$scratch/submask-without-normalization.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Submasks.bend as S
law omit_submask_normalization:
  S.Member(1,S.actual(G.Board{1,1,1,1,1,1,1,1,1,1},G.shape(G.O{},G.R0{}),0n))
def omit_submask_normalization(): Inl{{==}}
BEND
cat > "$scratch/submask-fifteen.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/Submasks.bend as S
law omit_sixteenth_mask:
  {Nat.is_le(List.length(&2,U32,S.actual(G.empty(),G.shape(G.I{},G.R90{}),0n)),15n) == True{} : Bool}
def omit_sixteenth_mask(): {==}
BEND
cat > "$scratch/grid-action-without-success.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseGrid.bend as I
import ../../proofs-bend/Tetris/Predecessor.bend as Pre
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/Placement.bend as Placement
law omit_grid_success:
  Pre.ActionMember(P.AtlasMove{G.R0{},10n},I.actions())
def omit_grid_success(): Inl{{==}}
BEND
cat > "$scratch/grid-shift-without-live.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseGrid.bend as I
import ../../proofs-bend/Tetris/Predecessor.bend as Pre
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/Placement.bend as Placement
def high() -> G.Board: G.Board{2147483648,0,0,0,2147483648,2147483648,2147483648,2147483648,2147483648,2147483648}
law omit_grid_live:
  I.ShiftMember(Placement.landing_shift(G.read_window(0n,high()),G.shape(G.I{},G.R0{})),I.shifts())
def omit_grid_live(): Inl{{==}}
BEND
cat > "$scratch/grid-without-normalization.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseGrid.bend as I
import ../../proofs-bend/Tetris/Predecessor.bend as Pre
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/Placement.bend as Placement
def old() -> G.Board: G.Board{31,31,31,31,31,31,31,31,31,31}
def child() -> G.Board: G.Board{7,7,1,1,1,1,1,1,1,1}
law omit_grid_normalization:
  I.Covered(child(),G.O{},old(),P.AtlasMove{G.R0{},0n},25n)
def omit_grid_normalization(): (Inl{{==}},Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}},Inl{{==}})
BEND
cat > "$scratch/grid-bucket-fifteen.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseGrid.bend as I
import ../../proofs-bend/Tetris/Predecessor.bend as Pre
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/Placement.bend as Placement
law omit_grid_sixteenth:
  {Nat.is_le(List.length(&2,G.Board,I.parents(G.empty(),G.I{},P.AtlasMove{G.R90{},0n},28n)),15n) == True{} : Bool}
def omit_grid_sixteenth(): {==}
BEND
cat > "$scratch/grid-without-acceptance.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseGrid.bend as I
import ../../proofs-bend/Tetris/Predecessor.bend as Pre
import ../../proofs-bend/Tetris/Policy.bend as P
import ../../proofs-bend/Tetris/Placement.bend as Placement
def old() -> G.Board: G.Board{15,15,15,15,16,16,16,16,16,16}
law omit_grid_accepted_child:
  I.Covered(G.empty(),G.I{},old(),P.AtlasMove{G.R0{},0n},27n)
def omit_grid_accepted_child(): (Inl{{==}},Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}},Inl{{==}})
BEND
cat > "$scratch/inverse-state-wrong-bag.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseState.bend as I
import ../../proofs-bend/Tetris/Policy.bend as P
law omit_inverse_child_bag:
  {I.accept(G.State{G.Board{3,3,0,0,0,0,0,0,0,0},125},G.init(),G.O{},P.AtlasMove{G.R0{},0n}) == True{} : Bool}
def omit_inverse_child_bag(): {==}
BEND
cat > "$scratch/inverse-state-unavailable.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseState.bend as I
import ../../proofs-bend/Tetris/Policy.bend as P
law omit_inverse_draw:
  {I.accept(G.State{G.Board{3,3,0,0,0,0,0,0,0,0},2},G.State{G.empty(),2},G.O{},P.AtlasMove{G.R0{},0n}) == True{} : Bool}
def omit_inverse_draw(): {==}
BEND
cat > "$scratch/inverse-state-lost-parent.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseState.bend as I
import ../../proofs-bend/Tetris/Policy.bend as P
law omit_inverse_admission:
  {I.accept(G.State{G.empty(),0},G.State{G.Board{2147483648,0,0,0,2147483648,2147483648,2147483648,2147483648,2147483648,2147483648},2},G.I{},P.AtlasMove{G.R0{},0n}) == True{} : Bool}
def omit_inverse_admission(): {==}
BEND
cat > "$scratch/inverse-state-fifteen.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseState.bend as I
import ../../proofs-bend/Tetris/Policy.bend as P
law omit_inverse_sixteenth:
  {Nat.is_le(List.length(&2,G.State,I.bucket(G.State{G.empty(),0},2,G.I{},P.AtlasMove{G.R90{},0n},28n)),15n) == True{} : Bool}
def omit_inverse_sixteenth(): {==}
BEND
cat > "$scratch/inverse-state-no-refill.bend" <<'BEND'
import Base
import ../../proofs-bend/Tetris/Game.bend as G
import ../../proofs-bend/Tetris/InverseState.bend as I
import ../../proofs-bend/Tetris/Policy.bend as P
law omit_inverse_refill:
  I.BagMember(0,[127])
def omit_inverse_refill(): Inl{{==}}
BEND
for name in inverse-state-wrong-bag inverse-state-unavailable inverse-state-lost-parent inverse-state-fifteen inverse-state-no-refill grid-action-without-success grid-shift-without-live grid-without-normalization grid-bucket-fifteen grid-without-acceptance submask-unsupported submask-forget-zero submask-without-normalization submask-fifteen parent-overlapping-overlay parent-merge-without-live parent-play-without-live parent-clear-without-normalization parent-play-without-acceptance sprite-without-normalization sprite-without-full-row sprite-clear-without-normalization restore-column-without-covered restore-board-without-covered restore-clear-without-fuel restore-arbitrary-child false open unsafe fuel bag-repeat forged-history not-closed-policy early-contact fixed-order-is-universal finish-refill empty-graph graph-zero-bound potential-nonfull-row potential-zero-converse potential-inserted-below bounded-empty bounded-is-exact return-budget-without-cap regional-without-balance regional-without-conservation floor-without-prefix floor-through-clear capacity-without-normalization capacity-without-height key-without-bag key-without-height packed-without-fit height-without-packed height-growth-three height-ignore-lines merge-height-without-packed history-height-three; do
    if python3 "$PROJECT_DIR/scripts/check.py" "$scratch/$name.bend" --check-only > "$scratch/$name.log" 2>&1; then
        echo "ERROR: checker accepted negative control $name ($scratch)." >&2
        exit 1
    fi
    if ! grep -q 'SOME PROOFS FAIL' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: $name failed without a proof rejection ($scratch)." >&2
        exit 1
    fi
    if [ "$name" = fuel ] && ! grep -q 'Location: insufficient_fuel' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: insufficient-fuel control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = potential-nonfull-row ] && ! grep -q 'Location: nonfull_row_preserves_potential' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: nonfull-row control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = potential-zero-converse ] && ! grep -q 'Location: zero_always_means_solid' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: zero-potential converse control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = potential-inserted-below ] && ! grep -q 'Location: arbitrary_four_cell_insertion_has_bound' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: underhang-insertion control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = bag-repeat ] && ! grep -q 'Location: repeated_bag_piece' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: repeated-piece control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = forged-history ] && ! grep -q 'Location: forged_line_count' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: forged-history control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = not-closed-policy ] && ! grep -q 'Location: opening_is_closed' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: false closed-policy control did not reach its intended claim." >&2
        exit 1
    fi
    if [ "$name" = early-contact ] && ! grep -q 'Location: premature_floor_contact' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: early-contact control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = fixed-order-is-universal ] && ! grep -q 'Location: fixed_order_is_universal' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: false universal-cycle control did not reach its intended claim." >&2
        exit 1
    fi
    if [ "$name" = finish-refill ] && ! grep -q 'Location: finish_also_refills' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: finish/refill control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = empty-graph ] && ! grep -q 'Location: empty_graph_progresses' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: empty-graph control did not reach its intended false claim." >&2
        exit 1
    fi
    if [ "$name" = graph-zero-bound ] && ! grep -q 'Location: response_has_zero_depth' "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: zero-bound control did not reach its intended false claim." >&2
        exit 1
    fi
    case "$name" in
        inverse-state-wrong-bag) expected=omit_inverse_child_bag ;;
        inverse-state-unavailable) expected=omit_inverse_draw ;;
        inverse-state-lost-parent) expected=omit_inverse_admission ;;
        inverse-state-fifteen) expected=omit_inverse_sixteenth ;;
        inverse-state-no-refill) expected=omit_inverse_refill ;;
        grid-action-without-success) expected=omit_grid_success ;;
        grid-shift-without-live) expected=omit_grid_live ;;
        grid-without-normalization) expected=omit_grid_normalization ;;
        grid-bucket-fifteen) expected=omit_grid_sixteenth ;;
        grid-without-acceptance) expected=omit_grid_accepted_child ;;
        submask-unsupported) expected=omit_submask_inclusion ;;
        submask-forget-zero) expected=omit_submask_zero ;;
        submask-without-normalization) expected=omit_submask_normalization ;;
        submask-fifteen) expected=omit_sixteenth_mask ;;
        parent-overlapping-overlay) expected=omit_parent_disjointness ;;
        parent-merge-without-live) expected=omit_parent_merge_live ;;
        parent-play-without-live) expected=omit_parent_play_live ;;
        parent-clear-without-normalization) expected=omit_parent_clear_normalization ;;
        parent-play-without-acceptance) expected=omit_parent_accepted_result ;;
        sprite-without-normalization) expected=omit_sprite_normalization ;;
        sprite-without-full-row) expected=omit_sprite_full_row ;;
        sprite-clear-without-normalization) expected=omit_sprite_clear_normalization ;;
        restore-column-without-covered) expected=omit_restore_covered ;;
        restore-board-without-covered) expected=omit_restore_full_row ;;
        restore-clear-without-fuel) expected=omit_restore_fuel ;;
        restore-arbitrary-child) expected=omit_restore_child_capacity ;;
        merge-height-without-packed) expected=omit_merge_height_packed ;;
        history-height-three) expected=omit_history_fourth_row ;;
        height-without-packed) expected=omit_height_packed ;;
        height-growth-three) expected=omit_fourth_row ;;
        height-ignore-lines) expected=omit_height_lines ;;
        packed-without-fit) expected=omit_packed_fit ;;
        bounded-empty) expected=bounded_target_already_suffices ;;
        bounded-is-exact) expected=bounded_success_implies_exact ;;
        return-budget-without-cap) expected=omit_terminal_cap ;;
        capacity-without-normalization) expected=omit_normalization ;;
        capacity-without-height) expected=omit_height_bound ;;
        key-without-bag) expected=omit_codec_bag ;;
        key-without-height) expected=omit_codec_height ;;
        floor-without-prefix) expected=omit_prefix ;;
        floor-through-clear) expected=complete_play_preserves_barrier ;;
        regional-without-balance) expected=omit_piece_balance ;;
        regional-without-conservation) expected=omit_base_conservation ;;
        *) expected= ;;
    esac
    if [ -n "$expected" ] && ! grep -q "Location: $expected" "$scratch/$name.log"; then
        cat "$scratch/$name.log" >&2
        echo "ERROR: $name did not reach its intended false claim." >&2
        exit 1
    fi
    echo "Rejected negative control: $name"
done
