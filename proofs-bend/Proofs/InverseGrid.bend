import Base
import ../Tetris/Game.bend as G
import ../Tetris/InverseGrid.bend as I
import ../Tetris/Placement.bend as P
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Predecessor
import ../Tetris/State.bend as State
import ../Tetris/Submasks.bend as Masks
import ../Tetris/ParentRestore.bend as Restore
import ../Tetris/Occupancy.bend as O
import ../Tetris/Cells.bend as C
import ./Arithmetic.bend as A
import ./GameHistory.bend as GameHistory
import ./Predecessor.bend as Catalog
import ./Shift.bend as Shift
import ./Submasks.bend as Submasks
import ./ParentRestore.bend as ParentRestore
import ./Subset.bend as Subset
import ./Budget.bend as Budget

# Acceptance proves the actual width check, even for otherwise arbitrary raw turns.
def play_if_fits(+board: G.Board,+remaining: U32,+shape: G.Shape,+column: Nat,valid: Bool,+next: G.State,+lines: Nat,
  accepted: {G.play_if(board,remaining,shape,column,valid) == G.Played{next,lines} : G.Outcome}) -> {valid == True{} : Bool}:
  match valid:
    case False{}:
      Empty.absurd({False{} == True{} : Bool},A.false_true(Equal.cong(G.Outcome,Bool,value => GameHistory.played(value),G.Invalid{},G.Played{next,lines},accepted)))
    case True{}: {==}

def play_shape_fits(+board: G.Board,+remaining: U32,+shape: G.Shape,+column: Nat,+next: G.State,+lines: Nat,
  accepted: {G.play_shape(board,remaining,shape,column) == G.Played{next,lines} : G.Outcome}) ->
  {Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) == True{} : Bool}:
  match shape:
    case G.Shape{+a,+b,+c,+d,+width}:
      play_if_fits(board,remaining,G.Shape{a,b,c,d,width},column,Nat.is_le(column,Nat.sub(10n,width)),next,lines,accepted)

def positive_width(+piece: G.Piece,+rotation: G.Rotation) -> {Nat.is_le(1n,P.shape_width(G.shape(piece,rotation))) == True{} : Bool}:
  match piece rotation:
    case G.O{} G.R0{}: {==}
    case G.O{} G.R90{}: {==}
    case G.O{} G.R180{}: {==}
    case G.O{} G.R270{}: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def width_limit(+width: Nat,positive: {Nat.is_le(1n,width) == True{} : Bool}) -> {Nat.is_le(Nat.sub(10n,width),9n) == True{} : Bool}:
  match width:
    case 0n: Empty.absurd({Nat.is_le(10n,9n) == True{} : Bool},A.false_true(positive))
    case 1n+p: A.sub_le(9n,p)

def column_bound(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) -> {Nat.is_le(column,9n) == True{} : Bool}:
  A.le_trans(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation))),9n,
    play_shape_fits(board,remaining,G.shape(piece,rotation),column,next,lines,accepted),width_limit(P.shape_width(G.shape(piece,rotation)),positive_width(piece,rotation)))

def successful_catalog(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  Predecessor.ActionMember(Policy.AtlasMove{rotation,column},I.actions()):
  Catalog.catalog_contains(rotation,column,column_bound(board,remaining,piece,rotation,column,next,lines,accepted))

# The grid covers actual live shifts; its endpoints are not inferred from child height.
def empty_ceiling(+piece: G.Piece,+rotation: G.Rotation) -> {Nat.is_le(P.empty_shift(G.shape(piece,rotation)),31n) == True{} : Bool}:
  match piece rotation:
    case G.O{} G.R0{}: {==}
    case G.O{} G.R90{}: {==}
    case G.O{} G.R180{}: {==}
    case G.O{} G.R270{}: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def shift_member(+value: Nat,lower: {Nat.is_le(8n,value) == True{} : Bool},upper: {Nat.is_le(value,31n) == True{} : Bool}) -> I.ShiftMember(value,I.shifts()):
  match value:
    case 0n: Empty.absurd(I.ShiftMember(0n,I.shifts()),A.false_true(lower))
    case 1n: Empty.absurd(I.ShiftMember(1n,I.shifts()),A.false_true(lower))
    case 2n: Empty.absurd(I.ShiftMember(2n,I.shifts()),A.false_true(lower))
    case 3n: Empty.absurd(I.ShiftMember(3n,I.shifts()),A.false_true(lower))
    case 4n: Empty.absurd(I.ShiftMember(4n,I.shifts()),A.false_true(lower))
    case 5n: Empty.absurd(I.ShiftMember(5n,I.shifts()),A.false_true(lower))
    case 6n: Empty.absurd(I.ShiftMember(6n,I.shifts()),A.false_true(lower))
    case 7n: Empty.absurd(I.ShiftMember(7n,I.shifts()),A.false_true(lower))
    case 8n: Inl{{==}}
    case 9n: Inr{Inl{{==}}}
    case 10n: Inr{Inr{Inl{{==}}}}
    case 11n: Inr{Inr{Inr{Inl{{==}}}}}
    case 12n: Inr{Inr{Inr{Inr{Inl{{==}}}}}}
    case 13n: Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}
    case 14n: Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}
    case 15n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}
    case 16n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}
    case 17n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}
    case 18n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}
    case 19n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}
    case 20n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}
    case 21n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}
    case 22n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}
    case 23n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}
    case 24n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}
    case 25n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}
    case 26n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}
    case 27n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}
    case 28n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}
    case 29n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}
    case 30n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}
    case 31n: Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inr{Inl{{==}}}}}}}}}}}}}}}}}}}}}}}}}
    case 32n+p: Empty.absurd(I.ShiftMember(32n+p,I.shifts()),A.false_true(upper))

def shift_lift(+value: Nat,+ceiling: Nat,bounds: {Nat.is_le(8n,value) == True{} : Bool} & {Nat.is_le(value,ceiling) == True{} : Bool},
  limit: {Nat.is_le(ceiling,31n) == True{} : Bool}) -> I.ShiftMember(value,I.shifts()):
  match bounds:
    case (lower,upper): shift_member(value,lower,A.le_trans(value,ceiling,31n,upper,limit))

def live_shift(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,live: {G.is_lost(board) == False{} : Bool}) ->
  I.ShiftMember(P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)),I.shifts()):
  shift_lift(P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)),P.empty_shift(G.shape(piece,rotation)),
    Shift.live_bounds(board,G.shape(piece,rotation),column,live),empty_ceiling(piece,rotation))

def mask_bridge(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat) ->
  {I.masks(piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))) == Masks.actual(board,G.shape(piece,rotation),column) : +List<U32>}:
  {==}

# Mapping one mask witness produces a witness for the reconstructed parent board.
def mapped_member(+removed: +List<U32>,+child: G.Board,+sprite: G.Board,+parent: G.Board,+mask: U32,
  member: Masks.Member(mask,removed),recovered: {Restore.restore(child,mask,sprite) == parent : G.Board}) ->
  I.BoardMember(parent,I.restore_all(child,sprite,removed)):
  match removed:
    case Nil{}: Empty.absurd(I.BoardMember(parent,I.restore_all(child,sprite,Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}:
          Inl{Equal.trans(G.Board,parent,Restore.restore(child,mask,sprite),Restore.restore(child,head,sprite),
            Equal.sym(G.Board,Restore.restore(child,mask,sprite),parent,recovered),
            Equal.cong(U32,G.Board,value => Restore.restore(child,value,sprite),mask,head,same))}
        case Inr{rest}: Inr{mapped_member(tail,child,sprite,parent,mask,rest,recovered)}

def actual_mask(+board: G.Board,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,normalized: {G.full_rows(board) == 0 : U32}) ->
  Masks.Member(G.full_rows(G.merge(board,G.shape(piece,rotation),column)),I.masks(piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)))):
  %Equal.sym(+List<U32>,I.masks(piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))),Masks.actual(board,G.shape(piece,rotation),column),mask_bridge(board,piece,rotation,column)) :
    Masks.Member(G.full_rows(G.merge(board,G.shape(piece,rotation),column)),_)
  Submasks.actual_complete(board,G.shape(piece,rotation),column,normalized)

def bucket_contains(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  live: {G.is_lost(board) == False{} : Bool},+normalized: {G.full_rows(board) == 0 : U32},
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  I.BoardMember(board,I.parents(State.state_board(next),piece,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation)))):
  +shape = G.shape(piece,rotation)
  +move: Policy.AtlasMove = Policy.AtlasMove{rotation,column}
  +shift = P.landing_shift(G.read_window(column,board),shape)
  +child = State.state_board(next)
  +mask = G.full_rows(G.merge(board,shape,column))
  mapped_member(I.masks(piece,move,shift),child,I.sprite(piece,move,shift),board,mask,actual_mask(board,piece,rotation,column,normalized),
    ParentRestore.successful(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted))

def covered(+board: G.Board,+remaining: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+next: G.State,+lines: Nat,
  +live: {G.is_lost(board) == False{} : Bool},normalized: {G.full_rows(board) == 0 : U32},
  +accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  I.Covered(State.state_board(next),piece,board,Policy.AtlasMove{rotation,column},P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))):
  (successful_catalog(board,remaining,piece,rotation,column,next,lines,accepted),live_shift(board,piece,rotation,column,live),
    bucket_contains(board,remaining,piece,rotation,column,next,lines,live,normalized,accepted))

# Bound one independently schedulable bucket; no flat carrier is allocated.
def restore_length(+removed: +List<U32>,+child: G.Board,+sprite: G.Board) ->
  {List.length(&2,G.Board,I.restore_all(child,sprite,removed)) == List.length(&2,U32,removed) : Nat}:
  match removed:
    case Nil{}: {==}
    case Con{head,+tail}:
      Equal.cong(Nat,Nat,value => 1n+value,List.length(&2,G.Board,I.restore_all(child,sprite,tail)),List.length(&2,U32,tail),restore_length(tail,child,sprite))

def bucket_bound(+child: G.Board,+piece: G.Piece,+move: Policy.AtlasMove,+shift: Nat) ->
  {Nat.is_le(List.length(&2,G.Board,I.parents(child,piece,move,shift)),16n) == True{} : Bool}:
  +band = U32.shrn(4026531840,shift)
  +sprite = I.sprite(piece,move,shift)
  +allowed = U32.and(band,O.rows(sprite))
  %Equal.sym(Nat,List.length(&2,G.Board,I.restore_all(child,sprite,Masks.masks(allowed))),List.length(&2,U32,Masks.masks(allowed)),restore_length(Masks.masks(allowed),child,sprite)) :
    {Nat.is_le(_,16n) == True{} : Bool}
  %Equal.sym(Nat,List.length(&2,U32,Masks.masks(allowed)),Nat.pow(2n,C.column_count(allowed)),Submasks.size(allowed)) :
    {Nat.is_le(_,16n) == True{} : Bool}
  Submasks.pow_bound(C.column_count(allowed),A.le_trans(C.column_count(allowed),C.column_count(band),4n,
    Subset.u32_count(allowed,band,Submasks.u32_projection(band,O.rows(sprite))),Budget.band_count(shift)))
