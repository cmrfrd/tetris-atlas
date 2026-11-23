import Base
import ../Tetris/Game.bend as G
import ../Rules/InverseState.bend as R
import ../Rules/InverseGrid.bend as Grid
import ../Rules/State.bend as State
import ../Rules/Policy.bend as Policy
import ../Rules/Equality.bend as E
import ../Rules/BagHistory.bend as BagHistorySpec
import ../Rules/Placement.bend as Placement
import ./WordEquality.bend as WordEq
import ./Bits.bend as Bits
import ./Arithmetic.bend as A
import ./FullClear.bend as FullClear
import ./Equality.bend as Equality
import ./Policy.bend as PolicyProof
import ./GameHistory.bend as GameHistory
import ./BagHistory.bend as BagHistory
import ./MaskHistory.bend as MaskHistory
import ./InverseGrid.bend as Geometry

# A single selected bit, used only for the inverse-bag proof.
def hot(n: Nat,row: Nat) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      match row:
        case 0n: WCon{True{},Word.zero(p)}
        case 1n+r: WCon{False{},hot(p,r)}

def piece_row(piece: G.Piece) -> Nat:
  match piece:
    case G.O{}: 0n
    case G.I{}: 1n
    case G.S{}: 2n
    case G.Z{}: 3n
    case G.T{}: 4n
    case G.L{}: 5n
    case G.J{}: 6n

def piece_hot(+piece: G.Piece) -> {G.piece_mask(piece) == U32{hot(32n,piece_row(piece))} : U32}:
  match piece:
    case G.O{}: {==}
    case G.I{}: {==}
    case G.S{}: {==}
    case G.Z{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

def zero_restore(+n: Nat,+word: Word(n)) -> {Word.or(n,Word.and(n,word,Word.not(n,Word.zero(n))),Word.zero(n)) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n++p:
      match word:
        case WCon{False{},+tail}:
          WordEq.cons(p,False{},Word.or(p,Word.and(p,tail,Word.not(p,Word.zero(p))),Word.zero(p)),tail,zero_restore(p,tail))
        case WCon{True{},+tail}:
          WordEq.cons(p,True{},Word.or(p,Word.and(p,tail,Word.not(p,Word.zero(p))),Word.zero(p)),tail,zero_restore(p,tail))

def nonzero_and_zero(+n: Nat,word: Word(n)) -> {Bits.nonzero(n,Word.and(n,word,Word.zero(n))) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: nonzero_and_zero(p,tail)
        case WCon{True{},tail}: nonzero_and_zero(p,tail)

def selected_restore(+n: Nat,+word: Word(n),+row: Nat,
  selected: {Bits.nonzero(n,Word.and(n,word,hot(n,row))) == True{} : Bool}) ->
  {Word.or(n,Word.and(n,word,Word.not(n,hot(n,row))),hot(n,row)) == word : Word(n)}:
  match n:
    case 0n:
      Empty.absurd({Word.or(0n,Word.and(0n,word,Word.not(0n,hot(0n,row))),hot(0n,row)) == word : Word(0n)},A.false_true(selected))
    case 1n++p:
      match word row:
        case WCon{False{},+tail} 0n:
          Empty.absurd({Word.or(1n+p,Word.and(1n+p,WCon{False{},tail},Word.not(1n+p,hot(1n+p,0n))),hot(1n+p,0n)) == WCon{False{},tail} : Word(1n+p)},
            A.false_true(Equal.trans(Bool,False{},Bits.nonzero(p,Word.and(p,tail,Word.zero(p))),True{},
              Equal.sym(Bool,Bits.nonzero(p,Word.and(p,tail,Word.zero(p))),False{},nonzero_and_zero(p,tail)),selected)))
        case WCon{True{},+tail} 0n:
          WordEq.cons(p,True{},Word.or(p,Word.and(p,tail,Word.not(p,Word.zero(p))),Word.zero(p)),tail,zero_restore(p,tail))
        case WCon{False{},+tail} 1n++r:
          WordEq.cons(p,False{},Word.or(p,Word.and(p,tail,Word.not(p,hot(p,r))),hot(p,r)),tail,selected_restore(p,tail,r,selected))
        case WCon{True{},+tail} 1n++r:
          WordEq.cons(p,True{},Word.or(p,Word.and(p,tail,Word.not(p,hot(p,r))),hot(p,r)),tail,selected_restore(p,tail,r,selected))

def hot_restore(+mask: U32,+row: Nat,selected: {U32.is_ne(U32.and(mask,U32{hot(32n,row)}),0) == True{} : Bool}) ->
  {U32.or(U32.and(mask,U32.not(U32{hot(32n,row)})),U32{hot(32n,row)}) == mask : U32}:
  match mask:
    case U32{+word}:
      WordEq.u32(Word.or(32n,Word.and(32n,word,Word.not(32n,hot(32n,row))),hot(32n,row)),word,
        selected_restore(32n,word,row,Equal.trans(Bool,Bits.nonzero(32n,Word.and(32n,word,hot(32n,row))),U32.is_ne(U32.and(U32{word},U32{hot(32n,row)}),0),True{},
          Equal.sym(Bool,U32.is_ne(U32.and(U32{word},U32{hot(32n,row)}),0),Bits.nonzero(32n,Word.and(32n,word,hot(32n,row))),Bits.u32_nonzero(Word.and(32n,word,hot(32n,row)))),selected)))

def put_back(+before: U32,+piece: G.Piece,present: {BagHistorySpec.presence(before,piece) == True{} : Bool}) ->
  {U32.or(U32.and(before,U32.not(G.piece_mask(piece))),G.piece_mask(piece)) == before : U32}:
  Equal.trans(U32,U32.or(U32.and(before,U32.not(G.piece_mask(piece))),G.piece_mask(piece)),
    U32.or(U32.and(before,U32.not(U32{hot(32n,piece_row(piece))})),U32{hot(32n,piece_row(piece))}),before,
    Equal.cong(U32,U32,bit => U32.or(U32.and(before,U32.not(bit)),bit),G.piece_mask(piece),U32{hot(32n,piece_row(piece))},piece_hot(piece)),
    hot_restore(before,piece_row(piece),Equal.trans(Bool,U32.is_ne(U32.and(before,U32{hot(32n,piece_row(piece))}),0),BagHistorySpec.presence(before,piece),True{},
      Equal.cong(U32,Bool,bit => U32.is_ne(U32.and(before,bit),0),U32{hot(32n,piece_row(piece))},G.piece_mask(piece),Equal.sym(U32,G.piece_mask(piece),U32{hot(32n,piece_row(piece))},piece_hot(piece))),present)))

def bag_from_facts(+before: U32,+piece: G.Piece,+after: U32,facts: BagHistory.Facts(before,piece,after)) -> R.BagMember(before,R.bags(after,piece)):
  match facts:
    case (present,cleared):
      Inr{Inl{Equal.trans(U32,before,U32.or(U32.and(before,U32.not(G.piece_mask(piece))),G.piece_mask(piece)),U32.or(after,G.piece_mask(piece)),
        Equal.sym(U32,U32.or(U32.and(before,U32.not(G.piece_mask(piece))),G.piece_mask(piece)),before,put_back(before,piece,present)),
        Equal.cong(U32,U32,value => U32.or(value,G.piece_mask(piece)),U32.and(before,U32.not(G.piece_mask(piece))),after,
          Equal.sym(U32,after,U32.and(before,U32.not(G.piece_mask(piece))),cleared)))}}

def availability_nonempty(+before: U32,+piece: G.Piece,nonempty: {U32.is_zero(before) == False{} : Bool}) ->
  {G.available(before,piece) == BagHistorySpec.presence(before,piece) : Bool}:
  %Equal.sym(Bool,U32.is_zero(before),False{},nonempty) :
    {U32.is_ne(U32.and(G.refill(before,_),G.piece_mask(piece)),0) == BagHistorySpec.presence(before,piece) : Bool}
  {==}

def bag_flags(+before: U32,+piece: G.Piece,+after: U32,zero: Bool,aligned: {U32.is_zero(before) == zero : Bool},
  drawn: {G.draw_if(G.empty(),G.refill(before,zero),piece,G.available(G.refill(before,zero),piece)) == Some{G.Turn{G.empty(),after,piece}} : Maybe<&2,G.Turn>}) ->
  R.BagMember(before,R.bags(after,piece)):
  match zero:
    case True{}: Inl{FullClear.zero_true(before,aligned)}
    case False{}: bag_from_facts(before,piece,after,BagHistory.if_facts(before,piece,after,G.available(before,piece),Equal.sym(Bool,G.available(before,piece),BagHistorySpec.presence(before,piece),availability_nonempty(before,piece,aligned)),drawn))

def bag_cover(+before: U32,+piece: G.Piece,+after: U32,
  drawn: {G.draw(G.State{G.empty(),before},piece) == Some{G.Turn{G.empty(),after,piece}} : Maybe<&2,G.Turn>}) -> R.BagMember(before,R.bags(after,piece)):
  bag_flags(before,piece,after,U32.is_zero(before),{==},drawn)

# Exact admission and replay are separate from raw candidate generation.
def node_complete(+parent: G.State,valid: State.StateValid(parent)) -> {Policy.node_valid(parent) == True{} : Bool}:
  match parent:
    case G.State{+board,+bag}:
      match valid:
        case ((normalized,live),seven):
          %Equal.sym(U32,G.full_rows(board),0,normalized) : {Bool.and(U32.is_zero(_),Bool.and(Bool.not(G.is_lost(board)),U32.is_zero(U32.shrn(bag,7n)))) == True{} : Bool}
          %Equal.sym(Bool,G.is_lost(board),False{},live) : {Bool.and(U32.is_zero(0),Bool.and(Bool.not(_),U32.is_zero(U32.shrn(bag,7n)))) == True{} : Bool}
          %Equal.sym(U32,U32.shrn(bag,7n),0,seven) : {Bool.and(U32.is_zero(0),Bool.and(Bool.not(False{}),U32.is_zero(_))) == True{} : Bool}
          {==}

def outcome_sound(+child: G.State,+outcome: G.Outcome,checked: {R.matches(child,outcome) == True{} : Bool}) ->
  Exists(Nat,lines => {outcome == G.Played{child,lines} : G.Outcome}):
  match outcome:
    case G.Invalid{}: Empty.absurd(Exists(Nat,lines => {G.Invalid{} == G.Played{child,lines} : G.Outcome}),A.false_true(checked))
    case G.TopOut{}: Empty.absurd(Exists(Nat,lines => {G.TopOut{} == G.Played{child,lines} : G.Outcome}),A.false_true(checked))
    case G.Played{+state,+lines}:
      (lines,Equal.cong(G.State,G.Outcome,value => G.Played{value,lines},state,child,Equality.state_sound(state,child,checked)))

def node_sound(+parent: G.State,checked: {Policy.node_valid(parent) == True{} : Bool}) -> State.StateValid(parent):
  match parent:
    case G.State{+board,+bag}: PolicyProof.node_valid_sound(G.State{board,bag},checked)

def accept_if_sound(+child: G.State,+parent: G.State,+piece: G.Piece,+move: Policy.AtlasMove,valid: Bool,
  aligned: {Policy.node_valid(parent) == valid : Bool},checked: {R.accept_if(child,parent,piece,move,valid) == True{} : Bool}) -> R.Edge(child,parent,piece,move):
  match valid:
    case False{}: Empty.absurd(R.Edge(child,parent,piece,move),A.false_true(checked))
    case True{}: (node_sound(parent,aligned),outcome_sound(child,R.replay(parent,piece,move),checked))

def accept_sound(+child: G.State,+parent: G.State,+piece: G.Piece,+move: Policy.AtlasMove,checked: {R.accept(child,parent,piece,move) == True{} : Bool}) ->
  R.Edge(child,parent,piece,move):
  accept_if_sound(child,parent,piece,move,Policy.node_valid(parent),{==},checked)

def accept_complete(+child: G.State,+parent: G.State,+piece: G.Piece,+move: Policy.AtlasMove,+lines: Nat,
  valid: State.StateValid(parent),accepted: {R.replay(parent,piece,move) == G.Played{child,lines} : G.Outcome}) -> {R.accept(child,parent,piece,move) == True{} : Bool}:
  %Equal.sym(Bool,Policy.node_valid(parent),True{},node_complete(parent,valid)) : {R.accept_if(child,parent,piece,move,_) == True{} : Bool}
  %Equal.sym(G.Outcome,R.replay(parent,piece,move),G.Played{child,lines},accepted) : {R.matches(child,_) == True{} : Bool}
  Equality.state_refl(child)

# Lift the geometric witness to exact states at the retained previous bag mask.
def lifted_member(+boards: +List<G.Board>,+before: U32,+value: G.Board,member: Grid.BoardMember(value,boards)) -> R.Member(G.State{value,before},R.lift(before,boards)):
  match boards:
    case Nil{}: Empty.absurd(R.Member(G.State{value,before},R.lift(before,Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}: Inl{Equal.cong(G.Board,G.State,board => G.State{board,before},value,head,same)}
        case Inr{rest}: Inr{lifted_member(tail,before,value,rest)}

def drawn_geometry_if(+board: G.Board,+effective: U32,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+child: G.State,+lines: Nat,allowed: Bool,
  normalized: {G.full_rows(board) == 0 : U32},live: {G.is_lost(board) == False{} : Bool},
  accepted: {State.play_draw(G.draw_if(board,effective,piece,allowed),rotation,column) == G.Played{child,lines} : G.Outcome}) ->
  Grid.Covered(State.state_board(child),piece,board,Policy.AtlasMove{rotation,column},Placement.landing_shift(G.read_window(column,board),G.shape(piece,rotation))):
  match allowed:
    case False{}:
      Empty.absurd(Grid.Covered(State.state_board(child),piece,board,Policy.AtlasMove{rotation,column},Placement.landing_shift(G.read_window(column,board),G.shape(piece,rotation))),
        A.false_true(Equal.cong(G.Outcome,Bool,value => GameHistory.played(value),G.Invalid{},G.Played{child,lines},accepted)))
    case True{}: Geometry.covered(board,U32.and(effective,U32.not(G.piece_mask(piece))),piece,rotation,column,child,lines,live,normalized,accepted)

def finish_cover(+parent: G.State,+child: G.State,+piece: G.Piece,+move: Policy.AtlasMove,+shift: Nat,
  geometry: Grid.Covered(State.state_board(child),piece,State.state_board(parent),move,shift),
  bag: R.BagMember(State.state_bag(parent),R.bags(State.state_bag(child),piece)),checked: {R.accept(child,parent,piece,move) == True{} : Bool}) ->
  R.Covered(child,piece,parent,move,shift):
  match parent:
    case G.State{+board,+before}:
      match geometry:
        case (action,rest):
          match rest:
            case (vertical,member):
              +found: Grid.BoardMember(board,Grid.parents(State.state_board(child),piece,move,shift)) = member
              ((action,vertical,found),bag,lifted_member(Grid.parents(State.state_board(child),piece,move,shift),before,board,found),checked)

def covered(+parent: G.State,+piece: G.Piece,+rotation: G.Rotation,+column: Nat,+child: G.State,+lines: Nat,
  valid: State.StateValid(parent),+accepted: {R.replay(parent,piece,Policy.AtlasMove{rotation,column}) == G.Played{child,lines} : G.Outcome}) ->
  R.Covered(child,piece,parent,Policy.AtlasMove{rotation,column},Placement.landing_shift(G.read_window(column,State.state_board(parent)),G.shape(piece,rotation))):
  match parent:
    case G.State{+board,+before}:
      match valid:
        case ((normal,alive),seven):
          +normalized: {G.full_rows(board) == 0 : U32} = normal
          +live: {G.is_lost(board) == False{} : Bool} = alive
          +move: Policy.AtlasMove = Policy.AtlasMove{rotation,column}
          +effective = G.refill(before,U32.is_zero(before))
          finish_cover(G.State{board,before},child,piece,move,Placement.landing_shift(G.read_window(column,board),G.shape(piece,rotation)),
            drawn_geometry_if(board,effective,piece,rotation,column,child,lines,G.available(effective,piece),normalized,live,accepted),
            bag_cover(before,piece,State.state_bag(child),MaskHistory.draw_step(G.State{board,before},piece,rotation,column,child,lines,accepted)),
            accept_complete(child,G.State{board,before},piece,move,lines,((normalized,live),seven),accepted))

def lift_length(+boards: +List<G.Board>,+before: U32) -> {List.length(&2,G.State,R.lift(before,boards)) == List.length(&2,G.Board,boards) : Nat}:
  match boards:
    case Nil{}: {==}
    case Con{head,+tail}: Equal.cong(Nat,Nat,value => 1n+value,List.length(&2,G.State,R.lift(before,tail)),List.length(&2,G.Board,tail),lift_length(tail,before))

def bucket_bound(+child: G.State,+before: U32,+piece: G.Piece,+move: Policy.AtlasMove,+shift: Nat) ->
  {Nat.is_le(List.length(&2,G.State,R.bucket(child,before,piece,move,shift)),16n) == True{} : Bool}:
  %Equal.sym(Nat,List.length(&2,G.State,R.lift(before,Grid.parents(State.state_board(child),piece,move,shift))),List.length(&2,G.Board,Grid.parents(State.state_board(child),piece,move,shift)),
    lift_length(Grid.parents(State.state_board(child),piece,move,shift),before)) : {Nat.is_le(_,16n) == True{} : Bool}
  Geometry.bucket_bound(State.state_board(child),piece,move,shift)
