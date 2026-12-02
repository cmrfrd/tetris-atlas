import Base
import ../Tetris/CodecReachability.bend as Scan
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Actions
import ../Tetris/State.bend as State
import ./Arithmetic.bend as A
import ./CodecRoofFitLaws.bend as Laws
import ./CodecRoofLocal.bend as LocalProof
import ./CodecRoofLocalLaws.bend as Local
import ./Equality.bend as Eq
import ./Policy.bend as Logic

def fits_if_candidate(+window: Game.Window4,+shape: Game.Shape,
  +checked: {Roof.candidate(window,shape) == True{} : Bool}) ->
  {Fit.fits(window,shape) == True{} : Bool}:
  +height = Game.height(Roof.left_lane(window))
  +shift = Nat.sub(Game.height(Roof.left_raw(shape)),height)
  +sprite = Place.sprite_window(shape,shift)
  +active = Nat.is_lt(0n,height)
  +in_range = Nat.is_le(shift,Place.empty_shift(shape))
  +fits = Roof.window_ok(window,sprite)
  +lands = Nat.is_eq(shift,Place.landing_shift(Roof.erase_window(window,sprite),shape))
  +full = Roof.at_shift(window,shape,shift)
  +part = Eq.and_right(active,full,checked)
  Logic.and_intro(active,Bool.and(in_range,fits),Eq.and_left(active,full,checked),
    Logic.and_intro(in_range,fits,Eq.and_left(in_range,Bool.and(fits,lands),part),
      Eq.and_left(fits,lands,Eq.and_right(in_range,Bool.and(fits,lands),part))))

def more_at_move(+query: Roof.Query,+move: Policy.AtlasMove,checked: {Roof.at_move(query,move) == True{} : Bool}) ->
  {Fit.at_move(query,move) == True{} : Bool}:
  Roof.Query{board,piece} = query
  Policy.AtlasMove{rotation,origin} = move
  fits_if_candidate(Game.read_window(origin,board),Game.shape(piece,rotation),checked)

def yes_step(before: Bool,after: Bool,+old_tail: Bool,+new_tail: Bool,
  head: {before == True{} : Bool} -> {after == True{} : Bool},
  tail: {old_tail == True{} : Bool} -> {new_tail == True{} : Bool},
  found: {List.any.if(_ => old_tail,before) == True{} : Bool}) ->
  {List.any.if(_ => new_tail,after) == True{} : Bool}:
  match before after:
    case True{} True{}: {==}
    case False{} True{}: {==}
    case True{} False{}: Empty.absurd({new_tail == True{} : Bool},A.false_true(head({==})))
    case False{} False{}: tail(found)

def any_more(~A: Data,~D: Data,~before: @+context: D -> @+item: A -> Bool,~after: @+context: D -> @+item: A -> Bool,
  ~step: @+context: D -> @+item: A -> @_: {before(context,item) == True{} : Bool} -> {after(context,item) == True{} : Bool},
  +context: D,items: +List<A>,found: {Scan.any(~A,~D,~before,context,items) == True{} : Bool}) ->
  {Scan.any(~A,~D,~after,context,items) == True{} : Bool}:
  match items:
    case Nil{}: found
    case Con{+head,+tail}:
      yes_step(before(context,head),after(context,head),Scan.any(~A,~D,~before,context,tail),
        Scan.any(~A,~D,~after,context,tail),yes => step(context,head,yes),
        yes => any_more(~A,~D,~before,~after,~step,context,tail,yes),found)

def more_at_piece(+board: Game.Board,+piece: Game.Piece,checked: {Roof.at_piece(board,piece) == True{} : Bool}) ->
  {Fit.at_piece(board,piece) == True{} : Bool}:
  any_more(~Policy.AtlasMove,~Roof.Query,~Roof.at_move,~Fit.at_move,~more_at_move,Roof.Query{board,piece},Actions.actions(piece),checked)

def more_possible(+board: Game.Board,checked: {Roof.possible(board) == True{} : Bool}) ->
  {Fit.possible(board) == True{} : Bool}:
  any_more(~Game.Piece,~Game.Board,~Roof.at_piece,~Fit.at_piece,~more_at_piece,board,Game.pieces(),checked)

def reject_from_fit(+gap: Bool,full: Bool,+fit: Bool,
  included: {full == True{} : Bool} -> {fit == True{} : Bool},rejected: {Bool.and(gap,Bool.not(fit)) == True{} : Bool}) ->
  {Bool.and(gap,Bool.not(full)) == True{} : Bool}:
  match full:
    case False{}: Logic.and_intro(gap,True{},Eq.and_left(gap,Bool.not(fit),rejected),{==})
    case True{}:
      Empty.absurd({Bool.and(gap,False{}) == True{} : Bool},
        A.false_true(Equal.trans(Bool,False{},Bool.not(fit),True{},
          Equal.sym(Bool,Bool.not(fit),False{},Equal.cong(Bool,Bool,Bool.not,fit,True{},included({==}))),
          Eq.and_right(gap,Bool.not(fit),rejected))))

def Laws.codec_roof_fit_subset(board,rejected):
  reject_from_fit(Roof.gapped(board),Roof.possible(board),Fit.possible(board),yes => more_possible(board,yes),rejected)

def no_rejection(result: Bool,strong: Bool,allows: {result == True{} : Bool} -> {strong == True{} : Bool},
  stayed: {strong == False{} : Bool}) -> {result == False{} : Bool}:
  match result:
    case False{}: {==}
    case True{}: Equal.trans(Bool,True{},strong,False{},Equal.sym(Bool,strong,True{},allows({==})),stayed)

def Laws.codec_roof_fit_unreachable(records,end,history):
  +board = State.state_board(end)
  no_rejection(Fit.excluded(board),Roof.excluded(board),yes => Laws.codec_roof_fit_subset(board,yes),
    Local.codec_roof_local_unreachable(records,end,history))
