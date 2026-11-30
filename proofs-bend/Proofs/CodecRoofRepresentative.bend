import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofClass.bend as Class
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy
import ../Tetris/Predecessor.bend as Moves
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofProfile.bend as Profile
import ./CodecRoofClass.bend as ClassProof
import ./CodecRoofClassLaws.bend as ClassLaws
import ./CodecRoofCheckLists.bend as Scan
import ./CodecRoofRepresentativeLaws.bend as Laws

def include_exact(+largest: Nat,flag: Bool,+piece: Game.Piece,+rotation: Game.Rotation,+tail: +List<Game.Shape>,
  exact: Laws.Exact(1n+largest,tail),+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  Laws.Exact(1n+largest,Frontier.include(flag,Game.shape(piece,rotation),tail)):
  match flag:
    case False{}: exact
    case True{}:
      window => Scan.any_same(Roof.candidate(window,Game.shape(piece,rotation)),
        Roof.candidate(ClassLaws.map_window(1n+largest,window),Game.shape(piece,rotation)),
        _ => Frontier.possible(window,tail),_ => Frontier.possible(ClassLaws.map_window(1n+largest,window),tail),
        ClassLaws.codec_roof_class_reduce_at_exact(largest,window,piece,rotation,enough),exact(window))

def move_checks(+largest: Nat,+origin: Nat,+piece: Game.Piece,+moves: +List<Policy.AtlasMove>,+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  Laws.Exact(1n+largest,Frontier.moves(origin,piece,moves)):
  match moves:
    case Nil{}: _ => {==}
    case Con{Policy.AtlasMove{rotation,origin_at},+tail}:
      include_exact(largest,Nat.is_eq(origin_at,origin),piece,rotation,Frontier.moves(origin,piece,tail),
        move_checks(largest,origin,piece,tail,enough),enough)

def append_checks(+count: Nat,+left: +List<Game.Shape>,+right: +List<Game.Shape>,
  a: Laws.Exact(count,left),b: Laws.Exact(count,right),+window: Game.Window4) ->
  {Frontier.possible(window,List.append(&2,Game.Shape,left,right)) ==
    Frontier.possible(ClassLaws.map_window(count,window),List.append(&2,Game.Shape,left,right)) : Bool}:
  +reduced = ClassLaws.map_window(count,window)
  +raw = Bool.or(Frontier.possible(window,left),Frontier.possible(window,right))
  +normalized = Bool.or(Frontier.possible(reduced,left),Frontier.possible(reduced,right))
  +joined = List.append(&2,Game.Shape,left,right)
  Equal.trans(Bool,Frontier.possible(window,joined),raw,Frontier.possible(reduced,joined),Scan.append_scan(window,left,right),
    Equal.trans(Bool,raw,normalized,Frontier.possible(reduced,joined),
      Scan.or_same(Frontier.possible(window,left),Frontier.possible(window,right),
        Frontier.possible(reduced,left),Frontier.possible(reduced,right),a(window),b(window)),
      Equal.sym(Bool,Frontier.possible(reduced,joined),normalized,Scan.append_scan(reduced,left,right))))

def piece_checks(+largest: Nat,+origin: Nat,+catalog: +List<Game.Piece>,+enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  Laws.Exact(1n+largest,Frontier.pieces(origin,catalog)):
  match catalog:
    case Nil{}: _ => {==}
    case Con{+piece,+tail}:
      +moves = Moves.actions(piece)
      append_checks(1n+largest,Frontier.moves(origin,piece,moves),Frontier.pieces(origin,tail),
        move_checks(largest,origin,piece,moves,enough),piece_checks(largest,origin,tail,enough))

def Laws.codec_roof_compiled_checks_exact(largest,catalog,enough):
  (_ => {==},(_ => {==},(_ => {==},(piece_checks(largest,0n,catalog,enough),(piece_checks(largest,1n,catalog,enough),
    (piece_checks(largest,2n,catalog,enough),(piece_checks(largest,3n,catalog,enough),(piece_checks(largest,4n,catalog,enough),
    (piece_checks(largest,5n,catalog,enough),(piece_checks(largest,6n,catalog,enough),Unit{}))))))))))

def Laws.codec_roof_representative_step(count,before,byte):
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = before
  Upper.Byte{_,_,_} = byte
  {==}

def reduced_window(+count: Nat,+before: Upper.Cursor,+byte: Upper.Byte) ->
  {ClassLaws.map_window(count,Upper.window(before,byte)) ==
    Upper.with_window(Laws.reduce(count,before),Groups.representative_at(count,byte)) : Game.Window4}:
  Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} = before
  Upper.Byte{_,_,_} = byte
  {==}

def Laws.codec_roof_representative_gate(count,before,byte,shapes,exact):
  %reduced_window(count,before,byte) : {Frontier.possible(Upper.window(before,byte),shapes) == Frontier.possible(_,shapes) : Bool}
  exact(Upper.window(before,byte))

def zero_at(flag: Bool) -> {Class.select(flag,0,0) == 0 : U32}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def empty_column(+count: Nat) -> {Class.representative_at(count,0) == 0 : U32}:
  zero_at(Class.agrees_at(count,0,Profile.filled(Profile.read(0))))

def Laws.codec_roof_representative_initial(count):
  Equal.cong(U32,Upper.Cursor,zero => Upper.Cursor{Upper.Tail{zero,zero,zero},Frontier.Leading{},255,0,0n,0n},
    Class.representative_at(count,0),0,empty_column(count))

def right_reduce(+count: Nat,+window: Game.Window4,zero: {Class.representative_at(count,0) == 0 : U32}) ->
  {ClassLaws.map_window(count,Frontier.right(window)) == Frontier.right(ClassLaws.map_window(count,window)) : Game.Window4}:
  Game.Window4{_,a,b,c} = window
  Equal.cong(U32,Game.Window4,value => Game.Window4{Class.representative_at(count,a),Class.representative_at(count,b),Class.representative_at(count,c),value},Class.representative_at(count,0),0,zero)

def right_check(+count: Nat,-rest: @+window: Game.Window4 -> Bool,+window: Game.Window4,+shapes: +List<Game.Shape>,
  exact: Laws.Exact(count,shapes),zero: {Class.representative_at(count,0) == 0 : U32},
  later: {rest(Frontier.right(window)) == rest(ClassLaws.map_window(count,Frontier.right(window))) : Bool}) ->
  {List.any.if(_ => rest(Frontier.right(window)),Frontier.possible(Frontier.right(window),shapes)) ==
    List.any.if(_ => rest(Frontier.right(ClassLaws.map_window(count,window))),
      Frontier.possible(Frontier.right(ClassLaws.map_window(count,window)),shapes)) : Bool}:
  +next = Frontier.right(window)
  +reduced = ClassLaws.map_window(count,next)
  +shifted = Frontier.right(ClassLaws.map_window(count,window))
  Equal.trans(Bool,List.any.if(_ => rest(next),Frontier.possible(next,shapes)),
    List.any.if(_ => rest(reduced),Frontier.possible(reduced,shapes)),
    List.any.if(_ => rest(shifted),Frontier.possible(shifted,shapes)),
    Scan.any_same(Frontier.possible(next,shapes),Frontier.possible(reduced,shapes),
      _ => rest(next),_ => rest(reduced),exact(next),later),
    Equal.cong(Game.Window4,Bool,at => List.any.if(_ => rest(at),Frontier.possible(at,shapes)),
      reduced,shifted,right_reduce(count,window,zero)))

def wall_inner(+shapes: +List<Game.Shape>,+window: Game.Window4) -> Bool:
  List.any.if(_ => False{},Frontier.possible(Frontier.right(window),shapes))

def wall_middle(+eight: +List<Game.Shape>,+nine: +List<Game.Shape>,+window: Game.Window4) -> Bool:
  +next = Frontier.right(window)
  List.any.if(_ => wall_inner(nine,next),Frontier.possible(next,eight))

def wall_exact(+largest: Nat,+window: Game.Window4,+catalog: +List<Game.Piece>,
  +enough: {Nat.is_le(32n,largest) == True{} : Bool}) ->
  {Frontier.wall(window,Laws.border(Frontier.assemble(catalog))) ==
    Frontier.wall(ClassLaws.map_window(1n+largest,window),Laws.border(Frontier.assemble(catalog))) : Bool}:
  +next = Frontier.right(window)
  +last = Frontier.right(next)
  +seven = Frontier.pieces(7n,catalog)
  +eight = Frontier.pieces(8n,catalog)
  +nine = Frontier.pieces(9n,catalog)
  right_check(1n+largest,wall_middle(eight,nine),window,seven,piece_checks(largest,7n,catalog,enough),empty_column(1n+largest),
    right_check(1n+largest,wall_inner(nine),next,eight,piece_checks(largest,8n,catalog,enough),empty_column(1n+largest),
      right_check(1n+largest,_ => False{},last,nine,piece_checks(largest,9n,catalog,enough),empty_column(1n+largest),{==})))

def Laws.codec_roof_representative_terminal(largest,before,cap,catalog,enough):
  Upper.Cursor{Upper.Tail{+a,+b,+c},+runs,+common,+occupied,+holes,_} = before
  +border = Laws.border(Frontier.assemble(catalog))
  +raw : Game.Window4 = Game.Window4{0,a,b,c}
  +gate = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
  +budget = Nat.is_le(holes,cap)
  +ceiling = Frontier.separated(runs)
  +left = Frontier.wall(raw,border)
  +right = Frontier.wall(ClassLaws.map_window(1n+largest,raw),border)
  %empty_column(1n+largest) :
    {Bool.and(gate,Bool.and(budget,Bool.and(ceiling,Bool.not(left)))) ==
      Bool.and(gate,Bool.and(budget,Bool.and(ceiling,Bool.not(Frontier.wall(Game.Window4{_,Class.representative_at(1n+largest,a),Class.representative_at(1n+largest,b),Class.representative_at(1n+largest,c)},border))))) : Bool}
  Equal.cong(Bool,Bool,test => Bool.and(gate,Bool.and(budget,Bool.and(ceiling,Bool.not(test)))),
    left,right,wall_exact(largest,raw,catalog,enough))
