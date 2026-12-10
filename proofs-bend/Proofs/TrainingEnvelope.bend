import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Reflection.bend as Reflection
import ../Training/BoardEnvelope.bend as Envelope
import ../Training/Metrics.bend as Metrics
import ./Arithmetic.bend as Arithmetic
import ./TrainingEnvelopeLaws.bend as Laws

# 20. Training search

def fold_forward(~op: @+left: Nat -> @+right: Nat -> Nat, values: +List<Nat>, accumulated: Nat) -> Nat:
  match values:
    case Nil{}: accumulated
    case Con{head,tail}: fold_forward(~op,tail,op(accumulated,head))

def fold_backward(~op: @+left: Nat -> @+right: Nat -> Nat, values: +List<Nat>, accumulated: Nat) -> Nat:
  match values:
    case Nil{}: accumulated
    case Con{head,tail}: op(fold_backward(~op,tail,accumulated),head)

def fold_left_seed(~op: @+left: Nat -> @+right: Nat -> Nat,
  ~assoc: @+a: Nat -> @+b: Nat -> @+c: Nat -> {op(op(a,b),c) == op(a,op(b,c)) : Nat},
  +values: +List<Nat>, +left: Nat, +seed: Nat) ->
  {fold_forward(~op,values,op(left,seed)) == op(left,fold_forward(~op,values,seed)) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +next = op(seed,head)
      +before = op(op(left,seed),head)
      +after = op(left,next)
      Equal.trans(Nat,fold_forward(~op,tail,before),fold_forward(~op,tail,after),
        op(left,fold_forward(~op,tail,next)),
        Equal.cong(Nat,Nat,value => fold_forward(~op,tail,value),before,after,assoc(left,seed,head)),
        fold_left_seed(~op,~assoc,tail,left,next))

def fold_right_seed(~op: @+left: Nat -> @+right: Nat -> Nat,
  ~assoc: @+a: Nat -> @+b: Nat -> @+c: Nat -> {op(op(a,b),c) == op(a,op(b,c)) : Nat},
  ~comm: @+a: Nat -> @+b: Nat -> {op(a,b) == op(b,a) : Nat},
  +values: +List<Nat>, +seed: Nat, +right: Nat) ->
  {fold_forward(~op,values,op(seed,right)) == op(fold_forward(~op,values,seed),right) : Nat}:
  +result = fold_forward(~op,values,seed)
  +before = op(seed,right)
  +after = op(right,seed)
  Equal.trans(Nat,fold_forward(~op,values,before),fold_forward(~op,values,after),op(result,right),
    Equal.cong(Nat,Nat,value => fold_forward(~op,values,value),before,after,comm(seed,right)),
    Equal.trans(Nat,fold_forward(~op,values,after),op(right,result),op(result,right),
      fold_left_seed(~op,~assoc,values,right,seed),comm(right,result)))

def fold_reversal(~op: @+left: Nat -> @+right: Nat -> Nat,
  ~assoc: @+a: Nat -> @+b: Nat -> @+c: Nat -> {op(op(a,b),c) == op(a,op(b,c)) : Nat},
  ~comm: @+a: Nat -> @+b: Nat -> {op(a,b) == op(b,a) : Nat},
  values: +List<Nat>, +seed: Nat) ->
  {fold_forward(~op,values,seed) == fold_backward(~op,values,seed) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +before = fold_forward(~op,tail,seed)
      +after = fold_backward(~op,tail,seed)
      Equal.trans(Nat,fold_forward(~op,tail,op(seed,head)),op(before,head),op(after,head),
        fold_right_seed(~op,~assoc,~comm,tail,seed,head),
        Equal.cong(Nat,Nat,n => op(n,head),before,after,fold_reversal(~op,~assoc,~comm,tail,seed)))

def max_comm(+a: Nat, +b: Nat) -> {Nat.max(a,b) == Nat.max(b,a) : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+y: {==}
    case 1n+x 0n: {==}
    case 1n+x 1n+y:
      Equal.cong(Nat,Nat,n => 1n+n,Nat.max(x,y),Nat.max(y,x),max_comm(x,y))

def board_height(surface: Metrics.Surface) -> Nat:
  Metrics.Surface{height,previous,holes,bumpiness} = surface
  height

def board_holes(surface: Metrics.Surface) -> Nat:
  Metrics.Surface{height,previous,holes,bumpiness} = surface
  holes

def column_holes(+bits: U32) -> Nat:
  Nat.sub(Game.height(bits),U32.popcount(bits))

def height_reversal(+board: Game.Board) ->
  {board_height(Metrics.surface(board)) == board_height(Metrics.surface(Reflection.board(board))) : Nat}:
  Game.Board{a,b,c,d,e,f,g,h,i,j}=board
  fold_reversal(~Nat.max,~Arithmetic.max_assoc,~max_comm,
    [Game.height(a),Game.height(b),Game.height(c),Game.height(d),Game.height(e),
      Game.height(f),Game.height(g),Game.height(h),Game.height(i),Game.height(j)],0n)

def adding(+a: Nat, +b: Nat) -> Nat:
  Nat.add(a,b)

def adding_assoc(+a: Nat, +b: Nat, +c: Nat) ->
  {adding(adding(a,b),c) == adding(a,adding(b,c)) : Nat}:
  Arithmetic.add_assoc(a,b,c)

def holes_reversal(+board: Game.Board) ->
  {board_holes(Metrics.surface(board)) == board_holes(Metrics.surface(Reflection.board(board))) : Nat}:
  Game.Board{a,b,c,d,e,f,g,h,i,j}=board
  fold_reversal(~adding,~adding_assoc,~Arithmetic.add_comm,
    [column_holes(a),column_holes(b),column_holes(c),column_holes(d),column_holes(e),
      column_holes(f),column_holes(g),column_holes(h),column_holes(i),column_holes(j)],0n)

def equivalent_surface(+height: Nat, +holes: Nat, +first: Metrics.Surface, +other: Metrics.Surface,
  same_height: {board_height(other) == board_height(first) : Nat},
  same_holes: {board_holes(other) == board_holes(first) : Nat}) ->
  {Envelope.accepts(Envelope.Bounded{height,holes},other) ==
    Envelope.accepts(Envelope.Bounded{height,holes},first) : Bool}:
  match first other:
    case Metrics.Surface{+a,p,+b,r} Metrics.Surface{+c,s,+d,t}:
      Equal.trans(Bool,Bool.and(Nat.is_le(c,height),Nat.is_le(d,holes)),
        Bool.and(Nat.is_le(a,height),Nat.is_le(d,holes)),Bool.and(Nat.is_le(a,height),Nat.is_le(b,holes)),
        Equal.cong(Nat,Bool,value => Bool.and(Nat.is_le(value,height),Nat.is_le(d,holes)),c,a,same_height),
        Equal.cong(Nat,Bool,value => Bool.and(Nat.is_le(a,height),Nat.is_le(value,holes)),d,b,same_holes))

def Laws.training_reflection_preserves_envelope(limits,board):
  match limits:
    case Envelope.Unbounded{}: {==}
    case Envelope.Bounded{height,holes}:
      +first = Metrics.surface(Reflection.board(board))
      +other = Metrics.surface(board)
      Equal.sym(Bool,Envelope.accepts(Envelope.Bounded{height,holes},other),
        Envelope.accepts(Envelope.Bounded{height,holes},first),
        equivalent_surface(height,holes,first,other,height_reversal(board),holes_reversal(board)))

def reflect_guard(guard: Bool, +outcome: Game.Outcome) ->
  {Reflection.outcome(Bool.pick(Game.Outcome,guard,outcome,Game.Invalid{})) ==
    Bool.pick(Game.Outcome,guard,Reflection.outcome(outcome),Game.Invalid{}) : Game.Outcome}:
  match guard:
    case True{}: {==}
    case False{}: {==}

def Laws.training_reflection_commutes_with_restriction(limits,outcome):
  match limits outcome:
    case Envelope.Unbounded{} _: {==}
    case Envelope.Bounded{height,holes} Game.Invalid{}: {==}
    case Envelope.Bounded{height,holes} Game.TopOut{}: {==}
    case Envelope.Bounded{+height,+holes} Game.Played{Game.State{+board,+bag},+lines}:
      +limits1 : Envelope.Limits = Envelope.Bounded{height,holes}
      +played : Game.Outcome = Game.Played{Game.State{board,bag},lines}
      +ordinary = Envelope.accepts(limits1,Metrics.surface(board))
      +mirrored = Envelope.accepts(limits1,Metrics.surface(Reflection.board(board)))
      +result = Reflection.outcome(played)
      Equal.trans(Game.Outcome,Reflection.outcome(Envelope.restrict(limits1,played)),
        Bool.pick(Game.Outcome,ordinary,result,Game.Invalid{}),
        Bool.pick(Game.Outcome,mirrored,result,Game.Invalid{}),
        reflect_guard(ordinary,played),
        Equal.cong(Bool,Game.Outcome,flag => Bool.pick(Game.Outcome,flag,result,Game.Invalid{}),
          ordinary,mirrored,Equal.sym(Bool,mirrored,ordinary,Laws.training_reflection_preserves_envelope(limits1,board))))


def Laws.training_reflection_lifts_outcome(limits,ordinary,mirrored,same):
  Equal.trans(Game.Outcome,Reflection.outcome(Envelope.restrict(limits,ordinary)),
    Envelope.restrict(limits,Reflection.outcome(ordinary)),Envelope.restrict(limits,mirrored),
    Laws.training_reflection_commutes_with_restriction(limits,ordinary),
    Equal.cong(Game.Outcome,Game.Outcome,result => Envelope.restrict(limits,result),
      Reflection.outcome(ordinary),mirrored,same))
