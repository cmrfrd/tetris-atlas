import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Return.bend as R
import ../Tetris/ReturnBank.bend as B
import ../Tetris/Equality.bend as E
import ./Arithmetic.bend as A
import ./Equality.bend as Eq
import ./FirstLossSafety.bend as Safety
import ./ReturnBranches.bend as Branches
import ../Tetris/Invariant.bend as I
import ./BoardUniverse.bend as Universe

# 1. One row per visible state
#
# One row gives seven one-piece replies. After a successful placement the
# child is Finish, so the next reveal looks up the complete successor state.
# No future piece or draw order is accessible to the compiled policy.
def expected(out: G.Outcome) -> G.State:
  match out:
    case G.Played{x,n}: x
    case _: G.init()

def edge(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ctx: D, draw: Maybe<&2,G.Turn>) -> R.ReturnEdge:
  match draw:
    case None{}: R.ReturnEdge{P.AtlasMove{G.R0{},0n},G.init(),R.Finish{}}
    case Some{+turn}:
      +move = choose(ctx,turn)
      R.ReturnEdge{move,expected(P.play_move(turn,move)),R.Finish{}}

def tree(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State) -> R.ReturnTree:
  R.Respond{edge(~D,~choose,ctx,G.draw(x,G.O{})),edge(~D,~choose,ctx,G.draw(x,G.I{})),
    edge(~D,~choose,ctx,G.draw(x,G.S{})),edge(~D,~choose,ctx,G.draw(x,G.Z{})),edge(~D,~choose,ctx,G.draw(x,G.T{})),
    edge(~D,~choose,ctx,G.draw(x,G.L{})),edge(~D,~choose,ctx,G.draw(x,G.J{}))}

def compile(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, states: +List<G.State>) -> +List<B.Row>:
  match states:
    case Nil{}: []
    case Con{+x,rest}: Con{B.Row{x,tree(~D,~choose,ctx,x)},compile(~D,~choose,ctx,rest)}

def when_head(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +key: G.State, +rest: +List<G.State>,
  flag: Bool, +observed: {E.state_same(x,key) == flag : Bool}, member: E.Member(G.State,x,Con{key,rest}),
  tail: E.Member(G.State,x,rest) -> {B.lookup(compile(~D,~choose,ctx,rest),x) == tree(~D,~choose,ctx,x) : R.ReturnTree}) ->
  {B.choose(flag,tree(~D,~choose,ctx,key),u => B.lookup(compile(~D,~choose,ctx,rest),x)) == tree(~D,~choose,ctx,x) : R.ReturnTree}:
  match flag:
    case True{}:
      Equal.cong(G.State,R.ReturnTree,s => tree(~D,~choose,ctx,s),key,x,Equal.sym(G.State,x,key,Eq.state_sound(x,key,observed)))
    case False{}:
      match member:
        case Inl{same}:
          Empty.absurd({B.lookup(compile(~D,~choose,ctx,rest),x) == tree(~D,~choose,ctx,x) : R.ReturnTree},
            A.false_true(Equal.trans(Bool,False{},E.state_same(x,key),True{},Equal.sym(Bool,E.state_same(x,key),False{},observed),
              Eq.state_complete(x,key,same))))
        case Inr{later}: tail(later)

def lookup(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +states: +List<G.State>, +x: G.State,
  member: E.Member(G.State,x,states)) ->
  {B.lookup(compile(~D,~choose,ctx,states),x) == tree(~D,~choose,ctx,x) : R.ReturnTree}:
  match states:
    case Nil{}: Empty.absurd({B.lookup([],x) == tree(~D,~choose,ctx,x) : R.ReturnTree},member)
    case Con{+key,+rest}:
      when_head(~D,~choose,ctx,x,key,rest,E.state_same(x,key),{==},member,later => lookup(~D,~choose,ctx,rest,x,later))

# Finite Cartesian product, constructed symbolically. From a list of column
# words the established board enumeration covers every raw ten-column board.
def with_masks(+board: G.Board, masks: +List<U32>, rest: +List<G.State>) -> +List<G.State>:
  match masks:
    case Nil{}: rest
    case Con{m,ms}: Con{G.State{board,m},with_masks(board,ms,rest)}

def states(boards: +List<G.Board>, +masks: +List<U32>) -> +List<G.State>:
  match boards:
    case Nil{}: []
    case Con{b,bs}: with_masks(b,masks,states(bs,masks))

def mask_hit(+b: G.Board, +ms: +List<U32>, +rest: +List<G.State>, +m: U32, found: E.Member(U32,m,ms)) ->
  E.Member(G.State,G.State{b,m},with_masks(b,ms,rest)):
  match ms:
    case Nil{}: Empty.absurd(E.Member(G.State,G.State{b,m},rest),found)
    case Con{+q,+qs}:
      match found:
        case Inl{same}: Inl{Equal.cong(U32,G.State,k => G.State{b,k},m,q,same)}
        case Inr{later}: Inr{mask_hit(b,qs,rest,m,later)}

def skip(b: G.Board, ms: +List<U32>, +rest: +List<G.State>, +x: G.State, found: E.Member(G.State,x,rest)) ->
  E.Member(G.State,x,with_masks(b,ms,rest)):
  match ms:
    case Nil{}: found
    case Con{q,qs}: Inr{skip(b,qs,rest,x,found)}

def listed(+bs: +List<G.Board>, +ms: +List<U32>, +b: G.Board, +m: U32, fb: E.Member(G.Board,b,bs), fm: E.Member(U32,m,ms)) ->
  E.Member(G.State,G.State{b,m},states(bs,ms)):
  match bs:
    case Nil{}: Empty.absurd(E.Member(G.State,G.State{b,m},[]),fb)
    case Con{+head,+tail}:
      match fb:
        case Inl{same}:
          %Equal.sym(G.Board,b,head,same) : E.Member(G.State,G.State{_,m},with_masks(head,ms,states(tail,ms)))
          mask_hit(head,ms,states(tail,ms),m,fm)
        case Inr{later}: skip(head,ms,states(tail,ms),G.State{b,m},listed(tail,ms,b,m,later,fm))

def step(actual: Maybe<&2,G.Outcome>) -> B.Step:
  match actual:
    case None{}: B.Unavailable{}
    case Some{out}: B.outcome(out,R.Finish{})

def reply(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +draw: Maybe<&2,G.Turn>) ->
  {B.reply(edge(~D,~choose,ctx,draw),draw) == step(V.step(~D,~choose,ctx,draw)) : B.Step}:
  match draw:
    case None{}: {==}
    case Some{turn}: {==}

def advance(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +p: G.Piece) ->
  {B.advance(tree(~D,~choose,ctx,x),x,p) == step(V.step(~D,~choose,ctx,G.draw(x,p))) : B.Step}:
  match p:
    case G.O{}: reply(~D,~choose,ctx,G.draw(x,G.O{}))
    case G.I{}: reply(~D,~choose,ctx,G.draw(x,G.I{}))
    case G.S{}: reply(~D,~choose,ctx,G.draw(x,G.S{}))
    case G.Z{}: reply(~D,~choose,ctx,G.draw(x,G.Z{}))
    case G.T{}: reply(~D,~choose,ctx,G.draw(x,G.T{}))
    case G.L{}: reply(~D,~choose,ctx,G.draw(x,G.L{}))
    case G.J{}: reply(~D,~choose,ctx,G.draw(x,G.J{}))

def resume(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +out: Maybe<&2,G.Outcome>, +rows: +List<B.Row>, +word: +List<G.Piece>,
  ih: @+y: G.State -> {B.run(word,rows,R.Finish{})(y) == V.run(~D,~choose,ctx,word)(y) : Bool}) ->
  {B.resume(step(out),t => B.run(word,rows,t)) == P.resume(V.run(~D,~choose,ctx,word),out) : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{+y,lines}}: ih(y)

def run_step(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +rows: +List<B.Row>, +ps: +List<G.Piece>, +x: G.State, +p: G.Piece,
  found: {B.lookup(rows,x) == tree(~D,~choose,ctx,x) : R.ReturnTree},
  ih: @+y: G.State -> {B.run(ps,rows,R.Finish{})(y) == V.run(~D,~choose,ctx,ps)(y) : Bool}) ->
  {B.run(Con{p,ps},rows,R.Finish{})(x) == V.run(~D,~choose,ctx,Con{p,ps})(x) : Bool}:
  %Equal.sym(R.ReturnTree,B.lookup(rows,x),tree(~D,~choose,ctx,x),found) :
    {B.resume(B.advance(_,x,p),t => B.run(ps,rows,t)) == V.run(~D,~choose,ctx,Con{p,ps})(x) : Bool}
  %Equal.sym(B.Step,B.advance(tree(~D,~choose,ctx,x),x,p),step(V.step(~D,~choose,ctx,G.draw(x,p))),advance(~D,~choose,ctx,x,p)) :
    {B.resume(_,t => B.run(ps,rows,t)) == V.run(~D,~choose,ctx,Con{p,ps})(x) : Bool}
  resume(~D,~choose,ctx,V.step(~D,~choose,ctx,G.draw(x,p)),rows,ps,ih)

def member_cast(-T: Data, +x: T, +bs: +List<T>, +universe: +List<T>, eq: {bs == universe : +List<T>},
  member: E.Member(T,x,universe)) -> E.Member(T,x,bs):
  %Equal.sym(+List<T>,bs,universe,eq) : E.Member(T,x,_)
  member

# Enumerate complete runtime states symbolically. The two equalities are data
# and can be carried through induction without specializing a template to
# the enumeration. At each turn only one board and one mask membership is used.
def run(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +bs: +List<G.Board>, +ms: +List<U32>,
  +boards: {bs == I.all_boards(I.wrap(I.words(32n))) : +List<G.Board>},
  +masks: {ms == I.wrap(I.words(32n)) : +List<U32>},
  +ctx: D, word: +List<G.Piece>, +x: G.State) ->
  {B.run(word,compile(~D,~choose,ctx,states(bs,ms)),R.Finish{})(x) == V.run(~D,~choose,ctx,word)(x) : Bool}:
  match word x:
    case Nil{} _: {==}
    case Con{+p,+ps} G.State{+b,+m}:
      +x = {G.State{b,m} : G.State}
      +fb = member_cast(G.Board,b,bs,I.all_boards(I.wrap(I.words(32n))),boards,Universe.board_listed(b))
      +fm = member_cast(U32,m,ms,I.wrap(I.words(32n)),masks,Universe.column_listed(m))
      run_step(~D,~choose,ctx,compile(~D,~choose,ctx,states(bs,ms)),ps,x,p,
        lookup(~D,~choose,ctx,states(bs,ms),x,listed(bs,ms,b,m,fb,fm)),
        y => run(~D,~choose,bs,ms,boards,masks,ctx,ps,y))

# 2. From a zero series to the project root
#
# Guarantees: zero coefficients for a fixed online policy from the new game
# give a finite return bank and entry tree for that same policy.
law first_loss_bank_from_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for zero: Safety.zeros(~D,~choose,ctx,G.init())
  Branches.InfinitePlay()
def first_loss_bank_from_zero(D,choose,ctx,zero):
  +bs = I.all_boards(I.wrap(I.words(32n)))
  +ms = I.wrap(I.words(32n))
  +rows = compile(~D,~choose,ctx,states(bs,ms))
  (rows,R.Finish{},+pieces => Equal.trans(Bool,B.run(pieces,rows,R.Finish{})(G.init()),V.run(~D,~choose,ctx,pieces)(G.init()),True{},
    run(~D,~choose,bs,ms,{==},{==},ctx,pieces,G.init()),
    Safety.first_loss_kernel_survives(~D,~choose,ctx,pieces,G.init(),zero)))
