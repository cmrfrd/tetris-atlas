# 18. First-loss coefficients across a checked bag handoff
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/StrategyTable.bend as T
import ../Tetris/BoundaryFamily.bend as F
import ./Arithmetic.bend as A
import ./FirstLossWords.bend as W
import ./FirstLossPopulation.bend as Pop
import ./FirstLossTable.bend as L

# A successful row carries the smaller winning horizon to its actual next
# state. Unavailable pieces contribute zero to both observations.
def branch_agrees(~table: T.Table, ~mem: G.Board -> Bool, +d: Nat, +out: Maybe<&2,G.Outcome>,
  f: G.State -> Nat, g: G.State -> Nat, good: L.step_ok(~T.moves(table),~mem,d,out),
  next: @+y: G.State -> L.Wins(~T.moves(table),~mem,d,y) -> {f(y) == g(y) : Nat}) ->
  {W.branch(0n,f,out) == W.branch(0n,g,out) : Nat}:
  match out:
    case Some{G.Played{+y,lines}}: next(y,good)
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

# Guarantees: after a checked table handoff, two continuation observations
# give the same history count whenever they agree on its valid, exhausted
# target states. Their values on every other board and bag are immaterial.
law first_loss_table_handoff:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for ~C: Data
  for ~f: C -> G.State -> Nat
  for ~g: C -> G.State -> Nat
  for ~agree: @+ctx: C -> @+y: G.State -> {F.landing(~mem,y) == True{} : Bool} -> {f(ctx,y) == g(ctx,y) : Nat}
  for +c: C
  for +d: Nat
  for +pieces: +List<G.Piece>
  for +x: G.State
  for +win: L.Wins(~T.moves(table),~mem,d,x)
  {Pop.paths(~T.Table,~L.choose,~C,~f,table,c,d,pieces,x) ==
    Pop.paths(~T.Table,~L.choose,~C,~g,table,c,d,pieces,x) : Nat}
def first_loss_table_handoff(table,mem,C,f,g,agree,c,d,pieces,x,win):
  match d pieces:
    case 0n ps: agree(c,x,win)
    case 1n+n Nil{}: {==}
    case 1n++n Con{+p,+rest}:
      +out = V.step(~T.Table,~L.choose,table,G.draw(x,p))
      A.add_equal(W.branch(0n,y => Pop.paths(~T.Table,~L.choose,~C,~f,table,c,n,G.pieces(),y),out),
        W.branch(0n,y => Pop.paths(~T.Table,~L.choose,~C,~g,table,c,n,G.pieces(),y),out),
        Pop.paths(~T.Table,~L.choose,~C,~f,table,c,1n+n,rest,x),
        Pop.paths(~T.Table,~L.choose,~C,~g,table,c,1n+n,rest,x),
        branch_agrees(~table,~mem,n,out,y => Pop.paths(~T.Table,~L.choose,~C,~f,table,c,n,G.pieces(),y),
          y => Pop.paths(~T.Table,~L.choose,~C,~g,table,c,n,G.pieces(),y),
          L.revealed(~table,~mem,n,G.draw(x,p),L.at_piece(~T.moves(table),~mem,n,x,p,L.split(~T.moves(table),~mem,n,x,win))),
          +y => good => first_loss_table_handoff(~table,~mem,~C,~f,~g,~agree,c,n,G.pieces(),y,good)),
        first_loss_table_handoff(~table,~mem,~C,~f,~g,~agree,c,1n+n,rest,x,win))

# Keep the continuation value only at an admitted boundary board and bag.
def on_target(~mem: G.Board -> Bool, ~C: Data, ~v: C -> G.State -> Nat, c: C, +x: G.State) -> Nat:
  Bool.pick(Nat,F.landing(~mem,x),v(c,x),0n)

def true_value(+bit: Bool, +n: Nat, yes: {bit == True{} : Bool}) -> {n == Bool.pick(Nat,bit,n,0n) : Nat}:
  match bit:
    case True{}: {==}
    case False{}: Empty.absurd({n == 0n : Nat},A.false_true(yes))

def keep(~mem: G.Board -> Bool, ~C: Data, ~v: C -> G.State -> Nat, +c: C, +x: G.State,
  landed: {F.landing(~mem,x) == True{} : Bool}) ->
  {v(c,x) == on_target(~mem,~C,~v,c,x) : Nat}:
  true_value(F.landing(~mem,x),v(c,x),landed)

# Guarantees: the full continuation count of a winning table is unchanged
# when all off-target continuations are set to zero. This applies to any
# later draw offset and any continuation policy through the observation v.
law first_loss_table_target_support:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for ~C: Data
  for ~v: C -> G.State -> Nat
  for +c: C
  for +d: Nat
  for +x: G.State
  for win: L.Wins(~T.moves(table),~mem,d,x)
  {Pop.paths(~T.Table,~L.choose,~C,~v,table,c,d,G.pieces(),x) ==
    Pop.paths(~T.Table,~L.choose,~C,~(q => y => on_target(~mem,~C,~v,q,y)),table,c,d,G.pieces(),x) : Nat}
def first_loss_table_target_support(table,mem,C,v,c,d,x,win):
  first_loss_table_handoff(~table,~mem,~C,~v,~(q => y => on_target(~mem,~C,~v,q,y)),
    ~(+q => +y => yes => keep(~mem,~C,~v,q,y,yes)),c,d,G.pieces(),x,win)

def branch_zero(~table: T.Table, ~mem: G.Board -> Bool, +d: Nat, +out: Maybe<&2,G.Outcome>,
  f: G.State -> Nat, good: L.step_ok(~T.moves(table),~mem,d,out),
  next: @+y: G.State -> L.Wins(~T.moves(table),~mem,d,y) -> {f(y) == 0n : Nat}) ->
  {W.branch(0n,f,out) == 0n : Nat}:
  match out:
    case Some{G.Played{+y,lines}}: next(y,good)
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}

# Guarantees: a continuation that vanishes at all admitted landings has
# zero count at entry. Its policy and draw offset may be supplied by c.
law first_loss_table_handoff_zero:
  for ~table: T.Table
  for ~mem: G.Board -> Bool
  for ~C: Data
  for ~v: C -> G.State -> Nat
  for ~lands: @+ctx: C -> @+y: G.State -> {F.landing(~mem,y) == True{} : Bool} -> {v(ctx,y) == 0n : Nat}
  for +c: C
  for +d: Nat
  for +ps: +List<G.Piece>
  for +x: G.State
  for +win: L.Wins(~T.moves(table),~mem,d,x)
  {Pop.paths(~T.Table,~L.choose,~C,~v,table,c,d,ps,x) == 0n : Nat}
def first_loss_table_handoff_zero(table,mem,C,v,lands,c,d,ps,x,win):
  match d ps:
    case 0n _: lands(c,x,win)
    case 1n+n Nil{}: {==}
    case 1n++n Con{+p,+rest}:
      +out = V.step(~T.Table,~L.choose,table,G.draw(x,p))
      A.add_equal(W.branch(0n,y => Pop.paths(~T.Table,~L.choose,~C,~v,table,c,n,G.pieces(),y),out),0n,
        Pop.paths(~T.Table,~L.choose,~C,~v,table,c,1n+n,rest,x),0n,
        branch_zero(~table,~mem,n,out,y => Pop.paths(~T.Table,~L.choose,~C,~v,table,c,n,G.pieces(),y),
          L.revealed(~table,~mem,n,G.draw(x,p),L.at_piece(~T.moves(table),~mem,n,x,p,L.split(~T.moves(table),~mem,n,x,win))),
          +y => good => first_loss_table_handoff_zero(~table,~mem,~C,~v,~lands,c,n,G.pieces(),y,good)),
        first_loss_table_handoff_zero(~table,~mem,~C,~v,~lands,c,1n+n,rest,x,win))
