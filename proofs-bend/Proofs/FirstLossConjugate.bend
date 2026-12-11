import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/Value.bend as V
import ../Tetris/Mirror.bend as M
import ../Tetris/Cells.bend as C
import ../Tetris/State.bend as R
import ../Tetris/BagPrefixes.bend as Radix
import ./Mirror.bend as Geometry
import ./Arithmetic.bend as A
import ./FirstLossWords.bend as W

# Evaluate the original policy at the opposite observation. Reflect its
# chosen placement back using the piece it actually saw. This construction
# also applies to asymmetric policies and to invalid fallback actions.
def conjugate(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, ctx: D, t: G.Turn) -> P.AtlasMove:
  +opposite = M.turn(t)
  M.move(M.current(opposite),choose(ctx,opposite))

def map_out(out: Maybe<&2,G.Outcome>) -> Maybe<&2,G.Outcome>:
  match out:
    case None{}: None{}
    case Some{o}: Some{M.outcome(o)}

def played(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +turn: G.Turn) ->
  {P.play_move(M.turn(turn),conjugate(~D,~choose,ctx,M.turn(turn))) == M.outcome(P.play_move(turn,choose(ctx,turn))) : G.Outcome}:
  +act = choose(ctx,turn)
  Equal.trans(G.Outcome,P.play_move(M.turn(turn),conjugate(~D,~choose,ctx,M.turn(turn))),
    P.play_move(M.turn(turn),M.move(M.current(turn),act)),M.outcome(P.play_move(turn,act)),
    Equal.cong(G.Turn,G.Outcome,t => P.play_move(M.turn(turn),M.move(M.current(t),choose(ctx,t))),
      M.turn(M.turn(turn)),turn,Geometry.turn_involution(turn)),Geometry.play_mirror(turn,act))

def on_draw(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +draw: Maybe<&2,G.Turn>) ->
  {V.step(~D,~conjugate(~D,~choose),ctx,M.drawn(draw)) == map_out(V.step(~D,~choose,ctx,draw)) : Maybe<&2,G.Outcome>}:
  match draw:
    case None{}: {==}
    case Some{+t}:
      Equal.cong(G.Outcome,Maybe<&2,G.Outcome>,o => Some{o},
        P.play_move(M.turn(t),conjugate(~D,~choose,ctx,M.turn(t))),M.outcome(P.play_move(t,choose(ctx,t))),played(~D,~choose,ctx,t))

def step(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +p: G.Piece) ->
  {V.step(~D,~conjugate(~D,~choose),ctx,G.draw(M.state(x),M.piece(p))) == map_out(V.step(~D,~choose,ctx,G.draw(x,p))) : Maybe<&2,G.Outcome>}:
  Equal.trans(Maybe<&2,G.Outcome>,V.step(~D,~conjugate(~D,~choose),ctx,G.draw(M.state(x),M.piece(p))),
    V.step(~D,~conjugate(~D,~choose),ctx,M.drawn(G.draw(x,p))),map_out(V.step(~D,~choose,ctx,G.draw(x,p))),
    Equal.cong(Maybe<&2,G.Turn>,Maybe<&2,G.Outcome>,t => V.step(~D,~conjugate(~D,~choose),ctx,t),
      G.draw(M.state(x),M.piece(p)),M.drawn(G.draw(x,p)),Geometry.draw_mirror(x,p)),on_draw(~D,~choose,ctx,G.draw(x,p)))

def word(ps: +List<G.Piece>) -> +List<G.Piece>:
  match ps:
    case Nil{}: []
    case Con{p,tail}: Con{M.piece(p),word(tail)}

def resume(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +ps: +List<G.Piece>, +out: Maybe<&2,G.Outcome>,
  ih: @+y: G.State -> {V.run(~D,~conjugate(~D,~choose),ctx,word(ps))(M.state(y)) == V.run(~D,~choose,ctx,ps)(y) : Bool}) ->
  {P.resume(V.run(~D,~conjugate(~D,~choose),ctx,word(ps)),map_out(out)) == P.resume(V.run(~D,~choose,ctx,ps),out) : Bool}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{G.State{+b,+m},lines}}: ih(G.State{b,m})

# Guarantees: a policy and its conjugate have the same survival result for
# every mirrored input word, including prefixes crossing bag boundaries.
law first_loss_conjugate_word:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +ps: +List<G.Piece>
  for +x: G.State
  {V.run(~D,~conjugate(~D,~choose),ctx,word(ps))(M.state(x)) == V.run(~D,~choose,ctx,ps)(x) : Bool}
def first_loss_conjugate_word(D,choose,ctx,ps,x):
  match ps:
    case Nil{}: {==}
    case Con{+p,+tail}:
      Equal.trans(Bool,V.run(~D,~conjugate(~D,~choose),ctx,word(Con{p,tail}))(M.state(x)),
        P.resume(V.run(~D,~conjugate(~D,~choose),ctx,word(tail)),map_out(V.step(~D,~choose,ctx,G.draw(x,p)))),
        V.run(~D,~choose,ctx,Con{p,tail})(x),
        Equal.cong(Maybe<&2,G.Outcome>,Bool,o => P.resume(V.run(~D,~conjugate(~D,~choose),ctx,word(tail)),o),
          V.step(~D,~conjugate(~D,~choose),ctx,G.draw(M.state(x),M.piece(p))),map_out(V.step(~D,~choose,ctx,G.draw(x,p))),
          step(~D,~choose,ctx,x,p)),resume(~D,~choose,ctx,tail,V.step(~D,~choose,ctx,G.draw(x,p)),
          +y => first_loss_conjugate_word(~D,~choose,ctx,tail,y)))

# The seven-way sum is invariant under the two swaps S/Z and L/J.
# The seven term values are independent of the order of addition.
def permute(+o: Nat,+i: Nat,+s: Nat,+z: Nat,+t: Nat,+l: Nat,+j: Nat) ->
  {Nat.add(o,Nat.add(i,Nat.add(z,Nat.add(s,Nat.add(t,Nat.add(j,Nat.add(l,0n))))))) ==
   Nat.add(o,Nat.add(i,Nat.add(s,Nat.add(z,Nat.add(t,Nat.add(l,Nat.add(j,0n))))))) : Nat}:
  +last = Nat.add(j,Nat.add(l,0n))
  %A.add_swap(j,l,0n) : {Nat.add(o,Nat.add(i,Nat.add(z,Nat.add(s,Nat.add(t,last))))) ==
    Nat.add(o,Nat.add(i,Nat.add(s,Nat.add(z,Nat.add(t,_))))) : Nat}
  Equal.cong(Nat,Nat,v => Nat.add(o,Nat.add(i,v)),Nat.add(z,Nat.add(s,Nat.add(t,last))),
    Nat.add(s,Nat.add(z,Nat.add(t,last))),A.add_swap(z,s,Nat.add(t,last)))

# One slot's contribution at a fixed offset. Summing these slots in a
# different order can change the expression but never the natural count.
def term(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, n: Nat, +x: G.State, +p: G.Piece) -> Nat:
  match n:
    case 0n: W.branch(1n,y => 0n,V.step(~D,~choose,ctx,G.draw(x,p)))
    case 1n++k: W.branch(0n,y => W.mass(~D,~choose,ctx,k,G.pieces(),y),V.step(~D,~choose,ctx,G.draw(x,p)))

def reorder(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +n: Nat, +x: G.State) ->
  {W.mass(~D,~choose,ctx,n,word(G.pieces()),x) == W.mass(~D,~choose,ctx,n,G.pieces(),x) : Nat}:
  match n:
    case 0n: permute(term(~D,~choose,ctx,0n,x,G.O{}), term(~D,~choose,ctx,0n,x,G.I{}), term(~D,~choose,ctx,0n,x,G.S{}), term(~D,~choose,ctx,0n,x,G.Z{}), term(~D,~choose,ctx,0n,x,G.T{}), term(~D,~choose,ctx,0n,x,G.L{}), term(~D,~choose,ctx,0n,x,G.J{}))
    case 1n++k: permute(term(~D,~choose,ctx,1n+k,x,G.O{}), term(~D,~choose,ctx,1n+k,x,G.I{}), term(~D,~choose,ctx,1n+k,x,G.S{}), term(~D,~choose,ctx,1n+k,x,G.Z{}), term(~D,~choose,ctx,1n+k,x,G.T{}), term(~D,~choose,ctx,1n+k,x,G.L{}), term(~D,~choose,ctx,1n+k,x,G.J{}))

def term_out(+n: Nat, +out: Maybe<&2,G.Outcome>, mirrored: G.State -> Nat, orig: G.State -> Nat,
  ih: @+y: G.State -> {mirrored(M.state(y)) == orig(y) : Nat}) ->
  {W.branch(n,mirrored,map_out(out)) == W.branch(n,orig,out) : Nat}:
  match out:
    case None{}: {==}
    case Some{G.Invalid{}}: {==}
    case Some{G.TopOut{}}: {==}
    case Some{G.Played{G.State{+b,+m},lines}}: ih(G.State{b,m})

def mirror_term(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +p: G.Piece, +n: Nat,
  ih: @+y: G.State -> {W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),M.state(y)) == W.mass(~D,~choose,ctx,n,G.pieces(),y) : Nat}) ->
  {term(~D,~conjugate(~D,~choose),ctx,1n+n,M.state(x),M.piece(p)) == term(~D,~choose,ctx,1n+n,x,p) : Nat}:
  +out = V.step(~D,~choose,ctx,G.draw(x,p))
  +other = V.step(~D,~conjugate(~D,~choose),ctx,G.draw(M.state(x),M.piece(p)))
  Equal.trans(Nat,term(~D,~conjugate(~D,~choose),ctx,1n+n,M.state(x),M.piece(p)),
    W.branch(0n,y => W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),y),map_out(out)),term(~D,~choose,ctx,1n+n,x,p),
    Equal.cong(Maybe<&2,G.Outcome>,Nat,o => W.branch(0n,y => W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),y),o),
      other,map_out(out),step(~D,~choose,ctx,x,p)),
    term_out(0n,out,y => W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),y),y => W.mass(~D,~choose,ctx,n,G.pieces(),y),ih))

def first_term(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +x: G.State, +p: G.Piece) ->
  {term(~D,~conjugate(~D,~choose),ctx,0n,M.state(x),M.piece(p)) == term(~D,~choose,ctx,0n,x,p) : Nat}:
  +out = V.step(~D,~choose,ctx,G.draw(x,p))
  +other = V.step(~D,~conjugate(~D,~choose),ctx,G.draw(M.state(x),M.piece(p)))
  Equal.trans(Nat,term(~D,~conjugate(~D,~choose),ctx,0n,M.state(x),M.piece(p)),W.branch(1n,y => 0n,map_out(out)),term(~D,~choose,ctx,0n,x,p),
    Equal.cong(Maybe<&2,G.Outcome>,Nat,o => W.branch(1n,y => 0n,o),other,map_out(out),step(~D,~choose,ctx,x,p)),
    term_out(1n,out,y => 0n,y => 0n,y => {==}))

def mass(~D: Data, ~choose: D -> G.Turn -> P.AtlasMove, +ctx: D, +n: Nat, +pieces: +List<G.Piece>, +x: G.State) ->
  {W.mass(~D,~conjugate(~D,~choose),ctx,n,word(pieces),M.state(x)) == W.mass(~D,~choose,ctx,n,pieces,x) : Nat}:
  match n pieces:
    case 0n Nil{}: {==}
    case 1n+k Nil{}: {==}
    case 0n Con{+p,+ps}:
      A.add_equal(term(~D,~conjugate(~D,~choose),ctx,0n,M.state(x),M.piece(p)),term(~D,~choose,ctx,0n,x,p),
        W.mass(~D,~conjugate(~D,~choose),ctx,0n,word(ps),M.state(x)),W.mass(~D,~choose,ctx,0n,ps,x),
        first_term(~D,~choose,ctx,x,p),mass(~D,~choose,ctx,0n,ps,x))
    case 1n++k Con{+p,+ps}:
      A.add_equal(term(~D,~conjugate(~D,~choose),ctx,1n+k,M.state(x),M.piece(p)),term(~D,~choose,ctx,1n+k,x,p),
        W.mass(~D,~conjugate(~D,~choose),ctx,1n+k,word(ps),M.state(x)),W.mass(~D,~choose,ctx,1n+k,ps,x),
        mirror_term(~D,~choose,ctx,x,p,k,+y =>
          Equal.trans(Nat,W.mass(~D,~conjugate(~D,~choose),ctx,k,G.pieces(),M.state(y)),
            W.mass(~D,~conjugate(~D,~choose),ctx,k,word(G.pieces()),M.state(y)),W.mass(~D,~choose,ctx,k,G.pieces(),y),
            Equal.sym(Nat,W.mass(~D,~conjugate(~D,~choose),ctx,k,word(G.pieces()),M.state(y)),W.mass(~D,~conjugate(~D,~choose),ctx,k,G.pieces(),M.state(y)),
              reorder(~D,~conjugate(~D,~choose),ctx,k,M.state(y))),mass(~D,~choose,ctx,k,G.pieces(),y))),
        mass(~D,~choose,ctx,1n+k,ps,x))

# Guarantees: every Taylor numerator is preserved by reflecting both the
# policy and the initial state. The result requires no equivariant tie-break.
law first_loss_conjugate_mass:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +n: Nat
  for +x: G.State
  {W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),M.state(x)) == W.mass(~D,~choose,ctx,n,G.pieces(),x) : Nat}
def first_loss_conjugate_mass(D,choose,ctx,n,x):
  Equal.trans(Nat,W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),M.state(x)),
    W.mass(~D,~conjugate(~D,~choose),ctx,n,word(G.pieces()),M.state(x)),W.mass(~D,~choose,ctx,n,G.pieces(),x),
    Equal.sym(Nat,W.mass(~D,~conjugate(~D,~choose),ctx,n,word(G.pieces()),M.state(x)),W.mass(~D,~conjugate(~D,~choose),ctx,n,G.pieces(),M.state(x)),
      reorder(~D,~conjugate(~D,~choose),ctx,n,M.state(x))),mass(~D,~choose,ctx,n,G.pieces(),x))

def retain(+n: Nat, +head: Bool, +a: Word(n), +b: Word(n), same: {C.count(n,a) == C.count(n,b) : Nat}) ->
  {C.count(1n+n,WCon{head,a}) == C.count(1n+n,WCon{head,b}) : Nat}:
  match head:
    case False{}: same
    case True{}: Equal.cong(Nat,Nat,v => 1n+v,C.count(n,a),C.count(n,b),same)

def exchange(+n: Nat, +a: Bool,+b: Bool,+tail: Word(n)) ->
  {C.count(2n+n,WCon{a,WCon{b,tail}}) == C.count(2n+n,WCon{b,WCon{a,tail}}) : Nat}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def two_swaps(+s: Bool,+z: Bool,+t: Bool,+l: Bool,+j: Bool,+tail: Word(25n)) ->
  {C.count(30n,WCon{z,WCon{s,WCon{t,WCon{j,WCon{l,tail}}}}}) == C.count(30n,WCon{s,WCon{z,WCon{t,WCon{l,WCon{j,tail}}}}}) : Nat}:
  +rev = {WCon{t,WCon{j,WCon{l,tail}}} : Word(28n)}
  +orig = {WCon{t,WCon{l,WCon{j,tail}}} : Word(28n)}
  Equal.trans(Nat,C.count(30n,WCon{z,WCon{s,rev}}),C.count(30n,WCon{s,WCon{z,rev}}),C.count(30n,WCon{s,WCon{z,orig}}),
    exchange(28n,z,s,rev),retain(29n,s,WCon{z,rev},WCon{z,orig},retain(28n,z,rev,orig,
      retain(27n,t,WCon{j,WCon{l,tail}},WCon{l,WCon{j,tail}},exchange(25n,j,l,tail)))))

def count_mask(+mask: U32) -> {C.column_count(M.mask(mask)) == C.column_count(mask) : Nat}:
  match mask:
    case U32{WCon{+o,WCon{+i,WCon{+s,WCon{+z,WCon{+t,WCon{+l,WCon{+j,+tail}}}}}}}}:
      +rev = {WCon{z,WCon{s,WCon{t,WCon{j,WCon{l,tail}}}}} : Word(30n)}
      +orig = {WCon{s,WCon{z,WCon{t,WCon{l,WCon{j,tail}}}}} : Word(30n)}
      retain(31n,o,WCon{i,rev},WCon{i,orig},retain(30n,i,rev,orig,two_swaps(s,z,t,l,j,tail)))

# Guarantees: conjugation preserves the entire integer representation of a
# Taylor coefficient, including the number of legal input prefixes.
law first_loss_conjugate_denominator:
  for +n: Nat
  for +x: G.State
  {Radix.prefix_count(1n+n,C.column_count(R.state_bag(M.state(x)))) ==
    Radix.prefix_count(1n+n,C.column_count(R.state_bag(x))) : Nat}
def first_loss_conjugate_denominator(n,x):
  match x:
    case G.State{board,+mask}:
      Equal.cong(Nat,Nat,k => Radix.prefix_count(1n+n,k),C.column_count(M.mask(mask)),C.column_count(mask),count_mask(mask))
