# 12. A reachable collision for the (bag mask, maximum height) partition
import Base
import ../Proofs/FirstLossClasses.bend as Q
import ../Proofs/FirstLossSeries.bend as S
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/Cells.bend as Cells
import ../Tetris/Return.bend as Return
import ../Tetris/Value.bend as V
import ../Tetris/Policy.bend as P

# Play both revealed pieces from the actual empty board. Failure and
# unavailable input cannot satisfy the witness below.
def second(step: Maybe<&2,G.Outcome>,p: G.Piece) -> Maybe<&2,G.Outcome>:
  match step:
    case Some{G.Played{x,lines}}: V.step(~Unit,~S.wall_drop,Unit{},G.draw(x,p))
    case _: None{}

def two(a: G.Piece,b: G.Piece) -> Maybe<&2,G.Outcome>:
  second(V.step(~Unit,~S.wall_drop,Unit{},G.draw(G.init(),a)),b)

# Membership in the single target class (54,5). After O,J, only drawing Z
# consumes bit 8 and changes mask 62 to mask 54.
def target(+x: G.State) -> Nat:
  Cells.weight(Bool.and(U32.is_eq(R.state_bag(x),54),Nat.is_eq(Return.board_height(R.state_board(x)),5n)))

def PairWitness(left: Maybe<&2,G.Outcome>,right: Maybe<&2,G.Outcome>) -> Data:
  match left right:
    case Some{G.Played{+x,l}} Some{G.Played{+y,r}}:
      Sigma<&2,&2,{R.state_bag(x) == 62 : U32},_ =>
      Sigma<&2,&2,{R.state_bag(y) == 62 : U32},_ =>
      Sigma<&2,&2,{Return.board_height(R.state_board(x)) == 4n : Nat},_ =>
      Sigma<&2,&2,{Return.board_height(R.state_board(y)) == 4n : Nat},_ =>
      Sigma<&2,&2,{Q.draws(Q.phase(x)) == 5n : Nat},_ =>
      Sigma<&2,&2,{Q.draws(Q.phase(y)) == 5n : Nat},_ =>
      Sigma<&2,&2,{S.turn(~Unit,~S.wall_drop,~(y => target(y)),Unit{},0n,x) == 1n : Nat},_ =>
        {S.turn(~Unit,~S.wall_drop,~(y => target(y)),Unit{},0n,y) == 0n : Nat}>>>>>>>
    case _ _: Empty

# Guarantees: O,J and J,O reach mask 62 and height 4 under the same fixed policy. Their next-piece probabilities of reaching (54,5) are respectively 1/5 and 0/5.
law first_loss_class_height_collision:
  PairWitness(two(G.O{},G.J{}),two(G.J{},G.O{}))
def first_loss_class_height_collision():
  ({==},{==},{==},{==},{==},{==},{==},{==})

# A two-class control exercises the surviving-draw row. A fresh bag gets the
# fixed legal left-wall move; the very next turn always picks column 10.
# From the empty board this gives two live classes, seven then six legal
# reveals, and exact first-loss probabilities 0, 1, 0, 0, ...
def select_by_width(n: Nat) -> P.AtlasMove:
  match n:
    case 6n: P.AtlasMove{G.R0{},0n}
    case _: P.AtlasMove{G.R0{},G.cols()}

def second_draw_fails(ctx: Unit,t: G.Turn) -> P.AtlasMove:
  match t:
    case G.Turn{b,mask,p}: select_by_width(Cells.column_count(mask))

def mark_full(k: Nat) -> Nat:
  match k:
    case 7n: 0n
    case _: 1n

def two_class_label(x: G.State) -> Nat:
  mark_full(Q.phase(x))

def fixture_loss(c: Nat) -> Nat:
  match c:
    case 0n: 0n
    case 1n+j: 1n

def fixture_row(c: Nat,j: Nat) -> Nat:
  match c j:
    case 0n 1n: 1n
    case _ _: 0n

def first_turn(p: G.Piece) -> Maybe<&2,G.Outcome>:
  V.step(~Unit,~second_draw_fails,Unit{},G.draw(G.init(),p))

def SecondRow(step: Maybe<&2,G.Outcome>) -> Data:
  match step:
    case Some{G.Played{+x,lines}}:
      Sigma<&2,&2,{Q.phase(x) == 6n : Nat},_ => {S.loss_count(~Unit,~second_draw_fails,0n,Unit{},x) == 6n : Nat}>
    case _: Empty

# Guarantees: every legal first draw survives into class one, where all six possible next draws fail.
law first_loss_class_two_rows:
  for +p: G.Piece
  SecondRow(first_turn(p))
def first_loss_class_two_rows(p):
  match p:
    case G.O{}: ({==},{==})
    case G.I{}: ({==},{==})
    case G.S{}: ({==},{==})
    case G.Z{}: ({==},{==})
    case G.T{}: ({==},{==})
    case G.L{}: ({==},{==})
    case G.J{}: ({==},{==})

# Guarantees: a policy from a new game with a live first step and a forced second-draw loss has the same first-loss fractions as its two-class model at all offsets.
law first_loss_class_two_turns:
  for +n: Nat
  Q.ClassCoefficient(~Unit,~second_draw_fails,~two_class_label,~fixture_loss,~fixture_row,~2n,~1n,n,Unit{},G.init())
def first_loss_class_two_turns(n):
  match n:
    case 0n: {==}
    case 1n: {==}
    case 2n+k: {==}

# Replay both bag histories using the fixed online move at every reveal.
def continue_play(step: Maybe<&2,G.Outcome>,advance: G.State -> Maybe<&2,G.State>) -> Maybe<&2,G.State>:
  match step:
    case Some{G.Played{y,lines}}: advance(y)
    case _: None{}

def replay(pieces: +List<G.Piece>,x: G.State) -> Maybe<&2,G.State>:
  match pieces:
    case Nil{}: Some{x}
    case Con{p,rest}: continue_play(V.step(~Unit,~S.wall_drop,Unit{},G.draw(x,p)),y => replay(rest,y))

def LossWitness(+losses: Nat,end: Maybe<&2,G.State>) -> Data:
  match end:
    case None{}: Empty
    case Some{+x}:
      Sigma<&2,&2,{R.state_bag(x) == 30 : U32},_ =>
      Sigma<&2,&2,{Return.board_height(R.state_board(x)) == 19n : Nat},_ =>
      Sigma<&2,&2,{Q.draws(Q.phase(x)) == 4n : Nat},_ =>
        {S.loss_count(~Unit,~S.wall_drop,0n,Unit{},x) == losses : Nat}>>>

# Guarantees: two ten-piece histories from the empty board reach the same mask and height, but their immediate first-loss coefficients are 1/4 and 3/4 under the same policy.
law first_loss_class_distinct_risk:
  LossWitness(1n,replay([G.T{},G.J{},G.S{},G.L{},G.Z{},G.I{},G.O{},G.O{},G.L{},G.J{}],G.init())) &
  LossWitness(3n,replay([G.S{},G.O{},G.T{},G.I{},G.Z{},G.L{},G.J{},G.L{},G.J{},G.O{}],G.init()))
def first_loss_class_distinct_risk():
  (({==},{==},{==},{==}),({==},{==},{==},{==}))
