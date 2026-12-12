# 18. Last reveals of physically possible empty refills
import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as S
import ./Arithmetic.bend as A
import ./GameHistory.bend as History
import ../Tetris/Cells.bend as C
import ./FirstReturnGeometry.bend as Geo

def skew_piece(p: G.Piece) -> Bool:
  match p:
    case G.S{}: True{}
    case G.Z{}: True{}
    case _: False{}

# A nonempty history ending with S or Z. An empty history has no last reveal.
def ends_skew(rs: +List<H.PlayRecord>) -> Bool:
  match rs:
    case Nil{}: False{}
    case Con{H.PlayRecord{p,r,c,y,n},Nil{}}: skew_piece(p)
    case Con{record,Con{q,qs}}: ends_skew(Con{q,qs})

def skew_draw(+b: G.Board,+mask: U32,+z: Bool,+r: G.Rotation,+c: Nat,+m: U32,+n: Nat,+legal: Bool,
  valid: S.BoardValid(b),
  accepted: {S.play_draw(G.draw_if(b,mask,Geo.skew(z),legal),r,c) == G.Played{G.State{G.empty(),m},n} : G.Outcome}) -> Empty:
  match legal:
    case False{}: A.false_true(Equal.cong(G.Outcome,Bool,History.played,G.Invalid{},G.Played{G.State{G.empty(),m},n},accepted))
    case True{}:
      (normal,live) = valid
      Geo.skew_excludes_empty_return(z,b,U32.and(mask,U32.not(G.piece_mask(Geo.skew(z)))),r,c,m,n,live,normal,accepted)

def skew_step(+x: G.State,+z: Bool,+r: G.Rotation,+c: Nat,+m: U32,+n: Nat,
  valid: S.BoardValid(S.state_board(x)),
  accepted: {S.play_draw(G.draw(x,Geo.skew(z)),r,c) == G.Played{G.State{G.empty(),m},n} : G.Outcome}) -> Empty:
  match x:
    case G.State{+b,+bag}:
      +mask = G.refill(bag,U32.is_zero(bag))
      skew_draw(b,mask,z,r,c,m,n,G.available(mask,Geo.skew(z)),valid,accepted)

def last_step(+p: G.Piece,+x: G.State,+r: G.Rotation,+c: Nat,+m: U32,+n: Nat,
  valid: S.BoardValid(S.state_board(x)),
  accepted: {S.play_draw(G.draw(x,p),r,c) == G.Played{G.State{G.empty(),m},n} : G.Outcome}) -> {skew_piece(p) == False{} : Bool}:
  match p:
    case G.S{}: Empty.absurd({True{} == False{} : Bool},skew_step(x,False{},r,c,m,n,valid,accepted))
    case G.Z{}: Empty.absurd({True{} == False{} : Bool},skew_step(x,True{},r,c,m,n,valid,accepted))
    case G.O{}: {==}
    case G.I{}: {==}
    case G.T{}: {==}
    case G.L{}: {==}
    case G.J{}: {==}

# Guarantees: every successful history from any live, normalized board
# ending on an empty board has no skew final piece, for every ending bag
# mask. In particular this applies to positive-time empty refill witnesses.
law first_return_excludes_skew_last:
  for +rs: +List<H.PlayRecord>
  for +x: G.State
  for +m: U32
  for valid: S.BoardValid(S.state_board(x))
  for path: H.GameHistory(rs,x,G.State{G.empty(),m})
  {ends_skew(rs) == False{} : Bool}
def first_return_excludes_skew_last(rs,x,m,valid,path):
  match rs:
    case Nil{}: {==}
    case Con{H.PlayRecord{+p,+r,+c,+y,+n},Nil{}}:
      (accepted,end) = path
      last_step(p,x,r,c,m,n,valid,
        %end : {S.play_draw(G.draw(x,p),r,c) == G.Played{_,n} : G.Outcome}
        accepted)
    case Con{H.PlayRecord{+p,+r,+c,+y,+n},Con{+q,+qs}}:
      (accepted,tail) = path
      first_return_excludes_skew_last(Con{q,qs},y,m,
        Pair.fst(S.BoardValid(S.state_board(y)),{Nat.add(C.total(S.state_board(y)),Nat.mul(n,10n)) ==
          Nat.add(C.total(S.state_board(x)),4n) : Nat},History.step(x,p,r,c,y,n,valid,accepted)),tail)
