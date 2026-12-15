import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/ModelReplay.bend as MR
import ../Tetris/BoundaryFamily.bend as F
import ../Proofs/Arithmetic.bend as A
import ../Proofs/ModelGood.bend as MG
import ../Proofs/ModelReplay.bend as PR
import ./ModelReplayEmpty.bend as Ex

# The empty board's one-bag record, replayed on the model by
# Examples/ModelReplayEmpty.bend, is a one-bag win of the game: from the
# empty board with an exhausted bag, every legal order of the next bag is
# answered by moves of `F.every_move` and ends on a board whose model form
# is one of the record's end boards (`record0_wins`, by PR.model_replay_wins).
#
# The landing predicate reads a game board back as hole-free model columns
# (`enc`); a model board the family trie accepts has only hole-free
# columns of height at most 6, which `enc` reads back exactly (`lands_fam`).
# This file states the end-to-end composition; it does not claim the end
# boards are closed under further bags.

def enc1(w: U32) -> M.Col:
  M.Col{G.height(w), []}

def enc(gb: G.Board) -> M.Board:
  match gb:
    case G.Board{a, b, c, d, e, f, g, h, i, j}:
      M.Board{enc1(a), enc1(b), enc1(c), enc1(d), enc1(e), enc1(f), enc1(g), enc1(h), enc1(i), enc1(j), []}

# A game board whose hole-free reading is one of the record's end boards.
def inv(gb: G.Board) -> Bool:
  MR.member(enc(gb), Ex.fam())

# ---------------------------------------------------------------------------
# A column the trie reads is hole-free and at most 6 high, and then `enc1` reads it back.

def hole_out(+h: Nat, +x: Nat, +rest: +List<Nat>, Y: MR.Fam) -> {MR.level(M.Col{h, Con{x, rest}}, Y) == MR.Out{} : MR.Fam}:
  match h Y:
    case 0n MR.Out{}: {==}
    case 0n MR.In{}: {==}
    case 0n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 1n MR.Out{}: {==}
    case 1n MR.In{}: {==}
    case 1n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 2n MR.Out{}: {==}
    case 2n MR.In{}: {==}
    case 2n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 3n MR.Out{}: {==}
    case 3n MR.In{}: {==}
    case 3n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 4n MR.Out{}: {==}
    case 4n MR.In{}: {==}
    case 4n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 5n MR.Out{}: {==}
    case 5n MR.In{}: {==}
    case 5n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 6n MR.Out{}: {==}
    case 6n MR.In{}: {==}
    case 6n MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}
    case 7n+m MR.Out{}: {==}
    case 7n+m MR.In{}: {==}
    case 7n+m MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}

def high_out(+m: Nat, Y: MR.Fam) -> {MR.level(M.Col{7n+m, []}, Y) == MR.Out{} : MR.Fam}:
  match Y:
    case MR.Out{}: {==}
    case MR.In{}: {==}
    case MR.F7{y0, y1, y2, y3, y4, y5, y6}: {==}

def out_sticks(c: M.Col) -> {MR.level(c, MR.Out{}) == MR.Out{} : MR.Fam}:
  match c:
    case M.Col{h, holes}:
      match h holes:
        case 0n Nil{}: {==}
        case 0n Con{x, rest}: {==}
        case 1n Nil{}: {==}
        case 1n Con{x, rest}: {==}
        case 2n Nil{}: {==}
        case 2n Con{x, rest}: {==}
        case 3n Nil{}: {==}
        case 3n Con{x, rest}: {==}
        case 4n Nil{}: {==}
        case 4n Con{x, rest}: {==}
        case 5n Nil{}: {==}
        case 5n Con{x, rest}: {==}
        case 6n Nil{}: {==}
        case 6n Con{x, rest}: {==}
        case 7n+m Nil{}: {==}
        case 7n+m Con{x, rest}: {==}

def col_case(c: M.Col, Y: MR.Fam) -> Either<&2, &2, {MR.level(c, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(c)) == c : M.Col}>:
  match c:
    case M.Col{h, holes}:
      match h holes:
        case 0n Nil{}: Inr{{==}}
        case 0n Con{+x, +rest}: Inl{hole_out(0n, x, rest, Y)}
        case 1n Nil{}: Inr{{==}}
        case 1n Con{+x, +rest}: Inl{hole_out(1n, x, rest, Y)}
        case 2n Nil{}: Inr{{==}}
        case 2n Con{+x, +rest}: Inl{hole_out(2n, x, rest, Y)}
        case 3n Nil{}: Inr{{==}}
        case 3n Con{+x, +rest}: Inl{hole_out(3n, x, rest, Y)}
        case 4n Nil{}: Inr{{==}}
        case 4n Con{+x, +rest}: Inl{hole_out(4n, x, rest, Y)}
        case 5n Nil{}: Inr{{==}}
        case 5n Con{+x, +rest}: Inl{hole_out(5n, x, rest, Y)}
        case 6n Nil{}: Inr{{==}}
        case 6n Con{+x, +rest}: Inl{hole_out(6n, x, rest, Y)}
        case 7n+ +m Nil{}: Inl{high_out(m, Y)}
        case 7n+ +m Con{+x, +rest}: Inl{hole_out(7n+m, x, rest, Y)}

def acc_false(-Y: MR.Fam, e: {Y == MR.Out{} : MR.Fam}, h: {MR.accepted(Y) == True{} : Bool}) -> Empty:
  A.false_true(Equal.trans(Bool, False{}, MR.accepted(Y), True{}, Equal.cong(MR.Fam, Bool, f => MR.accepted(f), MR.Out{}, Y, Equal.sym(MR.Fam, Y, MR.Out{}, e)), h))

def outs9(C9: M.Col) -> {MR.level(C9, MR.Out{}) == MR.Out{} : MR.Fam}:
  out_sticks(C9)

def outs8(C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.Out{})) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C8, MR.Out{}), MR.Out{}, out_sticks(C8)) : {MR.level(C9, _) == MR.Out{} : MR.Fam}
  outs9(C9)

def outs7(C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.Out{}))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C7, MR.Out{}), MR.Out{}, out_sticks(C7)) : {MR.level(C9, MR.level(C8, _)) == MR.Out{} : MR.Fam}
  outs8(C8, C9)

def outs6(C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.Out{})))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C6, MR.Out{}), MR.Out{}, out_sticks(C6)) : {MR.level(C9, MR.level(C8, MR.level(C7, _))) == MR.Out{} : MR.Fam}
  outs7(C7, C8, C9)

def outs5(C5: M.Col, C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.Out{}))))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C5, MR.Out{}), MR.Out{}, out_sticks(C5)) : {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, _)))) == MR.Out{} : MR.Fam}
  outs6(C6, C7, C8, C9)

def outs4(C4: M.Col, C5: M.Col, C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.Out{})))))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C4, MR.Out{}), MR.Out{}, out_sticks(C4)) : {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, _))))) == MR.Out{} : MR.Fam}
  outs5(C5, C6, C7, C8, C9)

def outs3(C3: M.Col, C4: M.Col, C5: M.Col, C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.Out{}))))))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C3, MR.Out{}), MR.Out{}, out_sticks(C3)) : {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, _)))))) == MR.Out{} : MR.Fam}
  outs4(C4, C5, C6, C7, C8, C9)

def outs2(C2: M.Col, C3: M.Col, C4: M.Col, C5: M.Col, C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.Out{})))))))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C2, MR.Out{}), MR.Out{}, out_sticks(C2)) : {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, _))))))) == MR.Out{} : MR.Fam}
  outs3(C3, C4, C5, C6, C7, C8, C9)

def outs1(C1: M.Col, C2: M.Col, C3: M.Col, C4: M.Col, C5: M.Col, C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.Out{}))))))))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C1, MR.Out{}), MR.Out{}, out_sticks(C1)) : {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, _)))))))) == MR.Out{} : MR.Fam}
  outs2(C2, C3, C4, C5, C6, C7, C8, C9)

def outs0(C0: M.Col, C1: M.Col, C2: M.Col, C3: M.Col, C4: M.Col, C5: M.Col, C6: M.Col, C7: M.Col, C8: M.Col, C9: M.Col) -> {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.level(C0, MR.Out{})))))))))) == MR.Out{} : MR.Fam}:
  %Equal.sym(MR.Fam, MR.level(C0, MR.Out{}), MR.Out{}, out_sticks(C0)) : {MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, _))))))))) == MR.Out{} : MR.Fam}
  outs1(C1, C2, C3, C4, C5, C6, C7, C8, C9)

def mem9_case(+C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C9, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C9)) == C9 : M.Col}>,
  h: {MR.accepted(MR.level(C9, Y)) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), Y)) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), Y)) == True{} : Bool}, acc_false(MR.level(C9, Y), e, h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C9)), C9, e) : {MR.accepted(MR.level(_, Y)) == True{} : Bool}
      h

def mem9(+C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, Y)) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), Y)) == True{} : Bool}:
  mem9_case(C9, Y, col_case(C9, Y), h)

def mem8_case(+C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C8, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C8)) == C8 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, Y))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), Y))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), Y))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, Y)),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, Y)), MR.level(C9, MR.Out{}), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, f), MR.level(C8, Y), MR.Out{}, e), outs9(C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C8)), C8, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(_, Y))) == True{} : Bool}
      mem9(C9, MR.level(C8, Y), h)

def mem8(+C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, Y))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), Y))) == True{} : Bool}:
  mem8_case(C8, C9, Y, col_case(C8, Y), h)

def mem7_case(+C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C7, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C7)) == C7 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, Y)))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), Y)))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), Y)))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, Y))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, Y))), MR.level(C9, MR.level(C8, MR.Out{})), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, f)), MR.level(C7, Y), MR.Out{}, e), outs8(C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C7)), C7, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(_, Y)))) == True{} : Bool}
      mem8(C8, C9, MR.level(C7, Y), h)

def mem7(+C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, Y)))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), Y)))) == True{} : Bool}:
  mem7_case(C7, C8, C9, Y, col_case(C7, Y), h)

def mem6_case(+C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C6, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C6)) == C6 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, Y))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), Y))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), Y))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, Y)))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, Y)))), MR.level(C9, MR.level(C8, MR.level(C7, MR.Out{}))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, f))), MR.level(C6, Y), MR.Out{}, e), outs7(C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C6)), C6, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(_, Y))))) == True{} : Bool}
      mem7(C7, C8, C9, MR.level(C6, Y), h)

def mem6(+C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, Y))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), Y))))) == True{} : Bool}:
  mem6_case(C6, C7, C8, C9, Y, col_case(C6, Y), h)

def mem5_case(+C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C5, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C5)) == C5 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, Y)))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), Y)))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), Y)))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, Y))))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, Y))))), MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.Out{})))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, f)))), MR.level(C5, Y), MR.Out{}, e), outs6(C6, C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C5)), C5, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(_, Y)))))) == True{} : Bool}
      mem6(C6, C7, C8, C9, MR.level(C5, Y), h)

def mem5(+C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, Y)))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), Y)))))) == True{} : Bool}:
  mem5_case(C5, C6, C7, C8, C9, Y, col_case(C5, Y), h)

def mem4_case(+C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C4, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C4)) == C4 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, Y))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), Y))))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), Y))))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, Y)))))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, Y)))))), MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.Out{}))))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, f))))), MR.level(C4, Y), MR.Out{}, e), outs5(C5, C6, C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C4)), C4, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(_, Y))))))) == True{} : Bool}
      mem5(C5, C6, C7, C8, C9, MR.level(C4, Y), h)

def mem4(+C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, Y))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), Y))))))) == True{} : Bool}:
  mem4_case(C4, C5, C6, C7, C8, C9, Y, col_case(C4, Y), h)

def mem3_case(+C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C3, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C3)) == C3 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, Y)))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), Y)))))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), Y)))))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, Y))))))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, Y))))))), MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.Out{})))))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, f)))))), MR.level(C3, Y), MR.Out{}, e), outs4(C4, C5, C6, C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C3)), C3, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(_, Y)))))))) == True{} : Bool}
      mem4(C4, C5, C6, C7, C8, C9, MR.level(C3, Y), h)

def mem3(+C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, Y)))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), Y)))))))) == True{} : Bool}:
  mem3_case(C3, C4, C5, C6, C7, C8, C9, Y, col_case(C3, Y), h)

def mem2_case(+C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C2, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C2)) == C2 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, Y))))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), Y))))))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), Y))))))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, Y)))))))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, Y)))))))), MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.Out{}))))))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, f))))))), MR.level(C2, Y), MR.Out{}, e), outs3(C3, C4, C5, C6, C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C2)), C2, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(_, Y))))))))) == True{} : Bool}
      mem3(C3, C4, C5, C6, C7, C8, C9, MR.level(C2, Y), h)

def mem2(+C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, Y))))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), Y))))))))) == True{} : Bool}:
  mem2_case(C2, C3, C4, C5, C6, C7, C8, C9, Y, col_case(C2, Y), h)

def mem1_case(+C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C1, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C1)) == C1 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, Y)))))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), Y)))))))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), Y)))))))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, Y))))))))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, Y))))))))), MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.Out{})))))))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, f)))))))), MR.level(C1, Y), MR.Out{}, e), outs2(C2, C3, C4, C5, C6, C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C1)), C1, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(_, Y)))))))))) == True{} : Bool}
      mem2(C2, C3, C4, C5, C6, C7, C8, C9, MR.level(C1, Y), h)

def mem1(+C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, Y)))))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), Y)))))))))) == True{} : Bool}:
  mem1_case(C1, C2, C3, C4, C5, C6, C7, C8, C9, Y, col_case(C1, Y), h)

def mem0_case(+C0: M.Col, +C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, cut: Either<&2, &2, {MR.level(C0, Y) == MR.Out{} : MR.Fam}, {enc1(M.word(C0)) == C0 : M.Col}>,
  h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.level(C0, Y))))))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), MR.level(enc1(M.word(C0)), Y))))))))))) == True{} : Bool}:
  match cut:
    case Inl{e}:
      Empty.absurd({MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), MR.level(enc1(M.word(C0)), Y))))))))))) == True{} : Bool}, acc_false(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.level(C0, Y)))))))))),
        Equal.trans(MR.Fam, MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.level(C0, Y)))))))))), MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.Out{}))))))))), MR.Out{},
          Equal.cong(MR.Fam, MR.Fam, f => MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, f))))))))), MR.level(C0, Y), MR.Out{}, e), outs1(C1, C2, C3, C4, C5, C6, C7, C8, C9)), h))
    case Inr{e}:
      %Equal.sym(M.Col, enc1(M.word(C0)), C0, e) : {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), MR.level(_, Y))))))))))) == True{} : Bool}
      mem1(C1, C2, C3, C4, C5, C6, C7, C8, C9, MR.level(C0, Y), h)

def mem0(+C0: M.Col, +C1: M.Col, +C2: M.Col, +C3: M.Col, +C4: M.Col, +C5: M.Col, +C6: M.Col, +C7: M.Col, +C8: M.Col, +C9: M.Col, +Y: MR.Fam, h: {MR.accepted(MR.level(C9, MR.level(C8, MR.level(C7, MR.level(C6, MR.level(C5, MR.level(C4, MR.level(C3, MR.level(C2, MR.level(C1, MR.level(C0, Y))))))))))) == True{} : Bool}) -> {MR.accepted(MR.level(enc1(M.word(C9)), MR.level(enc1(M.word(C8)), MR.level(enc1(M.word(C7)), MR.level(enc1(M.word(C6)), MR.level(enc1(M.word(C5)), MR.level(enc1(M.word(C4)), MR.level(enc1(M.word(C3)), MR.level(enc1(M.word(C2)), MR.level(enc1(M.word(C1)), MR.level(enc1(M.word(C0)), Y))))))))))) == True{} : Bool}:
  mem0_case(C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, Y, col_case(C0, Y), h)

# Guarantees: a model board the record's family trie accepts decodes to a game board `inv` accepts.
# Why it matters: the landing premise of `PR.model_replay_wins` for this record.
law lands_fam:
  for +board: M.Board
  for gd: {MG.good(board) == True{} : Bool}
  for mm: {MR.member(board, Ex.fam()) == True{} : Bool}
  {inv(M.decode(board)) == True{} : Bool}

def lands_fam(board, gd, mm):
  match board:
    case M.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j, rows}:
      mem0(a, b, c, d, e, f, g, h, i, j, Ex.fam(), mm)

# Guarantees: from the empty board with an exhausted bag, the game wins one whole bag, every rotation at every column as candidates, into boards whose hole-free reading is one of the record's end boards.
# Why it matters: the end-to-end use of `PR.model_replay_wins`: one checked model replay of 4,015 moves is a kernel-checked one-bag win of the game.
law record0_wins:
  {F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(M.Board{M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, []}), 0}) == True{} : Bool}

def record0_wins():
  PR.model_replay_wins(~inv, ~Ex.fam(), ~(+b => g => m => lands_fam(b, g, m)), M.Board{M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, M.Col{0n, []}, []},
    List.append(&2, MR.Step, Ex.steps0_0(), List.append(&2, MR.Step, Ex.steps0_1(), List.append(&2, MR.Step, Ex.steps0_2(), List.append(&2, MR.Step, Ex.steps0_3(), Ex.steps0_4())))), {==}, Ex.record0())
