import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ../Tetris/FastPlay.bend as Fast
import ./Arithmetic.bend as A
import ./FastPlay.bend as FP
import ./ModelColumn.bend as MC
import ./ModelClear.bend as MCl

# The loss test for the model bridge (Proofs/Model.bend, fact 8).
#
# `Fast.is_lost` (equal to `G.is_lost` by `lost_same`) asks whether any
# of bits 20..31 is set in the or of the ten column words. A column of
# height h <= 32 whose top cell is filled has such a bit exactly when
# 20 < h (`high_col`), and the test of an or is the or of the tests
# (`high_or`), so the game's test is `M.is_lost` (`model_lost_same`).
# The 32-bit case splits, the height cases and the ten-column chain are
# written out by the ignored generators artifacts/w1/bridge/gen/gen_*.py in
# the worker-1 worktree; they only expose bits and unfold fixed chains.

# A column the loss test reads correctly: height at most 32, top cell filled.
def wok(col: M.Col) -> Bool:
  match col:
    case M.Col{+h, holes}: Bool.and(Nat.is_le(h, 32n), MC.top_ok(h, holes))

def or_cong(-x1: Bool, -y1: Bool, -x2: Bool, -y2: Bool, e1: {x1 == y1 : Bool}, e2: {x2 == y2 : Bool}) ->
  {Bool.or(x1, x2) == Bool.or(y1, y2) : Bool}:
  %e1 : {Bool.or(x1, x2) == Bool.or(_, y2) : Bool}
  %e2 : {Bool.or(x1, x2) == Bool.or(x1, _) : Bool}
  {==}

def or4(a: Bool, +b: Bool, +x: Bool, +y: Bool) -> {Bool.or(Bool.or(a, b), Bool.or(x, y)) == Bool.or(Bool.or(a, x), Bool.or(b, y)) : Bool}:
  match a:
    case True{}: {==}
    case False{}:
      match b x:
        case True{} True{}: {==}
        case True{} False{}: {==}
        case False{} True{}: {==}
        case False{} False{}: {==}

# The or of the bits of two words, pair by pair, highest first.
def orp(as: +List<Bool>, bs: +List<Bool>, a: Bool, b: Bool) -> Bool:
  match as bs:
    case Nil{} _: Bool.or(a, b)
    case Con{a2, ar} Nil{}: Bool.or(a, b)
    case Con{a2, ar} Con{b2, br}: Bool.or(Bool.or(a, b), orp(ar, br, a2, b2))

def ora(as: +List<Bool>, a: Bool) -> Bool:
  match as:
    case Nil{}: a
    case Con{a2, ar}: Bool.or(a, ora(ar, a2))

def same_len(as: +List<Bool>, bs: +List<Bool>) -> Bool:
  match as bs:
    case Nil{} Nil{}: True{}
    case Con{a2, ar} Con{b2, br}: same_len(ar, br)
    case _ _: False{}

def orp_go(as: +List<Bool>, bs: +List<Bool>, a: Bool, b: Bool, n: {same_len(as, bs) == True{} : Bool}) ->
  {orp(as, bs, a, b) == Bool.or(ora(as, a), ora(bs, b)) : Bool}:
  match as bs:
    case Nil{} Nil{}: {==}
    case Nil{} Con{b2, br}: Empty.absurd({Bool.or(a, b) == Bool.or(a, Bool.or(b, ora(br, b2))) : Bool}, A.false_true(n))
    case Con{a2, ar} Nil{}: Empty.absurd({Bool.or(a, b) == Bool.or(Bool.or(a, ora(ar, a2)), b) : Bool}, A.false_true(n))
    case Con{+a2, +ar} Con{+b2, +br}:
      %Equal.sym(Bool, orp(ar, br, a2, b2), Bool.or(ora(ar, a2), ora(br, b2)), orp_go(ar, br, a2, b2, n)) :
        {Bool.or(Bool.or(a, b), _) == Bool.or(Bool.or(a, ora(ar, a2)), Bool.or(b, ora(br, b2))) : Bool}
      or4(a, b, ora(ar, a2), ora(br, b2))

# Guarantees: the loss test of an or of two words is the or of their loss tests.
def high_or(a: U32, b: U32) -> {Fast.high(U32.or(a, b)) == Bool.or(Fast.high(a), Fast.high(b)) : Bool}:
  match a:
    case U32{aw0}:
      match aw0:
        case WCon{+a0, aw1}:
          match aw1:
            case WCon{+a1, aw2}:
              match aw2:
                case WCon{+a2, aw3}:
                  match aw3:
                    case WCon{+a3, aw4}:
                      match aw4:
                        case WCon{+a4, aw5}:
                          match aw5:
                            case WCon{+a5, aw6}:
                              match aw6:
                                case WCon{+a6, aw7}:
                                  match aw7:
                                    case WCon{+a7, aw8}:
                                      match aw8:
                                        case WCon{+a8, aw9}:
                                          match aw9:
                                            case WCon{+a9, aw10}:
                                              match aw10:
                                                case WCon{+a10, aw11}:
                                                  match aw11:
                                                    case WCon{+a11, aw12}:
                                                      match aw12:
                                                        case WCon{+a12, aw13}:
                                                          match aw13:
                                                            case WCon{+a13, aw14}:
                                                              match aw14:
                                                                case WCon{+a14, aw15}:
                                                                  match aw15:
                                                                    case WCon{+a15, aw16}:
                                                                      match aw16:
                                                                        case WCon{+a16, aw17}:
                                                                          match aw17:
                                                                            case WCon{+a17, aw18}:
                                                                              match aw18:
                                                                                case WCon{+a18, aw19}:
                                                                                  match aw19:
                                                                                    case WCon{+a19, aw20}:
                                                                                      match aw20:
                                                                                        case WCon{+a20, aw21}:
                                                                                          match aw21:
                                                                                            case WCon{+a21, aw22}:
                                                                                              match aw22:
                                                                                                case WCon{+a22, aw23}:
                                                                                                  match aw23:
                                                                                                    case WCon{+a23, aw24}:
                                                                                                      match aw24:
                                                                                                        case WCon{+a24, aw25}:
                                                                                                          match aw25:
                                                                                                            case WCon{+a25, aw26}:
                                                                                                              match aw26:
                                                                                                                case WCon{+a26, aw27}:
                                                                                                                  match aw27:
                                                                                                                    case WCon{+a27, aw28}:
                                                                                                                      match aw28:
                                                                                                                        case WCon{+a28, aw29}:
                                                                                                                          match aw29:
                                                                                                                            case WCon{+a29, aw30}:
                                                                                                                              match aw30:
                                                                                                                                case WCon{+a30, aw31}:
                                                                                                                                  match aw31:
                                                                                                                                    case WCon{+a31, aw32}:
                                                                                                                                      match aw32:
                                                                                                                                        case WNil{}:
                                                                                                                                          match b:
                                                                                                                                            case U32{bw0}:
                                                                                                                                              match bw0:
                                                                                                                                                case WCon{+b0, bw1}:
                                                                                                                                                  match bw1:
                                                                                                                                                    case WCon{+b1, bw2}:
                                                                                                                                                      match bw2:
                                                                                                                                                        case WCon{+b2, bw3}:
                                                                                                                                                          match bw3:
                                                                                                                                                            case WCon{+b3, bw4}:
                                                                                                                                                              match bw4:
                                                                                                                                                                case WCon{+b4, bw5}:
                                                                                                                                                                  match bw5:
                                                                                                                                                                    case WCon{+b5, bw6}:
                                                                                                                                                                      match bw6:
                                                                                                                                                                        case WCon{+b6, bw7}:
                                                                                                                                                                          match bw7:
                                                                                                                                                                            case WCon{+b7, bw8}:
                                                                                                                                                                              match bw8:
                                                                                                                                                                                case WCon{+b8, bw9}:
                                                                                                                                                                                  match bw9:
                                                                                                                                                                                    case WCon{+b9, bw10}:
                                                                                                                                                                                      match bw10:
                                                                                                                                                                                        case WCon{+b10, bw11}:
                                                                                                                                                                                          match bw11:
                                                                                                                                                                                            case WCon{+b11, bw12}:
                                                                                                                                                                                              match bw12:
                                                                                                                                                                                                case WCon{+b12, bw13}:
                                                                                                                                                                                                  match bw13:
                                                                                                                                                                                                    case WCon{+b13, bw14}:
                                                                                                                                                                                                      match bw14:
                                                                                                                                                                                                        case WCon{+b14, bw15}:
                                                                                                                                                                                                          match bw15:
                                                                                                                                                                                                            case WCon{+b15, bw16}:
                                                                                                                                                                                                              match bw16:
                                                                                                                                                                                                                case WCon{+b16, bw17}:
                                                                                                                                                                                                                  match bw17:
                                                                                                                                                                                                                    case WCon{+b17, bw18}:
                                                                                                                                                                                                                      match bw18:
                                                                                                                                                                                                                        case WCon{+b18, bw19}:
                                                                                                                                                                                                                          match bw19:
                                                                                                                                                                                                                            case WCon{+b19, bw20}:
                                                                                                                                                                                                                              match bw20:
                                                                                                                                                                                                                                case WCon{+b20, bw21}:
                                                                                                                                                                                                                                  match bw21:
                                                                                                                                                                                                                                    case WCon{+b21, bw22}:
                                                                                                                                                                                                                                      match bw22:
                                                                                                                                                                                                                                        case WCon{+b22, bw23}:
                                                                                                                                                                                                                                          match bw23:
                                                                                                                                                                                                                                            case WCon{+b23, bw24}:
                                                                                                                                                                                                                                              match bw24:
                                                                                                                                                                                                                                                case WCon{+b24, bw25}:
                                                                                                                                                                                                                                                  match bw25:
                                                                                                                                                                                                                                                    case WCon{+b25, bw26}:
                                                                                                                                                                                                                                                      match bw26:
                                                                                                                                                                                                                                                        case WCon{+b26, bw27}:
                                                                                                                                                                                                                                                          match bw27:
                                                                                                                                                                                                                                                            case WCon{+b27, bw28}:
                                                                                                                                                                                                                                                              match bw28:
                                                                                                                                                                                                                                                                case WCon{+b28, bw29}:
                                                                                                                                                                                                                                                                  match bw29:
                                                                                                                                                                                                                                                                    case WCon{+b29, bw30}:
                                                                                                                                                                                                                                                                      match bw30:
                                                                                                                                                                                                                                                                        case WCon{+b30, bw31}:
                                                                                                                                                                                                                                                                          match bw31:
                                                                                                                                                                                                                                                                            case WCon{+b31, bw32}:
                                                                                                                                                                                                                                                                              match bw32:
                                                                                                                                                                                                                                                                                case WNil{}:
                                                                                                                                                                                                                                                                                  orp_go([a30, a29, a28, a27, a26, a25, a24, a23, a22, a21, a20], [b30, b29, b28, b27, b26, b25, b24, b23, b22, b21, b20], a31, b31, {==})

def high_col(h: Nat, +holes: +List<Nat>, top: {MC.top_ok(h, holes) == True{} : Bool}, hb: {Nat.is_le(h, 32n) == True{} : Bool}) ->
  {Fast.high(MC.cu(M.Col{h, holes})) == M.high(M.Col{h, holes}) : Bool}:
  match h:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n: {==}
    case 6n: {==}
    case 7n: {==}
    case 8n: {==}
    case 9n: {==}
    case 10n: {==}
    case 11n: {==}
    case 12n: {==}
    case 13n: {==}
    case 14n: {==}
    case 15n: {==}
    case 16n: {==}
    case 17n: {==}
    case 18n: {==}
    case 19n: {==}
    case 20n: {==}
    case 21n:
      %Equal.sym(Bool, M.member(20n, holes), False{}, MCl.not_true(M.member(20n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{21n, holes}), M.filled(1n, M.Col{21n, holes}), M.filled(2n, M.Col{21n, holes}), M.filled(3n, M.Col{21n, holes}), M.filled(4n, M.Col{21n, holes}), M.filled(5n, M.Col{21n, holes}), M.filled(6n, M.Col{21n, holes}), M.filled(7n, M.Col{21n, holes}), M.filled(8n, M.Col{21n, holes}), M.filled(9n, M.Col{21n, holes}), M.filled(10n, M.Col{21n, holes}), M.filled(11n, M.Col{21n, holes}), M.filled(12n, M.Col{21n, holes}), M.filled(13n, M.Col{21n, holes}), M.filled(14n, M.Col{21n, holes}), M.filled(15n, M.Col{21n, holes}), M.filled(16n, M.Col{21n, holes}), M.filled(17n, M.Col{21n, holes}), M.filled(18n, M.Col{21n, holes}), M.filled(19n, M.Col{21n, holes}), Bool.not(_), M.filled(21n, M.Col{21n, holes}), M.filled(22n, M.Col{21n, holes}), M.filled(23n, M.Col{21n, holes}), M.filled(24n, M.Col{21n, holes}), M.filled(25n, M.Col{21n, holes}), M.filled(26n, M.Col{21n, holes}), M.filled(27n, M.Col{21n, holes}), M.filled(28n, M.Col{21n, holes}), M.filled(29n, M.Col{21n, holes}), M.filled(30n, M.Col{21n, holes}), M.filled(31n, M.Col{21n, holes}))) == True{} : Bool}
      {==}
    case 22n:
      %Equal.sym(Bool, M.member(21n, holes), False{}, MCl.not_true(M.member(21n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{22n, holes}), M.filled(1n, M.Col{22n, holes}), M.filled(2n, M.Col{22n, holes}), M.filled(3n, M.Col{22n, holes}), M.filled(4n, M.Col{22n, holes}), M.filled(5n, M.Col{22n, holes}), M.filled(6n, M.Col{22n, holes}), M.filled(7n, M.Col{22n, holes}), M.filled(8n, M.Col{22n, holes}), M.filled(9n, M.Col{22n, holes}), M.filled(10n, M.Col{22n, holes}), M.filled(11n, M.Col{22n, holes}), M.filled(12n, M.Col{22n, holes}), M.filled(13n, M.Col{22n, holes}), M.filled(14n, M.Col{22n, holes}), M.filled(15n, M.Col{22n, holes}), M.filled(16n, M.Col{22n, holes}), M.filled(17n, M.Col{22n, holes}), M.filled(18n, M.Col{22n, holes}), M.filled(19n, M.Col{22n, holes}), M.filled(20n, M.Col{22n, holes}), Bool.not(_), M.filled(22n, M.Col{22n, holes}), M.filled(23n, M.Col{22n, holes}), M.filled(24n, M.Col{22n, holes}), M.filled(25n, M.Col{22n, holes}), M.filled(26n, M.Col{22n, holes}), M.filled(27n, M.Col{22n, holes}), M.filled(28n, M.Col{22n, holes}), M.filled(29n, M.Col{22n, holes}), M.filled(30n, M.Col{22n, holes}), M.filled(31n, M.Col{22n, holes}))) == True{} : Bool}
      {==}
    case 23n:
      %Equal.sym(Bool, M.member(22n, holes), False{}, MCl.not_true(M.member(22n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{23n, holes}), M.filled(1n, M.Col{23n, holes}), M.filled(2n, M.Col{23n, holes}), M.filled(3n, M.Col{23n, holes}), M.filled(4n, M.Col{23n, holes}), M.filled(5n, M.Col{23n, holes}), M.filled(6n, M.Col{23n, holes}), M.filled(7n, M.Col{23n, holes}), M.filled(8n, M.Col{23n, holes}), M.filled(9n, M.Col{23n, holes}), M.filled(10n, M.Col{23n, holes}), M.filled(11n, M.Col{23n, holes}), M.filled(12n, M.Col{23n, holes}), M.filled(13n, M.Col{23n, holes}), M.filled(14n, M.Col{23n, holes}), M.filled(15n, M.Col{23n, holes}), M.filled(16n, M.Col{23n, holes}), M.filled(17n, M.Col{23n, holes}), M.filled(18n, M.Col{23n, holes}), M.filled(19n, M.Col{23n, holes}), M.filled(20n, M.Col{23n, holes}), M.filled(21n, M.Col{23n, holes}), Bool.not(_), M.filled(23n, M.Col{23n, holes}), M.filled(24n, M.Col{23n, holes}), M.filled(25n, M.Col{23n, holes}), M.filled(26n, M.Col{23n, holes}), M.filled(27n, M.Col{23n, holes}), M.filled(28n, M.Col{23n, holes}), M.filled(29n, M.Col{23n, holes}), M.filled(30n, M.Col{23n, holes}), M.filled(31n, M.Col{23n, holes}))) == True{} : Bool}
      {==}
    case 24n:
      %Equal.sym(Bool, M.member(23n, holes), False{}, MCl.not_true(M.member(23n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{24n, holes}), M.filled(1n, M.Col{24n, holes}), M.filled(2n, M.Col{24n, holes}), M.filled(3n, M.Col{24n, holes}), M.filled(4n, M.Col{24n, holes}), M.filled(5n, M.Col{24n, holes}), M.filled(6n, M.Col{24n, holes}), M.filled(7n, M.Col{24n, holes}), M.filled(8n, M.Col{24n, holes}), M.filled(9n, M.Col{24n, holes}), M.filled(10n, M.Col{24n, holes}), M.filled(11n, M.Col{24n, holes}), M.filled(12n, M.Col{24n, holes}), M.filled(13n, M.Col{24n, holes}), M.filled(14n, M.Col{24n, holes}), M.filled(15n, M.Col{24n, holes}), M.filled(16n, M.Col{24n, holes}), M.filled(17n, M.Col{24n, holes}), M.filled(18n, M.Col{24n, holes}), M.filled(19n, M.Col{24n, holes}), M.filled(20n, M.Col{24n, holes}), M.filled(21n, M.Col{24n, holes}), M.filled(22n, M.Col{24n, holes}), Bool.not(_), M.filled(24n, M.Col{24n, holes}), M.filled(25n, M.Col{24n, holes}), M.filled(26n, M.Col{24n, holes}), M.filled(27n, M.Col{24n, holes}), M.filled(28n, M.Col{24n, holes}), M.filled(29n, M.Col{24n, holes}), M.filled(30n, M.Col{24n, holes}), M.filled(31n, M.Col{24n, holes}))) == True{} : Bool}
      {==}
    case 25n:
      %Equal.sym(Bool, M.member(24n, holes), False{}, MCl.not_true(M.member(24n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{25n, holes}), M.filled(1n, M.Col{25n, holes}), M.filled(2n, M.Col{25n, holes}), M.filled(3n, M.Col{25n, holes}), M.filled(4n, M.Col{25n, holes}), M.filled(5n, M.Col{25n, holes}), M.filled(6n, M.Col{25n, holes}), M.filled(7n, M.Col{25n, holes}), M.filled(8n, M.Col{25n, holes}), M.filled(9n, M.Col{25n, holes}), M.filled(10n, M.Col{25n, holes}), M.filled(11n, M.Col{25n, holes}), M.filled(12n, M.Col{25n, holes}), M.filled(13n, M.Col{25n, holes}), M.filled(14n, M.Col{25n, holes}), M.filled(15n, M.Col{25n, holes}), M.filled(16n, M.Col{25n, holes}), M.filled(17n, M.Col{25n, holes}), M.filled(18n, M.Col{25n, holes}), M.filled(19n, M.Col{25n, holes}), M.filled(20n, M.Col{25n, holes}), M.filled(21n, M.Col{25n, holes}), M.filled(22n, M.Col{25n, holes}), M.filled(23n, M.Col{25n, holes}), Bool.not(_), M.filled(25n, M.Col{25n, holes}), M.filled(26n, M.Col{25n, holes}), M.filled(27n, M.Col{25n, holes}), M.filled(28n, M.Col{25n, holes}), M.filled(29n, M.Col{25n, holes}), M.filled(30n, M.Col{25n, holes}), M.filled(31n, M.Col{25n, holes}))) == True{} : Bool}
      {==}
    case 26n:
      %Equal.sym(Bool, M.member(25n, holes), False{}, MCl.not_true(M.member(25n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{26n, holes}), M.filled(1n, M.Col{26n, holes}), M.filled(2n, M.Col{26n, holes}), M.filled(3n, M.Col{26n, holes}), M.filled(4n, M.Col{26n, holes}), M.filled(5n, M.Col{26n, holes}), M.filled(6n, M.Col{26n, holes}), M.filled(7n, M.Col{26n, holes}), M.filled(8n, M.Col{26n, holes}), M.filled(9n, M.Col{26n, holes}), M.filled(10n, M.Col{26n, holes}), M.filled(11n, M.Col{26n, holes}), M.filled(12n, M.Col{26n, holes}), M.filled(13n, M.Col{26n, holes}), M.filled(14n, M.Col{26n, holes}), M.filled(15n, M.Col{26n, holes}), M.filled(16n, M.Col{26n, holes}), M.filled(17n, M.Col{26n, holes}), M.filled(18n, M.Col{26n, holes}), M.filled(19n, M.Col{26n, holes}), M.filled(20n, M.Col{26n, holes}), M.filled(21n, M.Col{26n, holes}), M.filled(22n, M.Col{26n, holes}), M.filled(23n, M.Col{26n, holes}), M.filled(24n, M.Col{26n, holes}), Bool.not(_), M.filled(26n, M.Col{26n, holes}), M.filled(27n, M.Col{26n, holes}), M.filled(28n, M.Col{26n, holes}), M.filled(29n, M.Col{26n, holes}), M.filled(30n, M.Col{26n, holes}), M.filled(31n, M.Col{26n, holes}))) == True{} : Bool}
      {==}
    case 27n:
      %Equal.sym(Bool, M.member(26n, holes), False{}, MCl.not_true(M.member(26n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{27n, holes}), M.filled(1n, M.Col{27n, holes}), M.filled(2n, M.Col{27n, holes}), M.filled(3n, M.Col{27n, holes}), M.filled(4n, M.Col{27n, holes}), M.filled(5n, M.Col{27n, holes}), M.filled(6n, M.Col{27n, holes}), M.filled(7n, M.Col{27n, holes}), M.filled(8n, M.Col{27n, holes}), M.filled(9n, M.Col{27n, holes}), M.filled(10n, M.Col{27n, holes}), M.filled(11n, M.Col{27n, holes}), M.filled(12n, M.Col{27n, holes}), M.filled(13n, M.Col{27n, holes}), M.filled(14n, M.Col{27n, holes}), M.filled(15n, M.Col{27n, holes}), M.filled(16n, M.Col{27n, holes}), M.filled(17n, M.Col{27n, holes}), M.filled(18n, M.Col{27n, holes}), M.filled(19n, M.Col{27n, holes}), M.filled(20n, M.Col{27n, holes}), M.filled(21n, M.Col{27n, holes}), M.filled(22n, M.Col{27n, holes}), M.filled(23n, M.Col{27n, holes}), M.filled(24n, M.Col{27n, holes}), M.filled(25n, M.Col{27n, holes}), Bool.not(_), M.filled(27n, M.Col{27n, holes}), M.filled(28n, M.Col{27n, holes}), M.filled(29n, M.Col{27n, holes}), M.filled(30n, M.Col{27n, holes}), M.filled(31n, M.Col{27n, holes}))) == True{} : Bool}
      {==}
    case 28n:
      %Equal.sym(Bool, M.member(27n, holes), False{}, MCl.not_true(M.member(27n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{28n, holes}), M.filled(1n, M.Col{28n, holes}), M.filled(2n, M.Col{28n, holes}), M.filled(3n, M.Col{28n, holes}), M.filled(4n, M.Col{28n, holes}), M.filled(5n, M.Col{28n, holes}), M.filled(6n, M.Col{28n, holes}), M.filled(7n, M.Col{28n, holes}), M.filled(8n, M.Col{28n, holes}), M.filled(9n, M.Col{28n, holes}), M.filled(10n, M.Col{28n, holes}), M.filled(11n, M.Col{28n, holes}), M.filled(12n, M.Col{28n, holes}), M.filled(13n, M.Col{28n, holes}), M.filled(14n, M.Col{28n, holes}), M.filled(15n, M.Col{28n, holes}), M.filled(16n, M.Col{28n, holes}), M.filled(17n, M.Col{28n, holes}), M.filled(18n, M.Col{28n, holes}), M.filled(19n, M.Col{28n, holes}), M.filled(20n, M.Col{28n, holes}), M.filled(21n, M.Col{28n, holes}), M.filled(22n, M.Col{28n, holes}), M.filled(23n, M.Col{28n, holes}), M.filled(24n, M.Col{28n, holes}), M.filled(25n, M.Col{28n, holes}), M.filled(26n, M.Col{28n, holes}), Bool.not(_), M.filled(28n, M.Col{28n, holes}), M.filled(29n, M.Col{28n, holes}), M.filled(30n, M.Col{28n, holes}), M.filled(31n, M.Col{28n, holes}))) == True{} : Bool}
      {==}
    case 29n:
      %Equal.sym(Bool, M.member(28n, holes), False{}, MCl.not_true(M.member(28n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{29n, holes}), M.filled(1n, M.Col{29n, holes}), M.filled(2n, M.Col{29n, holes}), M.filled(3n, M.Col{29n, holes}), M.filled(4n, M.Col{29n, holes}), M.filled(5n, M.Col{29n, holes}), M.filled(6n, M.Col{29n, holes}), M.filled(7n, M.Col{29n, holes}), M.filled(8n, M.Col{29n, holes}), M.filled(9n, M.Col{29n, holes}), M.filled(10n, M.Col{29n, holes}), M.filled(11n, M.Col{29n, holes}), M.filled(12n, M.Col{29n, holes}), M.filled(13n, M.Col{29n, holes}), M.filled(14n, M.Col{29n, holes}), M.filled(15n, M.Col{29n, holes}), M.filled(16n, M.Col{29n, holes}), M.filled(17n, M.Col{29n, holes}), M.filled(18n, M.Col{29n, holes}), M.filled(19n, M.Col{29n, holes}), M.filled(20n, M.Col{29n, holes}), M.filled(21n, M.Col{29n, holes}), M.filled(22n, M.Col{29n, holes}), M.filled(23n, M.Col{29n, holes}), M.filled(24n, M.Col{29n, holes}), M.filled(25n, M.Col{29n, holes}), M.filled(26n, M.Col{29n, holes}), M.filled(27n, M.Col{29n, holes}), Bool.not(_), M.filled(29n, M.Col{29n, holes}), M.filled(30n, M.Col{29n, holes}), M.filled(31n, M.Col{29n, holes}))) == True{} : Bool}
      {==}
    case 30n:
      %Equal.sym(Bool, M.member(29n, holes), False{}, MCl.not_true(M.member(29n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{30n, holes}), M.filled(1n, M.Col{30n, holes}), M.filled(2n, M.Col{30n, holes}), M.filled(3n, M.Col{30n, holes}), M.filled(4n, M.Col{30n, holes}), M.filled(5n, M.Col{30n, holes}), M.filled(6n, M.Col{30n, holes}), M.filled(7n, M.Col{30n, holes}), M.filled(8n, M.Col{30n, holes}), M.filled(9n, M.Col{30n, holes}), M.filled(10n, M.Col{30n, holes}), M.filled(11n, M.Col{30n, holes}), M.filled(12n, M.Col{30n, holes}), M.filled(13n, M.Col{30n, holes}), M.filled(14n, M.Col{30n, holes}), M.filled(15n, M.Col{30n, holes}), M.filled(16n, M.Col{30n, holes}), M.filled(17n, M.Col{30n, holes}), M.filled(18n, M.Col{30n, holes}), M.filled(19n, M.Col{30n, holes}), M.filled(20n, M.Col{30n, holes}), M.filled(21n, M.Col{30n, holes}), M.filled(22n, M.Col{30n, holes}), M.filled(23n, M.Col{30n, holes}), M.filled(24n, M.Col{30n, holes}), M.filled(25n, M.Col{30n, holes}), M.filled(26n, M.Col{30n, holes}), M.filled(27n, M.Col{30n, holes}), M.filled(28n, M.Col{30n, holes}), Bool.not(_), M.filled(30n, M.Col{30n, holes}), M.filled(31n, M.Col{30n, holes}))) == True{} : Bool}
      {==}
    case 31n:
      %Equal.sym(Bool, M.member(30n, holes), False{}, MCl.not_true(M.member(30n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{31n, holes}), M.filled(1n, M.Col{31n, holes}), M.filled(2n, M.Col{31n, holes}), M.filled(3n, M.Col{31n, holes}), M.filled(4n, M.Col{31n, holes}), M.filled(5n, M.Col{31n, holes}), M.filled(6n, M.Col{31n, holes}), M.filled(7n, M.Col{31n, holes}), M.filled(8n, M.Col{31n, holes}), M.filled(9n, M.Col{31n, holes}), M.filled(10n, M.Col{31n, holes}), M.filled(11n, M.Col{31n, holes}), M.filled(12n, M.Col{31n, holes}), M.filled(13n, M.Col{31n, holes}), M.filled(14n, M.Col{31n, holes}), M.filled(15n, M.Col{31n, holes}), M.filled(16n, M.Col{31n, holes}), M.filled(17n, M.Col{31n, holes}), M.filled(18n, M.Col{31n, holes}), M.filled(19n, M.Col{31n, holes}), M.filled(20n, M.Col{31n, holes}), M.filled(21n, M.Col{31n, holes}), M.filled(22n, M.Col{31n, holes}), M.filled(23n, M.Col{31n, holes}), M.filled(24n, M.Col{31n, holes}), M.filled(25n, M.Col{31n, holes}), M.filled(26n, M.Col{31n, holes}), M.filled(27n, M.Col{31n, holes}), M.filled(28n, M.Col{31n, holes}), M.filled(29n, M.Col{31n, holes}), Bool.not(_), M.filled(31n, M.Col{31n, holes}))) == True{} : Bool}
      {==}
    case 32n:
      %Equal.sym(Bool, M.member(31n, holes), False{}, MCl.not_true(M.member(31n, holes), top)) :
        {Fast.high(FP.word(M.filled(0n, M.Col{32n, holes}), M.filled(1n, M.Col{32n, holes}), M.filled(2n, M.Col{32n, holes}), M.filled(3n, M.Col{32n, holes}), M.filled(4n, M.Col{32n, holes}), M.filled(5n, M.Col{32n, holes}), M.filled(6n, M.Col{32n, holes}), M.filled(7n, M.Col{32n, holes}), M.filled(8n, M.Col{32n, holes}), M.filled(9n, M.Col{32n, holes}), M.filled(10n, M.Col{32n, holes}), M.filled(11n, M.Col{32n, holes}), M.filled(12n, M.Col{32n, holes}), M.filled(13n, M.Col{32n, holes}), M.filled(14n, M.Col{32n, holes}), M.filled(15n, M.Col{32n, holes}), M.filled(16n, M.Col{32n, holes}), M.filled(17n, M.Col{32n, holes}), M.filled(18n, M.Col{32n, holes}), M.filled(19n, M.Col{32n, holes}), M.filled(20n, M.Col{32n, holes}), M.filled(21n, M.Col{32n, holes}), M.filled(22n, M.Col{32n, holes}), M.filled(23n, M.Col{32n, holes}), M.filled(24n, M.Col{32n, holes}), M.filled(25n, M.Col{32n, holes}), M.filled(26n, M.Col{32n, holes}), M.filled(27n, M.Col{32n, holes}), M.filled(28n, M.Col{32n, holes}), M.filled(29n, M.Col{32n, holes}), M.filled(30n, M.Col{32n, holes}), Bool.not(_))) == True{} : Bool}
      {==}
    case 33n+k: Empty.absurd({Fast.high(MC.cu(M.Col{33n+k, holes})) == M.high(M.Col{33n+k, holes}) : Bool}, A.false_true(hb))

def high_wok(col: M.Col, +ok: {wok(col) == True{} : Bool}) -> {Fast.high(MC.cu(col)) == M.high(col) : Bool}:
  match col:
    case M.Col{+h, +holes}: high_col(h, holes, MC.and_r(Nat.is_le(h, 32n), MC.top_ok(h, holes), ok), MC.and_l(Nat.is_le(h, 32n), MC.top_ok(h, holes), ok))

# ===========================================================================
# 1. Loss (fact 8)
# ===========================================================================

def or_lr2(x0: Bool, +x1: Bool) -> {Bool.or(x0, x1) == Bool.or(x0, x1) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: {==}

def or_lr3(x0: Bool, +x1: Bool, +x2: Bool) -> {Bool.or(Bool.or(x0, x1), x2) == Bool.or(x0, Bool.or(x1, x2)) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr2(x1, x2)

def or_lr4(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool) -> {Bool.or(Bool.or(Bool.or(x0, x1), x2), x3) == Bool.or(x0, Bool.or(x1, Bool.or(x2, x3))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr3(x1, x2, x3)

def or_lr5(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool) -> {Bool.or(Bool.or(Bool.or(Bool.or(x0, x1), x2), x3), x4) == Bool.or(x0, Bool.or(x1, Bool.or(x2, Bool.or(x3, x4)))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr4(x1, x2, x3, x4)

def or_lr6(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool, +x5: Bool) -> {Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(x0, x1), x2), x3), x4), x5) == Bool.or(x0, Bool.or(x1, Bool.or(x2, Bool.or(x3, Bool.or(x4, x5))))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr5(x1, x2, x3, x4, x5)

def or_lr7(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool, +x5: Bool, +x6: Bool) -> {Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(x0, x1), x2), x3), x4), x5), x6) == Bool.or(x0, Bool.or(x1, Bool.or(x2, Bool.or(x3, Bool.or(x4, Bool.or(x5, x6)))))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr6(x1, x2, x3, x4, x5, x6)

def or_lr8(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool, +x5: Bool, +x6: Bool, +x7: Bool) -> {Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(x0, x1), x2), x3), x4), x5), x6), x7) == Bool.or(x0, Bool.or(x1, Bool.or(x2, Bool.or(x3, Bool.or(x4, Bool.or(x5, Bool.or(x6, x7))))))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr7(x1, x2, x3, x4, x5, x6, x7)

def or_lr9(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool, +x5: Bool, +x6: Bool, +x7: Bool, +x8: Bool) -> {Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(x0, x1), x2), x3), x4), x5), x6), x7), x8) == Bool.or(x0, Bool.or(x1, Bool.or(x2, Bool.or(x3, Bool.or(x4, Bool.or(x5, Bool.or(x6, Bool.or(x7, x8)))))))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr8(x1, x2, x3, x4, x5, x6, x7, x8)

def or_lr10(x0: Bool, +x1: Bool, +x2: Bool, +x3: Bool, +x4: Bool, +x5: Bool, +x6: Bool, +x7: Bool, +x8: Bool, +x9: Bool) -> {Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(x0, x1), x2), x3), x4), x5), x6), x7), x8), x9) == Bool.or(x0, Bool.or(x1, Bool.or(x2, Bool.or(x3, Bool.or(x4, Bool.or(x5, Bool.or(x6, Bool.or(x7, Bool.or(x8, x9))))))))) : Bool}:
  match x0:
    case True{}: {==}
    case False{}: or_lr9(x1, x2, x3, x4, x5, x6, x7, x8, x9)

# Guarantees: on ten columns of height at most 32 whose top cells are filled, the game's loss test of their words is `M.is_lost`.
# Why it matters: fact 8 of the bridge; a cleared model board is lost exactly when the game's board is.
law model_lost_same:
  for +a: M.Col
  for +b: M.Col
  for +c: M.Col
  for +d: M.Col
  for +e: M.Col
  for +f: M.Col
  for +g: M.Col
  for +h: M.Col
  for +i: M.Col
  for +j: M.Col
  for rows: +List<Nat>
  for +ok_a: {wok(a) == True{} : Bool}
  for +ok_b: {wok(b) == True{} : Bool}
  for +ok_c: {wok(c) == True{} : Bool}
  for +ok_d: {wok(d) == True{} : Bool}
  for +ok_e: {wok(e) == True{} : Bool}
  for +ok_f: {wok(f) == True{} : Bool}
  for +ok_g: {wok(g) == True{} : Bool}
  for +ok_h: {wok(h) == True{} : Bool}
  for +ok_i: {wok(i) == True{} : Bool}
  for +ok_j: {wok(j) == True{} : Bool}
  {Fast.is_lost(G.Board{MC.cu(a), MC.cu(b), MC.cu(c), MC.cu(d), MC.cu(e), MC.cu(f), MC.cu(g), MC.cu(h), MC.cu(i), MC.cu(j)}) == M.is_lost(M.Board{a, b, c, d, e, f, g, h, i, j, rows}) : Bool}

def model_lost_same(a, b, c, d, e, f, g, h, i, j, rows, ok_a, ok_b, ok_c, ok_d, ok_e, ok_f, ok_g, ok_h, ok_i, ok_j):
  +e1 = Equal.trans(Bool, Fast.high(U32.or(MC.cu(a), MC.cu(b))), Bool.or(Fast.high(MC.cu(a)), Fast.high(MC.cu(b))), Bool.or(M.high(a), M.high(b)), high_or(MC.cu(a), MC.cu(b)), or_cong(Fast.high(MC.cu(a)), M.high(a), Fast.high(MC.cu(b)), M.high(b), high_wok(a, ok_a), high_wok(b, ok_b)))
  +e2 = Equal.trans(Bool, Fast.high(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c))), Bool.or(Fast.high(U32.or(MC.cu(a), MC.cu(b))), Fast.high(MC.cu(c))), Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), high_or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), or_cong(Fast.high(U32.or(MC.cu(a), MC.cu(b))), Bool.or(M.high(a), M.high(b)), Fast.high(MC.cu(c)), M.high(c), e1, high_wok(c, ok_c)))
  +e3 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d))), Bool.or(Fast.high(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c))), Fast.high(MC.cu(d))), Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), high_or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), or_cong(Fast.high(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c))), Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), Fast.high(MC.cu(d)), M.high(d), e2, high_wok(d, ok_d)))
  +e4 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e))), Bool.or(Fast.high(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d))), Fast.high(MC.cu(e))), Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), high_or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), or_cong(Fast.high(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d))), Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), Fast.high(MC.cu(e)), M.high(e), e3, high_wok(e, ok_e)))
  +e5 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f))), Bool.or(Fast.high(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e))), Fast.high(MC.cu(f))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), high_or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), or_cong(Fast.high(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e))), Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), Fast.high(MC.cu(f)), M.high(f), e4, high_wok(f, ok_f)))
  +e6 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g))), Bool.or(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f))), Fast.high(MC.cu(g))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), high_or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), or_cong(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), Fast.high(MC.cu(g)), M.high(g), e5, high_wok(g, ok_g)))
  +e7 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h))), Bool.or(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g))), Fast.high(MC.cu(h))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), M.high(h)), high_or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), or_cong(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), Fast.high(MC.cu(h)), M.high(h), e6, high_wok(h, ok_h)))
  +e8 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i))), Bool.or(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h))), Fast.high(MC.cu(i))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), M.high(h)), M.high(i)), high_or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i)), or_cong(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), M.high(h)), Fast.high(MC.cu(i)), M.high(i), e7, high_wok(i, ok_i)))
  +e9 = Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i)), MC.cu(j))), Bool.or(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i))), Fast.high(MC.cu(j))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), M.high(h)), M.high(i)), M.high(j)), high_or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i)), MC.cu(j)), or_cong(Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), M.high(h)), M.high(i)), Fast.high(MC.cu(j)), M.high(j), e8, high_wok(j, ok_j)))
  Equal.trans(Bool, Fast.high(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(U32.or(MC.cu(a), MC.cu(b)), MC.cu(c)), MC.cu(d)), MC.cu(e)), MC.cu(f)), MC.cu(g)), MC.cu(h)), MC.cu(i)), MC.cu(j))), Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(Bool.or(M.high(a), M.high(b)), M.high(c)), M.high(d)), M.high(e)), M.high(f)), M.high(g)), M.high(h)), M.high(i)), M.high(j)), M.is_lost(M.Board{a, b, c, d, e, f, g, h, i, j, rows}), e9, or_lr10(M.high(a), M.high(b), M.high(c), M.high(d), M.high(e), M.high(f), M.high(g), M.high(h), M.high(i), M.high(j)))
