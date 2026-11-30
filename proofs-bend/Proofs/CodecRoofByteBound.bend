import Base
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Equality.bend as Logic
import ./CodecRoofByteBoundLaws.bend as Laws

def holes(+bits: U32) -> Nat:
  Nat.sub(Game.height(bits),U32.popcount(bits))

def checked(left: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n++k: Bool.and(Nat.is_le(holes(U32.from_nat(16n+k)),7n),checked(k))

def include(fits: Bool, +bits: U32, +tail: +List<Upper.Byte>,
  +head_ok: {Nat.is_le(holes(bits),7n) == True{} : Bool}, tail_ok: {Upper.bytes_bounded(tail) == True{} : Bool}) ->
  {Upper.bytes_bounded(Upper.keep_byte(fits,bits,tail)) == True{} : Bool}:
  match fits:
    case False{}: tail_ok
    case True{}:
      +head = Nat.is_le(holes(bits),7n)
      Equal.trans(Bool,Bool.and(head,Upper.bytes_bounded(tail)),Upper.bytes_bounded(tail),True{},
        Equal.cong(Bool,Bool,ok => Bool.and(ok,Upper.bytes_bounded(tail)),head,True{},head_ok),tail_ok)

def options(+left: Nat, +yes: U32, +no: U32, +all_ok: {checked(left) == True{} : Bool}) ->
  {Upper.bytes_bounded(Upper.options(left,yes,no)) == True{} : Bool}:
  match left:
    case 0n: {==}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      +ok = Nat.is_le(holes(bits),7n)
      include(Upper.matches(bits,yes,no),bits,Upper.options(k,yes,no),
        Logic.and_left(ok,checked(k),all_ok),options(k,yes,no,Logic.and_right(ok,checked(k),all_ok)))

def Laws.codec_roof_upper_options_bounded(yes,no):
  options(240n,yes,no,{==})
