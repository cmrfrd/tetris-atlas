import Base
import ./Arithmetic.bend as A
import ./CodecDigits.bend as Digits
import ./CodecRoofByteOrderLaws.bend as Laws
import ./CodecRoofColumnRank.bend as RankProof
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecWide.bend as Wide

def double(+power: Nat) -> {Nat.add(power,power) == Nat.add(power,Nat.add(power,0n)) : Nat}:
  Equal.cong(Nat,Nat,Nat.add(power),power,Nat.add(power,0n),Equal.sym(Nat,Nat.add(power,0n),power,A.add_zero(power)))

def wide_zero(+power: Nat,+low: Nat,bounded: {Nat.is_le(1n+low,power) == True{} : Bool}) ->
  {Nat.is_le(1n+low,Nat.mul(2n,power)) == True{} : Bool}:
  A.le_trans(1n+low,power,Nat.mul(2n,power),bounded,
    A.le_right(power,Nat.add(power,power),Nat.mul(2n,power),double(power),Wide.le_append(power,power)))

def wide_one(+power: Nat,+low: Nat,bounded: {Nat.is_le(1n+low,power) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.add(power,low),Nat.mul(2n,power)) == True{} : Bool}:
  A.le_right(1n+Nat.add(power,low),Nat.add(power,power),Nat.mul(2n,power),double(power),
    A.le_left(Nat.add(power,1n+low),1n+Nat.add(power,low),Nat.add(power,power),A.add_succ(power,low),
      A.add_left(power,1n+low,power,bounded)))

def Laws.codec_roof_byte_order_width(width,word):
  match width word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+tail}: wide_zero(Nat.pow(2n,k),Laws.value(k,tail),Laws.codec_roof_byte_order_width(k,tail))
    case 1n++k WCon{True{},+tail}: wide_one(Nat.pow(2n,k),Laws.value(k,tail),Laws.codec_roof_byte_order_width(k,tail))

def crosses(+small: Nat,+power: Nat,+large: Nat,bounded: {Nat.is_le(1n+small,power) == True{} : Bool}) ->
  {Nat.is_le(1n+small,Nat.add(power,large)) == True{} : Bool}:
  A.le_trans(1n+small,power,Nat.add(power,large),bounded,Wide.le_append(power,large))

def Laws.codec_roof_byte_order_exact(width,left,right):
  match width left right:
    case 0n WNil{} WNil{}: {==}
    case 1n++k WCon{False{},a} WCon{False{},b}: Laws.codec_roof_byte_order_exact(k,a,b)
    case 1n++k WCon{False{},+a} WCon{True{},b}:
      +low = Laws.value(k,a)
      +power = Nat.pow(2n,k)
      +high = Laws.value(k,b)
      +value = Nat.add(power,high)
      Equal.sym(Cmp,Nat.cmp(low,value),LT{},Digits.compare_step_up(low,value,
        crosses(low,power,high,Laws.codec_roof_byte_order_width(k,a))))
    case 1n++k WCon{True{},a} WCon{False{},+b}:
      +low = Laws.value(k,b)
      +power = Nat.pow(2n,k)
      +high = Laws.value(k,a)
      +value = Nat.add(power,high)
      Equal.sym(Cmp,Nat.cmp(value,low),GT{},Digits.compare_step_down(value,low,
        crosses(low,power,high,Laws.codec_roof_byte_order_width(k,b))))
    case 1n++k WCon{True{},+a} WCon{True{},+b}:
      +left = Laws.value(k,a)
      +right = Laws.value(k,b)
      +power = Nat.pow(2n,k)
      Equal.trans(Cmp,Rank.compare(k,a,b),Nat.cmp(left,right),Nat.cmp(Nat.add(power,left),Nat.add(power,right)),
        Laws.codec_roof_byte_order_exact(k,a,b),Digits.shared_prefix_cmp(power,left,right))
