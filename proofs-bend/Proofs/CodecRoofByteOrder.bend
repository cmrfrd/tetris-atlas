import Base
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecArrayOrder.bend as ArrayOrder
import ./CodecDigits.bend as Digits
import ./CodecRoofBands.bend as BandsProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofByteOrderLaws.bend as Laws
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofProfile.bend as Profile
import ./CodecRoofColumnRank.bend as RankProof
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofWord.bend as PhysicalProof
import ./CodecRoofWordLaws.bend as Physical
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

def append_bit(bit: Bool,value: Nat) -> Nat:
  match bit:
    case False{}: Nat.double(value)
    case True{}: 1n+Nat.double(value)

def bit_carry(bit: Bool,+high: Nat,+rest: Nat) ->
  {Nat.add(Nat.double(high),append_bit(bit,rest)) == append_bit(bit,Nat.add(high,rest)) : Nat}:
  match bit:
    case False{}: Equal.sym(Nat,Nat.double(Nat.add(high,rest)),Nat.add(Nat.double(high),Nat.double(rest)),Address.double_add(high,rest))
    case True{}:
      Equal.trans(Nat,Nat.add(Nat.double(high),1n+Nat.double(rest)),1n+Nat.add(Nat.double(high),Nat.double(rest)),
        1n+Nat.double(Nat.add(high,rest)),A.add_succ(Nat.double(high),Nat.double(rest)),
        Equal.cong(Nat,Nat,n => 1n+n,Nat.add(Nat.double(high),Nat.double(rest)),Nat.double(Nat.add(high,rest)),
          Equal.sym(Nat,Nat.double(Nat.add(high,rest)),Nat.add(Nat.double(high),Nat.double(rest)),Address.double_add(high,rest))))

def width_double(n: Nat) -> {Nat.pow(2n,1n+n) == Nat.double(Nat.pow(2n,n)) : Nat}:
  +value = Nat.pow(2n,n)
  Equal.trans(Nat,Nat.mul(2n,value),Nat.add(value,value),Nat.double(value),
    Equal.sym(Nat,Nat.add(value,value),Nat.mul(2n,value),double(value)),ArrayOrder.double_sum(value))

def snoc_value(+width: Nat,+word: Word(width),+bit: Bool) ->
  {Laws.value(1n+width,Physical.snoc(width,bit,word)) == append_bit(bit,Laws.value(width,word)) : Nat}:
  match width word bit:
    case 0n WNil{} False{}: {==}
    case 0n WNil{} True{}: {==}
    case 1n++n WCon{False{},tail} held: snoc_value(n,tail,held)
    case 1n++n WCon{True{},+tail} +held:
      +power = Nat.pow(2n,n)
      +low = Laws.value(n,tail)
      +after = Laws.value(1n+n,Physical.snoc(n,held,tail))
      %Equal.sym(Nat,Nat.pow(2n,1n+n),Nat.double(power),width_double(n)) :
        {Nat.add(_,after) == append_bit(held,Nat.add(power,low)) : Nat}
      %Equal.sym(Nat,after,append_bit(held,low),snoc_value(n,tail,held)) :
        {Nat.add(Nat.double(power),_) == append_bit(held,Nat.add(power,low)) : Nat}
      bit_carry(held,power,low)

def last_native(+width: Nat,bit: Bool,+tail: Word(width),+previous: Nat,
  same: {previous == Word.to_nat(width,tail) : Nat}) ->
  {append_bit(bit,previous) == Word.to_nat(1n+width,WCon{bit,tail}) : Nat}:
  match bit:
    case False{}: Equal.cong(Nat,Nat,Nat.double,previous,Word.to_nat(width,tail),same)
    case True{}: Equal.cong(Nat,Nat,n => 1n+Nat.double(n),previous,Word.to_nat(width,tail),same)

def Laws.codec_roof_byte_order_physical_value(width,word):
  match width word:
    case 0n WNil{}: {==}
    case 1n++n WCon{+head,+tail}:
      +flipped = Physical.flip(n,tail)
      +previous = Laws.value(n,flipped)
      Equal.trans(Nat,Laws.value(1n+n,Physical.snoc(n,head,flipped)),append_bit(head,previous),Word.to_nat(1n+n,WCon{head,tail}),
        snoc_value(n,flipped,head),last_native(n,head,tail,previous,Laws.codec_roof_byte_order_physical_value(n,tail)))

def padding(+dst: Nat,+src: Nat,+word: Word(src),fits: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Word.to_nat(dst,Grid.fit(dst,src,word)) == Word.to_nat(src,word) : Nat}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({0n == Word.to_nat(1n+k,word) : Nat},A.false_true(fits))
    case 1n+k 0n WNil{}: Bits.zero_word_value(1n+k)
    case 1n++k 1n++j WCon{False{},+tail}:
      Equal.cong(Nat,Nat,Nat.double,Word.to_nat(k,Grid.fit(k,j,tail)),Word.to_nat(j,tail),padding(k,j,tail,fits))
    case 1n++k 1n++j WCon{True{},+tail}:
      Equal.cong(Nat,Nat,n => 1n+Nat.double(n),Word.to_nat(k,Grid.fit(k,j,tail)),Word.to_nat(j,tail),padding(k,j,tail,fits))

def Laws.codec_roof_byte_order_upper_projection(column):
  +top = Bands.drop(12n,8n,column)
  +packed : U32 = U32{Grid.fit(32n,8n,top)}
  +shifted = U32.shrn(U32{Grid.fit(32n,20n,column)},12n)
  +value = Laws.value(8n,Laws.upper_word(column))
  Equal.trans(Nat,Laws.upper_code(column),U32.to_nat(packed),value,
    Equal.sym(Nat,U32.to_nat(packed),Laws.upper_code(column),
      Equal.cong(U32,Nat,U32.to_nat,packed,shifted,
        Profile.equal_u32(packed,shifted,+row => BandsProof.shifted_cell(12n,8n,column,row,{==})))),
    Equal.trans(Nat,U32.to_nat(packed),Word.to_nat(8n,top),value,
      padding(32n,8n,top,{==}),
      Equal.sym(Nat,value,Word.to_nat(8n,top),Laws.codec_roof_byte_order_physical_value(8n,top))))

def Laws.codec_roof_byte_order_upper_cut(column,bound):
  +word = Laws.upper_word(column)
  +last = Laws.value(8n,bound)
  +here = Laws.value(8n,word)
  +lexical = Rank.compare(8n,word,bound)
  +number = Nat.cmp(here,last)
  Equal.trans(Bool,Nat.is_lt(Laws.upper_code(column),last),Cmp.is_lt(number),Cmp.is_lt(lexical),
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,last),Laws.upper_code(column),here,Laws.codec_roof_byte_order_upper_projection(column)),
    Equal.cong(Cmp,Bool,Cmp.is_lt,number,lexical,Equal.sym(Cmp,lexical,number,Laws.codec_roof_byte_order_exact(8n,word,bound))))

def snoc_prefix(+front: Nat,+width: Nat,+word: Word(width),+bit: Bool,inside: {Nat.is_le(front,width) == True{} : Bool}) ->
  {Grid.fit(front,1n+width,Physical.snoc(width,bit,word)) == Grid.fit(front,width,word) : Word(front)}:
  match front width word:
    case 0n _ _: {==}
    case 1n+k 0n WNil{}:
      Empty.absurd({Grid.fit(1n+k,1n,WCon{bit,WNil{}}) == Word.zero(1n+k) : Word(1n+k)},A.false_true(inside))
    case 1n++k 1n++j WCon{+head,+tail}:
      Equal.cong(Word(k),Word(1n+k),rest => WCon{head,rest},
        Grid.fit(k,1n+j,Physical.snoc(j,bit,tail)),Grid.fit(k,j,tail),snoc_prefix(k,j,tail,bit,inside))

def upper_prefix(+low: Nat,+high: Nat,+column: Word(Nat.add(low,high))) ->
  {Grid.fit(high,Nat.add(low,high),Physical.flip(Nat.add(low,high),column)) ==
    Physical.flip(high,Bands.drop(low,high,column)) : Word(high)}:
  match low column:
    case 0n tail: PhysicalProof.fit_same(high,Physical.flip(high,tail))
    case 1n++k WCon{+bit,+tail}:
      +width = Nat.add(k,high)
      +flipped = Physical.flip(width,tail)
      +before = Grid.fit(high,1n+width,Physical.snoc(width,bit,flipped))
      +after = Grid.fit(high,width,flipped)
      Equal.trans(Word(high),before,after,Physical.flip(high,Bands.drop(k,high,tail)),
        snoc_prefix(high,width,flipped,bit,A.add_right(0n,k,high,A.zero_le(k))),
        upper_prefix(k,high,tail))

def Laws.codec_roof_byte_order_upper_prefix(column):
  upper_prefix(12n,8n,column)
