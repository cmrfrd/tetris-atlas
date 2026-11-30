import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./Equality.bend as Equality
import ./CodecArrayAddress.bend as AP
import ./CodecArrayAddressLaws.bend as Addr
import ./CodecRoofLayoutLaws.bend as Laws

def power_value(+n: Nat,+depth: Nat, fits: {Nat.is_le(1n+depth,n) == True{} : Bool}) ->
  {Word.to_nat(n,AP.power(n,depth)) == Bits.word_range(depth) : Nat}:
  match n depth:
    case 0n _: Empty.absurd({0n == Bits.word_range(depth) : Nat},A.false_true(fits))
    case 1n++k 0n:
      Equal.cong(Nat,Nat,x => 1n+Nat.double(x),Word.to_nat(k,Word.zero(k)),0n,Bits.zero_word_value(k))
    case 1n++k 1n++d:
      Equal.cong(Nat,Nat,Nat.double,Word.to_nat(k,AP.power(k,d)),Bits.word_range(d),power_value(k,d,fits))

def mask_value(+n: Nat,+depth: Nat, fits: {Nat.is_le(depth,n) == True{} : Bool}) ->
  {1n+Word.to_nat(n,Cells.low_mask(n,depth)) == Bits.word_range(depth) : Nat}:
  match n depth:
    case 0n 0n: {==}
    case 1n++k 0n:
      Equal.cong(Nat,Nat,x => 1n+x,Word.to_nat(1n+k,Word.zero(1n+k)),0n,Bits.zero_word_value(1n+k))
    case 0n 1n+k:
      Empty.absurd({1n == Bits.word_range(1n+k) : Nat},A.false_true(fits))
    case 1n++k 1n++d:
      Equal.cong(Nat,Nat,Nat.double,1n+Word.to_nat(k,Cells.low_mask(k,d)),Bits.word_range(d),mask_value(k,d,fits))

def self_equal(+value: Nat) -> {Nat.is_eq(value,value) == True{} : Bool}:
  match value:
    case 0n: {==}
    case 1n+k: self_equal(k)

def native_value_injective(+left: U32,+right: U32,
  equal: {U32.to_nat(left) == U32.to_nat(right) : Nat}) -> {left == right : U32}:
  +x = U32.to_nat(left)
  +y = U32.to_nat(right)
  +cmp = Nat.cmp(x,y)
  Equality.column_sound(left,right,
    Equal.trans(Bool,U32.is_eq(left,right),Nat.is_eq(x,y),True{},
      Equal.cong(Cmp,Bool,Cmp.is_eq,U32.cmp(left,right),cmp,Addr.codec_array_u32_order_exact(left,right)),
      Equal.trans(Bool,Nat.is_eq(x,y),Nat.is_eq(x,x),True{},
        Equal.cong(Nat,Bool,n => Nat.is_eq(x,n),y,x,Equal.sym(Nat,x,y,equal)),self_equal(x))))

def Laws.codec_roof_merge_layout_width(depth,bins,fits):
  +shift = U32.shln(1,depth)
  +size = Addr.width(depth)
  +native : U32 = U32{AP.power(32n,depth)}
  +total = Bits.word_range(depth)
  Equal.trans(Nat,U32.to_nat(shift),U32.to_nat(size),total,
    Equal.cong(U32,Nat,U32.to_nat,shift,size,Equal.sym(U32,size,shift,AP.width_shifts(depth))),
    Equal.trans(Nat,U32.to_nat(size),U32.to_nat(native),total,
      Equal.cong(U32,Nat,U32.to_nat,size,native,AP.width_power(depth)),power_value(32n,depth,fits)))

def upper_last(+area: Nat, positive: {Nat.is_lt(0n,area) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.sub(area,1n),area) == True{} : Bool}:
  match area:
    case 0n: positive
    case 1n+k: A.le_right(Nat.sub(k,0n),Nat.sub(k,0n),k,A.sub_zero(k),A.le_refl(Nat.sub(k,0n)))

def area_positive(+depth: Nat,bins: Nat, fits: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  {Nat.is_lt(0n,U32.to_nat(U32.shln(1,depth))) == True{} : Bool}:
  +got = U32.to_nat(U32.shln(1,depth))
  +want = Bits.word_range(depth)
  Equal.trans(Bool,Nat.is_lt(0n,got),Nat.is_lt(0n,want),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),got,want,Laws.codec_roof_merge_layout_width(depth,bins,fits)),AP.positive_width(depth))

def Laws.codec_roof_merge_layout_mask(depth,bins,fits):
  +shift = U32.shln(1,depth)
  +area = U32.to_nat(shift)
  +last = Nat.sub(area,1n)
  +width = Bits.word_range(depth)
  +mask : U32 = U32{Cells.low_mask(32n,depth)}
  +written = U32.to_nat(mask)
  +base = A.le_step(depth,31n,fits)
  +span = Laws.codec_roof_merge_layout_width(depth,bins,fits)
  +words = mask_value(32n,depth,base)
  +native32 = Bits.word_range(32n)
  +max_ok = A.le_trans(1n+last,area,native32,
    upper_last(area,area_positive(depth,bins,fits)),A.le_left(width,area,native32,Equal.sym(Nat,area,width,span),AP.range_monotone(depth,32n,base)))
  +limit = Equal.trans(Nat,last,Nat.sub(1n+written,1n),written,
    Equal.cong(Nat,Nat,n => Nat.sub(n,1n),area,1n+written,Equal.trans(Nat,area,width,1n+written,span,Equal.sym(Nat,1n+written,width,words))),
    A.sub_zero(written))
  native_value_injective(U32.from_nat(last),mask,
    Equal.trans(Nat,U32.to_nat(U32.from_nat(last)),last,written,Bits.u32_from_nat_exact(last,max_ok),limit))


def mask_bounded(+depth: Nat,+word: Word(32n)) ->
  {Nat.is_lt(U32.to_nat(U32.and(U32{word},U32{Cells.low_mask(32n,depth)})),Bits.word_range(depth)) == True{} : Bool}:
  +native = Word.and(32n,word,Cells.low_mask(32n,depth))
  +view = AP.low(depth,32n,word)
  +limit = Bits.word_range(depth)
  Equal.trans(Bool,Nat.is_lt(Word.to_nat(32n,native),limit),Nat.is_lt(Word.to_nat(32n,view),limit),True{},
    Equal.cong(Word(32n),Bool,w => Nat.is_lt(Word.to_nat(32n,w),limit),native,view,AP.mask_exact(32n,depth,word)),
    AP.low_value_fits(depth,32n,word))

def after_mask_width(+depth: Nat,+bins: Nat,+word: Word(32n),
  mask: {Laws.mask(Merge.layout_limited(depth,bins)) == U32{Cells.low_mask(32n,depth)} : U32},
  fits: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  {Nat.is_lt(U32.to_nat(U32.and(U32{word},Laws.mask(Merge.layout_limited(depth,bins)))),Laws.slots(Merge.layout_limited(depth,bins))) == True{} : Bool}:
  +count = Laws.slots(Merge.layout_limited(depth,bins))
  +range = Bits.word_range(depth)
  +have = Laws.mask(Merge.layout_limited(depth,bins))
  +want : U32 = U32{Cells.low_mask(32n,depth)}
  +masked = U32.to_nat(U32.and(U32{word},want))
  Equal.trans(Bool,Nat.is_lt(U32.to_nat(U32.and(U32{word},have)),count),Nat.is_lt(masked,count),True{},
    Equal.cong(U32,Bool,m => Nat.is_lt(U32.to_nat(U32.and(U32{word},m)),count),have,want,mask),
    Equal.trans(Bool,Nat.is_lt(masked,count),Nat.is_lt(masked,range),True{},
      Equal.cong(Nat,Bool,n => Nat.is_lt(masked,n),count,range,Laws.codec_roof_merge_layout_width(depth,bins,fits)),mask_bounded(depth,word)))

def table_mask_bounded(+depth: Nat,+bins: Nat,+raw: U32, +fits: {Nat.is_le(depth,31n) == True{} : Bool}) ->
  {Nat.is_lt(U32.to_nat(U32.and(raw,Laws.mask(Merge.layout_limited(depth,bins)))),Laws.slots(Merge.layout_limited(depth,bins))) == True{} : Bool}:
  match raw:
    case U32{+word}: after_mask_width(depth,bins,word,Laws.codec_roof_merge_layout_mask(depth,bins,fits),fits)

def Laws.codec_roof_merge_seed_in_range(depth,bins,key,fits):
  table_mask_bounded(depth,bins,Merge.hash(key),fits)

def Laws.codec_roof_merge_next_in_range(depth,bins,at,fits):
  table_mask_bounded(depth,bins,U32.add(at,1),fits)
