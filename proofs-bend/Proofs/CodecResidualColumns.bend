import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecRoofWordRoute.bend as Route
import ./CodecPrefixCharge.bend as PrefixProof
import ./CodecPrefixChargeLaws.bend as Prefix

import ./CodecResidualColumnsLaws.bend as Laws

def after_bit(close: Bool,bit: Bool,columns: Prefix.PackedColumns) -> Prefix.PackedColumns:
  Prefix.PackedColumns{common,occupied,current} = columns
  Laws.finish(close,common,occupied,Residual.append_cell(bit,current))

def payable_shape(paid: Maybe<&2,Nat>,close: Bool,+bit: Bool,+common: U32,+occupied: U32,+current: U32) ->
  Laws.Reading(after_bit(close,bit,Prefix.PackedColumns{common,occupied,current}),
    Prefix.after_column(close,common,occupied,Residual.append_cell(bit,current),paid)):
  match paid close:
    case None{} False{}: Unit{}
    case None{} True{}: Unit{}
    case Some{_} False{}: {==}
    case Some{_} True{}: {==}

def restore(+expected: Prefix.PackedColumns,+before: Maybe<&2,Prefix.PackedColumns>,+after: Maybe<&2,Prefix.PackedColumns>,
  same: {before == after : Maybe<&2,Prefix.PackedColumns>},known: Laws.Reading(expected,before)) -> Laws.Reading(expected,after):
  %same : Laws.Reading(expected,_)
  known

def initial_match(+close: Bool,+bit: Bool,+actual: Prefix.PackedColumns,+expected: Prefix.PackedColumns,+done: Residual.State,
  equivalent: {actual == expected : Prefix.PackedColumns},known: Laws.Seen(after_bit(close,bit,actual),done)) ->
  Laws.Seen(after_bit(close,bit,expected),done):
  %equivalent : Laws.Seen(after_bit(close,bit,_),done)
  known

def step_live(+rows: Nat,+modulus: U32,+remaining: Nat,+bit: Bool,+common: U32,+occupied: U32,+current: U32,+budget: U32,+residue: U32) ->
  Laws.Seen(after_bit(Residual.closes_column(rows,remaining),bit,Prefix.PackedColumns{common,occupied,current}),
    Residual.step(Residual.Rules{rows,modulus},remaining,Residual.Live{common,occupied,current,budget,residue},bit)):
  +state : Residual.State = Residual.Live{common,occupied,current,budget,residue}
  +next = Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)
  +close = Residual.closes_column(rows,remaining)
  +paid = Prefix.pay(Prefix.debit(U32.is_ne(current,0),bit),U32.to_nat(budget))
  +model = Prefix.after_column(close,common,occupied,Residual.append_cell(bit,current),paid)
  +read = Prefix.packed_reading(next)
  restore(after_bit(close,bit,Prefix.PackedColumns{common,occupied,current}),model,read,
    Equal.sym(Maybe<&2,Prefix.PackedColumns>,read,model,
      Prefix.codec_residual_step_columns_exact(rows,modulus,remaining,common,occupied,current,budget,residue,bit)),
    payable_shape(paid,close,bit,common,occupied,current))

def step_shape(+rows: Nat,+modulus: U32,+remaining: Nat,+bit: Bool,+expected: Prefix.PackedColumns,+state: Residual.State,
  known: Laws.Seen(expected,state)) ->
  Laws.Seen(after_bit(Residual.closes_column(rows,remaining),bit,expected),Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+budget,+residue}:
      +actual : Prefix.PackedColumns = Prefix.PackedColumns{common,occupied,current}
      +next = Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)
      initial_match(Residual.closes_column(rows,remaining),bit,actual,expected,next,known,
        step_live(rows,modulus,remaining,bit,common,occupied,current,budget,residue))

def fold(+n: Nat,+rows: Nat,+suffix: Nat,+columns: Prefix.PackedColumns,word: Word(n)) -> Prefix.PackedColumns:
  match n word:
    case 0n WNil{}: columns
    case 1n++k WCon{bit,tail}:
      fold(k,rows,suffix,after_bit(Residual.closes_column(rows,Nat.add(k,suffix)),bit,columns),tail)

def restrict_shape(+n: Nat,+rows: Nat,+modulus: U32,+suffix: Nat,+word: Word(n),+columns: Prefix.PackedColumns,
  +state: Residual.State,seen: Laws.Seen(columns,state)) ->
  Laws.Seen(fold(n,rows,suffix,columns,word),
    Laws.fields(Dense.restrict(Nat.add(n,suffix),Sweep.Cursor{Residual.Rules{rows,modulus},state},Laws.bits(n,word)))):
  match n word:
    case 0n WNil{}:
      +initial : Sweep.Cursor = Sweep.Cursor{Residual.Rules{rows,modulus},state}
      %Equal.sym(Sweep.Cursor,Dense.restrict(suffix,initial,[]),initial,Route.restrict_empty(suffix,initial)) : Laws.Seen(columns,Laws.fields(_))
      seen
    case 1n++k WCon{+bit,+tail}:
      +remaining = Nat.add(k,suffix)
      +clock = Residual.closes_column(rows,remaining)
      +next = Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)
      restrict_shape(k,rows,modulus,suffix,tail,after_bit(clock,bit,columns),next,
        step_shape(rows,modulus,remaining,bit,columns,state,seen))

def closes_exact(+quota: Nat,+suffix: Nat,+unread: Nat,
  fits: {Nat.is_le(unread,quota) == True{} : Bool}) ->
  {Residual.closes_column(1n+quota,Nat.add(unread,Nat.mul(suffix,1n+quota))) == Nat.is_eq(unread,0n) : Bool}:
  +width = Nat.mul(suffix,1n+quota)
  +rows : Nat = 1n+quota
  +first = Nat.add(unread,width)
  +second = Nat.add(width,unread)
  Equal.trans(Bool,Residual.closes_column(rows,first),Residual.closes_column(rows,second),Nat.is_eq(unread,0n),
    Equal.cong(Nat,Bool,offset => Residual.closes_column(rows,offset),first,second,A.add_comm(unread,width)),
    Prefix.codec_residual_closes_column_exact(quota,suffix,unread,fits))

def portion_tail(+quota: Nat,+suffix: Nat,+unread: Nat,+steps: Nat,
  fits: {Nat.is_le(Nat.add(steps,unread),quota) == True{} : Bool}) ->
  {Residual.closes_column(1n+quota,Nat.add(steps,Nat.add(unread,Nat.mul(suffix,1n+quota)))) ==
    Nat.is_eq(Nat.add(steps,unread),0n) : Bool}:
  +rows : Nat = 1n+quota
  +width = Nat.mul(suffix,rows)
  +here = Nat.add(steps,Nat.add(unread,width))
  +there = Nat.add(Nat.add(steps,unread),width)
  Equal.trans(Bool,Residual.closes_column(rows,here),Residual.closes_column(rows,there),Nat.is_eq(Nat.add(steps,unread),0n),
    Equal.cong(Nat,Bool,len => Residual.closes_column(rows,len),here,there,
      Equal.sym(Nat,there,here,A.add_assoc(steps,unread,width))),
    closes_exact(quota,suffix,Nat.add(steps,unread),fits))

def fold_portion(+n: Nat,+quota: Nat,+suffix: Nat,+unread: Nat,+columns: Prefix.PackedColumns,+word: Word(n),
  +fits: {Nat.is_le(Nat.add(n,unread),1n+quota) == True{} : Bool}) ->
  {fold(n,1n+quota,Nat.add(unread,Nat.mul(suffix,1n+quota)),columns,word) == Laws.column_portion(n,unread,columns,word) : Prefix.PackedColumns}:
  match n columns word:
    case 0n _ WNil{}: {==}
    case 1n Prefix.PackedColumns{+common,+occupied,+current} WCon{+bit,WNil{}}:
      +rows : Nat = 1n+quota
      +width = Nat.add(unread,Nat.mul(suffix,rows))
      Equal.cong(Bool,Prefix.PackedColumns,closed => after_bit(closed,bit,columns),
        Residual.closes_column(rows,width),Nat.is_eq(unread,0n),closes_exact(quota,suffix,unread,fits))
    case 2n+k Prefix.PackedColumns{+common,+occupied,+current} WCon{+bit,+tail}:
      +rows : Nat = 1n+quota
      +width = Nat.add(unread,Nat.mul(suffix,rows))
      +closed = Residual.closes_column(rows,Nat.add(1n+k,width))
      +staged : Prefix.PackedColumns = Prefix.PackedColumns{common,occupied,Residual.append_cell(bit,current)}
      +end = Laws.column_portion(n,unread,columns,word)
      +before = fold(1n+k,rows,width,after_bit(closed,bit,columns),tail)
      +after = fold(1n+k,rows,width,staged,tail)
      Equal.trans(Prefix.PackedColumns,before,after,end,
        Equal.cong(Bool,Prefix.PackedColumns,closing => fold(1n+k,rows,width,after_bit(closing,bit,columns),tail),
          closed,False{},portion_tail(quota,suffix,unread,1n+k,fits)),
        fold_portion(1n+k,quota,suffix,unread,staged,tail,A.le_step(Nat.add(1n+k,unread),quota,fits)))

def Laws.codec_residual_column_portion(n,quota,modulus,suffix,unread,word,columns,state,fits,seen):
  +rows : Nat = 1n+quota
  +width = Nat.add(unread,Nat.mul(suffix,rows))
  +observed = Laws.fields(Dense.restrict(Nat.add(n,width),Sweep.Cursor{Residual.Rules{rows,modulus},state},Laws.bits(n,word)))
  %fold_portion(n,quota,suffix,unread,columns,word,fits) : Laws.Seen(_,observed)
  restrict_shape(n,rows,modulus,width,word,columns,state,seen)


def before_tail(+size: Nat,+remaining: Nat,+word: Word(size),+rules: Residual.Rules,+state: Residual.State,+tail: +List<Bool>) ->
  {Dense.restrict(Nat.add(size,remaining),Sweep.Cursor{rules,state},List.append(&2,Bool,Laws.bits(size,word),tail)) ==
    Dense.restrict(remaining,Sweep.Cursor{rules,Laws.fields(Dense.restrict(Nat.add(size,remaining),Sweep.Cursor{rules,state},Laws.bits(size,word)))},tail)
    : Sweep.Cursor}:
  match size word:
    case 0n WNil{}:
      +initial : Sweep.Cursor = Sweep.Cursor{rules,state}
      Equal.cong(Sweep.Cursor,Sweep.Cursor,c => Dense.restrict(remaining,Sweep.Cursor{rules,Laws.fields(c)},tail),
        initial,Dense.restrict(remaining,initial,[]),
        Equal.sym(Sweep.Cursor,Dense.restrict(remaining,initial,[]),initial,Route.restrict_empty(remaining,initial)))
    case 1n++k WCon{+bit,+rest}:
      before_tail(k,remaining,rest,rules,Residual.step(rules,Nat.add(k,remaining),state,bit),tail)

def fits(+height: Nat) -> {Nat.is_le(Nat.add(height,0n),height) == True{} : Bool}:
  A.le_left(height,Nat.add(height,0n),height,Equal.sym(Nat,Nat.add(height,0n),height,A.add_zero(height)),A.le_refl(height))

def Laws.codec_residual_whole_columns(quota,words,left,modulus,state,common,occupied,seen):
  match words:
    case Nil{}:
      +height : Nat = 1n+quota
      +remaining = Nat.mul(left,height)
      +initial : Sweep.Cursor = Sweep.Cursor{Residual.Rules{height,modulus},state}
      %Equal.sym(Sweep.Cursor,Dense.restrict(remaining,initial,[]),initial,Route.restrict_empty(remaining,initial)) :
        Laws.Seen(Prefix.PackedColumns{common,occupied,0},Laws.fields(_))
      seen
    case Con{+word,+tail}:
      +height : Nat = 1n+quota
      +later = Nat.add(List.length(&2,Word(height),tail),left)
      +remaining = Nat.mul(later,height)
      +rules : Residual.Rules = Residual.Rules{height,modulus}
      +initial : Sweep.Cursor = Sweep.Cursor{rules,state}
      +portion = Dense.restrict(Nat.add(height,remaining),initial,Laws.bits(height,word))
      +after = Laws.fields(portion)
      +left_bits = Laws.flatten(height,tail)
      +packed = Prefix.pack_prefix(height,0,word)
      +top = U32.and(common,packed)
      +filled = U32.or(occupied,packed)
      +out = Dense.restrict(Nat.add(height,remaining),initial,List.append(&2,Bool,Laws.bits(height,word),left_bits))
      +split = Dense.restrict(remaining,Sweep.Cursor{rules,after},left_bits)
      %Equal.sym(Sweep.Cursor,out,split,before_tail(height,remaining,word,rules,state,left_bits)) :
        Laws.Seen(Laws.masks(height,tail,top,filled),Laws.fields(_))
      Laws.codec_residual_whole_columns(quota,tail,left,modulus,after,top,filled,
        Laws.codec_residual_column_portion(height,quota,modulus,later,0n,word,Prefix.PackedColumns{common,occupied,0},state,fits(height),seen))

def restore_prepend(+n: Nat,+bit: Bool,+cut: Laws.Cut<n>) ->
  {Laws.restore(1n+n,Laws.prepend(n,bit,cut)) == Con{bit,Laws.restore(n,cut)} : +List<Bool>}:
  match cut:
    case Laws.Complete{_,_}: {==}
    case Laws.Partial{_,_,_,_}: {==}

def restore_take(+n: Nat,+bits: +List<Bool>) -> {Laws.restore(n,Laws.take(n,bits)) == bits : +List<Bool>}:
  match n bits:
    case 0n _: {==}
    case 1n+k Nil{}: {==}
    case 1n+k Con{+bit,+rest}:
      Equal.trans(+List<Bool>,Laws.restore(1n+k,Laws.take(1n+k,bits)),Con{bit,Laws.restore(k,Laws.take(k,rest))},bits,
        restore_prepend(k,bit,Laws.take(k,rest)),
        Equal.cong(+List<Bool>,+List<Bool>,tail => Con{bit,tail},Laws.restore(k,Laws.take(k,rest)),rest,restore_take(k,rest)))

def remaining(+columns: Nat,+quota: Nat) -> Nat:
  Nat.mul(columns,1n+quota)

def cursor(+quota: Nat,modulus: U32,state: Residual.State) -> Sweep.Cursor:
  Sweep.Cursor{Residual.Rules{1n+quota,modulus},state}

def PrefixShape(+columns: Nat,+quota: Nat,+modulus: U32) -> Type:
  @+bits: +List<Bool> -> @+state: Residual.State -> @+common: U32 -> @+occupied: U32 ->
    Laws.Seen(Prefix.PackedColumns{common,occupied,0},state) ->
    Laws.Seen(Laws.observe(columns,1n+quota,bits,common,occupied),
      Laws.fields(Dense.restrict(remaining(columns,quota),cursor(quota,modulus,state),bits)))

def partial_extent(+read: Nat,+unread: Nat,+height: Nat,+rest: Nat,
  span: {Nat.add(read,unread) == height : Nat}) ->
  {Nat.add(read,Nat.add(unread,rest)) == Nat.add(height,rest) : Nat}:
  +shifted = Nat.add(Nat.add(read,unread),rest)
  +sliced = Nat.add(read,Nat.add(unread,rest))
  Equal.trans(Nat,sliced,shifted,Nat.add(height,rest),
    Equal.sym(Nat,shifted,sliced,A.add_assoc(read,unread,rest)),
    Equal.cong(Nat,Nat,n => Nat.add(n,rest),Nat.add(read,unread),height,span))

def slice_fits(+read: Nat,+unread: Nat,+height: Nat,span: {Nat.add(read,unread) == height : Nat}) ->
  {Nat.is_le(Nat.add(read,unread),height) == True{} : Bool}:
  A.le_left(height,Nat.add(read,unread),height,Equal.sym(Nat,Nat.add(read,unread),height,span),A.le_refl(height))

def partial_mask(+read: Nat,+open: Nat,+word: Word(read),+common: U32,+occupied: U32) ->
  {Laws.column_portion(read,1n+open,Prefix.PackedColumns{common,occupied,0},word) ==
    Prefix.PackedColumns{common,occupied,Prefix.pack_prefix(read,0,word)} : Prefix.PackedColumns}:
  match read word:
    case 0n WNil{}: {==}
    case 1n+k WCon{_,_}: {==}

def observe_from_cut(+left: Nat,+quota: Nat,+modulus: U32,+state: Residual.State,+common: U32,+occupied: U32,
  +cut: Laws.Cut<1n+quota>,seen: Laws.Seen(Prefix.PackedColumns{common,occupied,0},state),
  previous: PrefixShape(left,quota,modulus)) ->
  Laws.Seen(Laws.observe_cut(1n+quota,cut,common,occupied,more => mask => filled => Laws.observe(left,1n+quota,more,mask,filled)),
    Laws.fields(Dense.restrict(remaining(1n+left,quota),cursor(quota,modulus,state),Laws.restore(1n+quota,cut)))):
  match cut:
    case Laws.Complete{+head,+tail}:
      +height = {1n+quota : Nat}
      +rules : Residual.Rules = Residual.Rules{height,modulus}
      +start = cursor(quota,modulus,state)
      +rest = remaining(left,quota)
      +first = Laws.fields(Dense.restrict(Nat.add(height,rest),start,Laws.bits(height,head)))
      +packed = Prefix.pack_prefix(height,0,head)
      +mask = U32.and(common,packed)
      +filled = U32.or(occupied,packed)
      +together = Dense.restrict(Nat.add(height,rest),start,List.append(&2,Bool,Laws.bits(height,head),tail))
      +separate = Dense.restrict(rest,cursor(quota,modulus,first),tail)
      %Equal.sym(Sweep.Cursor,together,separate,before_tail(height,rest,head,rules,state,tail)) :
        Laws.Seen(Laws.observe(left,height,tail,mask,filled),Laws.fields(_))
      previous(tail,first,mask,filled,
        Laws.codec_residual_column_portion(height,quota,modulus,left,0n,head,
          Prefix.PackedColumns{common,occupied,0},state,fits(height),seen))
    case Laws.Partial{+read,+open,+word,+span}:
      +height = {1n+quota : Nat}
      +rest = remaining(left,quota)
      +start = cursor(quota,modulus,state)
      +sliced = Nat.add(read,Nat.add(1n+open,rest))
      +expected : Prefix.PackedColumns = Prefix.PackedColumns{common,occupied,Prefix.pack_prefix(read,0,word)}
      %partial_extent(read,1n+open,height,rest,span) :
        Laws.Seen(expected,Laws.fields(Dense.restrict(_,start,Laws.bits(read,word))))
      %partial_mask(read,open,word,common,occupied) :
        Laws.Seen(_,Laws.fields(Dense.restrict(sliced,start,Laws.bits(read,word))))
      Laws.codec_residual_column_portion(read,quota,modulus,left,1n+open,word,
        Prefix.PackedColumns{common,occupied,0},state,slice_fits(read,1n+open,height,span),seen)

def native_prefix(+columns: Nat,+quota: Nat,+modulus: U32,+bits: +List<Bool>,+state: Residual.State,
  +common: U32,+occupied: U32,seen: Laws.Seen(Prefix.PackedColumns{common,occupied,0},state)) ->
  Laws.Seen(Laws.observe(columns,1n+quota,bits,common,occupied),
    Laws.fields(Dense.restrict(remaining(columns,quota),cursor(quota,modulus,state),bits))):
  match columns:
    case 0n: seen
    case 1n+left:
      +height = {1n+quota : Nat}
      +cut = Laws.take(height,bits)
      %restore_take(height,bits) : Laws.Seen(Laws.observe(1n+left,height,bits,common,occupied),
        Laws.fields(Dense.restrict(remaining(1n+left,quota),cursor(quota,modulus,state),_)))
      observe_from_cut(left,quota,modulus,state,common,occupied,cut,seen,
        +more => +next => +mask => +filled => evidence => native_prefix(left,quota,modulus,more,next,mask,filled,evidence))

def Laws.codec_residual_catalog_prefix_geometry(columns,quota,playable,holes,prefix):
  +height = {1n+quota : Nat}
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},height,holes}
  +modulus = U32.from_nat(Catalog.cell_modulus(Nat.mod(columns,4n)))
  native_prefix(columns,quota,modulus,prefix,Residual.initial(key),Laws.seed(height),0,{==})

def masked_append(bit: Bool,+stored: Nat,+before: +List<Bool>) ->
  {Catalog.mask(1n+stored,Con{bit,before}) == Residual.append_cell(bit,Catalog.mask(stored,before)) : U32}:
  match bit:
    case False{}: {==}
    case True{}:
      +shifted = U32.shln(Catalog.mask(stored,before),1n)
      Equal.sym(U32,U32.or(shifted,1),U32.or(1,shifted),PrefixProof.or_one_comm(shifted))

def Laws.codec_residual_catalog_word_mask(n,stored,before,word):
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{+bit,+tail}:
      +prior = Catalog.mask(stored,before)
      +more : +List<Bool> = Con{bit,before}
      +packed = Catalog.mask(1n+stored,more)
      +next = Residual.append_cell(bit,prior)
      +bits = Codec.collect(k,more,tail)
      %A.add_succ(k,stored) : {Catalog.mask(_,bits) == Prefix.pack_prefix(k,next,tail) : U32}
      Equal.trans(U32,Catalog.mask(Nat.add(k,1n+stored),bits),Prefix.pack_prefix(k,packed,tail),Prefix.pack_prefix(k,next,tail),
        Laws.codec_residual_catalog_word_mask(k,1n+stored,more,tail),
        Equal.cong(U32,U32,value => Prefix.pack_prefix(k,value,tail),packed,next,masked_append(bit,stored,before)))

def take_complete(+n: Nat,+word: Word(n),+after: +List<Bool>) ->
  {Laws.take(n,List.append(&2,Bool,Laws.bits(n,word),after)) == Laws.Complete{word,after} : Laws.Cut<n>}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{+bit,+tail}:
      Equal.cong(Laws.Cut<k>,Laws.Cut<1n+k>,cut => Laws.prepend(k,bit,cut),
        Laws.take(k,List.append(&2,Bool,Laws.bits(k,tail),after)),Laws.Complete{tail,after},
        take_complete(k,tail,after))

def Laws.codec_residual_flattened_masks(height,words,common,occupied):
  match words:
    case Nil{}: {==}
    case Con{+word,+tail}:
      +later = Laws.flatten(height,tail)
      +packed = Prefix.pack_prefix(height,0,word)
      +rest = List.length(&2,Word(height),tail)
      %Equal.sym(Laws.Cut<height>,Laws.take(height,List.append(&2,Bool,Laws.bits(height,word),later)),
        Laws.Complete{word,later},take_complete(height,word,later)) :
        {Laws.observe_cut(height,_,common,occupied,more => mask => filled => Laws.observe(rest,height,more,mask,filled)) ==
          Laws.masks(height,words,common,occupied) : Prefix.PackedColumns}
      Laws.codec_residual_flattened_masks(height,tail,U32.and(common,packed),U32.or(occupied,packed))
