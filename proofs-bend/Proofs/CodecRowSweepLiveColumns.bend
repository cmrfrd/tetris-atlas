import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumns.bend as ColumnProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidue.bend as NativeProof
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Laws

def take_partial(+seen: Nat,+bottom: Nat,+word: Word(seen)) ->
  {Columns.take(Nat.add(seen,1n+bottom),Columns.bits(seen,word)) ==
    Columns.Partial{seen,bottom,word,{==}} : Columns.Cut<Nat.add(seen,1n+bottom)>}:
  match seen word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+tail}:
      +size = Nat.add(k,1n+bottom)
      Equal.cong(Columns.Cut<size>,Columns.Cut<1n+size>,part => Columns.prepend(size,bit,part),
        Columns.take(size,Columns.bits(k,tail)),Columns.Partial{k,bottom,tail,{==}},take_partial(k,bottom,tail))

def current(columns: Charge.PackedColumns) -> U32:
  Charge.PackedColumns{_,_,bits} = columns
  bits

def observed_columns(+seen: Nat,+bottom: Nat,+suffix: Nat,+done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen),
  +common: U32,+occupied: U32) ->
  {Columns.observe(Nat.add(List.length(&2,Word(Nat.add(seen,1n+bottom)),done),1n+suffix),Nat.add(seen,1n+bottom),
    Laws.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper),common,occupied) ==
    Laws.with_current(Columns.masks(Nat.add(seen,1n+bottom),done,common,occupied),Charge.pack_prefix(seen,0,upper)) : Charge.PackedColumns}:
  match done:
    case Nil{}:
      +rows = Nat.add(seen,1n+bottom)
      +read = Columns.take(rows,Columns.bits(seen,upper))
      Equal.cong(Columns.Cut<rows>,Charge.PackedColumns,
        part => Columns.observe_cut(rows,part,common,occupied,more => mask => filled => Columns.observe(suffix,rows,more,mask,filled)),
        read,Columns.Partial{seen,bottom,upper,{==}},take_partial(seen,bottom,upper))
    case Con{+head,+tail}:
      +rows = Nat.add(seen,1n+bottom)
      +stored = Charge.pack_prefix(rows,0,head)
      +after = Laws.prefix_bits(rows,seen,tail,upper)
      +left = Nat.add(List.length(&2,Word(rows),tail),1n+suffix)
      +read = Columns.take(rows,List.append(&2,Bool,Columns.bits(rows,head),after))
      +closed = U32.and(common,stored)
      +filled = U32.or(occupied,stored)
      +expected = Laws.with_current(Columns.masks(rows,tail,closed,filled),Charge.pack_prefix(seen,0,upper))
      +remaining = Columns.observe(left,rows,after,closed,filled)
      Equal.trans(Charge.PackedColumns,Columns.observe_cut(rows,read,common,occupied,more => m => f => Columns.observe(left,rows,more,m,f)),
        remaining,expected,
        Equal.cong(Columns.Cut<rows>,Charge.PackedColumns,
          part => Columns.observe_cut(rows,part,common,occupied,more => m => f => Columns.observe(left,rows,more,m,f)),
          read,Columns.Complete{head,after},ColumnProof.take_complete(rows,head,after)),
        observed_columns(seen,bottom,suffix,tail,upper,closed,filled))

def geometry(+columns: Nat,+seen: Nat,+bottom: Nat,+playable: Nat,+holes: Nat,+bits: +List<Bool>) ->
  Columns.Seen(Columns.observe(columns,Nat.add(seen,1n+bottom),bits,Columns.seed(Nat.add(seen,1n+bottom)),0),
    Native.reached(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),holes},bits)):
  %Equal.sym(Nat,Nat.add(seen,1n+bottom),1n+Nat.add(seen,bottom),A.add_succ(seen,bottom)) :
    Columns.Seen(Columns.observe(columns,_,bits,Columns.seed(_),0),Native.reached(Catalog.CodecKey{Catalog.Dimensions{columns,playable},_,holes},bits))
  Columns.codec_residual_catalog_prefix_geometry(columns,Nat.add(seen,bottom),playable,holes,bits)

def seen_current(+expected: U32,+view: Charge.PackedColumns,+state: Residual.State,
  seen: Columns.Seen(view,state),exact: {current(view) == expected : U32}) ->
  Laws.Current(expected,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+packed,_,_}:
      Equal.trans(U32,packed,current(view),expected,
        Equal.cong(Charge.PackedColumns,U32,current,Charge.PackedColumns{common,occupied,packed},view,seen),exact)

def transport_columns(+actual: Charge.PackedColumns,+expected: Charge.PackedColumns,+state: Residual.State,
  seen: Columns.Seen(actual,state),same: {actual == expected : Charge.PackedColumns}) ->
  Columns.Seen(expected,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{common,occupied,packed,_,_}:
      Equal.trans(Charge.PackedColumns,Charge.PackedColumns{common,occupied,packed},actual,expected,seen,same)

def Laws.codec_row_sweep_live_column_masks(seen,bottom,suffix,playable,holes,done,upper):
  +rows = Nat.add(seen,1n+bottom)
  +columns = Nat.add(List.length(&2,Word(rows),done),1n+suffix)
  +bits = Laws.prefix_bits(rows,seen,done,upper)
  +key = Laws.key(rows,suffix,done,playable,holes)
  +common = Columns.seed(rows)
  +state = Native.reached(key,bits)
  +actual = Columns.observe(columns,rows,bits,common,0)
  +expected = Laws.with_current(Columns.masks(rows,done,common,0),Charge.pack_prefix(seen,0,upper))
  transport_columns(actual,expected,state,geometry(columns,seen,bottom,playable,holes,bits),
    observed_columns(seen,bottom,suffix,done,upper,common,0))

def supplied_current(columns: Charge.PackedColumns,+bits: U32) ->
  {current(Laws.with_current(columns,bits)) == bits : U32}:
  match columns:
    case Charge.PackedColumns{_,_,_}: {==}

def Laws.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,holes,done,upper):
  +rows = Nat.add(seen,1n+bottom)
  +key = Laws.key(rows,suffix,done,playable,holes)
  +bits = Laws.prefix_bits(rows,seen,done,upper)
  +complete = Columns.masks(rows,done,Columns.seed(rows),0)
  +packed = Charge.pack_prefix(seen,0,upper)
  seen_current(packed,Laws.with_current(complete,packed),Native.reached(key,bits),
    Laws.codec_row_sweep_live_column_masks(seen,bottom,suffix,playable,holes,done,upper),supplied_current(complete,packed))

def bits_width(+n: Nat,word: Word(n)) -> {List.length(&2,Bool,Columns.bits(n,word)) == n : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Bool,Columns.bits(k,tail)),k,bits_width(k,tail))

def append_width(+prefix: +List<Bool>,+suffix: +List<Bool>) ->
  {List.length(&2,Bool,List.append(&2,Bool,prefix,suffix)) == Nat.add(List.length(&2,Bool,prefix),List.length(&2,Bool,suffix)) : Nat}:
  match prefix:
    case Nil{}: {==}
    case Con{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Bool,List.append(&2,Bool,tail,suffix)),
        Nat.add(List.length(&2,Bool,tail),List.length(&2,Bool,suffix)),append_width(tail,suffix))

def Laws.codec_row_sweep_live_prefix_width(seen,bottom,suffix,done,upper):
  match done:
    case Nil{}:
      +rows = Nat.add(seen,1n+bottom)
      +area = Nat.mul(suffix,rows)
      +unread = Nat.add(1n+bottom,area)
      Equal.trans(Nat,Nat.add(List.length(&2,Bool,Columns.bits(seen,upper)),unread),Nat.add(seen,unread),Nat.add(rows,area),
        Equal.cong(Nat,Nat,n => Nat.add(n,unread),List.length(&2,Bool,Columns.bits(seen,upper)),seen,bits_width(seen,upper)),
        Equal.sym(Nat,Nat.add(rows,area),Nat.add(seen,unread),A.add_assoc(seen,1n+bottom,area)))
    case Con{+head,+tail}:
      +rows = Nat.add(seen,1n+bottom)
      +left = Columns.bits(rows,head)
      +past = Laws.prefix_bits(rows,seen,tail,upper)
      +unread = Nat.add(1n+bottom,Nat.mul(suffix,rows))
      +outer = List.length(&2,Bool,List.append(&2,Bool,left,past))
      +l = List.length(&2,Bool,left)
      +r = List.length(&2,Bool,past)
      +total = Nat.mul(Laws.columns(rows,suffix,tail),rows)
      Equal.trans(Nat,Nat.add(outer,unread),Nat.add(Nat.add(l,r),unread),Nat.add(rows,total),
        Equal.cong(Nat,Nat,n => Nat.add(n,unread),outer,Nat.add(l,r),append_width(left,past)),
        Equal.trans(Nat,Nat.add(Nat.add(l,r),unread),Nat.add(l,Nat.add(r,unread)),Nat.add(rows,total),A.add_assoc(l,r,unread),
          Equal.trans(Nat,Nat.add(l,Nat.add(r,unread)),Nat.add(rows,Nat.add(r,unread)),Nat.add(rows,total),
            Equal.cong(Nat,Nat,n => Nat.add(n,Nat.add(r,unread)),l,rows,bits_width(rows,head)),
            Equal.cong(Nat,Nat,n => Nat.add(rows,n),Nat.add(r,unread),total,
              Laws.codec_row_sweep_live_prefix_width(seen,bottom,suffix,tail,upper)))))
