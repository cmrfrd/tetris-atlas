import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecPrefix.bend as Join
import ./Arithmetic.bend as A
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumns.bend as ColumnProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidue.bend as NativeProof
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepPrefixResidue.bend as PrefixProof
import ./CodecRowSweepPrefixResidueLaws.bend as Prefix
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRoofBandStats.bend as Stats
import ./CodecRowSweepRestored.bend as RestoredProof
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecWide.bend as Div
import ./CodecRowSweepLiveResidueLaws.bend as Laws

def small_native(+r: Nat,fits: {Nat.is_le(r,3n) == True{} : Bool}) -> {U32.to_nat(U32.from_nat(r)) == r : Nat}:
  match r:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n+k: Empty.absurd({U32.to_nat(U32.from_nat(r)) == r : Nat},A.false_true(fits))

def small_quota(radix: Native.Radix) -> {Nat.is_le(Native.quota(radix),3n) == True{} : Bool}:
  match radix:
    case Native.Mod1{}: {==}
    case Native.Mod2{}: {==}
    case Native.Mod4{}: {==}

def natural_seen(+consumed: Nat,+radix: Native.Radix,+state: Residual.State,
  exact: Native.Seen(U32.from_nat(Nat.mod(consumed,1n+Native.quota(radix))),state)) ->
  Laws.NaturalResidue(consumed,Native.quota(radix),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{_,_,_,_,+residue}:
      +quota = Native.quota(radix)
      +wanted = Nat.mod(consumed,1n+quota)
      +fits = A.le_trans(wanted,quota,3n,Div.division_remainder_fits(quota,consumed),small_quota(radix))
      Equal.trans(Nat,U32.to_nat(residue),U32.to_nat(U32.from_nat(wanted)),wanted,
        Equal.cong(U32,Nat,U32.to_nat,residue,U32.from_nat(wanted),exact),small_native(wanted,fits))

def Laws.codec_row_sweep_live_natural_residue(key,bits):
  +consumed = Native.cells(Catalog.width(key),bits)
  +remainder = Native.catalog_remainder(key)
  +radix = Native.select(remainder)
  +base = {1n+Native.quota(radix) : Nat}
  +catalog = Catalog.cell_modulus(remainder)
  +state = Native.reached(key,bits)
  +exact = Equal.cong(Nat,U32,b => U32.from_nat(Nat.mod(consumed,b)),catalog,base,
    Equal.sym(Nat,base,catalog,NativeProof.catalog_modulus(remainder)))
  natural_seen(consumed,radix,state,
    (%exact : Native.Seen(_,state)
      Native.codec_residual_catalog_prefix_residue(key,bits)))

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

def gate_for_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+quota: Nat,+consumed: Nat,
  +upper: Word(seen),+lower: Word(1n+bottom),+rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom))),state: Residual.State,
  +inside: {Nat.is_le(Nat.add(seen,1n+bottom),32n) == True{} : Bool},
  known: Laws.NaturalResidue(consumed,quota,state),aligned: Laws.Current(Charge.pack_prefix(seen,0,upper),state)) ->
  Laws.Gate(Nat.add(seen,1n+bottom),1n+bottom,suffix,quota,
    Nat.add(consumed,Restored.unread(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)),lower,rest)),
    Restored.word(seen,1n+bottom,suffix,upper,lower,rest),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +open = {1n+bottom : Nat}
      +rows = Nat.add(seen,open)
      +unread = Restored.unread(open,Nat.mul(suffix,rows),lower,rest)
      +word = Restored.word(seen,open,suffix,upper,lower,rest)
      +mass = Residue.catalog_cells(rows,1n+suffix,word)
      +fixed = Charge.pack_prefix(seen,0,upper)
      +split = Equal.trans(Nat,mass,Nat.add(Cells.column_count(fixed),unread),Nat.add(Cells.column_count(current),unread),
        Restored.codec_row_sweep_restored_cell_split(seen,open,suffix,upper,lower,rest,inside),
        Equal.cong(U32,Nat,c => Nat.add(Cells.column_count(c),unread),fixed,current,Equal.sym(U32,current,fixed,aligned)))
      Prefix.codec_row_sweep_prefix_word_residue_gate(rows,suffix,quota,open,common,occupied,current,left,residue,consumed,unread,word,inside,known,split)


def count_prepend(+n: Nat,+w: Word(n),+left: Nat,+more: +List<Bool>) ->
  {Native.cells(Nat.add(n,left),List.append(&2,Bool,Columns.bits(n,w),more)) ==
    Nat.add(Cells.count(n,w),Native.cells(left,more)) : Nat}:
  match n w:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},+tail}: count_prepend(k,tail,left,more)
    case 1n++k WCon{True{},+tail}:
      Equal.cong(Nat,Nat,k => 1n+k,Native.cells(Nat.add(k,left),List.append(&2,Bool,Columns.bits(k,tail),more)),
        Nat.add(Cells.count(k,tail),Native.cells(left,more)),count_prepend(k,tail,left,more))

def empty_cells(n: Nat) -> {Native.cells(n,[]) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def single_prefix(+seen: Nat,+left: Nat,+upper: Word(seen)) ->
  {Native.cells(Nat.add(seen,left),Columns.bits(seen,upper)) == Cells.count(seen,upper) : Nat}:
  match seen upper:
    case 0n WNil{}: empty_cells(left)
    case 1n+k WCon{False{},+tail}: single_prefix(k,left,tail)
    case 1n++k WCon{True{},+tail}:
      Equal.cong(Nat,Nat,k => 1n+k,Native.cells(Nat.add(k,left),Columns.bits(k,tail)),Cells.count(k,tail),single_prefix(k,left,tail))

def joined_count(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+lower: Word(open),+rest: Word(Nat.mul(suffix,Nat.add(seen,open)))) ->
  {Cells.count(Nat.mul(1n+suffix,Nat.add(seen,open)),Restored.word(seen,open,suffix,upper,lower,rest)) ==
    Nat.add(Cells.count(seen,upper),Restored.unread(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest)) : Nat}:
  +rows = Nat.add(seen,open)
  +n = Nat.mul(suffix,rows)
  +col = Join.join(seen,open,upper,lower)
  +rest_count = Cells.count(n,rest)
  +a = Cells.count(seen,upper)
  +b = Cells.count(open,lower)
  +d = Cells.count(rows,col)
  Equal.trans(Nat,Cells.count(Nat.add(rows,n),Join.join(rows,n,col,rest)),Nat.add(d,rest_count),Nat.add(a,Nat.add(b,rest_count)),
    Stats.count_join(rows,n,col,rest),
    Equal.trans(Nat,Nat.add(d,rest_count),Nat.add(Nat.add(a,b),rest_count),Nat.add(a,Nat.add(b,rest_count)),
      Equal.cong(Nat,Nat,k => Nat.add(k,rest_count),d,Nat.add(a,b),Stats.count_join(seen,open,upper,lower)),A.add_assoc(a,b,rest_count)))

def consumed_and_unread(+seen: Nat,+open: Nat,+suffix: Nat,+done: +List<Word(Nat.add(seen,open))>,+upper: Word(seen),
  +lower: Word(open),+rest: Word(Nat.mul(suffix,Nat.add(seen,open)))) ->
  {Cells.count(Nat.mul(Laws.columns(Nat.add(seen,open),suffix,done),Nat.add(seen,open)),
    Laws.prepend_columns(Nat.add(seen,open),suffix,done,Restored.word(seen,open,suffix,upper,lower,rest))) ==
    Nat.add(Native.cells(Nat.mul(Laws.columns(Nat.add(seen,open),suffix,done),Nat.add(seen,open)),
      Laws.prefix_bits(Nat.add(seen,open),seen,done,upper)),Restored.unread(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest)) : Nat}:
  match done:
    case Nil{}:
      +rows = Nat.add(seen,open)
      +n = Nat.mul(suffix,rows)
      +left = Nat.add(open,n)
      +width = Nat.add(rows,n)
      +bits = Columns.bits(seen,upper)
      +consumed = Native.cells(width,bits)
      +top = Cells.count(seen,upper)
      +unread = Restored.unread(open,n,lower,rest)
      +matches = Equal.trans(Nat,consumed,Native.cells(Nat.add(seen,left),bits),top,
        Equal.cong(Nat,Nat,k => Native.cells(k,bits),width,Nat.add(seen,left),A.add_assoc(seen,open,n)),single_prefix(seen,left,upper))
      Equal.trans(Nat,Cells.count(width,Restored.word(seen,open,suffix,upper,lower,rest)),Nat.add(top,unread),Nat.add(consumed,unread),
        joined_count(seen,open,suffix,upper,lower,rest),
        Equal.cong(Nat,Nat,k => Nat.add(k,unread),top,consumed,Equal.sym(Nat,consumed,top,matches)))
    case Con{+head,+tail}:
      +rows = Nat.add(seen,open)
      +n = Nat.mul(suffix,rows)
      +width = Nat.mul(Laws.columns(rows,suffix,tail),rows)
      +unread = Restored.unread(open,n,lower,rest)
      +continuation = Restored.word(seen,open,suffix,upper,lower,rest)
      +word = Laws.prepend_columns(rows,suffix,tail,continuation)
      +head_cells = Cells.count(rows,head)
      +count = Cells.count(width,word)
      +more = Laws.prefix_bits(rows,seen,tail,upper)
      +prior = Native.cells(width,more)
      +actual = Native.cells(Nat.add(rows,width),List.append(&2,Bool,Columns.bits(rows,head),more))
      Equal.trans(Nat,Cells.count(Nat.add(rows,width),Join.join(rows,width,head,word)),Nat.add(head_cells,count),Nat.add(actual,unread),
        Stats.count_join(rows,width,head,word),
        Equal.trans(Nat,Nat.add(head_cells,count),Nat.add(head_cells,Nat.add(prior,unread)),Nat.add(actual,unread),
          Equal.cong(Nat,Nat,k => Nat.add(head_cells,k),count,Nat.add(prior,unread),consumed_and_unread(seen,open,suffix,tail,upper,lower,rest)),
          Equal.trans(Nat,Nat.add(head_cells,Nat.add(prior,unread)),Nat.add(Nat.add(head_cells,prior),unread),Nat.add(actual,unread),
            Equal.sym(Nat,Nat.add(Nat.add(head_cells,prior),unread),Nat.add(head_cells,Nat.add(prior,unread)),A.add_assoc(head_cells,prior,unread)),
            Equal.cong(Nat,Nat,k => Nat.add(k,unread),Nat.add(head_cells,prior),actual,
              Equal.sym(Nat,actual,Nat.add(head_cells,prior),count_prepend(rows,head,width,more))))))

def Laws.codec_row_sweep_live_complete_cell_split(seen,bottom,suffix,done,upper,lower,rest,bounded):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +width = Laws.columns(rows,suffix,done)
  +word = Laws.prepend_columns(rows,suffix,done,Restored.word(seen,open,suffix,upper,lower,rest))
  +consumed = Native.cells(Nat.mul(width,rows),Laws.prefix_bits(rows,seen,done,upper))
  +unread = Restored.unread(open,Nat.mul(suffix,rows),lower,rest)
  Equal.trans(Nat,Residue.catalog_cells(rows,width,word),Cells.count(Nat.mul(width,rows),word),Nat.add(consumed,unread),
    Restored.codec_row_sweep_catalog_word_population(rows,width,word,bounded),consumed_and_unread(seen,open,suffix,done,upper,lower,rest))

def Laws.codec_row_sweep_live_restored_residue(seen,bottom,suffix,playable,holes,done,upper,lower,rest,inside):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +key = Laws.key(rows,suffix,done,playable,holes)
  +quota = Laws.quota(key)
  +bits = Laws.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(key,bits)
  +consumed = Native.cells(Catalog.width(key),bits)
  +unread = Restored.unread(open,Nat.mul(suffix,rows),lower,rest)
  +word = Restored.word(seen,open,suffix,upper,lower,rest)
  +total = Residue.catalog_cells(rows,Laws.columns(rows,suffix,done),Laws.prepend_columns(rows,suffix,done,word))
  %Equal.sym(Nat,total,Nat.add(consumed,unread),Laws.codec_row_sweep_live_complete_cell_split(seen,bottom,suffix,done,upper,lower,rest,inside)) :
    Laws.Gate(rows,open,suffix,quota,_,word,state)
  gate_for_state(seen,bottom,suffix,quota,consumed,upper,lower,rest,state,inside,
    Laws.codec_row_sweep_live_natural_residue(key,bits),Laws.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,holes,done,upper))
