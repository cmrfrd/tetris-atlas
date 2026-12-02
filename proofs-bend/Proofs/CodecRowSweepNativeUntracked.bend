import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecHoleBound.bend as BoundProof
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixCharge.bend as ChargeProof
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualCatalog.bend as LayoutProof
import ./CodecResidualCatalogLaws.bend as Layout
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWord.bend as WordProof
import ./CodecRowSweepLiveBudgetLaws.bend as Budget
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidue.bend as ResidueProof
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepNativeCall.bend as CallProof
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeUntrackedLaws.bend as Laws
import ./CodecRowSweepRestored.bend as RestoredProof
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepWholeBudget.bend as Whole
import ./CodecRowSweepWholeBudgetLaws.bend as Holes

def pack_join(+seen: Nat,+open: Nat,+start: U32,+upper: Word(seen),+lower: Word(open)) ->
  {Charge.pack_prefix(Nat.add(seen,open),start,Prefix.join(seen,open,upper,lower)) ==
    Charge.pack_prefix(open,Charge.pack_prefix(seen,start,upper),lower) : U32}:
  match seen upper:
    case 0n WNil{}: {==}
    case 1n++s WCon{bit,head}: pack_join(s,open,Residual.append_cell(bit,start),head,lower)

def charge_restored(+seen: Nat,+open: Nat,+upper: Word(seen),+lower: Word(open),
  fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  {Bound.packed_holes(Charge.pack_prefix(Nat.add(seen,open),0,Prefix.join(seen,open,upper,lower))) ==
    Nat.add(Charge.prefix_debit(open,U32.is_ne(Charge.pack_prefix(seen,0,upper),0),lower),
      Bound.packed_holes(Charge.pack_prefix(seen,0,upper))) : Nat}:
  +current = Charge.pack_prefix(seen,0,upper)
  +mask = Catalog.mask(seen,Codec.collect(seen,[],upper))
  +height = Game.height(current)
  +rows = Nat.add(seen,open)
  +packed = Charge.pack_prefix(rows,0,Prefix.join(seen,open,upper,lower))
  +restored = Charge.pack_prefix(open,current,lower)
  +height_ok = A.le_left(Game.height(mask),height,seen,
    Equal.cong(U32,Nat,w => Game.height(w),mask,current,LayoutProof.mask_front(seen,[],upper)),
    Bound.codec_catalog_mask_height(seen,Codec.collect(seen,[],upper)))
  Equal.trans(Nat,Bound.packed_holes(packed),Bound.packed_holes(restored),
    Nat.add(Charge.prefix_debit(open,U32.is_ne(current,0),lower),Bound.packed_holes(current)),
    Equal.cong(U32,Nat,w => Bound.packed_holes(w),packed,restored,pack_join(seen,open,0,upper,lower)),
    Charge.codec_residual_prefix_charge_history(open,current,lower,
      A.le_trans(Nat.add(height,open),rows,32n,A.add_right(height,seen,open,height_ok),fits)))

def split_holes(+rows: Nat,+suffix: Nat,+first: Word(rows),+rest: Word(Nat.mul(suffix,rows)),
  +fits: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Holes.word_holes(rows,1n+suffix,Prefix.join(rows,Nat.mul(suffix,rows),first,rest)) ==
    Nat.add(Bound.packed_holes(Charge.pack_prefix(rows,0,first)),Holes.word_holes(rows,suffix,rest)) : Nat}:
  +cells = Nat.mul(suffix,rows)
  +joined = Prefix.join(rows,cells,first,rest)
  +words = Layout.layout(rows,suffix,rest)
  +seed = Catalog.measure([])
  +next = Layout.add_word(rows,first,seed)
  +partial = Bound.packed_holes(Charge.pack_prefix(rows,0,first))
  +tail = Holes.word_holes(rows,suffix,rest)
  +charged = Budget.closed_holes(rows,words)
  +cut = Cut.cut_word(rows,cells,joined)
  +split : Cut.Cut<rows,cells> = Cut.Cut{first,rest}
  +before = Bound.charged(Layout.summarize(rows,LayoutProof.layout_after(rows,suffix,cut),seed))
  +after = Bound.charged(Layout.summarize(rows,words,next))
  +total = Nat.add(partial,tail)
  +rest_exact = Equal.trans(Nat,tail,Bound.charged(Layout.summarize(rows,words,seed)),charged,
    Whole.measure_word(rows,suffix,rest),Whole.summarize_holes(rows,words,seed,fits))
  Equal.trans(Nat,Holes.word_holes(rows,1n+suffix,joined),before,total,Whole.measure_word(rows,1n+suffix,joined),
    Equal.trans(Nat,before,after,total,
      Equal.cong(Cut.Cut<rows,cells>,Nat,c => Bound.charged(Layout.summarize(rows,LayoutProof.layout_after(rows,suffix,c),seed)),
        cut,split,WordProof.cut_join(rows,cells,first,rest)),
      Equal.trans(Nat,after,Nat.add(Bound.charged(next),charged),total,
        Whole.summarize_holes(rows,words,next,fits),
        Equal.trans(Nat,Nat.add(Bound.charged(next),charged),Nat.add(partial,charged),total,
          Equal.cong(Nat,Nat,x => Nat.add(x,charged),Bound.charged(next),partial,
            BoundProof.add_column_holes(Charge.pack_prefix(rows,0,first),seed)),
          Equal.cong(Nat,Nat,Nat.add(partial),charged,tail,Equal.sym(Nat,tail,charged,rest_exact))))))

def covers_pending(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+lower: Word(open),
  +rest: Word(Nat.mul(suffix,Nat.add(seen,open))),+left: Nat,+fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool},
  disabled: {Sweep.tracks_pending_holes(Nat.add(seen,open),suffix,open,U32.is_ne(Charge.pack_prefix(seen,0,upper),0),left) == False{} : Bool}) ->
  {Nat.is_le(Holes.word_holes(Nat.add(seen,open),1n+suffix,Restored.word(seen,open,suffix,upper,lower,rest)),
    Nat.add(left,Bound.packed_holes(Charge.pack_prefix(seen,0,upper)))) == True{} : Bool}:
  +rows = Nat.add(seen,open)
  +current = Charge.pack_prefix(seen,0,upper)
  +old = Bound.packed_holes(current)
  +first = Prefix.join(seen,open,upper,lower)
  +holes = Holes.word_holes(rows,1n+suffix,Restored.word(seen,open,suffix,upper,lower,rest))
  +first_holes = Bound.packed_holes(Charge.pack_prefix(rows,0,first))
  +other = Holes.word_holes(rows,suffix,rest)
  +added = Charge.prefix_debit(open,U32.is_ne(current,0),lower)
  +total = Nat.add(Nat.add(added,other),old)
  +available = Nat.add(left,old)
  +before = Nat.add(Nat.add(added,old),other)
  +reordered = Equal.trans(Nat,before,Nat.add(added,Nat.add(old,other)),total,A.add_assoc(added,old,other),
    Equal.trans(Nat,Nat.add(added,Nat.add(old,other)),Nat.add(added,Nat.add(other,old)),total,
      Equal.cong(Nat,Nat,Nat.add(added),Nat.add(old,other),Nat.add(other,old),A.add_comm(old,other)),
      Equal.sym(Nat,total,Nat.add(added,Nat.add(other,old)),A.add_assoc(added,other,old))))
  +exact = Equal.trans(Nat,holes,Nat.add(first_holes,other),total,split_holes(rows,suffix,first,rest,fits),
    Equal.trans(Nat,Nat.add(first_holes,other),before,total,
      Equal.cong(Nat,Nat,h => Nat.add(h,other),first_holes,Nat.add(added,old),charge_restored(seen,open,upper,lower,fits)),reordered))
  A.le_left(total,holes,available,Equal.sym(Nat,holes,total,exact),
    A.add_right(Nat.add(added,other),left,old,
      Charge.codec_sweep_pending_completion_budget(rows,suffix,open,U32.is_ne(current,0),left,lower,
        Codec.collect(Nat.mul(suffix,rows),[],rest),disabled)))

def with_disabled(-T: Type,+a: Bool,+b: Bool,disabled: {Bool.and(a,b) == False{} : Bool},
  saturated: {a == False{} : Bool} -> T,pending: {b == False{} : Bool} -> T) -> T:
  match a:
    case False{}: saturated({==})
    case True{}: pending(disabled)

def at_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),+lower: Word(1n+bottom),
  +rest: Word(Nat.mul(suffix,Nat.add(seen,1n+bottom))),+state: Residual.State,
  +observed: Live.Current(Charge.pack_prefix(seen,0,upper),state),+fits: {Nat.is_le(Nat.add(seen,1n+bottom),32n) == True{} : Bool}) ->
  Laws.Allowed(Nat.add(seen,1n+bottom),bottom,suffix,key,
    Holes.word_holes(Nat.add(seen,1n+bottom),1n+suffix,Restored.word(seen,1n+bottom,suffix,upper,lower,rest)),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +open = {1n+bottom : Nat}
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +cap = Bound.restored_cap(factors)
      +restored = Restored.word(seen,open,suffix,upper,lower,rest)
      +bits = Codec.collect(Nat.mul(1n+suffix,rows),[],restored)
      +actual_test = Sweep.tracks_pending_holes(rows,suffix,open,U32.is_ne(current,0),U32.to_nat(left))
      disabled =>
        with_disabled({Nat.is_le(Holes.word_holes(rows,1n+suffix,restored),cap) == True{} : Bool},
          Sweep.tracks_holes(rows,suffix,cap),actual_test,disabled,
          saturated => Bound.codec_sweep_saturated_completion_budget(rows,suffix,cap,bits,saturated),
          unread =>
            +expected = Charge.pack_prefix(seen,0,upper)
            +expected_test = Sweep.tracks_pending_holes(rows,suffix,open,U32.is_ne(expected,0),U32.to_nat(left))
            skip = Equal.trans(Bool,expected_test,actual_test,False{},
              Equal.cong(U32,Bool,w => Sweep.tracks_pending_holes(rows,suffix,open,U32.is_ne(w,0),U32.to_nat(left)),expected,current,
                Equal.sym(U32,current,expected,observed)),unread)
            +reference_cap = Nat.add(U32.to_nat(left),Bound.packed_holes(expected))
            A.le_right(Holes.word_holes(rows,1n+suffix,restored),reference_cap,cap,
              Equal.cong(U32,Nat,w => Nat.add(U32.to_nat(left),Bound.packed_holes(w)),expected,current,
                Equal.sym(U32,current,expected,observed)),
              covers_pending(seen,open,suffix,upper,lower,rest,U32.to_nat(left),fits,skip)))

def Laws.codec_row_sweep_native_untracked_budget(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  at_state(seen,bottom,suffix,key,upper,lower,rest,state,
    Live.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,cap,done,upper),
    A.le_trans(rows,28n,32n,Natural.row_bound(width,playable,rows,cap,valid),{==}))

def catalog_at(+rows: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,
  +pending: Nat,+whole: Nat,+cap: Nat,+state: Residual.State,
  allowed: Laws.Allowed(rows,bottom,suffix,key,pending,state),
  equal: Holes.SameGate(rows,1n+bottom,suffix,1n+Residue.quota(key),pending,whole,cap,state)) ->
  Laws.CatalogAllowed(rows,bottom,suffix,key,whole,cap,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +limit = Budget.remaining_cap(rows,1n+bottom,suffix,1n+Residue.quota(key),common,occupied,current,left,residue)
      +actual = Nat.is_le(whole,cap)
      skip =>
        Equal.trans(Bool,actual,Nat.is_le(pending,limit),True{},
          Equal.sym(Bool,Nat.is_le(pending,limit),actual,equal),allowed(skip))

def Laws.codec_row_sweep_native_untracked_catalog_budget(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  +prefix_word = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  +whole = Live.prepend_columns(rows,suffix,done,prefix_word)
  +modulus = {1n+Residue.quota(key) : Nat}
  catalog_at(rows,bottom,suffix,key,Holes.word_holes(rows,1n+suffix,prefix_word),Holes.word_holes(rows,width,whole),cap,state,
    Laws.codec_row_sweep_native_untracked_budget(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid),
    Holes.codec_row_sweep_live_whole_hole_gate(seen,bottom,suffix,playable,cap,modulus,done,upper,prefix_word,valid))
