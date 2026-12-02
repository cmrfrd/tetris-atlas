import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecCapCarrier.bend as CutProof
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecFreeEncodedLaws.bend as Laws
import ./CodecFreeHistoryCopies.bend as CopiesProof
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreeSupport.bend as SupportProof
import ./CodecFreeSupportLaws.bend as Support
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecQuery.bend as Sum
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFree.bend as NativeFreeProof
import ./CodecRowSweepNativeFreeLaws.bend as NativeFree
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepReferenceSupport.bend as RefSupport
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordPopulation.bend as PackProof
import ./CodecRowSweepWordsLaws.bend as Words
import ./CodecWordPopulationLaws.bend as Word

def Laws.codec_free_encoded_occurrences(n,rows,context,word,items,supported):
  match items:
    case Nil{}: {==}
    case Con{+head,+rest}:
      ((sized,_),later) = supported
      +width = Nat.mul(1n+n,rows)
      +wanted = Words.decode(rows,1n+n,word)
      +packed = Words.encode(rows,1n+n,head)
      +match_word = Word.agrees(width,word,packed)
      +match_rows = Match.same_rows(n,wanted,head)
      Sum.sum_exact(Codec.size(match_word),Word.copies(width,word,Laws.encode(rows,n,rest)),
        Free.flag(match_rows),Copies.copies(n,wanted,rest),
        Equal.trans(Nat,Codec.size(match_word),Free.flag(match_word),Free.flag(match_rows),
          PackProof.size_flag(match_word),Equal.cong(Bool,Nat,Free.flag,match_word,match_rows,PackProof.compared(rows,n,word,head,sized))),
        Laws.codec_free_encoded_occurrences(n,rows,context,word,rest,later))

def encode_length(+rows: Nat,+n: Nat,items: History.Histories(n)) ->
  {History.size(n,items) == List.length(&2,Word(Nat.mul(1n+n,rows)),Laws.encode(rows,n,items)) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,k => 1n+k,History.size(n,rest),List.length(&2,Word(Nat.mul(1n+n,rows)),Laws.encode(rows,n,rest)),
        encode_length(rows,n,rest))

def uncapped(context: Trace.Context) -> Trace.Context:
  Trace.Context{_,quota,ones,zeros,common,occupied} = context
  Trace.Context{0n,quota,ones,zeros,common,occupied}

def fixed_cap(depth: Nat,+n: Nat,grid: Grid.Grid(depth,1n+n),+context: Trace.Context,+at: Nat) ->
  {Fixed.fixed_cells(depth,n,grid,uncapped(context),at) == Fixed.fixed_cells(depth,n,grid,context,at) : Bool}:
  match depth grid context:
    case 0n Unit{} _: {==}
    case 1n++k Grid.Line{WCon{+fill,_},+above} Trace.Context{+cap,+quota,+ones,+zeros,+common,+occupied}:
      +ctx : Trace.Context = Trace.Context{cap,quota,ones,zeros,common,occupied}
      +allowed = Fixed.allowed(Trace.row(ctx,at),fill)
      Equal.cong(Bool,Bool,Bool.and(allowed),Fixed.fixed_cells(k,n,above,uncapped(ctx),1n+at),
        Fixed.fixed_cells(k,n,above,ctx,1n+at),fixed_cap(k,n,above,ctx,1n+at))

def packed_head(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: RefSupport.Pins<seen,upper>,
  +layout: History.Layout(suffix),fit: Support.Fits(suffix,Nat.add(seen,open),uncapped(RefSupport.context(seen,open,suffix,upper,pins)),0n,layout),
  fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  {Suffix.agrees(seen,open,Nat.mul(suffix,Nat.add(seen,open)),upper,Words.encode(Nat.add(seen,open),1n+suffix,layout)) == True{} : Bool}:
  (sized,fixed) = fit
  +rows = Nat.add(seen,open)
  +tail = Nat.mul(suffix,rows)
  +word = Words.encode(rows,1n+suffix,layout)
  +context = RefSupport.context(seen,open,suffix,upper,pins)
  +decoded = Words.decode(rows,1n+suffix,word)
  +read = Words.to_grid(rows,1n+suffix,decoded)
  +original = Words.to_grid(rows,1n+suffix,layout)
  +old = Fixed.fixed_cells(rows,suffix,original,uncapped(context),0n)
  +model = Fixed.fixed_cells(rows,suffix,original,context,0n)
  +new = Fixed.fixed_cells(rows,suffix,read,context,0n)
  +same = Equal.cong(History.Layout(suffix),Bool,rs => Fixed.fixed_cells(rows,suffix,Words.to_grid(rows,1n+suffix,rs),context,0n),
    decoded,layout,Words.codec_row_sweep_decode_encode(rows,1n+suffix,layout,sized))
  RefSupport.packed_cut(seen,open,suffix,upper,pins,word,Cut.cut_word(rows,tail,word),CutProof.join_restores(rows,tail,word),fits)(
    Equal.trans(Bool,new,model,True{},same,
      Equal.trans(Bool,model,old,True{},Equal.sym(Bool,old,model,fixed_cap(rows,suffix,original,context,0n)),fixed)))

def pack_all(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: RefSupport.Pins<seen,upper>,items: History.Histories(suffix),
  supported: Support.Supported(suffix,Nat.add(seen,open),uncapped(RefSupport.context(seen,open,suffix,upper,pins)),0n,items),
  +fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  Suffix.Supported(seen,open,Nat.mul(suffix,Nat.add(seen,open)),upper,Laws.encode(Nat.add(seen,open),suffix,items)):
  match items:
    case Nil{}: Unit{}
    case Con{head,rest}:
      (first,later) = supported
      (packed_head(seen,open,suffix,upper,pins,head,first,fits),pack_all(seen,open,suffix,upper,pins,rest,later,fits))

def histories_supported(+rows: Nat,+suffix: Nat,+radix: Native.Radix,prefix: Factored.Prefix) ->
  Support.Supported(suffix,rows,uncapped(Trace.factor_context(Native.quota(radix),prefix)),0n,NativeFree.histories(rows,suffix,radix,prefix)):
  match prefix:
    case Factored.TailFactors{_,_,_,need,ones,zeros,common,occupied,_}:
      Support.codec_free_histories_supported(suffix,rows,radix,Trace.Context{0n,Native.quota(radix),ones,zeros,common,occupied},need)

def length_at(+seen: Nat,+bottom: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State,
  aligned: Live.Current(Charge.pack_prefix(seen,0,upper),state),fits: {Nat.is_le(Nat.add(seen,1n+bottom),32n) == True{} : Bool}) ->
  Laws.LengthAt(seen,bottom,suffix,key,upper,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +open = {1n+bottom : Nat}
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +width = Nat.mul(1n+suffix,rows)
      +radix = Native.select(Native.catalog_remainder(key))
      +pins : RefSupport.Pins<seen,upper> = RefSupport.Pins{Native.quota(radix),common,occupied,current,left,residue,aligned}
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +items = NativeFree.histories(rows,suffix,radix,factors)
      +encoded = Laws.encode(rows,suffix,items)
      +stripped = Suffix.strip(seen,open,tail,upper,encoded)
      Equal.trans(Nat,History.size(suffix,items),List.length(&2,Word(width),encoded),
        List.length(&2,Word(Nat.add(open,tail)),stripped),encode_length(rows,suffix,items),
        Suffix.codec_row_sweep_suffix_length(seen,open,tail,upper,encoded,
          pack_all(seen,open,suffix,upper,pins,items,histories_supported(rows,suffix,radix,factors),fits)))

def Laws.codec_free_live_stripped_length(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  length_at(seen,bottom,suffix,key,upper,state,
    Live.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,cap,done,upper),
    A.le_trans(rows,28n,32n,Natural.row_bound(Live.columns(rows,suffix,done),playable,rows,cap,valid),{==}))
