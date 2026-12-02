import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecHoleBound.bend as BoundProof
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualCatalog.bend as LayoutProof
import ./CodecResidualCatalogLaws.bend as Layout
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWord.bend as WordProof
import ./CodecRowSweepLiveBudget.bend as BudgetProof
import ./CodecRowSweepLiveBudgetLaws.bend as Budget
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepWholeBudgetLaws.bend as Laws
import ./CodecWide.bend as Wide

def prepend_layout(+rows: Nat,+suffix: Nat,done: +List<Word(rows)>,+word: Word(Nat.mul(1n+suffix,rows))) ->
  {Layout.layout(rows,Live.columns(rows,suffix,done),Live.prepend_columns(rows,suffix,done,word)) ==
    List.append(&2,Word(rows),done,Layout.layout(rows,1n+suffix,word)) : +List<Word(rows)>}:
  match done:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +columns = Live.columns(rows,suffix,tail)
      +size = Nat.mul(columns,rows)
      +rest = Live.prepend_columns(rows,suffix,tail,word)
      +cut = Cut.cut_word(rows,size,Prefix.join(rows,size,head,rest))
      +part : Cut.Cut<rows,size> = Cut.Cut{head,rest}
      +inner = Layout.layout(rows,columns,rest)
      +out = List.append(&2,Word(rows),tail,Layout.layout(rows,1n+suffix,word))
      Equal.trans(+List<Word(rows)>,LayoutProof.layout_after(rows,columns,cut),Con{head,inner},Con{head,out},
        Equal.cong(Cut.Cut<rows,size>,+List<Word(rows)>,LayoutProof.layout_after(rows,columns),cut,part,WordProof.cut_join(rows,size,head,rest)),
        Equal.cong(+List<Word(rows)>,+List<Word(rows)>,x => Con{head,x},inner,out,prepend_layout(rows,suffix,tail,word)))

def summarize_append(+rows: Nat,first: +List<Word(rows)>,+rest: +List<Word(rows)>,+initial: Catalog.BoardStats) ->
  {Layout.summarize(rows,List.append(&2,Word(rows),first,rest),initial) ==
    Layout.summarize(rows,rest,Layout.summarize(rows,first,initial)) : Catalog.BoardStats}:
  match first:
    case Nil{}: {==}
    case Con{head,tail}: summarize_append(rows,tail,rest,Layout.add_word(rows,head,initial))

def add_holes(+rows: Nat,+column: Word(rows),+initial: Catalog.BoardStats,
  fits: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Bound.charged(Layout.add_word(rows,column,initial)) ==
    Nat.add(Bound.charged(initial),Charge.prefix_debit(rows,False{},column)) : Nat}:
  +packed = Charge.pack_prefix(rows,0,column)
  +old = Bound.charged(initial)
  +holes = Bound.packed_holes(packed)
  +charged = Charge.prefix_debit(rows,False{},column)
  +debit = Equal.trans(Nat,holes,Nat.add(charged,0n),charged,Charge.codec_residual_prefix_charge_history(rows,0,column,fits),A.add_zero(charged))
  Equal.trans(Nat,Bound.charged(Layout.add_word(rows,column,initial)),Nat.add(old,holes),Nat.add(old,charged),
    BoundProof.add_column_holes(packed,initial),Equal.cong(Nat,Nat,Nat.add(old),holes,charged,debit))

def summarize_holes(+rows: Nat,words: +List<Word(rows)>,+initial: Catalog.BoardStats,
  +fits: {Nat.is_le(rows,32n) == True{} : Bool}) ->
  {Bound.charged(Layout.summarize(rows,words,initial)) ==
    Nat.add(Bound.charged(initial),Budget.closed_holes(rows,words)) : Nat}:
  match words:
    case Nil{}: Equal.sym(Nat,Nat.add(Bound.charged(initial),0n),Bound.charged(initial),A.add_zero(Bound.charged(initial)))
    case Con{+head,+tail}:
      +next = Layout.add_word(rows,head,initial)
      +old = Bound.charged(initial)
      +charged = Charge.prefix_debit(rows,False{},head)
      +more = Budget.closed_holes(rows,tail)
      Equal.trans(Nat,Bound.charged(Layout.summarize(rows,tail,next)),Nat.add(Bound.charged(next),more),Nat.add(old,Nat.add(charged,more)),
        summarize_holes(rows,tail,next,fits),
        Equal.trans(Nat,Nat.add(Bound.charged(next),more),Nat.add(Nat.add(old,charged),more),Nat.add(old,Nat.add(charged,more)),
          Equal.cong(Nat,Nat,x => Nat.add(x,more),Bound.charged(next),Nat.add(old,charged),add_holes(rows,head,initial,fits)),
          A.add_assoc(old,charged,more)))

def measure_word_stats(+rows: Nat,+columns: Nat,+word: Word(Nat.mul(columns,rows))) ->
  {Catalog.measure(Catalog.columns(columns,rows,Codec.collect(Nat.mul(columns,rows),[],word))) ==
    Layout.summarize(rows,Layout.layout(rows,columns,word),Catalog.measure([])) : Catalog.BoardStats}:
  %A.add_zero(columns) :
    {Catalog.measure(Catalog.columns(_,rows,Codec.collect(Nat.mul(columns,rows),[],word))) ==
      Layout.summarize(rows,Layout.layout(rows,columns,word),Catalog.measure([])) : Catalog.BoardStats}
  Layout.codec_catalog_layout_measures(rows,columns,word,0n,[])

def measure_word(+rows: Nat,+columns: Nat,+word: Word(Nat.mul(columns,rows))) ->
  {Laws.word_holes(rows,columns,word) ==
    Bound.charged(Layout.summarize(rows,Layout.layout(rows,columns,word),Catalog.measure([]))) : Nat}:
  +bits = Codec.collect(Nat.mul(columns,rows),[],word)
  +words = Layout.layout(rows,columns,word)
  +actual = Catalog.measure(Catalog.columns(columns,rows,bits))
  +result = Layout.summarize(rows,words,Catalog.measure([]))
  Equal.cong(Catalog.BoardStats,Nat,Bound.charged,actual,result,measure_word_stats(rows,columns,word))

def Laws.codec_row_sweep_catalog_hole_split(rows,suffix,done,word,fits):
  +columns = Live.columns(rows,suffix,done)
  +whole = Live.prepend_columns(rows,suffix,done,word)
  +before = Layout.layout(rows,columns,whole)
  +rest = Layout.layout(rows,1n+suffix,word)
  +all = List.append(&2,Word(rows),done,rest)
  +initial = Catalog.measure([])
  +saved = Layout.summarize(rows,done,initial)
  +pending = Laws.word_holes(rows,1n+suffix,word)
  +a = Budget.closed_holes(rows,done)
  +b = Budget.closed_holes(rows,rest)
  +total = Nat.add(a,pending)
  Equal.trans(Nat,Laws.word_holes(rows,columns,whole),Bound.charged(Layout.summarize(rows,before,initial)),total,
    measure_word(rows,columns,whole),
    Equal.trans(Nat,Bound.charged(Layout.summarize(rows,before,initial)),Bound.charged(Layout.summarize(rows,rest,saved)),total,
      Equal.trans(Nat,Bound.charged(Layout.summarize(rows,before,initial)),Bound.charged(Layout.summarize(rows,all,initial)),
        Bound.charged(Layout.summarize(rows,rest,saved)),
        Equal.cong(+List<Word(rows)>,Nat,w => Bound.charged(Layout.summarize(rows,w,initial)),before,all,prepend_layout(rows,suffix,done,word)),
        Equal.cong(Catalog.BoardStats,Nat,Bound.charged,Layout.summarize(rows,all,initial),Layout.summarize(rows,rest,saved),
          summarize_append(rows,done,rest,initial))),
      Equal.trans(Nat,Bound.charged(Layout.summarize(rows,rest,saved)),Nat.add(a,b),total,
        Equal.trans(Nat,Bound.charged(Layout.summarize(rows,rest,saved)),Nat.add(Bound.charged(saved),b),Nat.add(a,b),
          summarize_holes(rows,rest,saved,fits),
          Equal.cong(Nat,Nat,x => Nat.add(x,b),Bound.charged(saved),a,summarize_holes(rows,done,initial,fits))),
        Equal.cong(Nat,Nat,Nat.add(a),b,pending,
          Equal.sym(Nat,pending,b,Equal.trans(Nat,pending,Bound.charged(Layout.summarize(rows,rest,initial)),b,
            measure_word(rows,1n+suffix,word),summarize_holes(rows,rest,initial,fits)))))))

def shift_le(offset: Nat,+left: Nat,+right: Nat) ->
  {Nat.is_le(left,right) == Nat.is_le(Nat.add(offset,left),Nat.add(offset,right)) : Bool}:
  match offset:
    case 0n: {==}
    case 1n+k: shift_le(k,left,right)

def word_fit(+rows: Nat,+width: Nat,+word: Word(Nat.mul(width,rows))) ->
  {Nat.is_le(Laws.word_holes(rows,width,word),Nat.mul(width,rows)) == True{} : Bool}:
  +lo = Nat.sub(rows,1n)
  +bits = Codec.collect(Nat.mul(width,rows),[],word)
  A.le_trans(Laws.word_holes(rows,width,word),Nat.mul(width,lo),Nat.mul(width,rows),
    Bound.codec_catalog_holes_bounded(width,rows,bits),Wide.mul_fixed(width,lo,rows,A.sub_le(rows,1n)))

def compare_state(+rows: Nat,+open: Nat,+suffix: Nat,+modulus: Nat,+closed: Nat,+pending: Nat,+whole: Nat,+area: Nat,+cap: Nat,state: Residual.State,
  split: {whole == Nat.add(closed,pending) : Nat},fits: {Nat.is_le(whole,area) == True{} : Bool},
  paid: Budget.Balance(rows,open,suffix,modulus,closed,Nat.min(cap,area),state)) ->
  Laws.SameGate(rows,open,suffix,modulus,pending,whole,cap,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{common,occupied,current,left,residue}:
      +remaining = Budget.remaining_cap(rows,open,suffix,modulus,common,occupied,current,left,residue)
      +clipped = Nat.min(cap,area)
      +needed = Nat.add(closed,pending)
      +available = Nat.add(closed,remaining)
      Equal.trans(Bool,Nat.is_le(pending,remaining),Nat.is_le(needed,available),Nat.is_le(whole,cap),
        shift_le(closed,pending,remaining),
        Equal.trans(Bool,Nat.is_le(needed,available),Nat.is_le(whole,clipped),Nat.is_le(whole,cap),
          Equal.trans(Bool,Nat.is_le(needed,available),Nat.is_le(whole,available),Nat.is_le(whole,clipped),
            Equal.cong(Nat,Bool,x => Nat.is_le(x,available),needed,whole,Equal.sym(Nat,whole,needed,split)),
            Equal.cong(Nat,Bool,Nat.is_le(whole),available,clipped,paid)),Natural.capped_flag(whole,cap,area,fits)))

def Laws.codec_row_sweep_live_whole_hole_gate(seen,bottom,suffix,playable,cap,modulus,done,upper,word,valid):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +whole = Live.prepend_columns(rows,suffix,done,word)
  +state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(width,playable,rows,cap,valid),{==})
  compare_state(rows,1n+bottom,suffix,modulus,Budget.closed_holes(rows,done),Laws.word_holes(rows,1n+suffix,word),
    Laws.word_holes(rows,width,whole),Nat.mul(width,rows),cap,state,Laws.codec_row_sweep_catalog_hole_split(rows,suffix,done,word,fits),
    word_fit(rows,width,whole),Budget.codec_row_sweep_live_restored_budget(seen,bottom,suffix,playable,cap,modulus,done,upper,valid))
