import Base
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualCatalog.bend as LayoutProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordLaws.bend as Physical
import ./CodecRowSweepBoardWord.bend as BoardProof
import ./CodecRowSweepFixedColumnLaws.bend as Fixed
import ./CodecRowSweepFixedMasksLaws.bend as Masks
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepMaskedAdmission.bend as MaskedProof
import ./CodecRowSweepMaskedAdmissionLaws.bend as Masked
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRestored.bend as RestoredProof
import ./CodecRowSweepRestoredFixedLaws.bend as Laws
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWords.bend as WordsProof
import ./CodecRowSweepWordsLaws.bend as Words
import ./Equality.bend as Eq

def app(+a: +List<Bool>,b: +List<Bool>) -> +List<Bool>:
  List.append(&2,Bool,a,b)

def append_nil(bits: +List<Bool>) -> {app(bits,[]) == bits : +List<Bool>}:
  match bits:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Equal.cong(+List<Bool>,+List<Bool>,more => Con{head,more},app(tail,[]),tail,append_nil(tail))

def assoc(a: +List<Bool>,+b: +List<Bool>,+c: +List<Bool>) ->
  {app(app(a,b),c) == app(a,app(b,c)) : +List<Bool>}:
  match a:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Equal.cong(+List<Bool>,+List<Bool>,bits => Con{head,bits},app(app(tail,b),c),app(tail,app(b,c)),assoc(tail,b,c))

def snoc_bits(n: Nat,+bit: Bool,word: Word(n)) ->
  {Columns.bits(1n+n,Physical.snoc(n,bit,word)) == app(Columns.bits(n,word),[bit]) : +List<Bool>}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head,+tail}:
      Equal.cong(+List<Bool>,+List<Bool>,bits => Con{head,bits},Columns.bits(1n+k,Physical.snoc(k,bit,tail)),
        app(Columns.bits(k,tail),[bit]),snoc_bits(k,bit,tail))

def flip_join_bits(+seen: Nat,+open: Nat,upper: Word(seen),+lower: Word(open)) ->
  {Columns.bits(Nat.add(seen,open),Physical.flip(Nat.add(seen,open),Join.join(seen,open,upper,lower))) ==
    app(Columns.bits(open,Physical.flip(open,lower)),Columns.bits(seen,Physical.flip(seen,upper))) : +List<Bool>}:
  match seen upper:
    case 0n WNil{}:
      +bits = Columns.bits(open,Physical.flip(open,lower))
      Equal.sym(+List<Bool>,app(bits,[]),bits,append_nil(bits))
    case 1n++k WCon{+bit,+tail}:
      +n = Nat.add(k,open)
      +before = Physical.flip(n,Join.join(k,open,tail,lower))
      +low = Columns.bits(open,Physical.flip(open,lower))
      +high = Columns.bits(k,Physical.flip(k,tail))
      +next = Columns.bits(1n+k,Physical.snoc(k,bit,Physical.flip(k,tail)))
      +target = app(low,next)
      Equal.trans(+List<Bool>,Columns.bits(1n+n,Physical.snoc(n,bit,before)),app(Columns.bits(n,before),[bit]),target,
        snoc_bits(n,bit,before),
        Equal.trans(+List<Bool>,app(Columns.bits(n,before),[bit]),app(app(low,high),[bit]),target,
          Equal.cong(+List<Bool>,+List<Bool>,bits => app(bits,[bit]),Columns.bits(n,before),app(low,high),flip_join_bits(k,open,tail,lower)),
          Equal.trans(+List<Bool>,app(app(low,high),[bit]),app(low,app(high,[bit])),target,assoc(low,high,[bit]),
            Equal.cong(+List<Bool>,+List<Bool>,app(low),app(high,[bit]),next,
              Equal.sym(+List<Bool>,next,app(high,[bit]),snoc_bits(k,bit,Physical.flip(k,tail)))))))

def match_bits(bits: +List<Bool>,+ones: U32,+zeros: U32,+at: Nat) -> Bool:
  match bits:
    case Nil{}: True{}
    case Con{head,tail}: Bool.and(Fixed.mask_allows(ones,zeros,at,head),match_bits(tail,ones,zeros,1n+at))

def match_bits_exact(n: Nat,word: Word(n),+ones: U32,+zeros: U32,+at: Nat) ->
  {Fixed.matches(n,word,ones,zeros,at) == match_bits(Columns.bits(n,word),ones,zeros,at) : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head,+tail}:
      Equal.cong(Bool,Bool,Bool.and(Fixed.mask_allows(ones,zeros,at,head)),
        Fixed.matches(k,tail,ones,zeros,1n+at),match_bits(Columns.bits(k,tail),ones,zeros,1n+at),
        match_bits_exact(k,tail,ones,zeros,1n+at))

def match_same_bits(+a: Nat,+b: Nat,+before: Word(a),+after: Word(b),masks: Masks.Masks,
  equal: {Columns.bits(a,before) == Columns.bits(b,after) : +List<Bool>}) ->
  {Masked.matches(a,before,masks) == Masked.matches(b,after,masks) : Bool}:
  match masks:
    case Masks.Masks{+ones,+zeros}:
      +left = Columns.bits(a,before)
      +right = Columns.bits(b,after)
      Equal.trans(Bool,Fixed.matches(a,before,ones,zeros,0n),match_bits(left,ones,zeros,0n),Fixed.matches(b,after,ones,zeros,0n),
        match_bits_exact(a,before,ones,zeros,0n),
        Equal.trans(Bool,match_bits(left,ones,zeros,0n),match_bits(right,ones,zeros,0n),Fixed.matches(b,after,ones,zeros,0n),
          Equal.cong(+List<Bool>,Bool,bits => match_bits(bits,ones,zeros,0n),left,right,equal),
          Equal.sym(Bool,Fixed.matches(b,after,ones,zeros,0n),match_bits(right,ones,zeros,0n),match_bits_exact(b,after,ones,zeros,0n))))

def fixed_top(+seen: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+upper: Word(seen),+candidate: Word(seen),+lower: Word(open),
  +common: U32,+occupied: U32,+left: U32,+residue: U32,
  +fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  {Masked.matches(Nat.add(seen,open),Physical.flip(Nat.add(seen,open),Join.join(seen,open,candidate,lower)),
    Masks.from_prefix(Factored.prefix_factors(Nat.add(seen,open),1n+quota,suffix,open,common,occupied,
      Charge.pack_prefix(seen,0,upper),left,residue,Factors.OnDemand{}))) ==
    Cmp.is_eq(Word.cmp(seen,Physical.flip(seen,candidate),Physical.flip(seen,upper))) : Bool}:
  +rows = Nat.add(seen,open)
  +size = Nat.add(open,seen)
  +current = Charge.pack_prefix(seen,0,upper)
  +before = Physical.flip(rows,Join.join(seen,open,candidate,lower))
  +low = Physical.flip(open,lower)
  +high = Physical.flip(seen,candidate)
  +after = Join.join(open,seen,low,high)
  +masks = Masks.from_prefix(Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{}))
  +wanted = Masks.from_prefix(Factored.prefix_factors(size,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{}))
  +passes = Cmp.is_eq(Word.cmp(seen,high,Physical.flip(seen,upper)))
  +order = A.add_comm(seen,open)
  +bits = Equal.trans(+List<Bool>,Columns.bits(rows,before),app(Columns.bits(open,low),Columns.bits(seen,high)),Columns.bits(size,after),
    flip_join_bits(seen,open,candidate,lower),
    Equal.sym(+List<Bool>,Columns.bits(size,after),app(Columns.bits(open,low),Columns.bits(seen,high)),LayoutProof.bits_join(open,seen,low,high)))
  Equal.trans(Bool,Masked.matches(rows,before,masks),Masked.matches(size,after,masks),passes,
    match_same_bits(rows,size,before,after,masks,bits),
    Equal.trans(Bool,Masked.matches(size,after,masks),Masked.matches(size,after,wanted),passes,
      Equal.cong(Nat,Bool,h => Masked.matches(size,after,Masks.from_prefix(Factored.prefix_factors(h,1n+quota,suffix,open,common,occupied,
        current,left,residue,Factors.OnDemand{}))),rows,size,order),
      Masked.codec_row_sweep_native_fixed_admission(open,seen,upper,high,low,1n+quota,suffix,common,occupied,left,residue,
        A.le_left(rows,size,32n,order,fits))))

def first_decoded(+rows: Nat,+suffix: Nat,+column: Word(rows),+rest: Word(Nat.mul(suffix,rows))) ->
  {Fixed.first(suffix,rows,Grid.transpose(rows,1n+suffix,
    Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,Join.join(rows,Nat.mul(suffix,rows),column,rest))))) ==
    Physical.flip(rows,column) : Word(rows)}:
  +word = Join.join(rows,Nat.mul(suffix,rows),column,rest)
  +cols = Words.split(1n+suffix,rows,word)
  +grid = Grid.transpose(1n+suffix,rows,cols)
  +decoded = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
  +after = Grid.transpose(rows,1n+suffix,grid)
  +first = Physical.flip(rows,column)
  Equal.trans(Word(rows),Fixed.first(suffix,rows,Grid.transpose(rows,1n+suffix,decoded)),Fixed.first(suffix,rows,cols),first,
    Equal.cong(Grid.Grid(1n+suffix,rows),Word(rows),Fixed.first(suffix,rows),Grid.transpose(rows,1n+suffix,decoded),cols,
      Equal.trans(Grid.Grid(1n+suffix,rows),Grid.transpose(rows,1n+suffix,decoded),after,cols,
        Equal.cong(Grid.Grid(rows,1n+suffix),Grid.Grid(1n+suffix,rows),Grid.transpose(rows,1n+suffix),decoded,grid,
          WordsProof.grid_from_list(rows,1n+suffix,grid)),
        Grid.codec_roof_grid_transpose_involution(1n+suffix,rows,cols))),
    Equal.cong(Grid.Grid(1n+suffix,rows),Word(rows),Fixed.first(suffix,rows),cols,Grid.Line{first,Words.split(suffix,rows,rest)},
      BoardProof.split_first(rows,suffix,column,rest)))

def at_state(+seen: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+upper: Word(seen),+candidate: Word(seen),+lower: Word(open),
  +rest: Word(Nat.mul(suffix,Nat.add(seen,open))),state: Residual.State,
  +fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool},
  aligned: Live.Current(Charge.pack_prefix(seen,0,upper),state)) ->
  Laws.FixedAt(Nat.add(seen,open),open,suffix,quota,Restored.word(seen,open,suffix,candidate,lower,rest),
    Cmp.is_eq(Word.cmp(seen,Physical.flip(seen,candidate),Physical.flip(seen,upper))),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,open)
      +word = Restored.word(seen,open,suffix,candidate,lower,rest)
      +grid = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +packed = Charge.pack_prefix(seen,0,upper)
      +masks = Masks.from_prefix(factors)
      +col = Join.join(seen,open,candidate,lower)
      +head = Fixed.first(suffix,rows,Grid.transpose(rows,1n+suffix,grid))
      +physical = Physical.flip(rows,col)
      +want = Masks.from_prefix(Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,packed,left,residue,Factors.OnDemand{}))
      +passes = Cmp.is_eq(Word.cmp(seen,Physical.flip(seen,candidate),Physical.flip(seen,upper)))
      Equal.trans(Bool,Replay.fixed_cells(rows,suffix,grid,Trace.factor_context(quota,factors),0n),Masked.matches(rows,head,masks),passes,
        MaskedProof.factor_matches(rows,suffix,grid,quota,factors,fits),
        Equal.trans(Bool,Masked.matches(rows,head,masks),Masked.matches(rows,physical,masks),passes,
          Equal.cong(Word(rows),Bool,w => Masked.matches(rows,w,masks),head,physical,first_decoded(rows,suffix,col,rest)),
          Equal.trans(Bool,Masked.matches(rows,physical,masks),Masked.matches(rows,physical,want),passes,
            Equal.cong(U32,Bool,c => Masked.matches(rows,physical,Masks.from_prefix(
              Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,c,left,residue,Factors.OnDemand{}))),current,packed,aligned),
            fixed_top(seen,open,suffix,quota,upper,candidate,lower,common,occupied,left,residue,fits))))

def Laws.codec_row_sweep_fixed_packed_top(seen,bottom,suffix,playable,cap,quota,done,upper,candidate,lower,rest,valid):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(width,playable,rows,cap,valid),{==})
  at_state(seen,1n+bottom,suffix,quota,upper,candidate,lower,rest,state,fits,
    Live.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,cap,done,upper))

def Laws.codec_row_sweep_restored_fixed(seen,bottom,suffix,playable,cap,quota,done,upper,lower,rest,valid):
  +rows = Nat.add(seen,1n+bottom)
  +state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  +word = Restored.word(seen,1n+bottom,suffix,upper,lower,rest)
  %Eq.word_refl(seen,Physical.flip(seen,upper)) : Laws.FixedAt(rows,1n+bottom,suffix,quota,word,_,state)
  Laws.codec_row_sweep_fixed_packed_top(seen,bottom,suffix,playable,cap,quota,done,upper,upper,lower,rest,valid)
