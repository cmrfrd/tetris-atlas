import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecCapCarrier.bend as CutProof
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWord.bend as PhysicalProof
import ./CodecRoofWordLaws.bend as Physical
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepReferenceOccurrences.bend as OccursProof
import ./CodecRowSweepReferenceOccurrencesLaws.bend as Occurs
import ./CodecRowSweepReferenceSupportLaws.bend as Laws
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRestoredFixed.bend as FixedProof
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepWordsLaws.bend as Words
import ./Equality.bend as Eq

def present(+n: Nat,partial: Maybe<&2,History.Partial<n>>) -> Bool:
  Maybe.is_some(&2,History.Partial<n>,partial)

def step_fixed(+n: Nat,context: Trace.Context,row: Free.Row,+cells: Word(n),fill: Bool,prior: Maybe<&2,History.Partial<n>>,
  success: {present(n,Replay.place(n,context,row,cells,fill,prior)) == True{} : Bool}) ->
  {Bool.and(present(n,prior),Replay.allowed(row,fill)) == True{} : Bool}:
  match context row fill prior:
    case _ _ _ None{}: success
    case Trace.Context{cap,quota,_,_,_,_} Free.Row{False{},_,_,_,_} False{} Some{History.Partial{_,_,_,_}}: success
    case Trace.Context{cap,quota,_,_,_,_} Free.Row{True{},_,_,_,_} False{} Some{History.Partial{_,_,_,_}}: {==}
    case Trace.Context{cap,quota,_,_,_,_} Free.Row{_,False{},_,_,_} True{} Some{History.Partial{_,_,_,_}}: success
    case Trace.Context{cap,quota,_,_,_,_} Free.Row{_,True{},_,_,_} True{} Some{History.Partial{_,_,_,_}}: {==}

def replay_fixed(height: Nat,+n: Nat,grid: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat,
  success: {present(n,Replay.replay(n,context,Grid.row_words(height,1n+n,grid),at)) == True{} : Bool}) ->
  {Replay.fixed_cells(height,n,grid,context,at) == True{} : Bool}:
  match height grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{WCon{+fill,+cells},+higher}:
      +row = Trace.row(context,at)
      +prior = Replay.replay(n,context,Grid.row_words(k,1n+n,higher),1n+at)
      +before = present(n,prior)
      +allowed = Replay.allowed(row,fill)
      +both = step_fixed(n,context,row,cells,fill,prior,success)
      +live = Eq.and_left(before,allowed,both)
      +allowed_now = Eq.and_right(before,allowed,both)
      +rest = Replay.fixed_cells(k,n,higher,context,1n+at)
      Equal.trans(Bool,Bool.and(allowed,rest),rest,True{},Equal.cong(Bool,Bool,b => Bool.and(b,rest),allowed,True{},allowed_now),
        replay_fixed(k,n,higher,context,1n+at,live))

type Pins<-seen: Nat,-upper: Word(seen)> is Data:
  Pins{quota: Nat, common: U32, occupied: U32, current: U32, left: U32, residue: U32,
    aligned: {current == Charge.pack_prefix(seen,0,upper) : U32}}

def factors(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),pins: Pins<seen,upper>) -> Factored.Prefix:
  Pins{quota,common,occupied,current,left,residue,_} = pins
  Factored.prefix_factors(Nat.add(seen,open),1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})

def context(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),pins: Pins<seen,upper>) -> Trace.Context:
  Pins{+quota,+common,+occupied,+current,+left,+residue,_} = pins
  Trace.factor_context(quota,Factored.prefix_factors(Nat.add(seen,open),1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{}))

def Good(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: Pins<seen,upper>,+word: Word(Nat.mul(1n+suffix,Nat.add(seen,open)))) -> Type:
  +rows = Nat.add(seen,open)
  +grid = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
  {Replay.fixed_cells(rows,suffix,grid,context(seen,open,suffix,upper,pins),0n) == True{} : Bool} ->
    {Suffix.agrees(seen,open,Nat.mul(suffix,rows),upper,word) == True{} : Bool}

def restored_agrees(seen: Nat,+open: Nat,+tail: Nat,upper: Word(seen),+word: Word(Nat.add(open,tail))) ->
  {Suffix.agrees(seen,open,tail,upper,Suffix.restore(seen,open,tail,upper,word)) == True{} : Bool}:
  match seen upper:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},rest}: restored_agrees(k,open,tail,rest,word)
    case 1n++k WCon{True{},rest}: restored_agrees(k,open,tail,rest,word)

def same_top(+seen: Nat,+candidate: Word(seen),+upper: Word(seen),
  exact: {Cmp.is_eq(Word.cmp(seen,Physical.flip(seen,candidate),Physical.flip(seen,upper))) == True{} : Bool}) ->
  {candidate == upper : Word(seen)}:
  +once = Physical.flip(seen,candidate)
  +twice = Physical.flip(seen,once)
  +want = Physical.flip(seen,upper)
  +out = Physical.flip(seen,want)
  Equal.trans(Word(seen),candidate,twice,upper,Equal.sym(Word(seen),twice,candidate,PhysicalProof.flip_twice(seen,candidate)),
    Equal.trans(Word(seen),twice,out,upper,Equal.cong(Word(seen),Word(seen),Physical.flip(seen),once,want,Eq.word_sound(seen,once,want,exact)),
      PhysicalProof.flip_twice(seen,upper)))

def candidate_good(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),pins: Pins<seen,upper>,+candidate: Word(seen),
  +lower: Word(open),+rest: Word(Nat.mul(suffix,Nat.add(seen,open))),fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  Good(seen,open,suffix,upper,pins,Restored.word(seen,open,suffix,candidate,lower,rest)):
  match pins:
    case Pins{+quota,+common,+occupied,+current,+left,+residue,+aligned}:
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +saved : Pins<seen,upper> = Pins{quota,common,occupied,current,left,residue,aligned}
      +word = Restored.word(seen,open,suffix,candidate,lower,rest)
      +want = Restored.word(seen,open,suffix,upper,lower,rest)
      +unread = Join.join(open,tail,lower,rest)
      +restored = Suffix.restore(seen,open,tail,upper,unread)
      +decoded = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
      +actual = Replay.fixed_cells(rows,suffix,decoded,context(seen,open,suffix,upper,saved),0n)
      +cmp = Cmp.is_eq(Word.cmp(seen,Physical.flip(seen,candidate),Physical.flip(seen,upper)))
      +observed = FixedProof.at_state(seen,open,suffix,quota,upper,candidate,lower,rest,state,fits,aligned)
      evidence =>
        Equal.trans(Bool,Suffix.agrees(seen,open,tail,upper,word),Suffix.agrees(seen,open,tail,upper,want),True{},
          Equal.cong(Word(seen),Bool,top => Suffix.agrees(seen,open,tail,upper,Restored.word(seen,open,suffix,top,lower,rest)),
            candidate,upper,same_top(seen,candidate,upper,Equal.trans(Bool,cmp,actual,True{},Equal.sym(Bool,actual,cmp,observed),evidence))),
          Equal.trans(Bool,Suffix.agrees(seen,open,tail,upper,want),Suffix.agrees(seen,open,tail,upper,restored),True{},
            Equal.cong(Word(Suffix.width(seen,open,tail)),Bool,Suffix.agrees(seen,open,tail,upper),want,restored,
              Equal.sym(Word(Suffix.width(seen,open,tail)),restored,want,Suffix.codec_row_sweep_suffix_restore(seen,open,tail,upper,lower,rest))),
            restored_agrees(seen,open,tail,upper,unread)))

def first_cut(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: Pins<seen,upper>,
  +column: Word(Nat.add(seen,open)),+rest: Word(Nat.mul(suffix,Nat.add(seen,open))),
  cut: Cut.Cut<seen,open>,same: {CutProof.join_cut(seen,open,cut) == column : Word(Nat.add(seen,open))},
  fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  Good(seen,open,suffix,upper,pins,Join.join(Nat.add(seen,open),Nat.mul(suffix,Nat.add(seen,open)),column,rest)):
  match cut:
    case Cut.Cut{candidate,lower}:
      %same : Good(seen,open,suffix,upper,pins,Join.join(Nat.add(seen,open),Nat.mul(suffix,Nat.add(seen,open)),_,rest))
      candidate_good(seen,open,suffix,upper,pins,candidate,lower,rest,fits)

def packed_cut(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: Pins<seen,upper>,
  +word: Word(Nat.mul(1n+suffix,Nat.add(seen,open))),cut: Cut.Cut<Nat.add(seen,open),Nat.mul(suffix,Nat.add(seen,open))>,
  same: {CutProof.join_cut(Nat.add(seen,open),Nat.mul(suffix,Nat.add(seen,open)),cut) == word : Word(Nat.mul(1n+suffix,Nat.add(seen,open)))},
  fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  Good(seen,open,suffix,upper,pins,word):
  match cut:
    case Cut.Cut{+column,rest}:
      %same : Good(seen,open,suffix,upper,pins,_)
      first_cut(seen,open,suffix,upper,pins,column,rest,Cut.cut_word(seen,open,column),CutProof.join_restores(seen,open,column),fits)

def supported_word(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: Pins<seen,upper>,
  +reverse: +List<Word(1n+suffix)>,+saved: History.Partial<suffix>,
  size: {List.length(&2,Word(1n+suffix),reverse) == Nat.add(seen,open) : Nat},
  proof: {Replay.replay(suffix,context(seen,open,suffix,upper,pins),reverse,0n) == Some{saved} : Maybe<&2,History.Partial<suffix>>},
  fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  {Suffix.agrees(seen,open,Nat.mul(suffix,Nat.add(seen,open)),upper,Words.encode(Nat.add(seen,open),1n+suffix,reverse)) == True{} : Bool}:
  +rows = Nat.add(seen,open)
  +tail = Nat.mul(suffix,rows)
  +word = Words.encode(rows,1n+suffix,reverse)
  +ctx = context(seen,open,suffix,upper,pins)
  +decoded = Words.decode(rows,1n+suffix,word)
  +grid = Words.to_grid(rows,1n+suffix,decoded)
  +read = Grid.row_words(rows,1n+suffix,grid)
  +old = Replay.replay(suffix,ctx,reverse,0n)
  +new = Replay.replay(suffix,ctx,read,0n)
  +same = Equal.trans(+List<Word(1n+suffix)>,read,decoded,reverse,Words.codec_row_sweep_decode_grid_rows(rows,1n+suffix,word),
    Words.codec_row_sweep_decode_encode(rows,1n+suffix,reverse,size))
  +live = Equal.trans(Bool,present(suffix,new),present(suffix,old),True{},
    Equal.cong(+List<Word(1n+suffix)>,Bool,rs => present(suffix,Replay.replay(suffix,ctx,rs,0n)),read,reverse,same),
    Equal.cong(Maybe<&2,History.Partial<suffix>>,Bool,present(suffix),old,Some{saved},proof))
  packed_cut(seen,open,suffix,upper,pins,word,Cut.cut_word(rows,tail,word),CutProof.join_restores(rows,tail,word),fits)(
    replay_fixed(rows,suffix,grid,ctx,0n,live))

def kept(+seen: Nat,+open: Nat,+tail: Nat,+upper: Word(seen),+word: Word(Suffix.width(seen,open,tail)),take: Bool,
  +items: +List<Word(Suffix.width(seen,open,tail))>,head: {Suffix.agrees(seen,open,tail,upper,word) == True{} : Bool},
  rest: Suffix.Supported(seen,open,tail,upper,items)) ->
  Suffix.Supported(seen,open,tail,upper,Population.keep(Suffix.width(seen,open,tail),word,take,items)):
  match take:
    case False{}: rest
    case True{}: (head,rest)

def all_words(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+pins: Pins<seen,upper>,+need: Nat,
  population: +List<Trace.Trace<suffix>>,
  verified: Replay.Verified(suffix,context(seen,open,suffix,upper,pins),0n,Nat.add(seen,open),population),
  +fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  Suffix.Supported(seen,open,Nat.mul(suffix,Nat.add(seen,open)),upper,Population.encoded(Nat.add(seen,open),suffix,need,population)):
  match population:
    case Nil{}: Unit{}
    case Con{Trace.Trace{+reverse,+saved},+rest}:
      ((proof,size),later) = verified
      +rows = Nat.add(seen,open)
      kept(seen,open,Nat.mul(suffix,rows),upper,Words.encode(rows,1n+suffix,reverse),Population.admits(suffix,need,Some{saved}),
        Population.encoded(rows,suffix,need,rest),supported_word(seen,open,suffix,upper,pins,reverse,saved,size,proof,fits),
        all_words(seen,open,suffix,upper,pins,need,rest,later,fits))

def at_state(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State,
  aligned: Live.Current(Charge.pack_prefix(seen,0,upper),state),fits: {Nat.is_le(Nat.add(seen,open),32n) == True{} : Bool}) ->
  Laws.Support(seen,open,suffix,key,upper,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,open)
      +quota = Residue.quota(key)
      +pins : Pins<seen,upper> = Pins{quota,common,occupied,current,left,residue,aligned}
      +ctx = context(seen,open,suffix,upper,pins)
      all_words(seen,open,suffix,upper,pins,Need.need(factors(seen,open,suffix,upper,pins)),Trace.run(rows,suffix,ctx,Trace.initial(suffix)),
        Replay.codec_row_sweep_seeded_traces_replay(suffix,rows,ctx),fits)

def Laws.codec_row_sweep_reference_support(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(Live.columns(rows,suffix,done),playable,rows,cap,valid),{==})
  at_state(seen,1n+bottom,suffix,key,upper,state,Live.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,cap,done,upper),fits)

def length_at_state(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),state: Residual.State,
  supported: Laws.Support(seen,open,suffix,key,upper,state)) ->
  Laws.StripLength(seen,open,suffix,key,upper,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,open)
      +quota = Residue.quota(key)
      +prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      Suffix.codec_row_sweep_suffix_length(seen,open,Nat.mul(suffix,rows),upper,Occurs.encoded(rows,suffix,quota,prefix),supported)

def Laws.codec_row_sweep_reference_strip_length(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  length_at_state(seen,1n+bottom,suffix,key,upper,state,
    Laws.codec_row_sweep_reference_support(seen,bottom,suffix,playable,cap,done,upper,valid))
