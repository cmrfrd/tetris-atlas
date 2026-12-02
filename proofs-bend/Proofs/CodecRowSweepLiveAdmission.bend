import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepLiveAdmissionLaws.bend as Laws
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepPrefixAcceptance.bend as AdmissionProof
import ./CodecRowSweepPrefixAcceptanceLaws.bend as Admission
import ./CodecRowSweepPrefixGeometryLaws.bend as Prefix
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWholeBudget.bend as BudgetProof
import ./CodecRowSweepWholeBudgetLaws.bend as Budget
import ./CodecRowSweepWords.bend as WordProof
import ./CodecRowSweepWordsLaws.bend as Words

def stats_gate(geometry: Bool,fixed: Bool,cap: Nat,stats: Catalog.BoardStats) -> Bool:
  Bool.and(geometry,Bool.and(fixed,Nat.is_le(Bound.charged(stats),cap)))

def Laws.codec_row_sweep_prefix_word_admission(height,n,done,word,cap,quota,ones,zeros,fits):
  +decoded = Words.decode(height,1n+n,word)
  +pending = Words.to_grid(height,1n+n,decoded)
  +geometry = Admission.joined_geometry(height,n,done,pending)
  +ctx = Prefix.prefix_context(height,done,cap,quota,ones,zeros)
  +fixed = Replay.fixed_cells(height,n,pending,ctx,0n)
  +got = Grid.row_words(height,1n+n,pending)
  +measured = Catalog.measure(Grid.native_columns(1n+n,height,Grid.transpose(height,1n+n,pending)))
  +catalog = Catalog.measure(Catalog.columns(1n+n,height,Codec.collect(Nat.mul(1n+n,height),[],word)))
  +actual = Admission.replay_succeeds(n,ctx,decoded)
  +read = Admission.replay_succeeds(n,ctx,got)
  +target = stats_gate(geometry,fixed,cap,catalog)
  Equal.trans(Bool,actual,read,target,
    Equal.cong(+List<Word(1n+n)>,Bool,Admission.replay_succeeds(n,ctx),decoded,got,
      Equal.sym(+List<Word(1n+n)>,got,decoded,Words.codec_row_sweep_decode_grid_rows(height,1n+n,word))),
    Equal.trans(Bool,read,stats_gate(geometry,fixed,cap,measured),target,
      Admission.codec_row_sweep_prefix_admission(height,n,done,pending,cap,quota,ones,zeros,fits),
      Equal.cong(Catalog.BoardStats,Bool,stats_gate(geometry,fixed,cap),measured,catalog,
        Equal.sym(Catalog.BoardStats,catalog,measured,Words.codec_row_sweep_catalog_measure(height,1n+n,word)))))

def with_geometry(quota: Nat,prefix: Factored.Prefix,geometry: Charge.PackedColumns) -> Trace.Context:
  Factored.TailFactors{_,_,cap,_,ones,zeros,_,_,_} = prefix
  Prefix.from_masks(cap,quota,ones,zeros,geometry)

def ignore_current(+quota: Nat,+prefix: Factored.Prefix,geometry: Charge.PackedColumns,+seen: U32) ->
  {with_geometry(quota,prefix,Live.with_current(geometry,seen)) == with_geometry(quota,prefix,geometry) : Trace.Context}:
  match prefix geometry:
    case Factored.TailFactors{_,_,_,_,_,_,_,_,_} Charge.PackedColumns{_,_,_}: {==}

def context_exact(+rows: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32,
  +geometry: Charge.PackedColumns,+seen: U32,
  exact: {Charge.PackedColumns{common,occupied,current} == Live.with_current(geometry,seen) : Charge.PackedColumns}) ->
  {Trace.factor_context(quota,Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})) ==
    with_geometry(quota,Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{}),geometry) : Trace.Context}:
  +prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
  +actual : Charge.PackedColumns = Charge.PackedColumns{common,occupied,current}
  +expected = Live.with_current(geometry,seen)
  Equal.trans(Trace.Context,with_geometry(quota,prefix,actual),with_geometry(quota,prefix,expected),with_geometry(quota,prefix,geometry),
    Equal.cong(Charge.PackedColumns,Trace.Context,with_geometry(quota,prefix),actual,expected,exact),
    ignore_current(quota,prefix,geometry,seen))

def fixed_ones(prefix: Factored.Prefix) -> U32:
  Factored.TailFactors{_,_,_,_,ones,_,_,_,_} = prefix
  ones

def fixed_zeros(prefix: Factored.Prefix) -> U32:
  Factored.TailFactors{_,_,_,_,_,zeros,_,_,_} = prefix
  zeros

def checks(geometry: Bool,fixed: Bool,paid: Bool) -> Bool:
  Bool.and(geometry,Bool.and(fixed,paid))

def at_state(+rows: Nat,+open: Nat,+suffix: Nat,+quota: Nat,+cap: Nat,+done: +List<Word(rows)>,
  +word: Word(Nat.mul(1n+suffix,rows)),+seen: U32,state: Residual.State,
  +fits: {Nat.is_le(rows,32n) == True{} : Bool},
  aligned: Columns.Seen(Live.with_current(Columns.masks(rows,done,Columns.seed(rows),0),seen),state),
  hole_gate: Budget.SameGate(rows,open,suffix,1n+quota,Budget.word_holes(rows,1n+suffix,word),
    Budget.word_holes(rows,Live.columns(rows,suffix,done),Live.prepend_columns(rows,suffix,done,word)),cap,state)) ->
  Laws.AdmissionAt(rows,open,suffix,quota,cap,done,word,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +prefix = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +ones = fixed_ones(prefix)
      +zeros = fixed_zeros(prefix)
      +remaining = Bound.restored_cap(prefix)
      +actual = Trace.factor_context(quota,prefix)
      +reference = Prefix.prefix_context(rows,done,remaining,quota,ones,zeros)
      +exact = context_exact(rows,open,suffix,quota,common,occupied,current,left,residue,
        Columns.masks(rows,done,Columns.seed(rows),0),seen,aligned)
      +decoded = Words.decode(rows,1n+suffix,word)
      +pending = Words.to_grid(rows,1n+suffix,decoded)
      +geometry = Admission.joined_geometry(rows,suffix,done,pending)
      +holes = Budget.word_holes(rows,1n+suffix,word)
      +whole = Budget.word_holes(rows,Live.columns(rows,suffix,done),Live.prepend_columns(rows,suffix,done,word))
      +actual_replay = Admission.replay_succeeds(suffix,actual,decoded)
      +reference_replay = Admission.replay_succeeds(suffix,reference,decoded)
      +actual_fixed = Replay.fixed_cells(rows,suffix,pending,actual,0n)
      +reference_fixed = Replay.fixed_cells(rows,suffix,pending,reference,0n)
      +paid = Nat.is_le(holes,remaining)
      +reference_gate = checks(geometry,reference_fixed,paid)
      +actual_gate = checks(geometry,actual_fixed,paid)
      +target = checks(geometry,actual_fixed,Nat.is_le(whole,cap))
      Equal.trans(Bool,actual_replay,reference_replay,target,
        Equal.cong(Trace.Context,Bool,ctx => Admission.replay_succeeds(suffix,ctx,decoded),actual,reference,exact),
        Equal.trans(Bool,reference_replay,reference_gate,target,
          Laws.codec_row_sweep_prefix_word_admission(rows,suffix,done,word,remaining,quota,ones,zeros,fits),
          Equal.trans(Bool,reference_gate,actual_gate,target,
            Equal.cong(Trace.Context,Bool,ctx => checks(geometry,Replay.fixed_cells(rows,suffix,pending,ctx,0n),paid),
              reference,actual,Equal.sym(Trace.Context,actual,reference,exact)),
            Equal.cong(Bool,Bool,checks(geometry,actual_fixed),paid,Nat.is_le(whole,cap),hole_gate))))

def Laws.codec_row_sweep_live_replay_admission(seen,bottom,suffix,playable,cap,quota,done,upper,word,valid):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +state = Native.reached(Live.key(rows,suffix,done,playable,cap),Live.prefix_bits(rows,seen,done,upper))
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(width,playable,rows,cap,valid),{==})
  at_state(rows,1n+bottom,suffix,quota,cap,done,word,Charge.pack_prefix(seen,0,upper),state,fits,
    Live.codec_row_sweep_live_column_masks(seen,bottom,suffix,playable,cap,done,upper),
    Budget.codec_row_sweep_live_whole_hole_gate(seen,bottom,suffix,playable,cap,1n+quota,done,upper,word,valid))
