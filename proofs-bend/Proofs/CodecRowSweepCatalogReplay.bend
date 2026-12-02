import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidue.bend as NativeProof
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofBandRows.bend as BandProof
import ./CodecRoofBandRowsLaws.bend as Band
import ./CodecRoofCountLaws.bend as Count
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardWord.bend as BoardProof
import ./CodecRowSweepBoardWordLaws.bend as Board
import ./CodecRowSweepCatalogReplayLaws.bend as Laws
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepLiveAdmission.bend as ReplayProof
import ./CodecRowSweepLiveAdmissionLaws.bend as LiveReplay
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidue.bend as ResidueProof
import ./CodecRowSweepLiveResidueLaws.bend as LiveResidue
import ./CodecRowSweepPrefixAcceptanceLaws.bend as Admission
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepRestoredFixed.bend as FixedProof
import ./CodecRowSweepRestoredFixedLaws.bend as Fixed
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepSuffixBuffer.bend as BufferProof
import ./CodecRowSweepSuffixBufferLaws.bend as Buffer
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepWordsLaws.bend as Words

def gates(geometry: Bool,fixed: Bool,+holes: Bool,+residue: Bool) ->
  {Bool.and(Bool.and(geometry,Bool.and(fixed,holes)),residue) ==
    Bool.and(fixed,Bool.and(geometry,Bool.and(holes,residue))) : Bool}:
  match geometry fixed:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def replay_present(+n: Nat,result: Maybe<&2,History.Partial<n>>) ->
  {Residue.succeeded(n,result) == Maybe.is_some(&2,History.Partial<n>,result) : Bool}:
  match result:
    case None{}: {==}
    case Some{_}: {==}

def structural_parts(+width: Nat,+cap: Nat,stats: Catalog.BoardStats) ->
  {Bool.and(Band.catalog(stats),Bool.and(Nat.is_le(Bound.charged(stats),cap),
    Nat.is_eq(Nat.mod(Count.cells(stats),Catalog.cell_modulus(Nat.mod(width,4n))),0n))) == Catalog.accepts_stats(width,cap,stats) : Bool}:
  match stats:
    case Catalog.Stats{+full,+occupied,+cells,+holes}:
      +given : Catalog.BoardStats = Catalog.Stats{full,occupied,cells,holes}
      Equal.sym(Bool,Catalog.accepts_stats(width,cap,given),Bool.and(Band.catalog(given),Band.budget(width,cap,given)),
        BandProof.structural_gate(width,cap,given))

def finish_gate(+width: Nat,+cap: Nat,+geometry: Bool,+fixed: Bool,+stats: Catalog.BoardStats,+base: Nat,
  row_gate: {geometry == Band.catalog(stats) : Bool},
  modulus: {base == Catalog.cell_modulus(Nat.mod(width,4n)) : Nat}) ->
  {Bool.and(Bool.and(geometry,Bool.and(fixed,Nat.is_le(Bound.charged(stats),cap))),Nat.is_eq(Nat.mod(Count.cells(stats),base),0n)) ==
    Bool.and(fixed,Catalog.accepts_stats(width,cap,stats)) : Bool}:
  +paid = Nat.is_le(Bound.charged(stats),cap)
  +good = Nat.is_eq(Nat.mod(Count.cells(stats),base),0n)
  +row = Band.catalog(stats)
  +want = Nat.is_eq(Nat.mod(Count.cells(stats),Catalog.cell_modulus(Nat.mod(width,4n))),0n)
  +target = Bool.and(fixed,Catalog.accepts_stats(width,cap,stats))
  Equal.trans(Bool,Bool.and(Bool.and(geometry,Bool.and(fixed,paid)),good),Bool.and(fixed,Bool.and(geometry,Bool.and(paid,good))),target,
    gates(geometry,fixed,paid,good),
    Equal.trans(Bool,Bool.and(fixed,Bool.and(geometry,Bool.and(paid,good))),Bool.and(fixed,Bool.and(row,Bool.and(paid,good))),target,
      Equal.cong(Bool,Bool,b => Bool.and(fixed,Bool.and(b,Bool.and(paid,good))),geometry,row,row_gate),
      Equal.trans(Bool,Bool.and(fixed,Bool.and(row,Bool.and(paid,good))),Bool.and(fixed,Bool.and(row,Bool.and(paid,want))),target,
        Equal.cong(Nat,Bool,b => Bool.and(fixed,Bool.and(row,Bool.and(paid,Nat.is_eq(Nat.mod(Count.cells(stats),b),0n)))),
          base,Catalog.cell_modulus(Nat.mod(width,4n)),modulus),
        Equal.cong(Bool,Bool,Bool.and(fixed),Bool.and(row,Bool.and(paid,want)),Catalog.accepts_stats(width,cap,stats),
          structural_parts(width,cap,stats)))))

def at_state(+rows: Nat,+open: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,+done: +List<Word(rows)>,
  +word: Word(Nat.mul(1n+suffix,rows)),state: Residual.State,
  replay: LiveReplay.AdmissionAt(rows,open,suffix,LiveResidue.quota(Live.key(rows,suffix,done,playable,cap)),cap,done,word,state),
  residue: LiveResidue.Gate(rows,open,suffix,LiveResidue.quota(Live.key(rows,suffix,done,playable,cap)),
    Residue.catalog_cells(rows,Live.columns(rows,suffix,done),Live.prepend_columns(rows,suffix,done,word)),word,state)) ->
  Laws.CatalogGate(rows,open,suffix,playable,cap,done,word,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+seen}:
      +key = Live.key(rows,suffix,done,playable,cap)
      +quota = LiveResidue.quota(key)
      +width = Live.columns(rows,suffix,done)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,seen,Factors.OnDemand{})
      +ctx = Trace.factor_context(quota,factors)
      +decoded = Words.decode(rows,1n+suffix,word)
      +pending = Words.to_grid(rows,1n+suffix,decoded)
      +geometry = Admission.joined_geometry(rows,suffix,done,pending)
      +fixed = Replay.fixed_cells(rows,suffix,pending,ctx,0n)
      +result = Replay.replay(suffix,ctx,decoded,0n)
      +bits = Codec.collect(Nat.mul(width,rows),[],Live.prepend_columns(rows,suffix,done,word))
      +stats = Catalog.measure(Catalog.columns(width,rows,bits))
      +from_grid = Catalog.measure(Grid.from_rows(rows,width,Board.joined(rows,suffix,done,word)))
      +rows_exact = Equal.cong(Catalog.BoardStats,Bool,Band.catalog,from_grid,stats,
        Equal.sym(Catalog.BoardStats,stats,from_grid,Board.codec_row_sweep_joined_catalog_measure(rows,suffix,done,word)))
      +population = Nat.is_eq(Nat.mod(Count.cells(stats),1n+quota),0n)
      +structural = Bool.and(geometry,Bool.and(fixed,Nat.is_le(Bound.charged(stats),cap)))
      +accepted = Population.accepted(rows,suffix,ctx,Need.need(factors),word)
      +target = Bool.and(fixed,Catalog.structural(key,bits))
      Equal.trans(Bool,accepted,Bool.and(Residue.succeeded(suffix,result),population),target,residue,
        Equal.trans(Bool,Bool.and(Residue.succeeded(suffix,result),population),Bool.and(structural,population),target,
          Equal.cong(Bool,Bool,b => Bool.and(b,population),Residue.succeeded(suffix,result),structural,
            Equal.trans(Bool,Residue.succeeded(suffix,result),Admission.replay_succeeds(suffix,ctx,decoded),structural,
              replay_present(suffix,result),replay)),
          finish_gate(width,cap,geometry,fixed,stats,1n+quota,rows_exact,NativeProof.catalog_modulus(Native.catalog_remainder(key)))))

def Laws.codec_row_sweep_catalog_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +width = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  +word = Restored.word(seen,open,suffix,upper,lower,rest)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(width,playable,rows,cap,valid),{==})
  at_state(rows,open,suffix,playable,cap,done,word,state,
    LiveReplay.codec_row_sweep_live_replay_admission(seen,bottom,suffix,playable,cap,LiveResidue.quota(key),done,upper,word,valid),
    LiveResidue.codec_row_sweep_live_restored_residue(seen,bottom,suffix,playable,cap,done,upper,lower,rest,fits))

def remove_fixed(+rows: Nat,+open: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,+done: +List<Word(rows)>,
  +word: Word(Nat.mul(1n+suffix,rows)),state: Residual.State,
  gate: Laws.CatalogGate(rows,open,suffix,playable,cap,done,word,state),
  fixed: Fixed.FixedAt(rows,open,suffix,LiveResidue.quota(Live.key(rows,suffix,done,playable,cap)),word,True{},state)) ->
  Laws.ExactCatalogGate(rows,open,suffix,Live.key(rows,suffix,done,playable,cap),word,Laws.packed_bits(rows,suffix,done,word),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +key = Live.key(rows,suffix,done,playable,cap)
      +quota = LiveResidue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +ctx = Trace.factor_context(quota,factors)
      +pending = Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))
      +pins = Replay.fixed_cells(rows,suffix,pending,ctx,0n)
      +whole = Live.prepend_columns(rows,suffix,done,word)
      +bits = Codec.collect(Nat.mul(Live.columns(rows,suffix,done),rows),[],whole)
      +structural = Catalog.structural(key,bits)
      Equal.trans(Bool,Population.accepted(rows,suffix,ctx,Need.need(factors),word),Bool.and(pins,structural),structural,gate,
        Equal.cong(Bool,Bool,ok => Bool.and(ok,structural),pins,True{},fixed))

def Laws.codec_row_sweep_exact_catalog_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +key = Live.key(rows,suffix,done,playable,cap)
  +word = Restored.word(seen,open,suffix,upper,lower,rest)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  remove_fixed(rows,open,suffix,playable,cap,done,word,state,
    Laws.codec_row_sweep_catalog_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid),
    Fixed.codec_row_sweep_restored_fixed(seen,bottom,suffix,playable,cap,LiveResidue.quota(key),done,upper,lower,rest,valid))

def Laws.codec_row_sweep_exact_leaf_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +key = Live.key(rows,suffix,done,playable,cap)
  +word = Restored.word(seen,open,suffix,upper,lower,rest)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  %Buffer.codec_row_sweep_restored_leaf_buffer(seen,open,suffix,done,upper,lower,rest) :
    Laws.ExactCatalogGate(rows,open,suffix,key,word,_,state)
  Laws.codec_row_sweep_exact_catalog_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid)
