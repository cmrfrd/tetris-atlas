import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecFreeBoardResidue.bend as FilterProof
import ./CodecFreeBoardResidueLaws.bend as Filter
import ./CodecFreeCatalogLaws.bend as Laws
import ./CodecFreeHistoryLaws.bend as Histories
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeReplayLaws.bend as Probe
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofBandRows.bend as Band
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepBoardAlignment.bend as AlignProof
import ./CodecRowSweepBoardAlignmentLaws.bend as Align
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepCatalogReplay.bend as CatalogProof
import ./CodecRowSweepCatalogReplayLaws.bend as Original
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepLiveAdmission.bend as LiveProof
import ./CodecRowSweepLiveAdmissionLaws.bend as LiveAdmission
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as LiveResidue
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFree.bend as FreeProof
import ./CodecRowSweepNativeFreeLaws.bend as NativeFree
import ./CodecRowSweepNativeUntracked.bend as CapProof
import ./CodecRowSweepNativeUntrackedLaws.bend as Cap
import ./CodecRowSweepOccurrence.bend as MatchProof
import ./CodecRowSweepPrefixAcceptanceLaws.bend as Admission
import ./CodecRowSweepPrefixGeometryLaws.bend as Prefix
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWholeBudgetLaws.bend as Budget
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecRowSweepWordsLaws.bend as Words
import ./CodecWide.bend as Wide
import ./CodecWordPopulationLaws.bend as Ref

def uncap(context: Trace.Context) -> Trace.Context:
  Trace.Context{_,quota,ones,zeros,full,occupied} = context
  Trace.Context{0n,quota,ones,zeros,full,occupied}

def omit_cap(+n: Nat,+radix: Native.Radix,+context: Trace.Context,layout: Histories.Layout(n),+at: Nat) ->
  {Probe.replay(n,radix,uncap(context),layout,at) == Probe.replay(n,radix,context,layout,at) : Probe.Status}:
  match context layout:
    case _ Nil{}: {==}
    case Trace.Context{+cap,+quota,+ones,+zeros,+full,+occupied} Con{WCon{+fill,+cells},+more}:
      +context : Trace.Context = Trace.Context{cap,quota,ones,zeros,full,occupied}
      +row = Trace.row(context,at)
      Equal.cong(Probe.Status,Probe.Status,prior => Probe.row_step(n,Native.quota(radix),row,fill,cells,prior),
        Probe.replay(n,radix,uncap(context),more,1n+at),Probe.replay(n,radix,context,more,1n+at),omit_cap(n,radix,context,more,1n+at))

def flip_eq(a: Nat,b: Nat) -> {Nat.is_eq(a,b) == Nat.is_eq(b,a) : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n++k 1n++j: flip_eq(k,j)

def and_unit(a: Bool) -> {Bool.and(a,True{}) == a : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def supplied_alignment(+rows: Nat,+done: +List<Word(rows)>,+radix: Native.Radix,+prefix: Factored.Prefix,
  +fits: {Nat.is_le(rows,32n) == True{} : Bool},
  equal: {Trace.factor_context(Native.quota(radix),prefix) ==
    Prefix.prefix_context(rows,done,Bound.restored_cap(prefix),Native.quota(radix),LiveProof.fixed_ones(prefix),LiveProof.fixed_zeros(prefix)) : Trace.Context}) ->
  Board.Aligned(rows,List.length(&2,Word(rows),done),
    Grid.transpose(List.length(&2,Word(rows),done),rows,Completed.columns(rows,done)),Trace.factor_context(Native.quota(radix),prefix),0n):
  +width = List.length(&2,Word(rows),done)
  +closed = Grid.transpose(width,rows,Completed.columns(rows,done))
  +quota = Native.quota(radix)
  +cap = Bound.restored_cap(prefix)
  +ones = LiveProof.fixed_ones(prefix)
  +zeros = LiveProof.fixed_zeros(prefix)
  +actual = Trace.factor_context(quota,prefix)
  +folded = Prefix.prefix_context(rows,done,cap,quota,ones,zeros)
  +model = Align.context(rows,width,closed,cap,quota,ones,zeros)
  +expose = Equal.trans(Trace.Context,actual,folded,model,equal,
    Prefix.codec_row_sweep_prefix_context(rows,done,cap,quota,ones,zeros))
  %Equal.sym(Trace.Context,actual,model,expose) : Board.Aligned(rows,width,closed,_,0n)
  Align.codec_row_sweep_board_alignment(rows,width,closed,cap,quota,ones,zeros,fits)

def replay_vote(+n: Nat,+radix: Native.Radix,+context: Trace.Context,+layout: Histories.Layout(n),+need: Nat) -> Nat:
  +status = Probe.replay(n,radix,context,layout,0n)
  Bool.pick(Nat,Nat.is_eq(need,Probe.residue(status)),Probe.mass(status),0n)

def exposed_vote(+rows: Nat,+suffix: Nat,+done: +List<Word(rows)>,+radix: Native.Radix,+context: Trace.Context,+need: Nat,
  +word: Word(Nat.mul(1n+suffix,rows)),+fits: {Nat.is_le(rows,32n) == True{} : Bool},
  aligned: Board.Aligned(rows,List.length(&2,Word(rows),done),
    Grid.transpose(List.length(&2,Word(rows),done),rows,Completed.columns(rows,done)),context,0n)) ->
  {replay_vote(suffix,radix,uncap(context),Words.decode(rows,1n+suffix,word),need) ==
    Free.flag(Bool.and(
      Bool.and(Admission.joined_geometry(rows,suffix,done,Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))),
        Replay.fixed_cells(rows,suffix,Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word)),context,0n)),
      Nat.is_eq(Nat.mod(Residue.catalog_cells(rows,1n+suffix,word),1n+Native.quota(radix)),need))) : Nat}:
  +width = List.length(&2,Word(rows),done)
  +closed = Grid.transpose(width,rows,Completed.columns(rows,done))
  +layout = Words.decode(rows,1n+suffix,word)
  +pending = Words.to_grid(rows,1n+suffix,layout)
  +physical = Grid.row_words(rows,1n+suffix,pending)
  +above = Board.board_geometry(rows,width,suffix,closed,pending)
  +geometry = Admission.joined_geometry(rows,suffix,done,pending)
  +fixed = Replay.fixed_cells(rows,suffix,pending,context,0n)
  +quota = Native.quota(radix)
  +mod = {1n+quota : Nat}
  +joined = Plane.join_rows(rows,width,1n+suffix,closed,pending)
  +total = Nat.mod(Residue.cells(1n+suffix,physical),mod)
  +raw = Nat.mod(Residue.cells(1n+suffix,layout),mod)
  +catalog = Nat.mod(Residue.catalog_cells(rows,1n+suffix,word),mod)
  +heights = Words.codec_row_sweep_decode_grid_rows(rows,1n+suffix,word)
  +start = replay_vote(suffix,radix,uncap(context),layout,need)
  +native = replay_vote(suffix,radix,context,layout,need)
  +read = replay_vote(suffix,radix,context,physical,need)
  +gate = Free.flag(Bool.and(Bool.and(above,fixed),Nat.is_eq(need,total)))
  +target = Free.flag(Bool.and(Bool.and(geometry,fixed),Nat.is_eq(catalog,need)))
  +total_exact = Equal.trans(Nat,total,raw,catalog,
    Equal.cong(Histories.Layout(suffix),Nat,x => Nat.mod(Residue.cells(1n+suffix,x),mod),physical,layout,heights),
    Equal.cong(Nat,Nat,x => Nat.mod(x,mod),Residue.cells(1n+suffix,layout),Residue.catalog_cells(rows,1n+suffix,word),
      Equal.sym(Nat,Residue.catalog_cells(rows,1n+suffix,word),Residue.cells(1n+suffix,layout),
        Residue.codec_row_sweep_catalog_cell_count(rows,1n+suffix,word,fits))))
  Equal.trans(Nat,start,native,target,
    Equal.cong(Probe.Status,Nat,status => Bool.pick(Nat,Nat.is_eq(need,Probe.residue(status)),Probe.mass(status),0n),
      Probe.replay(suffix,radix,uncap(context),layout,0n),Probe.replay(suffix,radix,context,layout,0n),omit_cap(suffix,radix,context,layout,0n)),
    Equal.trans(Nat,native,read,target,
      Equal.cong(Histories.Layout(suffix),Nat,x => replay_vote(suffix,radix,context,x,need),layout,physical,
        Equal.sym(Histories.Layout(suffix),physical,layout,heights)),
      Equal.trans(Nat,read,gate,target,
        Filter.codec_free_board_filter(rows,width,suffix,closed,pending,radix,context,0n,need,aligned),
        Equal.trans(Nat,gate,Free.flag(Bool.and(Bool.and(geometry,fixed),Nat.is_eq(need,total))),target,
          Equal.cong(Bool,Nat,g => Free.flag(Bool.and(Bool.and(g,fixed),Nat.is_eq(need,total))),above,geometry,
            Equal.sym(Bool,geometry,above,AlignProof.catalog_exact(rows,width,suffix,joined,fits))),
          Equal.cong(Bool,Nat,x => Free.flag(Bool.and(Bool.and(geometry,fixed),x)),Nat.is_eq(need,total),Nat.is_eq(catalog,need),
            Equal.trans(Bool,Nat.is_eq(need,total),Nat.is_eq(total,need),Nat.is_eq(catalog,need),flip_eq(need,total),
              Equal.cong(Nat,Bool,r => Nat.is_eq(r,need),total,catalog,total_exact)))))))

def finish_vote(+rows: Nat,+suffix: Nat,+done: +List<Word(rows)>,+radix: Native.Radix,+context: Trace.Context,+need: Nat,
  +word: Word(Nat.mul(1n+suffix,rows)),+fits: {Nat.is_le(rows,32n) == True{} : Bool},
  modulus: {Residue.modulus(context) == 1n+Native.quota(radix) : Nat},
  aligned: Board.Aligned(rows,List.length(&2,Word(rows),done),
    Grid.transpose(List.length(&2,Word(rows),done),rows,Completed.columns(rows,done)),context,0n),
  +paid: Bool,paid_ok: {paid == True{} : Bool},
  replay: {Admission.replay_succeeds(suffix,context,Words.decode(rows,1n+suffix,word)) ==
    Bool.and(Admission.joined_geometry(rows,suffix,done,Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word))),
      Bool.and(Replay.fixed_cells(rows,suffix,Words.to_grid(rows,1n+suffix,Words.decode(rows,1n+suffix,word)),context,0n),paid)) : Bool}) ->
  {replay_vote(suffix,radix,uncap(context),Words.decode(rows,1n+suffix,word),need) ==
    Free.flag(Population.accepted(rows,suffix,context,need,word)) : Nat}:
  +layout = Words.decode(rows,1n+suffix,word)
  +pending = Words.to_grid(rows,1n+suffix,layout)
  +geometry = Admission.joined_geometry(rows,suffix,done,pending)
  +fixed = Replay.fixed_cells(rows,suffix,pending,context,0n)
  +total = Residue.catalog_cells(rows,1n+suffix,word)
  +mod = {1n+Native.quota(radix) : Nat}
  +required = Nat.is_eq(Nat.mod(total,mod),need)
  +actual = Nat.is_eq(Nat.mod(total,Residue.modulus(context)),need)
  +report = Replay.replay(suffix,context,layout,0n)
  +admitted = Residue.succeeded(suffix,report)
  +unrestricted = Bool.and(Bool.and(geometry,fixed),required)
  +tracked = Population.accepted(rows,suffix,context,need,word)
  +exact_fixed = Equal.trans(Bool,Bool.and(fixed,paid),Bool.and(fixed,True{}),fixed,
    Equal.cong(Bool,Bool,Bool.and(fixed),paid,True{},paid_ok),and_unit(fixed))
  +admitted_exact = Equal.trans(Bool,admitted,Admission.replay_succeeds(suffix,context,layout),Bool.and(geometry,fixed),
    CatalogProof.replay_present(suffix,report),
    Equal.trans(Bool,Admission.replay_succeeds(suffix,context,layout),Bool.and(geometry,Bool.and(fixed,paid)),Bool.and(geometry,fixed),
      replay,Equal.cong(Bool,Bool,Bool.and(geometry),Bool.and(fixed,paid),fixed,exact_fixed)))
  Equal.trans(Nat,replay_vote(suffix,radix,uncap(context),layout,need),Free.flag(unrestricted),Free.flag(tracked),
    exposed_vote(rows,suffix,done,radix,context,need,word,fits,aligned),
    Equal.cong(Bool,Nat,Free.flag,unrestricted,tracked,
      Equal.sym(Bool,tracked,unrestricted,Equal.trans(Bool,tracked,Bool.and(admitted,actual),unrestricted,
        Residue.codec_row_sweep_catalog_residue_gate(rows,suffix,context,need,word,fits),
        Band.and_cong(admitted,actual,Bool.and(geometry,fixed),required,admitted_exact,
          Equal.cong(Nat,Bool,m => Nat.is_eq(Nat.mod(total,m),need),Residue.modulus(context),mod,modulus))))))

def context_modulus(+quota: Nat,prefix: Factored.Prefix) ->
  {Residue.modulus(Trace.factor_context(quota,prefix)) == 1n+quota : Nat}:
  match prefix:
    case Factored.TailFactors{_,_,_,_,_,_,_,_,_}: {==}

def live_leaf(+rows: Nat,+bottom: Nat,+suffix: Nat,+playable: Nat,+cap: Nat,+done: +List<Word(rows)>,
  +seen: U32,+word: Word(Nat.mul(1n+suffix,rows)),+bits: +List<Bool>,state: Residual.State,
  +fits: {Nat.is_le(rows,32n) == True{} : Bool},
  masks: Columns.Seen(Live.with_current(Columns.masks(rows,done,Columns.seed(rows),0),seen),state),
  admission: LiveAdmission.AdmissionAt(rows,1n+bottom,suffix,LiveResidue.quota(Live.key(rows,suffix,done,playable,cap)),cap,done,word,state),
  paid: Cap.CatalogAllowed(rows,bottom,suffix,Live.key(rows,suffix,done,playable,cap),Budget.word_holes(rows,Live.columns(rows,suffix,done),
    Live.prepend_columns(rows,suffix,done,word)),cap,state),
  leaf: Original.ExactCatalogGate(rows,1n+bottom,suffix,Live.key(rows,suffix,done,playable,cap),word,bits,state)) ->
  Laws.AtLeaf(rows,bottom,suffix,Live.key(rows,suffix,done,playable,cap),word,bits,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +key = Live.key(rows,suffix,done,playable,cap)
      +radix = Native.select(Native.catalog_remainder(key))
      +quota = Native.quota(radix)
      +mod = {1n+quota : Nat}
      +prefix = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +context = Trace.factor_context(quota,prefix)
      +layout = Words.decode(rows,1n+suffix,word)
      +need = Need.need(prefix)
      +actual = Copies.copies(suffix,layout,NativeFree.histories(rows,suffix,radix,prefix))
      +vote = replay_vote(suffix,radix,uncap(context),layout,need)
      +tracked = Population.accepted(rows,suffix,context,need,word)
      +budget = Nat.is_le(Budget.word_holes(rows,Live.columns(rows,suffix,done),Live.prepend_columns(rows,suffix,done,word)),cap)
      +exact = LiveProof.context_exact(rows,1n+bottom,suffix,quota,common,occupied,current,left,residue,
        Columns.masks(rows,done,Columns.seed(rows),0),seen,masks)
      +result = Codec.size(Catalog.structural(key,bits))
      disabled =>
        Equal.trans(Nat,actual,vote,result,Probe.codec_free_replay_occurrences(suffix,rows,radix,uncap(context),layout,need,
          Words.codec_row_sweep_decoded_height(rows,1n+suffix,word),
          Wide.division_remainder_fits(quota,Nat.sub(Nat.add(Cells.column_count(current),mod),U32.to_nat(residue)))),
          Equal.trans(Nat,vote,Free.flag(tracked),result,
            finish_vote(rows,suffix,done,radix,context,need,word,fits,context_modulus(quota,prefix),
              supplied_alignment(rows,done,radix,prefix,fits,exact),budget,paid(disabled),admission),
            Equal.trans(Nat,Free.flag(tracked),Codec.size(tracked),result,MatchProof.as_size(tracked),
              Equal.cong(Bool,Nat,Codec.size,tracked,Catalog.structural(key,bits),leaf))))

def Laws.codec_free_catalog_leaf_occurrence(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +width = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(key,prefix)
  +word = Restored.word(seen,open,suffix,upper,lower,rest)
  +tail = Nat.mul(suffix,rows)
  +bits = Codec.collect(Nat.add(open,tail),Ref.seen(Route.grow(prefix,Ref.Root{})),Join.join(open,tail,lower,rest))
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(width,playable,rows,cap,valid),{==})
  live_leaf(rows,bottom,suffix,playable,cap,done,Charge.pack_prefix(seen,0,upper),word,bits,state,fits,
    Live.codec_row_sweep_live_column_masks(seen,bottom,suffix,playable,cap,done,upper),
    LiveAdmission.codec_row_sweep_live_replay_admission(seen,bottom,suffix,playable,cap,LiveResidue.quota(key),done,upper,word,valid),
    Cap.codec_row_sweep_native_untracked_catalog_budget(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid),
    Original.codec_row_sweep_exact_leaf_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid))
