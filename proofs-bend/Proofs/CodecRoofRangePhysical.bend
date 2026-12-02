import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Native
import ../Tetris/Game.bend as Game
import ./CodecQuery.bend as Query
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBands.bend as BandProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofBoardPairsLaws.bend as Pair
import ./CodecRoofCorrectionCount.bend as Count
import ./CodecRoofGridPopulation.bend as PopulationProof
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofPairCarrier.bend as CarrierProof
import ./CodecRoofPairCarrierLaws.bend as Carrier
import ./CodecRoofRangeCorrection.bend as RowProof
import ./CodecRoofRangeCorrectionLaws.bend as Correction
import ./CodecRoofRangeModel.bend as RangeModel
import ./CodecRoofRangePairs.bend as PairProof
import ./CodecRoofRangePairsLaws.bend as Pairs
import ./CodecRoofRangePhysicalLaws.bend as Laws
import ./CodecRoofRangeReadoutLaws.bend as Readout
import ./CodecRoofRangeWordsLaws.bend as Words
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentative.bend as RepresentativeProof
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofStageBudget.bend as Bounds
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def PackedPairs(items: +List<Pair.BandPair>) -> Data:
  Lower.All(~Lower.Size,~Pair.BandPair,~Carrier.Reconstructed,Lower.Size{12n,10n},items)

def restored_count(+column: Nat,+limit: Nat,pairs: +List<Pair.BandPair>,represented: PackedPairs(pairs)) ->
  {Laws.count(column,limit,Population.restore_all(12n,10n,pairs)) == Pairs.total(column,limit,pairs) : Nat}:
  match pairs:
    case Nil{}: {==}
    case Con{+head,+tail}:
      (known,rest) = represented
      +board = Carrier.reconstruct(12n,10n,head)
      +repacked = Carrier.project(12n,10n,board)
      +checked = Codec.size(Pairs.admits(column,limit,repacked))
      +expected = Codec.size(Pairs.admits(column,limit,head))
      +remaining = Laws.count(column,limit,Population.restore_all(12n,10n,tail))
      +after = Pairs.total(column,limit,tail)
      Query.sum_exact(checked,remaining,expected,after,
        Equal.cong(Pair.BandPair,Nat,pair => Codec.size(Pairs.admits(column,limit,pair)),repacked,head,
          Carrier.codec_roof_pair_raw_roundtrip(12n,10n,head,known)),restored_count(column,limit,tail,rest))

def schedule_sum(+prefix: +List<Bool>,+cap: Nat,+column: Nat,+limit: Nat,+shapes: +List<+List<Game.Shape>>,+border: Frontier.Border) ->
  {Row.count(7n,0,0,Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,border},
      Upper.stages(Native.narrow(column,limit,Upper.columns(Upper.masks(10n,prefix))),shapes))) ==
    Readout.sum(Pairs.scan(prefix,cap,column,limit,
      Assembly.assemble(12n,10n,1n+Join.area(12n,10n),Upper.masks(10n,prefix),Assembly.Seed{}),Frontier.Plan{shapes,border}),
      1n+Terms.max_holes(cap)) : Nat}:
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +ordinary = Upper.stages(columns,shapes)
  +typed = Words.stages(column,limit,ordinary)
  +scheduled = Upper.stages(Native.narrow(column,limit,columns),shapes)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +query : Relaxed.Query = Relaxed.Query{model,cap,border}
  +scan = Pairs.scan(prefix,cap,column,limit,Assembly.assemble(12n,10n,1n+Join.area(12n,10n),fixed,Assembly.Seed{}),Frontier.Plan{shapes,border})
  +n : Nat = 1n+Terms.max_holes(cap)
  Equal.trans(Nat,Row.count(7n,0,0,Relaxed.from_stages(query,scheduled)),Row.count(7n,0,0,Relaxed.from_stages(query,typed)),
    Readout.sum(scan,n),
    Equal.cong(+List<Upper.Stage>,Nat,schedule => Row.count(7n,0,0,Relaxed.from_stages(query,schedule)),scheduled,typed,
      Words.codec_roof_range_compiled_stages(column,limit,columns,shapes)),
    Readout.codec_roof_range_readout_exact(model,cap,border,ordinary,column,limit,Count.stage_fit(fixed,shapes),
      Bounds.prefix_budget(prefix,shapes),Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,shapes)))

def assembly_slots() -> {1n+Join.area(12n,10n) == 121n : Nat}:
  {==}

def corrected_sum(+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,+column: Nat,+limit: Nat,plan: Frontier.Plan) ->
  {Row.count(7n,0,0,Correction.items_with(RangeModel.context(prefix,cap,fuel,column,limit),plan)) ==
    Readout.sum(Pairs.scan(prefix,cap,column,limit,Assembly.assemble(12n,10n,121n,Upper.masks(10n,prefix),Assembly.Seed{}),plan),
      1n+Terms.max_holes(cap)) : Nat}:
  Frontier.Plan{+shapes,+border} = plan
  %assembly_slots() :
    {Row.count(7n,0,0,Correction.items_with(RangeModel.context(prefix,cap,fuel,column,limit),Frontier.Plan{shapes,border})) ==
      Readout.sum(Pairs.scan(prefix,cap,column,limit,Assembly.assemble(12n,10n,_,Upper.masks(10n,prefix),Assembly.Seed{}),Frontier.Plan{shapes,border}),
        1n+Terms.max_holes(cap)) : Nat}
  schedule_sum(prefix,cap,column,limit,shapes,border)

def matching_pairs(+prefix: +List<Bool>,+cap: Nat,+column: Nat,+limit: Nat) ->
  {Laws.physical(prefix,cap,column,limit) == Pairs.total(column,limit,Pair.all_pairs(prefix,12n,10n,cap,Upper.masks(10n,prefix))) : Nat}:
  restored_count(column,limit,Pair.all_pairs(prefix,12n,10n,cap,Upper.masks(10n,prefix)),Carrier.codec_roof_full_pair_carriers(prefix,12n,cap))

def Laws.codec_roof_range_physical_count(prefix,cap,fuel,column,limit):
  +pairs = Pairs.total(column,limit,Pair.all_pairs(prefix,12n,10n,cap,Upper.masks(10n,prefix)))
  +physical = Laws.physical(prefix,cap,column,limit)
  +model = Pairs.model(prefix,cap,column,limit)
  +row = Row.model(~Native.Query,~Correction.items,RangeModel.context(prefix,cap,fuel,column,limit),7n,0,0)
  Equal.trans(Nat,row,model,physical,corrected_sum(prefix,cap,fuel,column,limit,Frontier.compile()),
    Equal.sym(Nat,physical,model,Equal.trans(Nat,physical,pairs,model,
      matching_pairs(prefix,cap,column,limit),Pairs.codec_roof_range_pairs_exact(prefix,cap,column,limit))))

def Laws.codec_roof_range_physical_cutoff(column,limit,board):
  Equal.cong(+List<U32>,Bool,layout => Words.admits(column,limit,layout),
    Bands.native_upper(10n,12n,8n,board),Upper.shifted_layout(12n,Grid.native_columns(10n,20n,board)),
    Bands.codec_roof_bands_native_upper(10n,12n,8n,board,{==}))
