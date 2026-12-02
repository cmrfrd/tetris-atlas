import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Native
import ./CodecRoofCanonicalReadout.bend as Readout
import ./CodecRoofCanonicalWeight.bend as HistogramProof
import ./CodecRoofCanonicalWeightLaws.bend as Histogram
import ./CodecRoofCorrectionCount.bend as Count
import ./CodecRoofCorrectionCountLaws.bend as Weighted
import ./CodecRoofDot.bend as Dot
import ./CodecRoofRangeMasks.bend as Masks
import ./CodecRoofRangeReadoutLaws.bend as Laws
import ./CodecRoofRangeWords.bend as WordsProof
import ./CodecRoofRangeWordsLaws.bend as Range
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofStageBudget.bend as Bounds
import ./CodecRoofUpperWordsLaws.bend as Words

def keep_code(pass: Bool,+byte: Upper.Byte,+tail: +List<Upper.Byte>,
  byte_ok: Count.InBand(8n,Upper.codes([byte])),rest_ok: Count.InBand(8n,Upper.codes(tail))) ->
  Count.InBand(8n,Upper.codes(List.filter.put(Upper.Byte,byte,tail,pass))):
  match pass byte:
    case False{} _: rest_ok
    case True{} Upper.Byte{_,_,_}:
      (known,_) = byte_ok
      (known,rest_ok)

def below_codes(+limit: Nat,choices: +List<Upper.Byte>,ready: Count.InBand(8n,Upper.codes(choices))) ->
  Count.InBand(8n,Upper.codes(Native.below(limit,choices))):
  match choices:
    case Nil{}: Unit{}
    case Con{Upper.Byte{+bits,+holes,+cells},+tail}:
      (first,later) = ready
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      keep_code(Native.accepts(limit,byte),byte,Native.below(limit,tail),(first,Unit{}),below_codes(limit,tail,later))

def codes_remain(column: Nat,+limit: Nat,source: +List<Upper.Stage>,ready: Count.StageFit(source)) ->
  Count.StageFit(Range.stages(column,limit,source)):
  match column source:
    case _ Nil{}: Unit{}
    case 0n Con{Upper.Stage{options,_},_}:
      (first,later) = ready
      (below_codes(limit,options,first),later)
    case 1n+k Con{Upper.Stage{_,_},tail}:
      (first,later) = ready
      (first,codes_remain(k,limit,tail,later))

def bounded_bytes_remain(column: Nat,+limit: Nat,source: +List<Upper.Stage>,ready: Bounds.StageFit(source)) ->
  Bounds.StageFit(Range.stages(column,limit,source)):
  match column source:
    case _ Nil{}: Unit{}
    case 0n Con{Upper.Stage{options,_},_}:
      (first,later) = ready
      (Masks.below_bounded(limit,options,first),later)
    case 1n+k Con{Upper.Stage{_,_},tail}:
      (first,later) = ready
      (first,bounded_bytes_remain(k,limit,tail,later))

def width_remains(column: Nat,+limit: Nat,source: +List<Upper.Stage>) ->
  {List.length(&2,Upper.Stage,Range.stages(column,limit,source)) == List.length(&2,Upper.Stage,source) : Nat}:
  match column source:
    case _ Nil{}: {==}
    case 0n Con{Upper.Stage{_,_},_}: {==}
    case 1n+k Con{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Upper.Stage,Range.stages(k,limit,tail)),
        List.length(&2,Upper.Stage,tail),width_remains(k,limit,tail))

def total_fits(+column: Nat,+limit: Nat,+source: +List<Upper.Stage>,ready: Bounds.Fits(0n,source)) ->
  Bounds.Fits(0n,Range.stages(column,limit,source)):
  %Equal.sym(Nat,List.length(&2,Upper.Stage,Range.stages(column,limit,source)),List.length(&2,Upper.Stage,source),
      width_remains(column,limit,source)) : {Nat.is_le(Nat.mul(_,7n),70n) == True{} : Bool}
  ready

def narrower(+window: Laws.FilteredScan) -> Histogram.Scan:
  Laws.FilteredScan{column,limit,Histogram.Scan{leaf,+source,active}} = window
  Histogram.Scan{leaf,Range.stages(column,limit,source),Range.options(column,limit,active)}

def narrow_count(+window: Laws.FilteredScan,+holes: Nat,+odd: Bool) -> Nat:
  Histogram.count(narrower(window),holes,odd)

def same_lower(+window: Laws.FilteredScan,+holes: Nat,+odd: Bool) ->
  {Laws.lower(window,holes,odd) == Histogram.scan_weight(narrower(window),holes,odd) : Nat}:
  match window:
    case Laws.FilteredScan{_,_,Histogram.Scan{Histogram.Leaf{_,_,_,_},_,_}}: {==}

def count_matches(+window: Laws.FilteredScan,+holes: Nat,+odd: Bool) ->
  {narrow_count(window,holes,odd) == Laws.count(window,holes,odd) : Nat}:
  match window:
    case Laws.FilteredScan{+column,+limit,Histogram.Scan{Histogram.Leaf{+model,+cap,+border,+cursor},+source,+active}}:
      +current : Laws.FilteredScan = Laws.FilteredScan{column,limit,Histogram.Scan{Histogram.Leaf{model,cap,border,cursor},source,active}}
      +scan = narrower(current)
      +query = Histogram.query(cap,border,holes,odd)
      +raw = Words.enumerate(source,active,cursor,query)
      +after = Words.enumerate(Range.stages(column,limit,source),Range.options(column,limit,active),cursor,query)
      +length = List.length(&2,Words.Layout(),after)
      Equal.trans(Nat,narrow_count(current,holes,odd),length,Laws.count(current,holes,odd),
        Equal.sym(Nat,length,narrow_count(current,holes,odd),Readout.counts_layouts(scan,holes,odd)),
        Equal.cong(+List<Words.Layout()>,Nat,List.length(&2,Words.Layout()),after,Range.select(column,limit,raw),
          Range.codec_roof_range_upper_words(column,limit,source,active,cursor,query)))

def same_sum(+window: Laws.FilteredScan,+scan: Histogram.Scan,+size: Nat,same: {scan == narrower(window) : Histogram.Scan}) ->
  {Histogram.total(scan,size) == Laws.sum(window,size) : Nat}:
  +filtered = Dot.dot(~Laws.FilteredScan,~narrow_count,~Laws.lower,window,size)
  Equal.trans(Nat,Histogram.total(scan,size),Histogram.total(narrower(window),size),Laws.sum(window,size),
    Equal.cong(Histogram.Scan,Nat,scan => Histogram.total(scan,size),scan,narrower(window),same),
    Equal.trans(Nat,Histogram.total(narrower(window),size),filtered,Laws.sum(window,size),
      Equal.sym(Nat,filtered,Histogram.total(narrower(window),size),
        Dot.project(~Laws.FilteredScan,~Histogram.Scan,~narrower,~Histogram.count,~Laws.lower,~Histogram.scan_weight,~same_lower,window,size)),
      Dot.congruent(~Laws.FilteredScan,~narrow_count,~Laws.count,~Laws.lower,~count_matches,window,size)))

def options_match(+leaf: Histogram.Leaf,+column: Nat,+limit: Nat,+source: +List<Upper.Stage>) ->
  {Histogram.Scan{leaf,Range.stages(column,limit,source),Upper.head_options(Range.stages(column,limit,source))} ==
    narrower(Laws.FilteredScan{column,limit,Histogram.Scan{leaf,source,Upper.head_options(source)}}) : Histogram.Scan}:
  +stage = Range.stages(column,limit,source)
  +plain = Range.options(column,limit,Upper.head_options(source))
  +active = Upper.head_options(stage)
  Equal.cong(+List<Upper.Byte>,Histogram.Scan,options => Histogram.Scan{leaf,stage,options},active,plain,
    Equal.sym(+List<Upper.Byte>,plain,active,WordsProof.options_stages(column,limit,source)))

def Laws.codec_roof_range_readout_exact(model,cap,border,source,column,limit,codes,fit,bounded):
  +schedule = Range.stages(column,limit,source)
  +room : Nat = 1n+Nat.min(70n,cap)
  +scan : Histogram.Scan = Histogram.Scan{Histogram.Leaf{model,cap,border,Upper.initial()},schedule,Upper.head_options(schedule)}
  +window : Laws.FilteredScan = Laws.FilteredScan{column,limit,Histogram.Scan{Histogram.Leaf{model,cap,border,Upper.initial()},source,Upper.head_options(source)}}
  +weight = Weighted.weighted(model,cap,border,schedule,Upper.head_options(schedule),Upper.initial())
  Equal.trans(Nat,Row.count(7n,0,0,Relaxed.from_stages(Relaxed.Query{model,cap,border},schedule)),weight,Laws.sum(window,room),
    Count.initial_sum(model,cap,border,schedule,codes_remain(column,limit,source,codes)),
    Equal.trans(Nat,weight,Histogram.total(scan,room),Laws.sum(window,room),
      Equal.sym(Nat,Histogram.total(scan,room),weight,
        Histogram.codec_roof_canonical_histogram_weight_exact(model,cap,border,schedule,total_fits(column,limit,source,fit),
          bounded_bytes_remain(column,limit,source,bounded))),
      same_sum(window,scan,room,options_match(Histogram.Leaf{model,cap,border,Upper.initial()},column,limit,source))))
