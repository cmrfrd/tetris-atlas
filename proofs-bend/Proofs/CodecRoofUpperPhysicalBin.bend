import Base
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofEmitBounds.bend as EmitProof
import ./CodecRoofEmitBoundsLaws.bend as Emit
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofLabelRead.bend as LabelProof
import ./CodecRoofLabelReadLaws.bend as Label
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperTrace.bend as TraceProof
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq
import ./ParityResidue.bend as Residue
import ./CodecRoofUpperPhysicalBinLaws.bend as Laws

def residue_bit(+cells: Nat) -> {Residue.bit(Nat.mod(cells,2n)) == Residue.bit(cells) : Bool}:
  +odd = Residue.bit(cells)
  +mod = Nat.mod(cells,2n)
  +one = Bool.pick(Nat,odd,1n,0n)
  Equal.trans(Bool,Residue.bit(mod),Residue.bit(one),odd,
    Equal.cong(Nat,Bool,Residue.bit,mod,one,Residue.canonical(cells)),Residue.parity_cell(odd))

def cursor_indicates(+cap: Nat,+border: Frontier.Border,+wanted: Nat,+expected: Bool,+cursor: Upper.Cursor,+holes: Nat,+cells: Nat,
  count: {Cursor.spent(cursor) == holes : Nat},parity: {Cursor.parity(cursor) == Nat.mod(cells,2n) : Nat}) ->
  {Bin.selected(Bin.Bin{cap,border,wanted,expected},cursor) ==
    Laws.accepted(Bin.Bin{cap,border,wanted,expected},Options.Metrics{holes,cells},cursor) : Nat}:
  match cursor:
    case Upper.Cursor{+tail,+runs,+common,+occupied,+old_holes,+old_cells}:
      +whole : Upper.Cursor = Upper.Cursor{tail,runs,common,occupied,old_holes,old_cells}
      +accept = Upper.terminal(whole,cap,border)
      +a = Nat.is_eq(old_holes,wanted)
      +b = Nat.is_eq(holes,wanted)
      +x = Residue.bit(old_cells)
      +y = Residue.bit(cells)
      +same = Equal.trans(Bool,x,Residue.bit(Nat.mod(cells,2n)),y,
        Equal.cong(Nat,Bool,Residue.bit,old_cells,Nat.mod(cells,2n),parity),residue_bit(cells))
      Equal.trans(Nat,Bin.indicator(accept,a,expected,x),Bin.indicator(accept,b,expected,x),Bin.indicator(accept,b,expected,y),
        Equal.cong(Nat,Nat,n => Bin.indicator(accept,Nat.is_eq(n,wanted),expected,x),old_holes,holes,count),
        Equal.cong(Bool,Nat,v => Bin.indicator(accept,b,expected,v),x,y,same))

def known_label(bin: Bin.Bin,metrics: Options.Metrics,+cursor: Upper.Cursor,proof: Options.Labeled(cursor,metrics)) ->
  {Bin.selected(bin,cursor) == Laws.accepted(bin,metrics,cursor) : Nat}:
  match bin metrics:
    case Bin.Bin{cap,border,wanted,expected} Options.Metrics{holes,cells}:
      (count,parity) = proof
      cursor_indicates(cap,border,wanted,expected,cursor,holes,cells,count,parity)

def observe_measure(query: Raw.Query,+cursor: Upper.Cursor) ->
  {Bool.pick(Nat,Trace.observed(query,Some{cursor}),1n,0n) == Raw.leaf(query,cursor) : Nat}:
  match query:
    case Raw.Query{_,_,_,_}: {==}

def geometry(cursor: Upper.Cursor,bounded: {Nat.is_le(Cursor.spent(cursor),70n) == True{} : Bool}) ->
  {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool}:
  match cursor:
    case Upper.Cursor{_,_,_,_,_,_}: bounded

def apply_read(+bin: Bin.Bin,+depth: Nat,+read: U32,+metrics: Options.Metrics,+cursor: Upper.Cursor,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool},
  +fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +address: {U32.to_nat(read) == Label.index(bin) : Nat},proof: Trace.Measured(Some{cursor},metrics)) ->
  {Bool.pick(Nat,Trace.observed(Label.query(bin,depth,read),Some{cursor}),1n,0n) == Laws.accepted(bin,metrics,cursor) : Nat}:
  (exact,bounded) = proof
  +query = Label.query(bin,depth,read)
  +n = Bool.pick(Nat,Trace.observed(query,Some{cursor}),1n,0n)
  +raw = Raw.leaf(query,cursor)
  +label = Bin.selected(bin,cursor)
  +physical = Laws.accepted(bin,metrics,cursor)
  Equal.trans(Nat,n,raw,physical,observe_measure(query,cursor),
    Equal.trans(Nat,raw,label,physical,Label.codec_roof_cursor_label_read_exact(bin,depth,read,cursor,scope,room,fit,address,geometry(cursor,bounded)),
      known_label(bin,metrics,cursor,exact)))

def interpret(+bin: Bin.Bin,+depth: Nat,+read: U32,+metrics: Options.Metrics,result: Maybe<&2,Upper.Cursor>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool},
  +fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +address: {U32.to_nat(read) == Label.index(bin) : Nat},proof: Trace.Measured(result,metrics)) ->
  {Bool.pick(Nat,Trace.observed(Label.query(bin,depth,read),result),1n,0n) == Laws.selected(bin,metrics,result) : Nat}:
  match result:
    case None{}: {==}
    case Some{+cursor}: apply_read(bin,depth,read,metrics,cursor,scope,room,fit,address,proof)

def reserved_observation(+cap: Nat,+holes: Nat,+odd: Bool,+border: Frontier.Border,+metrics: Options.Metrics,+result: Maybe<&2,Upper.Cursor>,
  proof: Trace.Measured(result,metrics),
  geometric: {Nat.is_le(holes,70n) == True{} : Bool},capped: {Nat.is_le(holes,cap) == True{} : Bool}) ->
  {Bool.pick(Nat,Trace.observed(Label.query(Bin.Bin{cap,border,holes,odd},Packed.slot_depth(Upper.spectrum_slots(cap)),
    U32.from_nat(Bucket.slot(holes,odd))),result),1n,0n) == Laws.selected(Bin.Bin{cap,border,holes,odd},metrics,result) : Nat}:
  +bins = Upper.spectrum_slots(cap)
  +depth = Packed.slot_depth(bins)
  +bound = Bits.word_range(depth)
  +small = Nat.is_le(depth,8n)
  +roomy = Nat.is_le(bins,bound)
  +allocation = Emit.codec_roof_histogram_allocation(cap)
  +scope = A.le_trans(depth,8n,31n,Eq.and_left(small,roomy,allocation),{==})
  +room = Eq.and_right(small,roomy,allocation)
  +s = Bucket.slot(holes,odd)
  +fit = Bucket.slot_fits(holes,odd,bound,EmitProof.shifted_bin_fits(holes,cap,geometric,capped))
  +read = U32.from_nat(s)
  +address = Bits.u32_from_nat_exact(s,A.le_trans(1n+s,bound,Bits.word_range(32n),fit,
    Address.range_monotone(depth,32n,A.le_step(depth,31n,scope))))
  +actual = Equal.trans(Bool,Nat.is_lt(U32.to_nat(read),bound),Nat.is_lt(s,bound),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,bound),U32.to_nat(read),s,address),Address.successor_le_lt(s,bound,fit))
  interpret(Bin.Bin{cap,border,holes,odd},depth,read,metrics,result,scope,room,actual,address,proof)

def Laws.codec_roof_prefix_upper_physical_bin_occurrences(prefix,cap,holes,odd,plan,layout,geometric,capped):
  match plan:
    case Frontier.Plan{+layers,+border}:
      +compiled : Frontier.Plan = Frontier.Plan{layers,border}
      +stages = Words.prefix_schedule(prefix,compiled)
      +choices = Upper.head_options(stages)
      +start = Upper.initial()
      +read = U32.from_nat(Bucket.slot(holes,odd))
      +query = Words.prefix_query(cap,read,compiled)
      +replay = Members.replay(stages,choices,start,query,layout)
      +end = Trace.follow(stages,choices,start,layout)
      +metrics = Trace.measure(layout,Options.Metrics{0n,0n})
      +bin : Bin.Bin = Bin.Bin{cap,border,holes,odd}
      +a = Bool.pick(Nat,replay,1n,0n)
      +b = Bool.pick(Nat,Trace.observed(query,end),1n,0n)
      +expected = Laws.selected(bin,metrics,end)
      Equal.trans(Nat,Members.copies(layout,Words.from_prefix(prefix,cap,read,compiled)),a,expected,
        Members.codec_roof_prefix_upper_word_once(prefix,cap,read,compiled,layout),
        Equal.trans(Nat,a,b,expected,
          Equal.cong(Bool,Nat,n => Bool.pick(Nat,n,1n,0n),replay,Trace.observed(query,end),
            Trace.codec_roof_upper_trace_replay(stages,choices,start,query,layout)),
          reserved_observation(cap,holes,odd,border,metrics,end,Trace.codec_roof_prefix_upper_trace_metrics(prefix,compiled,layout),
            geometric,capped)))
