import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofEmitBounds.bend as EmitProof
import ./CodecRoofEmitBoundsLaws.bend as Emit
import ./CodecRoofForwardBounds.bend as BoundsProof
import ./CodecRoofForwardBoundsLaws.bend as Bounds
import ./CodecRoofForwardCountLaws.bend as ForwardCount
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofForwardProjection.bend as ProjectionProof
import ./CodecRoofForwardProjectionLaws.bend as Projection
import ./CodecRoofForwardScore.bend as ScoreProof
import ./CodecRoofForwardScoreLaws.bend as Score
import ./CodecRoofLabelRead.bend as LabelProof
import ./CodecRoofLabelReadLaws.bend as Label
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofTerminalBin.bend as Bin
import ./Equality.bend as Logic
import ./CodecRoofReferenceLabelLaws.bend as Laws

def terminal_sum(+mode: Forward.Columns,+bin: Bin.Bin,+depth: Nat,+read: U32,states: +List<Upper.Cursor>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool},
  +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +exact: {U32.to_nat(read) == Label.index(bin) : Nat}, bounded: Bounds.AtMost(70n,states)) ->
  {ForwardCount.amount([],states,Label.query(bin,depth,read)) == Score.sum(mode,bin,Score.Terminal{},states) : Nat}:
  match states:
    case Nil{}: {==}
    case Con{+head,+tail}:
      (first,last) = bounded
      +query = Label.query(bin,depth,read)
      +raw = Raw.leaf(query,head)
      +label = Bin.selected(bin,head)
      +raw_rest = ForwardCount.amount([],tail,query)
      +selected = Score.sum(mode,bin,Score.Terminal{},tail)
      Equal.trans(Nat,Nat.add(raw,raw_rest),Nat.add(label,raw_rest),Nat.add(label,selected),
        Equal.cong(Nat,Nat,n => Nat.add(n,raw_rest),raw,label,Label.codec_roof_cursor_label_read_exact(bin,depth,read,head,scope,room,read_fit,exact,first)),
        Equal.cong(Nat,Nat,n => Nat.add(label,n),raw_rest,selected,terminal_sum(mode,bin,depth,read,tail,scope,room,read_fit,exact,last)))

def prefix_checked(+prefix: +List<Bool>,+cap: Nat,+holes: Nat,+odd: Bool,
  +scope: {Nat.is_le(Laws.depth(cap),31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(cap),Bits.word_range(Laws.depth(cap))) == True{} : Bool},
  +fit: {Nat.is_le(1n+Bucket.slot(holes,odd),Bits.word_range(Laws.depth(cap))) == True{} : Bool}) ->
  Raw.Ready(Laws.query(cap,holes,odd),Laws.count(prefix,cap,holes,odd),Laws.table(prefix,cap)):
  +depth = Laws.depth(cap)
  +width = Bits.word_range(depth)
  +slot = Bucket.slot(holes,odd)
  +read = U32.from_nat(slot)
  +bin = Laws.bin(cap,holes,odd)
  +query = Laws.query(cap,holes,odd)
  +stages = Projection.prefix_stages(prefix)
  +mode : Forward.Columns = Forward.Representatives{33n}
  +states = Forward.forward(mode,stages,[Upper.initial()],cap)
  +plans = Rep.checks(Frontier.compile())
  +native = Bits.u32_from_nat_exact(slot,A.le_trans(1n+slot,width,Bits.word_range(32n),fit,Address.range_monotone(depth,32n,A.le_step(depth,31n,scope))))
  +read_fit = Equal.trans(Bool,Nat.is_lt(U32.to_nat(read),width),Nat.is_lt(slot,width),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,width),U32.to_nat(read),slot,native),Address.successor_le_lt(slot,width,fit))
  +bounded = Bounds.codec_roof_forward_hole_bound(mode,stages,[Upper.initial()],cap,0n,({==},Unit{}),
    Bytes.codec_roof_prefix_schedule_bytes_bounded(prefix,plans),Budget.prefix_budget(prefix,plans))
  +masked = ForwardCount.amount([],states,query)
  +direct = Score.sum(mode,bin,Score.Terminal{},states)
  +same = Equal.trans(Nat,masked,direct,Laws.count(prefix,cap,holes,odd),
    terminal_sum(mode,bin,depth,read,states,scope,room,read_fit,native,bounded),
    Equal.sym(Nat,Laws.count(prefix,cap,holes,odd),direct,Score.codec_roof_backward_representatives_exact(bin,stages)))
  %same : Raw.Ready(query,_,Laws.table(prefix,cap))
  Projection.codec_roof_prefix_representative_histogram(prefix,cap,depth,read,scope)

def Laws.codec_roof_prefix_reference_label_exact(prefix,cap,holes,odd,geometric,capped):
  +depth = Laws.depth(cap)
  +width = Bits.word_range(depth)
  +small = Nat.is_le(depth,8n)
  +roomy = Nat.is_le(Upper.spectrum_slots(cap),width)
  +allocated = Emit.codec_roof_histogram_allocation(cap)
  +scope = A.le_trans(depth,8n,31n,Logic.and_left(small,roomy,allocated),{==})
  prefix_checked(prefix,cap,holes,odd,scope,Logic.and_right(small,roomy,allocated),
    Bucket.slot_fits(holes,odd,width,EmitProof.shifted_bin_fits(holes,cap,geometric,capped)))
