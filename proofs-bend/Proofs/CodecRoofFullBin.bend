import Base
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./CodecRoofBinGate.bend as GateProof
import ./CodecRoofBinGateLaws.bend as Gate
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofFullBinLaws.bend as Laws
import ./CodecRoofFullTrace.bend as FullProof
import ./CodecRoofFullTraceLaws.bend as Full
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words

def translate(+prefix: +List<Bool>,+layout: Words.Layout(),+cap: Nat,+holes: Nat,+odd: Bool,
  +plan: Frontier.Plan,+wanted: Bool,geometric: {Nat.is_le(holes,70n) == True{} : Bool},
  capped: {Nat.is_le(holes,cap) == True{} : Bool},
  exact: {Gate.geometry(Bin.border(Physical.bin(cap,holes,odd,plan)),Physical.trace(prefix,plan,layout)) == wanted : Bool}) ->
  {Members.copies(layout,Words.from_prefix(prefix,cap,U32.from_nat(Bucket.slot(holes,odd)),plan)) ==
    Gate.accepted(Physical.bin(cap,holes,odd,plan),Trace.measure(layout,Options.Metrics{0n,0n}),Gate.rows(layout),wanted) : Nat}:
  +bin = Physical.bin(cap,holes,odd,plan)
  +metrics = Trace.measure(layout,Options.Metrics{0n,0n})
  +rows = Gate.rows(layout)
  +geometry = Gate.geometry(Bin.border(bin),Physical.trace(prefix,plan,layout))
  +copies = Members.copies(layout,Words.from_prefix(prefix,cap,U32.from_nat(Bucket.slot(holes,odd)),plan))
  Equal.trans(Nat,copies,Gate.accepted(bin,metrics,rows,geometry),Gate.accepted(bin,metrics,rows,wanted),
    Gate.codec_roof_upper_bin_physical_gates(prefix,cap,holes,odd,plan,layout,geometric,capped),
    Equal.cong(Bool,Nat,pass => Gate.accepted(bin,metrics,rows,pass),geometry,wanted,exact))

def Laws.codec_roof_full_board_bin_occurrences(prefix,board,cap,holes,odd,live,tall,fits,geometric,capped):
  translate(prefix,Top.upper_layout(board),cap,holes,odd,Frontier.compile(),Roof.excluded(board),geometric,capped,
    Full.codec_roof_full_board_trace_exact(prefix,board,live,tall,fits))
