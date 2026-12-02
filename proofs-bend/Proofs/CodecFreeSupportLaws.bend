import Base
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordsLaws.bend as Words

# 389. Physical support of the unrestricted population

def Fits(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+layout: History.Layout(n)) -> Data:
  Sigma<&2,&2,{List.length(&2,Word(1n+n),layout) == depth : Nat},_ =>
    {Fixed.fixed_cells(depth,n,Words.to_grid(depth,1n+n,layout),context,at) == True{} : Bool}>

def Supported(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,items: History.Histories(n)) -> Data:
  match items:
    case Nil{}: Unit
    case Con{head,rest}: Sigma<&2,&2,Fits(n,depth,context,at,head),_ => Supported(n,depth,context,at,rest)>

# Guarantees: every emitted layout has the exact board depth and agrees with the scan's fixed first-column masks.
# Why it matters: all histories can be encoded without padding or truncation and restricted to the observed prefix.
law codec_free_histories_supported:
  for +n: Nat
  for +rows: Nat
  for +radix: Residue.Radix
  for +context: Trace.Context
  for +need: Nat
  -result = History.run(n,rows,0n,radix,context,Replay.initial(n))
  Supported(n,rows,context,0n,History.readout(n,rows,need,result))
