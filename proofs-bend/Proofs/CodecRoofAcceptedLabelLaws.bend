import Base
import ../Tetris/BoardCodec.bend as Board
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBinGateLaws.bend as Upper
import ./CodecRoofPairMembershipLaws.bend as Member
import ./CodecRoofUpperWordsLaws.bend as Words

# 244. Exact native acceptance without duplicate label guards

def gate(+area: Nat,+cap: Nat,+modulus: Nat,+prefix: +List<Bool>,+top: Words.Layout(),target: Sweep.Target) -> Bool:
  +metrics = Member.metrics(top)
  Bool.and(Member.geometry(prefix,top),Bool.and(Upper.rows(top),
    Member.lower_pass(area,cap,modulus,Member.holes(metrics),Member.parity(metrics),Member.population(target))))

# Guarantees: the geometry and the joint budget already enforce both reserved upper hole bounds.
# Why it matters: the pointwise occurrence condition can be compared to the catalog without adding a separate restriction on admissible hole labels.
law codec_roof_expected_label_gate:
  for +area: Nat
  for +cap: Nat
  for +modulus: Nat
  for +prefix: +List<Bool>
  for +top: Words.Layout()
  for +target: Sweep.Target
  {Member.expected(area,cap,modulus,top,target,Member.geometry(prefix,top)) ==
    Board.size(gate(area,cap,modulus,prefix,top,target)) : Nat}
