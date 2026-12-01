import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofChargeRouteLaws.bend as Laws
import ./CodecRoofCorrection.bend as CorrectionProof
import ./CodecRoofCorrectionLaws.bend as Correction
import ./CodecRoofRelaxedPopulation.bend as RelaxedProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

def selected_config(+prefix: +List<Bool>,+cap: Nat,+allowed: Bool,
  guard: {Nat.is_le(List.length(&2,Bool,prefix),200n) == allowed : Bool}) ->
  {Bound.charged_config(Relaxed.full_height(cap),Nat.is_le(List.length(&2,Bool,prefix),200n)) ==
    Bound.charged_config(Relaxed.full_height(cap),allowed) : Maybe<&2,Nat>}:
  Equal.cong(Bool,Maybe<&2,Nat>,ok => Bound.charged_config(Relaxed.full_height(cap),ok),
    Nat.is_le(List.length(&2,Bool,prefix),200n),allowed,guard)

def lift(+quota: Nat,+count: Nat,+prefix: +List<Bool>,+fuel: Nat,+cap: Nat,+config: Maybe<&2,Nat>,
  route: {Some{cap} == config : Maybe<&2,Nat>},
  known: Correction.Sound(1n+quota,count,Bound.charged_from(quota,Some{cap},prefix,fuel))) ->
  Correction.Sound(1n+quota,count,Bound.charged_from(quota,config,prefix,fuel)):
  %route : Correction.Sound(1n+quota,count,Bound.charged_from(quota,_,prefix,fuel))
  known

def prepared_sound(+quota: Nat,+count: Nat,+prefix: +List<Bool>,+cap: Nat,+fuel: Nat,
  known: Correction.Sound(1n+quota,count,Laws.prepared(quota,prefix,cap,fuel))) ->
  Correction.Sound(1n+quota,count,Bound.charged_from(quota,Some{cap},prefix,fuel)):
  known

def Laws.codec_roof_charged_prefix_guard_sound(quota,count,prefix,cap,fuel,inside,known):
  +config = Bound.charged_config(Relaxed.full_height(cap),Nat.is_le(List.length(&2,Bool,prefix),200n))
  lift(quota,count,prefix,fuel,cap,config,Equal.sym(Maybe<&2,Nat>,config,Some{cap},selected_config(prefix,cap,True{},inside)),
    prepared_sound(quota,count,prefix,cap,fuel,known))

def Laws.codec_roof_charged_prefix_guard_rejects(quota,prefix,cap,fuel,outside):
  Equal.cong(Maybe<&2,Nat>,Upper.Receipt,config => Bound.charged_from(quota,config,prefix,fuel),
    Bound.charged_config(Relaxed.full_height(cap),Nat.is_le(List.length(&2,Bool,prefix),200n)),None{},
    selected_config(prefix,cap,False{},outside))
