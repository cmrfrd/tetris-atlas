import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Production
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecPublicPlanLaws.bend as Laws
import ./CodecFreeNativeWeight.bend as Weight
import ./CodecPublicPrefixLaws.bend as Prefix
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidueLaws.bend as Native
import ./CodecPublicWeights.bend as Weights

def Laws.codec_structural_compile_plan(base,key,valid):
  %Equal.sym(Bool,Catalog.valid(key),True{},valid) :
    {Production.compile_if_at(base,key,_) == Some{Production.WidePlan{Laws.initial(key),Laws.size_at(base,key)}} : Maybe<&2,Production.Codec<key>>}
  {==}

def restrict_empty(n: Nat,+cursor: Sweep.Cursor) -> {Dense.restrict(n,cursor,[]) == cursor : Sweep.Cursor}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def Laws.codec_structural_compile_capacity(base,key,valid,radix):
  +n = Catalog.width(key)
  +rules = Residual.rules(key)
  +actual = Laws.size_at(base,key)
  +source = Production.count_at(base,rules,n,Native.reached(key,[]))
  +cursor = Laws.initial(key)
  +state = Equal.cong(Sweep.Cursor,Residual.State,Columns.fields,Dense.restrict(n,cursor,[]),cursor,restrict_empty(n,cursor))
  Weight.transfer_weight(base,11n,actual,source,Prefix.Count(key,[],n),
    Equal.cong(Residual.State,Digits.Number,s => Production.count_at(base,rules,n,s),Residual.initial(key),Native.reached(key,[]),
      Equal.sym(Residual.State,Native.reached(key,[]),Residual.initial(key),state)),
    Weights.prefix_weight(base,key,[],n,valid,{==},radix,Weights.radix_room(base,radix)))
