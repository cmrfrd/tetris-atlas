import Base
import ../Tetris/CodecRoofBound.bend as Mask
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecPacked.bend as Bound

def StageFit(stages: +List<Upper.Stage>) -> Data:
  match stages:
    case Nil{}: Unit
    case Con{Upper.Stage{options,_},tail}:
      Sigma<&2,&2,{Upper.bytes_bounded(options) == True{} : Bool},_ => StageFit(tail)>

def charge(stages: +List<Upper.Stage>) -> Nat:
  Nat.mul(List.length(&2,Upper.Stage,stages),7n)

def Fits(+limit: Nat,+stages: +List<Upper.Stage>) -> Data:
  {Nat.is_le(Nat.add(limit,charge(stages)),70n) == True{} : Bool}

def take_length(+n: Nat,selected: Upper.Masked,
  len: @+bits: +List<Bool> -> {List.length(&2,Count.Fixed,Upper.masks(n,bits)) == n : Nat}) ->
  {List.length(&2,Count.Fixed,Upper.append_mask(selected,tail => Upper.masks(n,tail))) == 1n+n : Nat}:
  Upper.Masked{_,+rest} = selected
  Equal.cong(Nat,Nat,k => 1n+k,List.length(&2,Count.Fixed,Upper.masks(n,rest)),n,len(rest))

def masks_length(+width: Nat,+bits: +List<Bool>) ->
  {List.length(&2,Count.Fixed,Upper.masks(width,bits)) == width : Nat}:
  match width:
    case 0n: {==}
    case 1n++k: take_length(k,Upper.take(20n,bits),rest => masks_length(k,rest))

def columns_length(+fixed: +List<Count.Fixed>) ->
  {List.length(&2,+List<Upper.Byte>,Upper.columns(fixed)) == List.length(&2,Count.Fixed,fixed) : Nat}:
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{_,_},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,+List<Upper.Byte>,Upper.columns(rest)),List.length(&2,Count.Fixed,rest),columns_length(rest))

def stages_bounded(+raw: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>) ->
  {Nat.is_le(List.length(&2,Upper.Stage,Upper.stages(raw,plans)),List.length(&2,+List<Upper.Byte>,raw)) == True{} : Bool}:
  match raw plans:
    case Nil{} _: {==}
    case Con{_,rest} Nil{}: {==}
    case Con{_,+rest} Con{_,+more}: stages_bounded(rest,more)


def prefix_stages_bounded(+prefix: +List<Bool>,+plans: +List<+List<Game.Shape>>) ->
  {Nat.is_le(List.length(&2,Upper.Stage,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)),10n) == True{} : Bool}:
  +fixed = Upper.masks(10n,prefix)
  +columns = Upper.columns(fixed)
  +stages = Upper.stages(columns,plans)
  +count = List.length(&2,+List<Upper.Byte>,columns)
  +fixed_count = List.length(&2,Count.Fixed,fixed)
  +length = Equal.trans(Nat,count,fixed_count,10n,columns_length(fixed),masks_length(10n,prefix))
  A.le_right(List.length(&2,Upper.Stage,stages),count,10n,length,stages_bounded(columns,plans))

def after_charge(+limit: Nat,+head: Upper.Stage,+rest: +List<Upper.Stage>,fits: Fits(limit,Con{head,rest})) ->
  Fits(Nat.add(limit,7n),rest):
  +later = charge(rest)
  A.le_left(Nat.add(limit,7n+later),Nat.add(Nat.add(limit,7n),later),70n,
    Equal.sym(Nat,Nat.add(Nat.add(limit,7n),later),Nat.add(limit,7n+later),A.add_assoc(limit,7n,later)),fits)

def prefix_budget(+prefix: +List<Bool>,+plans: +List<+List<Game.Shape>>) ->
  Fits(0n,Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)):
  +stages = Upper.stages(Upper.columns(Upper.masks(10n,prefix)),plans)
  Bound.mul_right(List.length(&2,Upper.Stage,stages),10n,7n,prefix_stages_bounded(prefix,plans))

def masked_columns_length(+ones: U32,+zeros: U32,fixed: +List<Count.Fixed>) ->
  {List.length(&2,+List<Upper.Byte>,Mask.columns(fixed,ones,zeros)) == List.length(&2,Count.Fixed,fixed) : Nat}:
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{_,_},+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,+List<Upper.Byte>,Mask.columns(rest,ones,zeros)),
        List.length(&2,Count.Fixed,rest),masked_columns_length(ones,zeros,rest))

def masked_budget(+fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,+plans: +List<+List<Game.Shape>>,
  within: {Nat.is_le(List.length(&2,Count.Fixed,fixed),10n) == True{} : Bool}) ->
  Fits(0n,Upper.stages(Mask.columns(fixed,ones,zeros),plans)):
  +raw = Mask.columns(fixed,ones,zeros)
  +pending = Upper.stages(raw,plans)
  +columns = List.length(&2,+List<Upper.Byte>,raw)
  +width = List.length(&2,Count.Fixed,fixed)
  +count = List.length(&2,Upper.Stage,pending)
  +limit = A.le_right(count,columns,width,masked_columns_length(ones,zeros,fixed),stages_bounded(raw,plans))
  Bound.mul_right(count,10n,7n,A.le_trans(count,width,10n,limit,within))
