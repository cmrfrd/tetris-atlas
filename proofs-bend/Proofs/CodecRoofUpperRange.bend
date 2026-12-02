import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ./Arithmetic.bend as A
import ./CodecRoofUpperOptions.bend as OptionsProof
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperRangeLaws.bend as Laws

def copy_head(+code: Nat,keep: Bool,+head: Upper.Byte,+tail: +List<Upper.Byte>) ->
  {Options.copies(code,List.filter.put(Upper.Byte,head,tail,keep)) ==
    Nat.add(Bool.pick(Nat,keep,Options.copies(code,[head]),0n),Options.copies(code,tail)) : Nat}:
  match keep head:
    case False{} _: {==}
    case True{} Upper.Byte{bits,_,_}:
      +value = Bool.pick(Nat,Nat.is_eq(code,U32.to_nat(bits)),1n,0n)
      Equal.cong(Nat,Nat,n => Nat.add(n,Options.copies(code,tail)),value,Nat.add(value,0n),
        Equal.sym(Nat,Nat.add(value,0n),value,A.add_zero(value)))

def combine(keep: Bool,hit: Bool,below: Bool,+count: Nat,
  agrees: {hit == True{} : Bool} -> {keep == below : Bool}) ->
  {Nat.add(Bool.pick(Nat,keep,Bool.pick(Nat,hit,1n,0n),0n),Bool.pick(Nat,below,count,0n)) ==
    Bool.pick(Nat,below,Nat.add(Bool.pick(Nat,hit,1n,0n),count),0n) : Nat}:
  match keep hit below:
    case False{} False{} _: {==}
    case True{} False{} _: {==}
    case False{} True{} False{}: {==}
    case True{} True{} True{}: {==}
    case True{} True{} False{}: Empty.absurd({1n == 0n : Nat},A.false_true(Equal.sym(Bool,True{},False{},agrees({==}))))
    case False{} True{} True{}:
      Empty.absurd({count == 1n+count : Nat},A.false_true(agrees({==})))

def singleton(+code: Nat,+bits: U32,holes: Nat,cells: Nat) ->
  {Options.copies(code,[Upper.Byte{bits,holes,cells}]) == Bool.pick(Nat,Nat.is_eq(code,U32.to_nat(bits)),1n,0n) : Nat}:
  A.add_zero(Bool.pick(Nat,Nat.is_eq(code,U32.to_nat(bits)),1n,0n))

def empty_copy(flag: Bool) -> {0n == Bool.pick(Nat,flag,0n,0n) : Nat}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_upper_range_copies(code,limit,choices):
  match choices:
    case Nil{}: empty_copy(Nat.is_lt(code,limit))
    case Con{Upper.Byte{+bits,+holes,+cells},+tail}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +passed = Range.accepts(limit,head)
      +hit = Nat.is_eq(code,U32.to_nat(bits))
      +earlier = Nat.is_lt(code,limit)
      +rest = Options.copies(code,tail)
      +selected = Options.copies(code,Range.below(limit,tail))
      +here = Options.copies(code,[head])
      +out = Bool.pick(Nat,earlier,Nat.add(Bool.pick(Nat,hit,1n,0n),rest),0n)
      %Equal.sym(Nat,Options.copies(code,List.filter.put(Upper.Byte,head,Range.below(limit,tail),passed)),
        Nat.add(Bool.pick(Nat,passed,here,0n),selected),copy_head(code,passed,head,Range.below(limit,tail))) :
        {_ == out : Nat}
      %Equal.sym(Nat,here,Bool.pick(Nat,hit,1n,0n),singleton(code,bits,holes,cells)) :
        {Nat.add(Bool.pick(Nat,passed,_,0n),selected) == out : Nat}
      %Equal.sym(Nat,selected,Bool.pick(Nat,earlier,rest,0n),Laws.codec_roof_upper_range_copies(code,limit,tail)) :
        {Nat.add(Bool.pick(Nat,passed,Bool.pick(Nat,hit,1n,0n),0n),_) == out : Nat}
      combine(passed,hit,earlier,rest,yes => Equal.cong(Nat,Bool,b => Nat.is_lt(b,limit),U32.to_nat(bits),code,
        Equal.sym(Nat,code,U32.to_nat(bits),OptionsProof.nat_equal(code,U32.to_nat(bits),yes))))

def empty_schedule(flag: Bool) -> {[] == Bool.pick(+List<Upper.Byte>,flag,[],[]) : +List<Upper.Byte>}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_upper_range_selected_column(selected,column,limit,schedule):
  match selected column schedule:
    case _ _ Nil{}: empty_schedule(Nat.is_eq(column,selected))
    case 0n 0n Con{_,_}: {==}
    case 0n 1n+k Con{_,_}: {==}
    case 1n+k 0n Con{_,_}: {==}
    case 1n+k 1n+j Con{_,tail}: Laws.codec_roof_upper_range_selected_column(k,j,limit,tail)
