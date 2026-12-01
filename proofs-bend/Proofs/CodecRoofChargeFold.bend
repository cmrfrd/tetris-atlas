import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofStageScore.bend as StageProof
import ./Equality.bend as Eq
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofLabelScoreLaws.bend as Layer
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofChargeFoldLaws.bend as Laws

def bit_sound(+a: Bool,+b: Bool,yes: {Cmp.is_eq(Bool.cmp(a,b)) == True{} : Bool}) -> {a == b : Bool}:
  match a b:
    case False{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: Empty.absurd({False{} == True{} : Bool},A.false_true(yes))
    case True{} False{}: Empty.absurd({True{} == False{} : Bool},A.false_true(yes))

def nat_sound(+a: Nat,+b: Nat,yes: {Nat.is_eq(a,b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat},A.false_true(yes))
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat},A.false_true(yes))
    case 1n+k 1n+j: Equal.cong(Nat,Nat,n => 1n+n,k,j,nat_sound(k,j,yes))

def charge_eq(+a: Bool,+b: Bool,+holes: Nat,+more: Nat,+odd: Bool,+other: Bool,
  ceiling: {a == b : Bool},cost: {holes == more : Nat},parity: {odd == other : Bool}) ->
  {Groups.Charge{a,holes,odd} == Groups.Charge{b,more,other} : Groups.Charge}:
  Equal.trans(Groups.Charge,Groups.Charge{a,holes,odd},Groups.Charge{b,holes,odd},Groups.Charge{b,more,other},
    Equal.cong(Bool,Groups.Charge,bit => Groups.Charge{bit,holes,odd},a,b,ceiling),
    Equal.trans(Groups.Charge,Groups.Charge{b,holes,odd},Groups.Charge{b,more,odd},Groups.Charge{b,more,other},
      Equal.cong(Nat,Groups.Charge,n => Groups.Charge{b,n,odd},holes,more,cost),
      Equal.cong(Bool,Groups.Charge,bit => Groups.Charge{b,more,bit},odd,other,parity)))

def charge_sound(+left: Groups.Charge,+right: Groups.Charge,+yes: {Groups.charge_equal(left,right) == True{} : Bool}) ->
  {left == right : Groups.Charge}:
  Groups.Charge{+a,+holes,+odd} = left
  Groups.Charge{+b,+more,+other} = right
  +top = Cmp.is_eq(Bool.cmp(a,b))
  +cost = Nat.is_eq(holes,more)
  +last = Cmp.is_eq(Bool.cmp(odd,other))
  +tail = Eq.and_right(top,Bool.and(cost,last),yes)
  charge_eq(a,b,holes,more,odd,other,bit_sound(a,b,Eq.and_left(top,Bool.and(cost,last),yes)),
    nat_sound(holes,more,Eq.and_left(cost,last,tail)),bit_sound(odd,other,Eq.and_right(cost,last,tail)))

def count_step(~D: Data,~score: @+context: D -> Groups.Charge -> Nat,
  hit: Bool,+context: D,+wanted: Groups.Charge,+old: Groups.Charge,+ways: Nat,
  +tail: +List<Groups.Counted>,+more: +List<Groups.Counted>,
  eq: {Groups.charge_equal(wanted,old) == hit : Bool},
  next: Unit -> {Laws.charge_sum(~D,~score,context,more) ==
    Nat.add(score(context,wanted),Laws.charge_sum(~D,~score,context,tail)) : Nat}) ->
  {Laws.charge_sum(~D,~score,context,Groups.count_step(hit,old,ways,tail,_ => more)) ==
    Nat.add(score(context,wanted),Laws.charge_sum(~D,~score,context,Con{Groups.Counted{old,ways},tail})) : Nat}:
  match hit:
    case True{}:
      +add = score(context,wanted)
      +before = Nat.mul(ways,score(context,old))
      +rest = Laws.charge_sum(~D,~score,context,tail)
      +previous = score(context,old)
      Equal.trans(Nat,Nat.add(Nat.add(previous,before),rest),Nat.add(previous,Nat.add(before,rest)),Nat.add(add,Nat.add(before,rest)),
        A.add_assoc(previous,before,rest),
        Equal.cong(Groups.Charge,Nat,value => Nat.add(score(context,value),Nat.add(before,rest)),old,wanted,
          Equal.sym(Groups.Charge,wanted,old,charge_sound(wanted,old,eq))))
    case False{}:
      +add = score(context,wanted)
      +before = Nat.mul(ways,score(context,old))
      +rest = Laws.charge_sum(~D,~score,context,tail)
      +after = Laws.charge_sum(~D,~score,context,more)
      Equal.trans(Nat,Nat.add(before,after),Nat.add(before,Nat.add(add,rest)),Nat.add(add,Nat.add(before,rest)),
        Equal.cong(Nat,Nat,n => Nat.add(before,n),after,Nat.add(add,rest),next(Unit{})),A.add_swap(before,add,rest))

def counted_add(~D: Data,~score: @+context: D -> Groups.Charge -> Nat,
  +groups: +List<Groups.Counted>,+context: D,+wanted: Groups.Charge) ->
  {Laws.charge_sum(~D,~score,context,Groups.add_charge(groups,wanted)) ==
    Nat.add(score(context,wanted),Laws.charge_sum(~D,~score,context,groups)) : Nat}:
  match groups:
    case Nil{}: A.add_zero(Nat.add(score(context,wanted),0n))
    case Con{Groups.Counted{+old,ways},+tail}:
      count_step(~D,~score,Groups.charge_equal(wanted,old),context,wanted,old,ways,tail,Groups.add_charge(tail,wanted),{==},
        _ => counted_add(~D,~score,tail,context,wanted))

def Laws.codec_roof_counted_charges_exact(D,score,context,bytes):
  match bytes:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +key = Groups.charge(head)
      +here = score(context,key)
      +groups = Groups.count_charges(rest)
      +before = Laws.charge_sum(~D,~score,context,groups)
      +original = Laws.original_charges(~D,~score,context,rest)
      Equal.trans(Nat,Laws.charge_sum(~D,~score,context,Groups.count_charges(bytes)),Nat.add(here,before),Nat.add(here,original),
        counted_add(~D,~score,groups,context,key),
        Equal.cong(Nat,Nat,n => Nat.add(here,n),before,original,Laws.codec_roof_counted_charges_exact(~D,~score,context,rest)))

def original_units(bytes: +List<Upper.Byte>) ->
  {Laws.original_charges(~Unit,~Laws.one,Unit{},bytes) == List.length(&2,Upper.Byte,bytes) : Nat}:
  match bytes:
    case Nil{}: {==}
    case Con{_,+tail}:
      Equal.cong(Nat,Nat,n => 1n+n,Laws.original_charges(~Unit,~Laws.one,Unit{},tail),List.length(&2,Upper.Byte,tail),original_units(tail))

def Laws.codec_roof_counted_charge_units(bytes):
  Equal.trans(Nat,Laws.charge_sum(~Unit,~Laws.one,Unit{},Groups.count_charges(bytes)),Laws.original_charges(~Unit,~Laws.one,Unit{},bytes),
    List.length(&2,Upper.Byte,bytes),Laws.codec_roof_counted_charges_exact(~Unit,~Laws.one,Unit{},bytes),original_units(bytes))

def charge_observation(~C: Data,~score: Layer.Score(~C),
  +source: Choice.Source<C>,+column: U32,+holes: Nat,+odd: Bool,+blocked: Bool,+byte: Upper.Byte) ->
  {Laws.observe_charge(~C,~score,Laws.Fold{source,column,holes,odd,blocked},Groups.charge(byte)) ==
    Laws.observe_byte(~C,~score,Laws.Fold{source,column,holes,odd,blocked},column,byte) : Nat}:
  match source blocked byte:
    case Choice.Source{_,_,_,_} True{} _: {==}
    case Choice.Source{_,_,Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_},_} False{} Upper.Byte{_,_,_}: {==}

def charge_fold(~C: Data,~score: Layer.Score(~C),
  +source: Choice.Source<C>,+column: U32,+holes: Nat,+odd: Bool,+blocked: Bool,bytes: +List<Upper.Byte>) ->
  {Laws.original_charges(~Laws.ChargeFold<C>,~Laws.observe_charge(~C,~score),Laws.Fold{source,column,holes,odd,blocked},bytes) ==
    G.byte_sum(~Laws.ChargeFold<C>,~Laws.observe_byte(~C,~score),Laws.Fold{source,column,holes,odd,blocked},column,bytes) : Nat}:
  match bytes:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +input : Laws.ChargeFold<C> = Laws.Fold{source,column,holes,odd,blocked}
      +before = Laws.original_charges(~Laws.ChargeFold<C>,~Laws.observe_charge(~C,~score),input,tail)
      +after = G.byte_sum(~Laws.ChargeFold<C>,~Laws.observe_byte(~C,~score),input,column,tail)
      +first = Laws.observe_charge(~C,~score,input,Groups.charge(head))
      +second = Laws.observe_byte(~C,~score,input,column,head)
      Equal.trans(Nat,Nat.add(first,before),Nat.add(second,before),Nat.add(second,after),
        Equal.cong(Nat,Nat,n => Nat.add(n,before),first,second,charge_observation(~C,~score,source,column,holes,odd,blocked,head)),
        Equal.cong(Nat,Nat,n => Nat.add(second,n),before,after,charge_fold(~C,~score,source,column,holes,odd,blocked,tail)))

def Laws.codec_roof_relaxed_counted_score(C,score,source,column,holes,odd,bytes):
  +blocked = Choice.blocked(~C,source,column)
  +input : Laws.ChargeFold<C> = Laws.Fold{source,column,holes,odd,blocked}
  Equal.trans(Nat,Laws.charge_sum(~Laws.ChargeFold<C>,~Laws.observe_charge(~C,~score),input,Groups.count_charges(bytes)),
    Laws.original_charges(~Laws.ChargeFold<C>,~Laws.observe_charge(~C,~score),input,bytes),
    G.byte_sum(~Laws.ChargeFold<C>,~Laws.observe_byte(~C,~score),input,column,bytes),
    Laws.codec_roof_counted_charges_exact(~Laws.ChargeFold<C>,~Laws.observe_charge(~C,~score),input,bytes),
    charge_fold(~C,~score,source,column,holes,odd,blocked,bytes))
