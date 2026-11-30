import Base
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Equality.bend as Eq
import ./CodecRoofGroupsLaws.bend as Laws

def group_step(~D: Data, ~score: @+context: D -> @+column: U32 -> @+byte: Upper.Byte -> Nat,
  +hit: Bool, +context: D, +column: U32, +old: U32, +count: Nat,
  +bytes: +List<Upper.Byte>, +byte: Upper.Byte, +tail: +List<Groups.Choice>, +more: +List<Groups.Choice>,
  eq: {U32.is_eq(column,old) == hit : Bool},
  next: Unit -> {Laws.grouped(~D,~score,context,more) ==
    Nat.add(score(context,column,byte),Laws.grouped(~D,~score,context,tail)) : Nat}) ->
  {Laws.grouped(~D,~score,context,Groups.group_step(hit,old,count,bytes,byte,tail,unit => more)) ==
    Nat.add(score(context,column,byte),Laws.grouped(~D,~score,context,Con{Groups.Choice{old,count,bytes},tail})) : Nat}:
  match hit:
    case True{}:
      +was = score(context,old,byte)
      +add = score(context,column,byte)
      +he = Laws.byte_sum(~D,~score,context,old,bytes)
      +rest = Laws.grouped(~D,~score,context,tail)
      Equal.trans(Nat,Nat.add(Nat.add(was,he),rest),Nat.add(was,Nat.add(he,rest)),Nat.add(add,Nat.add(he,rest)),
        A.add_assoc(was,he,rest),
        Equal.cong(U32,Nat,lane => Nat.add(score(context,lane,byte),Nat.add(he,rest)),old,column,
          Equal.sym(U32,column,old,Eq.column_sound(column,old,eq))))
    case False{}:
      +he = Laws.byte_sum(~D,~score,context,old,bytes)
      +rest = Laws.grouped(~D,~score,context,tail)
      +sum = Laws.grouped(~D,~score,context,more)
      +add = score(context,column,byte)
      Equal.trans(Nat,Nat.add(he,sum),Nat.add(he,Nat.add(add,rest)),Nat.add(add,Nat.add(he,rest)),
        Equal.cong(Nat,Nat,n => Nat.add(he,n),sum,Nat.add(add,rest),next(Unit{})),A.add_swap(he,add,rest))

def add_exact(~D: Data, ~score: @+context: D -> @+column: U32 -> @+byte: Upper.Byte -> Nat,
  +groups: +List<Groups.Choice>, +context: D, +column: U32, +byte: Upper.Byte) ->
  {Laws.grouped(~D,~score,context,Groups.group_add(groups,column,byte)) ==
    Nat.add(score(context,column,byte),Laws.grouped(~D,~score,context,groups)) : Nat}:
  match groups:
    case Nil{}: A.add_zero(Nat.add(score(context,column,byte),0n))
    case Con{Groups.Choice{+old,count,bytes},+tail}:
      group_step(~D,~score,U32.is_eq(column,old),context,column,old,count,bytes,byte,tail,Groups.group_add(tail,column,byte),{==},
        unit => add_exact(~D,~score,tail,context,column,byte))

def Laws.codec_roof_groups_exact(D, key, score, context, bytes):
  match bytes:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +column = key(head)
      +here = score(context,column,head)
      +groups = Groups.choices(~key,rest)
      +a = Laws.grouped(~D,~score,context,groups)
      +b = Laws.original(~D,~key,~score,context,rest)
      Equal.trans(Nat,Laws.grouped(~D,~score,context,Groups.choices(~key,bytes)),Nat.add(here,a),Nat.add(here,b),
        add_exact(~D,~score,groups,context,column,head),
        Equal.cong(Nat,Nat,n => Nat.add(here,n),a,b,Laws.codec_roof_groups_exact(~D,~key,~score,context,rest)))

def charge_insert(+hit: Bool, +column: U32, +count: Nat, +bytes: +List<Upper.Byte>, +byte: Upper.Byte,
  +tail: +List<Groups.Choice>, +more: +List<Groups.Choice>,
  size: {count == List.length(&2,Upper.Byte,bytes) : Nat}, old: Laws.Charged(tail),
  next: Laws.Charged(tail) -> Laws.Charged(more)) -> Laws.Charged(Groups.group_step(hit,column,count,bytes,byte,tail,unit => more)):
  match hit:
    case True{}: (Equal.cong(Nat,Nat,n => 1n+n,count,List.length(&2,Upper.Byte,bytes),size),old)
    case False{}: (size,next(old))

def add_charged(+groups: +List<Groups.Choice>, +column: U32, +byte: Upper.Byte, known: Laws.Charged(groups)) ->
  Laws.Charged(Groups.group_add(groups,column,byte)):
  match groups:
    case Nil{}: ({==},Unit{})
    case Con{Groups.Choice{+old,count,bytes},+tail}:
      (size,rest) = known
      # Reuse the old proof when this is the matching group, or recurse otherwise.
      charge_insert(U32.is_eq(column,old),old,count,bytes,byte,tail,Groups.group_add(tail,column,byte),size,rest,
        old_tail => add_charged(tail,column,byte,old_tail))

def Laws.codec_roof_groups_charged(key, bytes):
  match bytes:
    case Nil{}: Unit{}
    case Con{+head,+rest}: add_charged(Groups.choices(~key,rest),key(head),head,
      Laws.codec_roof_groups_charged(~key,rest))

def inserted(hit: Bool,+limit: Nat,+key: U32,+n: Nat,+bytes: +List<Upper.Byte>,+byte: Upper.Byte,+tail: +List<Groups.Choice>,+later: +List<Groups.Choice>,
  small: Laws.Small(limit,byte), ready: Laws.BytesFit(limit,bytes), kept: Laws.GroupsFit(limit,tail), next: Laws.GroupsFit(limit,later)) ->
  Laws.GroupsFit(limit,Groups.group_step(hit,key,n,bytes,byte,tail,_ => later)):
  match hit:
    case False{}: (ready,next)
    case True{}: ((small,ready),kept)

def add_fit(+groups: +List<Groups.Choice>,+column: U32,+byte: Upper.Byte,+limit: Nat,+small: Laws.Small(limit,byte),+ready: Laws.GroupsFit(limit,groups)) ->
  Laws.GroupsFit(limit,Groups.group_add(groups,column,byte)):
  match groups:
    case Nil{}: ((small,Unit{}),Unit{})
    case Con{Groups.Choice{+old,+count,+bytes},+tail}:
      (within,+remaining) = ready
      inserted(U32.is_eq(column,old),limit,old,count,bytes,byte,tail,Groups.group_add(tail,column,byte),
        small,within,remaining,add_fit(tail,column,byte,limit,small,remaining))

def Laws.codec_roof_groups_bound_holes(key,bytes,limit,ready):
  match bytes:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      (small,kept) = ready
      add_fit(Groups.choices(~key,rest),key(head),head,limit,small,Laws.codec_roof_groups_bound_holes(~key,rest,limit,kept))
