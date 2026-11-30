# Preserve original bytes while sharing the geometry eligibility test.
import Base
import ./CodecRoofClass.bend as Class
import ./CodecRoofUpper.bend as Upper

type Choice is Data:
  Choice{column: U32, count: Nat, raws: +List<Upper.Byte>}

def group_step(hit: Bool, +old: U32, n: Nat, bytes: +List<Upper.Byte>, +byte: Upper.Byte,
  tail: +List<Choice>, more: Unit -> +List<Choice>) -> +List<Choice>:
  match hit:
    case True{}: Con{Choice{old, 1n+n, Con{byte,bytes}},tail}
    case False{}: Con{Choice{old, n, bytes},more(Unit{})}

def group_add(groups: +List<Choice>, +column: U32, +byte: Upper.Byte) -> +List<Choice>:
  match groups:
    case Nil{}: [Choice{column,1n,[byte]}]
    case Con{Choice{+old,n,bytes},+tail}:
      group_step(U32.is_eq(column,old),old,n,bytes,byte,tail,unit => group_add(tail,column,byte))

def representative_at(count: Nat, byte: Upper.Byte) -> U32:
  Class.representative_at(count, Upper.physical(byte))

def representative(byte: Upper.Byte) -> U32:
  Class.representative(Upper.physical(byte))

def choices(~key: Upper.Byte -> U32, raw: +List<Upper.Byte>) -> +List<Choice>:
  match raw:
    case Nil{}: []
    case Con{+byte, tail}: group_add(choices(~key,tail), key(byte), byte)
