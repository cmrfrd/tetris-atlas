# Preserve original bytes while sharing the geometry eligibility test.
import Base
import ./Cells.bend as Cells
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

# The relaxed transition needs only these observations of an original byte.
type Charge is Data:
  Charge{ceiling: Bool, holes: Nat, odd: Bool}

type Counted is Data:
  Counted{charge: Charge, ways: Nat}

def charge(+byte: Upper.Byte) -> Charge:
  Upper.Byte{_,holes,cells} = byte
  Charge{Cells.cell(Upper.physical(byte),19n),holes,Nat.is_eq(Nat.mod(cells,2n),1n)}

def charge_equal(left: Charge,right: Charge) -> Bool:
  Charge{ceiling,holes,odd} = left
  Charge{other,different,parity} = right
  Bool.and(Cmp.is_eq(Bool.cmp(ceiling,other)),
    Bool.and(Nat.is_eq(holes,different),Cmp.is_eq(Bool.cmp(odd,parity))))

def count_step(hit: Bool,old: Charge,ways: Nat,tail: +List<Counted>,more: Unit -> +List<Counted>) -> +List<Counted>:
  match hit:
    case True{}: Con{Counted{old,1n+ways},tail}
    case False{}: Con{Counted{old,ways},more(Unit{})}

def add_charge(groups: +List<Counted>,+value: Charge) -> +List<Counted>:
  match groups:
    case Nil{}: [Counted{value,1n}]
    case Con{Counted{+old,ways},+tail}:
      count_step(charge_equal(value,old),old,ways,tail,_ => add_charge(tail,value))

def count_charges(bytes: +List<Upper.Byte>) -> +List<Counted>:
  match bytes:
    case Nil{}: []
    case Con{byte,tail}: add_charge(count_charges(tail),charge(byte))

type ChargedChoice is Data:
  ChargedChoice{column: U32, total: Nat, charges: +List<Counted>}

def charged_choices(options: +List<Choice>) -> +List<ChargedChoice>:
  match options:
    case Nil{}: []
    case Con{Choice{column,total,bytes},rest}:
      Con{ChargedChoice{column,total,count_charges(bytes)},charged_choices(rest)}
