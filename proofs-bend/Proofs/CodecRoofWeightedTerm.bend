import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofTermsLaws.bend as Terms

def add_label(~mass: Digits.Number -> Nat,+amount: Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,
  +holes: Nat,+odd: Bool,value: Digits.Number,+rest: +List<Band.Upper>,+prior: Nat,
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  exact: {mass(value) == amount : Nat},
  before: {Budget.total(~mass,model,area,cap,modulus,rest) == prior : Nat}) ->
  {Budget.total(~mass,model,area,cap,modulus,Terms.add_label(holes,odd,value,rest)) ==
    Nat.add(Nat.mul(amount,Budget.every(model,area,area,0n,holes,Terms.parity(odd),cap,modulus)),prior) : Nat}:
  match value:
    case Digits.NumberZero{}:
      +weight = Budget.every(model,area,area,0n,holes,Terms.parity(odd),cap,modulus)
      +to_amount = Equal.trans(Nat,0n,mass(Digits.NumberZero{}),amount,Equal.sym(Nat,mass(Digits.NumberZero{}),0n,zero),exact)
      Equal.trans(Nat,Budget.total(~mass,model,area,cap,modulus,rest),prior,Nat.add(Nat.mul(amount,weight),prior),before,
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),0n,amount,to_amount))
    case Digits.NumberDigit{+low,+high}:
      +weight = Budget.every(model,area,area,0n,holes,Terms.parity(odd),cap,modulus)
      +old = Nat.mul(mass(Digits.NumberDigit{low,high}),weight)
      +new = Nat.mul(amount,weight)
      +tail = Budget.total(~mass,model,area,cap,modulus,rest)
      Equal.trans(Nat,Nat.add(old,tail),Nat.add(old,prior),Nat.add(new,prior),
        Equal.cong(Nat,Nat,n => Nat.add(old,n),tail,prior,before),
        Equal.cong(Nat,Nat,n => Nat.add(Nat.mul(n,weight),prior),mass(Digits.NumberDigit{low,high}),amount,exact))
