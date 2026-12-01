import Base
import ./CodecQuery.bend as Eq
import ./CodecRoofForwardCount.bend as Charge
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./ParityResidue.bend as Residue

def parity_cells(+upper: Nat,+lower: Nat) ->
  {Nat.mod(Nat.add(upper,lower),2n) == Nat.mod(Nat.add(Bool.pick(Nat,Residue.bit(upper),1n,0n),lower),2n) : Nat}:
  +reduced = Nat.mod(Nat.add(Nat.mod(upper,2n),lower),2n)
  +parity = Nat.mod(Nat.add(Bool.pick(Nat,Residue.bit(upper),1n,0n),lower),2n)
  Equal.trans(Nat,Nat.mod(Nat.add(upper,lower),2n),reduced,parity,
    Equal.sym(Nat,reduced,Nat.mod(Nat.add(upper,lower),2n),Residue.add(upper,lower)),
    Equal.cong(Nat,Nat,n => Nat.mod(Nat.add(n,lower),2n),Nat.mod(upper,2n),Bool.pick(Nat,Residue.bit(upper),1n,0n),Residue.canonical(upper)))

def parity_weight(+model: Polynomial.Polynomial,+area: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat) ->
  {Budget.selected(model,area,index,holes,cells,cap,2n) ==
    Budget.selected(model,area,index,holes,Bool.pick(Nat,Residue.bit(cells),1n,0n),cap,2n) : Nat}:
  +within = Nat.is_le(Nat.add(holes,Nat.sub(area,index)),cap)
  +coefficient = Polynomial.coefficient(model,index)
  +reduced = Bool.pick(Nat,Residue.bit(cells),1n,0n)
  Equal.cong(Nat,Nat,m => Bool.pick(Nat,Bool.and(within,Nat.is_eq(m,0n)),coefficient,0n),
    Nat.mod(Nat.add(cells,index),2n),Nat.mod(Nat.add(reduced,index),2n),parity_cells(cells,index))

def parity_total(+model: Polynomial.Polynomial,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat) ->
  {Budget.every(model,area,left,index,holes,cells,cap,2n) ==
    Budget.every(model,area,left,index,holes,Bool.pick(Nat,Residue.bit(cells),1n,0n),cap,2n) : Nat}:
  match left:
    case 0n: parity_weight(model,area,index,holes,cells,cap)
    case 1n+k:
      +bits = Bool.pick(Nat,Residue.bit(cells),1n,0n)
      Eq.sum_exact(Budget.selected(model,area,index,holes,cells,cap,2n),Budget.every(model,area,k,1n+index,holes,cells,cap,2n),
        Budget.selected(model,area,index,holes,bits,cap,2n),Budget.every(model,area,k,1n+index,holes,bits,cap,2n),
        parity_weight(model,area,index,holes,cells,cap),parity_total(model,area,k,1n+index,holes,cells,cap))

def rejected_weight(+model: Polynomial.Polynomial,+area: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,
  over: {Nat.is_le(holes,cap) == False{} : Bool}) ->
  {Budget.selected(model,area,index,holes,cells,cap,2n) == 0n : Nat}:
  +extra = Nat.sub(area,index)
  +fit = Nat.is_le(Nat.add(holes,extra),cap)
  Equal.cong(Bool,Nat,ok => Bool.pick(Nat,Bool.and(ok,Nat.is_eq(Nat.mod(Nat.add(cells,index),2n),0n)),Polynomial.coefficient(model,index),0n),
    fit,False{},Charge.reject_extended(holes,extra,cap,fit,{==},over))

def rejected_total(+model: Polynomial.Polynomial,+area: Nat,left: Nat,+index: Nat,+holes: Nat,+cells: Nat,+cap: Nat,
  +over: {Nat.is_le(holes,cap) == False{} : Bool}) ->
  {Budget.every(model,area,left,index,holes,cells,cap,2n) == 0n : Nat}:
  match left:
    case 0n: rejected_weight(model,area,index,holes,cells,cap,over)
    case 1n+k:
      Eq.sum_exact(Budget.selected(model,area,index,holes,cells,cap,2n),Budget.every(model,area,k,1n+index,holes,cells,cap,2n),0n,0n,
        rejected_weight(model,area,index,holes,cells,cap,over),rejected_total(model,area,k,1n+index,holes,cells,cap,over))
