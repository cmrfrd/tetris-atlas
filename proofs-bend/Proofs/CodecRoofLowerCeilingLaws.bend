import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPhysicalRowLaws.bend as Row

# 273. Lower-band population ceiling

def factor_mass(terms: +List<Count.Term>) -> Nat:
  match terms:
    case Nil{}: 0n
    case Con{Count.Term{_,weight},rest}: Nat.add(weight,factor_mass(rest))

# Guarantees: the sum of the physical row weights is at most the number of free-cell fillings.
# Why it matters: the lower band can be bounded by binary layouts before imposing holes, parity or upper-row constraints.
law codec_roof_physical_factor_mass_bounded:
  for +limit: Nat
  for +cells: +List<Row.Cell>
  for valid: Row.consistent(cells)
  {Nat.is_le(factor_mass(Row.factor(limit,cells)),Nat.pow(2n,Row.free_count(cells))) == True{} : Bool}

def Coefficients(~model: Polynomial.Polynomial,~limit: Nat) -> Type:
  @+index: Nat -> {Nat.is_le(Polynomial.coefficient(model,index),limit) == True{} : Bool}

def ceiling(+rows: Nat,+slots: Nat,+width: Nat) -> Nat:
  Nat.pow(Nat.mul(slots,Nat.pow(2n,width)),rows)

# Guarantees: every coefficient of a physical lower-band assembly is bounded by its slot and free-cell budget.
# Why it matters: this holds for every index, including coefficients outside the physical population, without allocating the proof's layout lists.
law codec_roof_assembled_coefficients_bounded:
  for ~rows: Nat
  for ~limit: Nat
  for ~slots: Nat
  for ~fixed: +List<Count.Fixed>
  for valid: Row.ValidRows(rows,fixed)
  Coefficients(~Assembly.sizes(Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{})),
    ~ceiling(rows,slots,List.length(&2,Count.Fixed,fixed)))

# Guarantees: the actual lower weight for any upper label fits a uniform ceiling for the assembled lower band.
# Why it matters: the forced-row upper enumeration can use this ceiling independently of its pruning and remaining hole budget.
law codec_roof_assembly_weight_bounded:
  for ~rows: Nat
  for ~width: Nat
  for ~area: Nat
  for ~fixed: +List<Count.Fixed>
  for ~valid: Row.ValidRows(rows,fixed)
  for +holes: Nat
  for +cells: Nat
  for +cap: Nat
  for +modulus: Nat
  {Nat.is_le(Budget.every(Assembly.sizes(Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})),
      area,area,0n,holes,cells,cap,modulus),
    Nat.mul(1n+area,ceiling(rows,1n+area,List.length(&2,Count.Fixed,fixed)))) == True{} : Bool}
