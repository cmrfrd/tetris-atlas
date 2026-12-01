import Base
import ../Tetris/CodecRoofCount.bend as Count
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
