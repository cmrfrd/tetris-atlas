import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Solid.bend as Solid
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualColumnsLaws.bend as Columns

# 309. Native occupancy residue

type Radix is Data:
  Mod1{}
  Mod2{}
  Mod4{}

def quota(radix: Radix) -> Nat:
  match radix:
    case Mod1{}: 0n
    case Mod2{}: 1n
    case Mod4{}: 3n

def select(remainder: Nat) -> Radix:
  match remainder:
    case 0n: Mod4{}
    case 2n: Mod2{}
    case _: Mod1{}

def cells(remaining: Nat,bits: +List<Bool>) -> Nat:
  match remaining bits:
    case 1n++k Con{False{},tail}: cells(k,tail)
    case 1n++k Con{True{},tail}: 1n+cells(k,tail)
    case _ _: 0n

def Seen(expected: U32,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{_,_,_,_,residue}: {residue == expected : U32}

def catalog_remainder(key: Catalog.Key) -> Nat:
  Catalog.CodecKey{Catalog.Dimensions{columns,_},_,_} = key
  Nat.mod(columns,4n)

# Guarantees: every live catalog prefix has the occupancy residue of its consumed bits at the key's modulus.
# Why it matters: the row sweep can use the native residue as an exact constraint on the unfinished suffix.
law codec_residual_catalog_prefix_residue:
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  Seen(U32.from_nat(Nat.mod(cells(Catalog.width(key),prefix),Catalog.cell_modulus(catalog_remainder(key)))),
    Columns.fields(Dense.restrict(Catalog.width(key),Sweep.Cursor{Residual.rules(key),Residual.initial(key)},prefix)))

# 310. Acceptance from the physical prefix observations

def observed_accepts(mask: Prefix.PackedColumns,budget: Maybe<&2,Nat>,residue: U32) -> Bool:
  match mask budget:
    case _ None{}: False{}
    case Prefix.PackedColumns{common,occupied,_} Some{_}:
      Bool.and(U32.is_zero(common),Bool.and(Solid.column_prefix(occupied),U32.is_zero(residue)))

def observed_key(+key: Catalog.Key,+prefix: +List<Bool>) -> Bool:
  Catalog.CodecKey{Catalog.Dimensions{+columns,_},+rows,_} = key
  observed_accepts(Columns.observe(columns,rows,prefix,Columns.seed(rows),0),
    Budget.spend(Budget.prefix_holes(columns,rows,prefix),Prefix.budget_reading(Residual.initial(key))),
    U32.from_nat(Nat.mod(cells(Catalog.width(key),prefix),Catalog.cell_modulus(catalog_remainder(key)))))

def reached(+key: Catalog.Key,prefix: +List<Bool>) -> Residual.State:
  Columns.fields(Dense.restrict(Catalog.width(key),Sweep.Cursor{Residual.rules(key),Residual.initial(key)},prefix))

# Guarantees: at the supplied prefix the residual acceptance test agrees with the geometric, hole and occupancy observations on the input.
# Why it matters: for a full word the reference observations can establish the structural leaf decision without replaying the residual scan.
law codec_residual_catalog_observed_acceptance:
  for +columns: Nat
  for +quota: Nat
  for +playable: Nat
  for +holes: Nat
  for +prefix: +List<Bool>
  for room: {Nat.is_le(1n+quota,32n) == True{} : Bool}
  {Residual.accepts(reached(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes},prefix)) ==
    observed_key(Catalog.CodecKey{Catalog.Dimensions{columns,playable},1n+quota,holes},prefix) : Bool}
