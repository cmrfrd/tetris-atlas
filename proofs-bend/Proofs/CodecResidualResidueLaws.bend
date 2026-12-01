import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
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
