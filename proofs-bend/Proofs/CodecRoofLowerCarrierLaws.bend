import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofGridLaws.bend as Grid

# 230. Rectangular carriers of the materialized lower bands

def erase(rows: Nat,+width: Nat,grid: Grid.Grid(rows,width)) -> Assembly.Layout:
  match rows grid:
    case 0n Unit{}: Assembly.Ground{}
    case 1n+k Grid.Line{word,rest}: Assembly.RowLayout{Assembly.bits(width,word),erase(k,width,rest)}

def read_word(width: Nat,raw: +List<Bool>) -> Word(width):
  match width raw:
    case 0n _: WNil{}
    case 1n+k Nil{}: Word.zero(1n+k)
    case 1n+k Con{bit,tail}: WCon{bit,read_word(k,tail)}

def restore(rows: Nat,+width: Nat,raw: Assembly.Layout) -> Grid.Grid(rows,width):
  match rows raw:
    case 0n _: Unit{}
    case 1n+k Assembly.Ground{}: Grid.Line{Word.zero(width),restore(k,width,Assembly.Ground{})}
    case 1n+k Assembly.RowLayout{word,tail}: Grid.Line{read_word(width,word),restore(k,width,tail)}

# Guarantees: restoring an erased rectangular layout recovers its original grid cell for cell and in the original row order.
# Why it matters: two different lower boards cannot share the same raw lower layout in the reference count.
law codec_roof_lower_carrier_restore:
  for +rows: Nat
  for +width: Nat
  for +grid: Grid.Grid(rows,width)
  {restore(rows,width,erase(rows,width,grid)) == grid : Grid.Grid(rows,width)}

def Represented(+rows: Nat,+width: Nat,+raw: Assembly.Layout) -> Data:
  Sigma<&2,&2,Grid.Grid(rows,width),grid => {erase(rows,width,grid) == raw : Assembly.Layout}>

# Guarantees: restoring any represented raw layout and erasing it again returns the same ordered rows and bits.
# Why it matters: a counted raw layout can be restored by a deterministic function with no changes to its cells.
law codec_roof_lower_carrier_erase:
  for +rows: Nat
  for +width: Nat
  for +raw: Assembly.Layout
  for represented: Represented(rows,width,raw)
  {erase(rows,width,restore(rows,width,raw)) == raw : Assembly.Layout}

type Size is Data:
  Size{rows: Nat,width: Nat}

def rectangle(+size: Size,+raw: Assembly.Layout) -> Data:
  Size{rows,width} = size
  Represented(rows,width,raw)

def All(~E: Data,~T: Data,~P: @+env: E -> @+value: T -> Data,+env: E,items: +List<T>) -> Data:
  match items:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,P(env,head),_ => All(~E,~T,~P,env,tail)>

# Guarantees: every raw lower layout in any bucket is the exact erasure of a typed grid with the sweep's row count and the mask list's width.
# Why it matters: every counted lower layout can be joined to a full board without clipping or padding any of its cells.
law codec_roof_lower_bucket_carrier:
  for +rows: Nat
  for +limit: Nat
  for +slots: Nat
  for +fixed: +List<Count.Fixed>
  for +bucket: Nat
  All(~Size,~Assembly.Layout,~rectangle,Size{rows,List.length(&2,Count.Fixed,fixed)},
    Assembly.bucket(Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{}),bucket))
