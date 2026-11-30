import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./BoardCodecLaws.bend as Table
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Wide

# 106. Selection in wide retained intervals

# Each queried zero child splits the retained reference at its exact weight.
# A clean leaf or subtree is justified directly against the structural walk.
def Ready(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat, +key: Catalog.Key, +fuel: Nat, +n: Nat, +cursor: Dense.Cursor, +table: Codec.Table<n>) -> Data:
  match n cursor table:
    case m Dense.Cursor{structural,_,Dense.Mass{_,Digits.NumberZero{}}} _: Wide.Ready(~weight,base,11n,m,structural,table)
    case 0n _ Codec.Table{_,accept}: {accept == False{} : Bool}
    case 1n++k Dense.Cursor{+structural,+reversed,+mass} Codec.Table{_,Codec.Fork{+zero,+one}}:
      +zc = Sweep.step(k,structural,False{})
      +oc = Sweep.step(k,structural,True{})
      Sigma<&2,&2,Dense.Mass, left =>
        Sigma<&2,&2,Dense.Mass, right =>
          Sigma<&2,&2,{Dense.children_at(~count,~weight,base,k,key,fuel,zc,reversed,mass) ==
            Dense.Found{Dense.Fork{left,right}} : Dense.Outcome<Dense.Fork>}, _ =>
            Sigma<&2,&2,Wide.Weight(base,11n,Dense.kept(base,left),Codec.count(k,zero)), _ =>
              Sigma<&2,&2,Ready(~count,~weight,base,key,fuel,k,Dense.Cursor{zc,Con{False{},reversed},left},zero), _ =>
                Ready(~count,~weight,base,key,fuel,k,Dense.Cursor{oc,Con{True{},reversed},right},one)>>>>>

# Guarantees: the actual wide decoder agrees with the retained reference at every canonical ID when branch intervals and terminal decisions agree.
# Why it matters: a partition certificate can verify all native selection and rejection paths without restricting exclusion counts to scalars.
law codec_roof_dense_select_ready:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +id: Digits.Number
  for ready: Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  for id_ok: Sub.Valid(1n+quota,11n,id)
  {Dense.select_at(~count,~weight,1n+quota,n,key,fuel,cursor,id) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}

# Guarantees: the public decode guard preserves reference selection for every canonical ID, including IDs at or above capacity.
# Why it matters: the numeric bound rejects exactly the out-of-range canonical IDs when the plan's capacity and intervals are exact.
law codec_roof_dense_decode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +table: Codec.Table<n>
  for +id: Digits.Number
  for exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,n,Dense.Plan{key,fuel,cursor}),Codec.count(n,table))
  for ready: Ready(~count,~weight,1n+quota,key,fuel,n,cursor,table)
  for counted: Table.Counted(n,table)
  for +id_ok: Sub.Valid(1n+quota,11n,id)
  {Dense.decode_with_at(~count,~weight,1n+quota,n,Dense.Plan{key,fuel,cursor},id) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}

# Guarantees: exact canonical parent counts and zero-child counts justify a ready native fork once both child walks are justified.
# Why it matters: the readiness proof needs one exclusion query at each visited fork. The exact right interval is a consequence of the counts.
law codec_roof_dense_ready_fork:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +reversed: +List<Bool>
  for +all: Digits.Number
  for +low: Nat
  for +high: Digits.Number
  for +zdrop: Digits.Number
  for +zt: Codec.Table<n>
  for +ot: Codec.Table<n>
  for +dz: Nat
  for +dr: Nat
  for +all_ok: Wide.Weight(1n+quota,11n,all,Nat.add(Nat.add(Codec.count(n,zt),dz),Nat.add(Codec.count(n,ot),dr)))
  for +loss_ok: Wide.Weight(1n+quota,11n,Digits.NumberDigit{low,high},Nat.add(dz,dr))
  for +zero_ok: Wide.Weight(1n+quota,11n,weight(n,Sweep.step(n,cursor,False{})),Nat.add(Codec.count(n,zt),dz))
  for +zdrop_ok: Wide.Weight(1n+quota,11n,zdrop,dz)
  for receipt: {Dense.query(~count,key,Con{False{},reversed},fuel,Digits.is_zero(weight(n,Sweep.step(n,cursor,False{})))) ==
    Upper.Exact{zdrop} : Upper.Receipt}
  for ready_zero: Ready(~count,~weight,1n+quota,key,fuel,n,
    Dense.Cursor{Sweep.step(n,cursor,False{}),Con{False{},reversed},Dense.Mass{weight(n,Sweep.step(n,cursor,False{})),zdrop}},zt)
  for ready_one: Ready(~count,~weight,1n+quota,key,fuel,n,
    Dense.Cursor{Sweep.step(n,cursor,True{}),Con{True{},reversed},Dense.Mass{
      Digits.subtract_at(1n+quota,all,weight(n,Sweep.step(n,cursor,False{})),0n),
      Digits.subtract_at(1n+quota,Digits.NumberDigit{low,high},zdrop,0n)}},ot)
  Ready(~count,~weight,1n+quota,key,fuel,1n+n,Dense.Cursor{cursor,reversed,Dense.Mass{all,Digits.NumberDigit{low,high}}},Codec.fork(n,zt,ot))
