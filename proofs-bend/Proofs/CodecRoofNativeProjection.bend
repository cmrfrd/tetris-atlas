import Base
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofNativeEligibility.bend as EligibleProof
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofNativeProjectionLaws.bend as Laws
import ./CodecRoofPhysicalRowLaws.bend as Row

def row_last(count: Nat,+first: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+after: Assembly.Layout) ->
  {Laws.physical_rows(count,first,fixed,columns,Assembly.RowLayout{Laws.native_bits(Nat.add(count,first),fixed,columns),after}) ==
    Laws.physical_rows(1n+count,first,fixed,columns,after) : Assembly.Layout}:
  match count:
    case 0n: {==}
    case 1n++k:
      +head = Laws.native_bits(first,fixed,columns)
      +last = Nat.add(k,1n+first)
      +tail = Laws.physical_rows(1n+k,1n+first,fixed,columns,after)
      %A.add_succ(k,first) :
        {Assembly.RowLayout{head,Laws.physical_rows(k,1n+first,fixed,columns,
          Assembly.RowLayout{Laws.native_bits(_,fixed,columns),after})} == Assembly.RowLayout{head,tail} : Assembly.Layout}
      Equal.cong(Assembly.Layout,Assembly.Layout,part => Assembly.RowLayout{head,part},
        Laws.physical_rows(k,1n+first,fixed,columns,Assembly.RowLayout{Laws.native_bits(last,fixed,columns),after}),tail,
        row_last(k,1n+first,fixed,columns,after))

def last_zero(+count: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+after: Assembly.Layout) ->
  {Laws.physical_rows(count,0n,fixed,columns,Assembly.RowLayout{Laws.native_bits(count,fixed,columns),after}) ==
    Laws.physical_rows(1n+count,0n,fixed,columns,after) : Assembly.Layout}:
  %A.add_zero(count) :
    {Laws.physical_rows(count,0n,fixed,columns,Assembly.RowLayout{Laws.native_bits(_,fixed,columns),after}) ==
      Laws.physical_rows(1n+count,0n,fixed,columns,after) : Assembly.Layout}
  row_last(count,0n,fixed,columns,after)

def sweep(rows: Nat,+slots: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,
  +after: Assembly.Layout,total: Maybe<&2,Nat>) ->
  {Eligible.layout(Sweep.fold_target(rows,slots,width,fixed,Sweep.native_rows(rows,fixed,columns),Sweep.Target{after,total})) ==
    Laws.physical_rows(rows,0n,fixed,columns,after) : Assembly.Layout}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +column_word = Sweep.native_word(k,fixed,columns)
      +next : Assembly.Layout = Assembly.RowLayout{Laws.native_bits(k,fixed,columns),after}
      +more = Sweep.advance_total(slots,width,Row.constraints(k,fixed),column_word,total)
      +result = Eligible.layout(Sweep.fold_target(k,slots,width,fixed,Sweep.native_rows(k,fixed,columns),Sweep.Target{next,more}))
      +physical = Laws.physical_rows(k,0n,fixed,columns,next)
      Equal.trans(Assembly.Layout,result,physical,Laws.physical_rows(1n+k,0n,fixed,columns,after),
        sweep(k,slots,width,fixed,columns,next,more),
        last_zero(k,fixed,columns,after))

def Laws.codec_roof_native_sweep_layout(rows,slots,width,fixed,columns):
  sweep(rows,slots,width,fixed,columns,Assembly.Ground{},Some{0n})
