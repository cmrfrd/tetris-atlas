import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as View
import ./CodecQuery.bend as Sum
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepGroups.bend as GroupProof
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepAdvanceLaws.bend as Advance
import ./CodecRowSweepFinish.bend as FinishProof
import ./CodecRowSweepFinishLaws.bend as Finish
import ./CodecRowSweepScan.bend as ScanProof
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepTrackedLaws.bend as Laws

def length_unchanged(rows: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,+values: +List<Nat>,
  width: {List.length(&2,Nat,values) == Scan.sized(suffix,cap,modulus_tail) : Nat}) ->
  {List.length(&2,Nat,Scan.scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,values)) == Scan.sized(suffix,cap,modulus_tail) : Nat}:
  match rows:
    case 0n: width
    case 1n++k:
      +slots = Scan.sized(suffix,cap,modulus_tail)
      +row = Free.row_masks(k,ones,zeros,common,occupied)
      length_unchanged(k,suffix,cap,modulus_tail,ones,zeros,common,occupied,Scan.row_values(slots,0n,suffix,cap,modulus_tail,row,values),
        ScanProof.row_values_length(slots,0n,suffix,cap,modulus_tail,row,values))

def read_at(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+values: +List<Nat>,+skip: Nat,+start: Nat,-table: Array<D>,
  fits: {Nat.is_le(1n+skip,List.length(&2,Nat,values)) == True{} : Bool},
  known: Scan.Reads(~D,~E,~mass,env,values,start,table)) ->
  {Transfer.read(~D,~E,~mass,env,U32.from_nat(Nat.add(start,skip)),table) == Laws.value(values,skip) : Nat}:
  match values skip:
    case Nil{} k: Empty.absurd({Transfer.read(~D,~E,~mass,env,U32.from_nat(Nat.add(start,k)),table) == 0n : Nat},A.false_true(fits))
    case Con{+head,tail} 0n:
      (first,rest) = known
      %Equal.sym(Nat,Nat.add(start,0n),start,A.add_zero(start)) :
        {Transfer.read(~D,~E,~mass,env,U32.from_nat(_),table) == head : Nat}
      first
    case Con{head,+tail} 1n++k:
      (first,rest) = known
      %Equal.sym(Nat,Nat.add(start,1n+k),1n+Nat.add(start,k),A.add_succ(start,k)) :
        {Transfer.read(~D,~E,~mass,env,U32.from_nat(_),table) == Laws.value(tail,k) : Nat}
      read_at(~D,~E,~mass,env,tail,k,1n+start,table,fits,rest)

def ordinal_bound(+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+ordinal: Nat,
  checked: {Nat.divmod(Bounds.finish_index(need,1n+modulus_tail,ordinal),1n+modulus_tail) == (ordinal,need) : Nat & Nat}
    & {Nat.is_le(1n+Bounds.finish_index(need,1n+modulus_tail,ordinal),Scan.sized(suffix,cap,modulus_tail)) == True{} : Bool}) ->
  {Nat.is_le(1n+Bounds.finish_index(need,1n+modulus_tail,ordinal),Scan.sized(suffix,cap,modulus_tail)) == True{} : Bool}:
  (_,bound) = checked
  bound

def lane_head(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+ordinal: Nat,
  +values: +List<Nat>,+source: View.Tree<D>,need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool},
  ordinal_ok: {Nat.is_le(ordinal,Bounds.finish_last(suffix,cap)) == True{} : Bool},
  width: {List.length(&2,Nat,values) == Scan.sized(suffix,cap,modulus_tail) : Nat},known: Scan.Reads(~D,~E,~mass,env,values,0n,View.build(D,source))) ->
  {mass(env,Advance.coefficient(~D,source,Bounds.finish_index(need,1n+modulus_tail,ordinal))) ==
    Laws.value(values,Bounds.finish_index(need,1n+modulus_tail,ordinal)) : Nat}:
  +index = Bounds.finish_index(need,1n+modulus_tail,ordinal)
  +slots = Scan.sized(suffix,cap,modulus_tail)
  +length = List.length(&2,Nat,values)
  +bounded = ordinal_bound(suffix,cap,modulus_tail,need,ordinal,
    Bounds.codec_row_sweep_finish_index_bounded(suffix,cap,modulus_tail,need,ordinal,need_ok,ordinal_ok))
  read_at(~D,~E,~mass,env,values,index,0n,View.build(D,source),A.le_right(1n+index,slots,length,Equal.sym(Nat,length,slots,width),bounded),known)

def lane_matches(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+left: Nat,+ordinal: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,
  +values: +List<Nat>,+source: View.Tree<D>,+need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool},
  +within: {Nat.is_le(Nat.add(ordinal,left),Bounds.finish_last(suffix,cap)) == True{} : Bool},
  +width: {List.length(&2,Nat,values) == Scan.sized(suffix,cap,modulus_tail) : Nat},+known: Scan.Reads(~D,~E,~mass,env,values,0n,View.build(D,source))) ->
  {Finish.lane_sum(~D,~E,~mass,env,left,1n+modulus_tail,Bounds.finish_index(need,1n+modulus_tail,ordinal),source) ==
    Laws.lane(left,ordinal,1n+modulus_tail,need,values) : Nat}:
  match left:
    case 0n:
      lane_head(~D,~E,~mass,env,suffix,cap,modulus_tail,need,ordinal,values,source,need_ok,
        GroupProof.opening_fits(0n,ordinal,0n,Bounds.finish_last(suffix,cap),within),width,known)
    case 1n++k:
      +stride = {1n+modulus_tail : Nat}
      +index = Bounds.finish_index(need,stride,ordinal)
      +next = Bounds.finish_index(need,stride,1n+ordinal)
      +head = mass(env,Advance.coefficient(~D,source,index))
      +expected = Laws.value(values,index)
      +tail = Laws.lane(k,1n+ordinal,stride,need,values)
      +last = Bounds.finish_last(suffix,cap)
      +here = GroupProof.opening_fits(1n+k,ordinal,0n,last,within)
      +later = GroupProof.next_opening_fits(k,ordinal,0n,last,within)
      %Equal.sym(Nat,Nat.add(index,stride),next,Bounds.codec_row_sweep_finish_index_step(need,stride,ordinal)) :
        {Nat.add(head,Finish.lane_sum(~D,~E,~mass,env,k,stride,_,source)) == Nat.add(expected,tail) : Nat}
      Sum.sum_exact(head,Finish.lane_sum(~D,~E,~mass,env,k,stride,next,source),expected,tail,
        lane_head(~D,~E,~mass,env,suffix,cap,modulus_tail,need,ordinal,values,source,need_ok,here,width,known),
        lane_matches(~D,~E,~mass,env,k,1n+ordinal,suffix,cap,modulus_tail,need,values,source,need_ok,later,width,known))

def finish_reads(~D: Data,~add: D -> D -> D,~E: Data,~mass: E -> D -> Nat,~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),+env: E,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+need: Nat,+values: +List<Nat>,+zero_value: D,-native: Array<D>,
  need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool},zero: {mass(env,zero_value) == 0n : Nat},
  width: {List.length(&2,Nat,values) == Scan.sized(suffix,cap,modulus_tail) : Nat},known: Scan.Reads(~D,~E,~mass,env,values,0n,native),
  view: View.Snapshot(D,native)) ->
  {mass(env,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,1n+modulus_tail},need,native,zero_value)) ==
    Laws.lane(Bounds.finish_last(suffix,cap),0n,1n+modulus_tail,need,values) : Nat}:
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +stride = {1n+modulus_tail : Nat}
  +last = Bounds.finish_last(suffix,cap)
  +expect = Laws.lane(last,0n,stride,need,values)
  %same : {mass(env,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,stride},need,_,zero_value)) == expect : Nat}
  Equal.trans(Nat,mass(env,Sweep.finish(~D,~add,Sweep.Limits{suffix,cap,stride},need,copy,zero_value)),
    Finish.lane_sum(~D,~E,~mass,env,last,stride,need,tree),expect,
    Finish.codec_row_sweep_finish_exact(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,need,tree,zero_value,zero),
    lane_matches(~D,~E,~mass,env,last,0n,suffix,cap,modulus_tail,need,values,tree,need_ok,A.le_refl(last),width,
      (%Equal.sym(Array<D>,copy,native,same) : Scan.Reads(~D,~E,~mass,env,values,0n,_)
       known)))

def Laws.codec_row_sweep_tracked_exact(D,add,scale,free_scale,is_zero,lift,E,mass,sum,scaled,sound,env,rows,suffix,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok,zero,one):
  +slots = Scan.sized(suffix,cap,modulus_tail)
  +seed = Scan.seed_values(slots,0n)
  +values = Scan.scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,seed)
  -scanned = Sweep.scan(~D,~add,~scale,~is_zero,~lift,rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,Scan.initial(~D,~lift,suffix,cap,modulus_tail))
  finish_reads(~D,~add,~E,~mass,~sum,env,suffix,cap,modulus_tail,need,values,lift(0n),scanned,need_ok,zero,
    length_unchanged(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,seed,ScanProof.seed_width(slots,0n)),
    Scan.codec_row_sweep_initialized_exact(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,
      scope,capacity,zero,one),
    View.snapshot(D,Sweep.scan(~D,~add,~scale,~is_zero,~lift,rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,Scan.initial(~D,~lift,suffix,cap,modulus_tail))))
