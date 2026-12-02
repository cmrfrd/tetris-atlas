import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecSlotPopulation.bend as SlotProof
import ./CodecSlotPopulationLaws.bend as Slots
import ./CodecRowSweepGroups.bend as Groups
import ./CodecRowSweepHistory.bend as HistoryProof
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepScan.bend as ScanProof
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepLaws.bend as Bounds
import ./CodecRowSweepTrackedLaws.bend as Tracked
import ./CodecRowSweepTracked.bend as TrackedProof
import ./CodecRowSweepProjectionLaws.bend as Laws

type Transfer is Data:
  Transfer{n: Nat,cap: Nat,modulus_tail: Nat,row: Free.Row,at: U32}

def weight(query: Transfer,index: Nat) -> Nat:
  Transfer{n,cap,modulus_tail,row,at} = query
  Matrix.weight(index,n,cap,modulus_tail,row,at)

def fitted(+n: Nat,+cap: Nat,+modulus_tail: Nat,+items: +List<History.Partial<n>>,
  fit: History.AllFit(n,cap,modulus_tail,items)) ->
  Slots.InRange(Scan.sized(n,cap,modulus_tail),Laws.indices(n,cap,modulus_tail,items)):
  match items:
    case Nil{}: Unit{}
    case Con{_,+tail}:
      ((_,within),rest) = fit
      (within,fitted(n,cap,modulus_tail,tail,rest))

def literal_counts(+n: Nat,+cap: Nat,+modulus_tail: Nat,+at: U32,items: +List<History.Partial<n>>) ->
  {History.histogram(n,cap,modulus_tail,at,items) ==
    Slots.count(U32.to_nat(at),Laws.indices(n,cap,modulus_tail,items)) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +hit = Free.flag(History.at_slot(n,cap,modulus_tail,at,head))
      Equal.cong(Nat,Nat,k => Nat.add(hit,k),History.histogram(n,cap,modulus_tail,at,tail),
        Slots.count(U32.to_nat(at),Laws.indices(n,cap,modulus_tail,tail)),literal_counts(n,cap,modulus_tail,at,tail))

def literal_weights(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,items: +List<History.Partial<n>>) ->
  {Finite.sum(~Nat,~Transfer,~weight,Laws.indices(n,cap,modulus_tail,items),Transfer{n,cap,modulus_tail,row,at}) ==
    History.weighted(n,cap,modulus_tail,row,at,items) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +value = Matrix.weight(History.index(n,cap,modulus_tail,head),n,cap,modulus_tail,row,at)
      Equal.cong(Nat,Nat,k => Nat.add(value,k),
        Finite.sum(~Nat,~Transfer,~weight,Laws.indices(n,cap,modulus_tail,tail),Transfer{n,cap,modulus_tail,row,at}),
        History.weighted(n,cap,modulus_tail,row,at,tail),literal_weights(n,cap,modulus_tail,row,at,tail))

def dot_exact(values: +List<Nat>,+index: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32) ->
  {Scan.dot(values,index,n,cap,modulus_tail,row,at) ==
    Slots.dot(~Transfer,~weight,values,index,Transfer{n,cap,modulus_tail,row,at}) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +value = Nat.mul(Matrix.weight(index,n,cap,modulus_tail,row,at),head)
      Equal.cong(Nat,Nat,k => Nat.add(value,k),Scan.dot(tail,1n+index,n,cap,modulus_tail,row,at),
        Slots.dot(~Transfer,~weight,tail,1n+index,Transfer{n,cap,modulus_tail,row,at}),dot_exact(tail,1n+index,n,cap,modulus_tail,row,at))

def observed_layer(+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+at: U32,
  +items: +List<History.Partial<n>>,+fit: History.AllFit(n,cap,modulus_tail,items)) ->
  {Scan.dot(Laws.vector(n,cap,modulus_tail,items),0n,n,cap,modulus_tail,row,at) ==
    Slots.count(U32.to_nat(at),Laws.indices(n,cap,modulus_tail,History.advance(n,cap,modulus_tail,row,items))) : Nat}:
  +values = Laws.vector(n,cap,modulus_tail,items)
  +indices = Laws.indices(n,cap,modulus_tail,items)
  +query : Transfer = Transfer{n,cap,modulus_tail,row,at}
  +abstract = Slots.dot(~Transfer,~weight,values,0n,query)
  +literal = Finite.sum(~Nat,~Transfer,~weight,indices,query)
  +weighted = History.weighted(n,cap,modulus_tail,row,at,items)
  +next = History.advance(n,cap,modulus_tail,row,items)
  +hist = History.histogram(n,cap,modulus_tail,at,next)
  +ending = Slots.count(U32.to_nat(at),Laws.indices(n,cap,modulus_tail,next))
  Equal.trans(Nat,Scan.dot(values,0n,n,cap,modulus_tail,row,at),abstract,ending,dot_exact(values,0n,n,cap,modulus_tail,row,at),
    Equal.trans(Nat,abstract,literal,ending,Slots.codec_slot_population_dot_exact(~Transfer,~weight,query,Scan.sized(n,cap,modulus_tail),
      indices,fitted(n,cap,modulus_tail,items,fit)),
      Equal.trans(Nat,literal,weighted,ending,literal_weights(n,cap,modulus_tail,row,at,items),
        Equal.trans(Nat,weighted,hist,ending,History.codec_row_sweep_history_layer_exact(n,cap,modulus_tail,row,at,items,fit),
          literal_counts(n,cap,modulus_tail,at,next)))))

def rows_exact(+left: Nat,+at: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,
  +items: +List<History.Partial<n>>,
  +scope: {Nat.is_le(Scan.depth(n,cap,modulus_tail),31n) == True{} : Bool},
  +capacity: {Nat.is_le(Scan.sized(n,cap,modulus_tail),Bits.word_range(Scan.depth(n,cap,modulus_tail))) == True{} : Bool},
  +within: {Nat.is_le(Nat.add(at,left),Scan.sized(n,cap,modulus_tail)) == True{} : Bool},
  +fit: History.AllFit(n,cap,modulus_tail,items)) ->
  {Scan.row_values(left,at,n,cap,modulus_tail,row,Laws.vector(n,cap,modulus_tail,items)) ==
    Slots.coefficients(left,at,Laws.indices(n,cap,modulus_tail,History.advance(n,cap,modulus_tail,row,items))) : +List<Nat>}:
  match left:
    case 0n: {==}
    case 1n++k:
      +length = Scan.sized(n,cap,modulus_tail)
      +remaining = Groups.next_opening_fits(k,at,0n,length,within)
      +here = Groups.opening_fits(k,1n+at,0n,length,remaining)
      +address = U32.from_nat(at)
      +exact = ScanProof.address_exact(at,length,Scan.depth(n,cap,modulus_tail),here,capacity,scope)
      +source = Laws.vector(n,cap,modulus_tail,items)
      +dest = Laws.indices(n,cap,modulus_tail,History.advance(n,cap,modulus_tail,row,items))
      +head = Scan.dot(source,0n,n,cap,modulus_tail,row,address)
      +count = Slots.count(at,dest)
      +tail = Scan.row_values(k,1n+at,n,cap,modulus_tail,row,source)
      +more = Slots.coefficients(k,1n+at,dest)
      Equal.trans(+List<Nat>,Con{head,tail},Con{count,tail},Con{count,more},
        Equal.cong(Nat,+List<Nat>,x => Con{x,tail},head,count,
          Equal.trans(Nat,head,Slots.count(U32.to_nat(address),dest),count,
            observed_layer(n,cap,modulus_tail,row,address,items,fit),
            Equal.cong(Nat,Nat,i => Slots.count(i,dest),U32.to_nat(address),at,exact))),
        Equal.cong(+List<Nat>,+List<Nat>,xs => Con{count,xs},tail,more,
          rows_exact(k,1n+at,n,cap,modulus_tail,row,items,scope,capacity,remaining,fit)))

def Laws.codec_row_sweep_layer_projection(n,cap,modulus_tail,row,items,scope,capacity,fit):
  +length = Scan.sized(n,cap,modulus_tail)
  rows_exact(length,0n,n,cap,modulus_tail,row,items,scope,capacity,A.le_refl(length),fit)

def scan_exact(+rows: Nat,+n: Nat,+cap: Nat,+modulus_tail: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +items: +List<History.Partial<n>>,+scope: {Nat.is_le(Scan.depth(n,cap,modulus_tail),31n) == True{} : Bool},
  +capacity: {Nat.is_le(Scan.sized(n,cap,modulus_tail),Bits.word_range(Scan.depth(n,cap,modulus_tail))) == True{} : Bool},
  +fit: History.AllFit(n,cap,modulus_tail,items)) ->
  {Scan.scan(rows,n,cap,modulus_tail,ones,zeros,common,occupied,Laws.vector(n,cap,modulus_tail,items)) ==
    Laws.vector(n,cap,modulus_tail,History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,items)) : +List<Nat>}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +row = Free.row_masks(k,ones,zeros,common,occupied)
      +before = Scan.row_values(Scan.sized(n,cap,modulus_tail),0n,n,cap,modulus_tail,row,Laws.vector(n,cap,modulus_tail,items))
      +next = History.advance(n,cap,modulus_tail,row,items)
      +after = Laws.vector(n,cap,modulus_tail,next)
      Equal.trans(+List<Nat>,Scan.scan(k,n,cap,modulus_tail,ones,zeros,common,occupied,before),
        Scan.scan(k,n,cap,modulus_tail,ones,zeros,common,occupied,after),
        Laws.vector(n,cap,modulus_tail,History.run(k,n,cap,modulus_tail,ones,zeros,common,occupied,next)),
        Equal.cong(+List<Nat>,+List<Nat>,xs => Scan.scan(k,n,cap,modulus_tail,ones,zeros,common,occupied,xs),before,after,
          Laws.codec_row_sweep_layer_projection(n,cap,modulus_tail,row,items,scope,capacity,fit)),
        scan_exact(k,n,cap,modulus_tail,ones,zeros,common,occupied,next,scope,capacity,HistoryProof.advance_fits(n,cap,modulus_tail,row,items)))

def empty_mask_count(n: Nat) -> {Cells.count(n,Word.zero(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+k: empty_mask_count(k)

def empty_slot(+n: Nat,+cap: Nat,+modulus_tail: Nat) ->
  {History.index(n,cap,modulus_tail,History.Partial{Word.zero(n),False{},0n,0n}) == 0n : Nat}:
  Equal.cong(Nat,Nat,k => Sweep.slot(Sweep.Limits{n,cap,1n+modulus_tail},Sweep.State{k,False{},0n,0n}),Cells.count(n,Word.zero(n)),0n,empty_mask_count(n))

def seed_values(+left: Nat,+at: Nat) ->
  {Scan.seed_values(left,at) == Slots.coefficients(left,at,[0n]) : +List<Nat>}:
  match left:
    case 0n: {==}
    case 1n++k:
      +test = Nat.is_eq(0n,at)
      +flag = Free.flag(test)
      +a = Bool.pick(Nat,test,1n,0n)
      +b = Nat.add(flag,0n)
      +tail = Scan.seed_values(k,1n+at)
      +more = Slots.coefficients(k,1n+at,[0n])
      Equal.trans(+List<Nat>,Con{a,tail},Con{b,tail},Con{b,more},
        Equal.cong(Nat,+List<Nat>,x => Con{x,tail},a,b,Equal.sym(Nat,b,a,
          Equal.trans(Nat,b,flag,a,A.add_zero(flag),HistoryProof.flag_exact(test)))),
        Equal.cong(+List<Nat>,+List<Nat>,xs => Con{b,xs},tail,more,seed_values(k,1n+at)))

def seed_exact(+n: Nat,+cap: Nat,+modulus_tail: Nat) ->
  {Scan.seed_values(Scan.sized(n,cap,modulus_tail),0n) == Laws.vector(n,cap,modulus_tail,History.seed(n)) : +List<Nat>}:
  +size = Scan.sized(n,cap,modulus_tail)
  +initial = History.index(n,cap,modulus_tail,History.Partial{Word.zero(n),False{},0n,0n})
  %Equal.sym(Nat,initial,0n,empty_slot(n,cap,modulus_tail)) :
    {Scan.seed_values(size,0n) == Slots.coefficients(size,0n,[_]) : +List<Nat>}
  seed_values(size,0n)

def Laws.codec_row_sweep_initialized_projection(rows,n,cap,modulus_tail,ones,zeros,common,occupied,scope,capacity):
  +seed = Scan.seed_values(Scan.sized(n,cap,modulus_tail),0n)
  +initial = History.seed(n)
  +model = Laws.vector(n,cap,modulus_tail,initial)
  +fit = History.codec_row_sweep_history_run_fits(0n,n,cap,modulus_tail,ones,zeros,common,occupied)
  Equal.trans(+List<Nat>,Scan.scan(rows,n,cap,modulus_tail,ones,zeros,common,occupied,seed),
    Scan.scan(rows,n,cap,modulus_tail,ones,zeros,common,occupied,model),
    Laws.vector(n,cap,modulus_tail,History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,initial)),
    Equal.cong(+List<Nat>,+List<Nat>,xs => Scan.scan(rows,n,cap,modulus_tail,ones,zeros,common,occupied,xs),seed,model,seed_exact(n,cap,modulus_tail)),
    scan_exact(rows,n,cap,modulus_tail,ones,zeros,common,occupied,initial,scope,capacity,fit))

def Laws.codec_row_sweep_physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity):
  +initial = Scan.seed_values(Scan.sized(n,cap,modulus_tail),0n)
  +reference = History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,History.seed(n))
  Equal.cong(+List<Nat>,Nat,coeffs => Tracked.lane(Bounds.finish_last(n,cap),0n,1n+modulus_tail,need,coeffs),
    Scan.scan(rows,n,cap,modulus_tail,ones,zeros,common,occupied,initial),Laws.vector(n,cap,modulus_tail,reference),
    Laws.codec_row_sweep_initialized_projection(rows,n,cap,modulus_tail,ones,zeros,common,occupied,scope,capacity))

def Laws.codec_row_sweep_native_physical_tally(D,add,scale,free_scale,is_zero,lift,E,mass,sum,scaled,sound,env,
  rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok,zero,one):
  -native = Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,True{},rows,
    Sweep.Limits{n,cap,1n+modulus_tail},need,ones,zeros,common,occupied)
  +natural = Tracked.count(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied)
  +physical = Laws.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied)
  Equal.trans(Nat,mass(env,native),natural,physical,
    Tracked.codec_row_sweep_tracked_exact(~D,~add,~scale,~free_scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,
      rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity,need_ok,zero,one),
    Laws.codec_row_sweep_physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,scope,capacity))
