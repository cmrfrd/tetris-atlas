import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecArrayUpdate.bend as View
import ./CodecQuery.bend as Sum
import ./CodecRowSweepGroups.bend as GroupProof
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepAdvanceLaws.bend as Advance
import ./CodecRowSweepMatrix.bend as MatrixProof
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepSeed.bend as SeedProof
import ./CodecRowSweepSeedLaws.bend as Seed
import ./CodecRowSweepScanLaws.bend as Laws

def row_values_length(left: Nat,+at: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+values: +List<Nat>) ->
  {List.length(&2,Nat,Laws.row_values(left,at,suffix,cap,modulus_tail,row,values)) == left : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Nat,Laws.row_values(k,1n+at,suffix,cap,modulus_tail,row,values)),k,
        row_values_length(k,1n+at,suffix,cap,modulus_tail,row,values))

def dot_reads(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+values: +List<Nat>,+index: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: View.Tree<D>,+at: U32,known: Laws.Reads(~D,~E,~mass,env,values,index,View.build(D,source))) ->
  {Matrix.dot(~Matrix.Source<E,D>,~Matrix.numeric_coefficient(~D,~E,~mass),List.length(&2,Nat,values),index,suffix,cap,modulus_tail,row,Matrix.Observed{env,source},at) ==
    Laws.dot(values,index,suffix,cap,modulus_tail,row,at) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{+head,+tail}:
      (first,rest) = known
      +w = Matrix.weight(index,suffix,cap,modulus_tail,row,at)
      +coefficient = Matrix.numeric_coefficient(~D,~E,~mass,Matrix.Observed{env,source},index)
      +native_tail = Matrix.dot(~Matrix.Source<E,D>,~Matrix.numeric_coefficient(~D,~E,~mass),List.length(&2,Nat,tail),1n+index,
        suffix,cap,modulus_tail,row,Matrix.Observed{env,source},at)
      +pure_tail = Laws.dot(tail,1n+index,suffix,cap,modulus_tail,row,at)
      Sum.sum_exact(Nat.mul(w,coefficient),native_tail,Nat.mul(w,head),pure_tail,
        Equal.cong(Nat,Nat,n => Nat.mul(w,n),coefficient,head,first),
        dot_reads(~D,~E,~mass,env,tail,1n+index,suffix,cap,modulus_tail,row,source,at,rest))

def matrix_reads(~D: Data,~is_zero: D -> Bool,~E: Data,~mass: E -> D -> Nat,~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass),+env: E,
  +suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: View.Tree<D>,+values: +List<Nat>,+at: U32,
  width: {List.length(&2,Nat,values) == Laws.sized(suffix,cap,modulus_tail) : Nat},
  known: Laws.Reads(~D,~E,~mass,env,values,0n,View.build(D,source))) ->
  {Advance.scan_count(~D,~is_zero,~E,~mass,env,Laws.sized(suffix,cap,modulus_tail),0n,suffix,cap,modulus_tail,row,source,at) ==
    Laws.dot(values,0n,suffix,cap,modulus_tail,row,at) : Nat}:
  +slots = Laws.sized(suffix,cap,modulus_tail)
  +native = Advance.scan_count(~D,~is_zero,~E,~mass,env,slots,0n,suffix,cap,modulus_tail,row,source,at)
  +middle = Matrix.dot(~Matrix.Source<E,D>,~Matrix.numeric_coefficient(~D,~E,~mass),slots,0n,suffix,cap,modulus_tail,row,Matrix.Observed{env,source},at)
  +model = Laws.dot(values,0n,suffix,cap,modulus_tail,row,at)
  Equal.trans(Nat,native,middle,model,Matrix.codec_row_sweep_scan_matrix(~D,~is_zero,~E,~mass,~sound,env,slots,0n,suffix,cap,modulus_tail,row,source,at),
    (%width : {Matrix.dot(~Matrix.Source<E,D>,~Matrix.numeric_coefficient(~D,~E,~mass),_,0n,suffix,cap,modulus_tail,row,Matrix.Observed{env,source},at) == model : Nat}
     dot_reads(~D,~E,~mass,env,values,0n,suffix,cap,modulus_tail,row,source,at,known)))

def observed(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+depth: Nat,+at: U32,+amount: Nat,-table: Array<D>,
  known: Transfer.At(~D,~E,~mass,env,depth,at,amount,table)) -> {Transfer.read(~D,~E,~mass,env,at,table) == amount : Nat}:
  (_,count) = known
  count

def address_exact(+at: Nat,+slots: Nat,+depth: Nat,
  within: {Nat.is_le(1n+at,slots) == True{} : Bool},capacity: {Nat.is_le(slots,Bits.word_range(depth)) == True{} : Bool},
  scope: {Nat.is_le(depth,31n) == True{} : Bool}) -> {U32.to_nat(U32.from_nat(at)) == at : Nat}:
  +bound = Bits.word_range(depth)
  Bits.u32_from_nat_exact(at,A.le_trans(1n+at,slots,Bits.word_range(32n),within,
    A.le_trans(slots,bound,Bits.word_range(32n),capacity,Address.range_monotone(depth,32n,A.le_trans(depth,31n,32n,scope,{==})))))

def address_within(+at: Nat,+slots: Nat,+depth: Nat,
  +within: {Nat.is_le(1n+at,slots) == True{} : Bool},+capacity: {Nat.is_le(slots,Bits.word_range(depth)) == True{} : Bool},
  scope: {Nat.is_le(depth,31n) == True{} : Bool}) -> {Nat.is_lt(U32.to_nat(U32.from_nat(at)),Bits.word_range(depth)) == True{} : Bool}:
  +bound = Bits.word_range(depth)
  +fits = A.le_trans(1n+at,slots,bound,within,capacity)
  %Equal.sym(Nat,U32.to_nat(U32.from_nat(at)),at,address_exact(at,slots,depth,within,capacity,scope)) : {Nat.is_lt(_,bound) == True{} : Bool}
  Address.successor_le_lt(at,bound,fits)

def row_reads(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Groups.ScaledAt(~D,~scale,~E,~mass),~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass),+env: E,
  +left: Nat,+at: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+row: Free.Row,+source: View.Tree<D>,+values: +List<Nat>,
  +scope: {Nat.is_le(Laws.depth(suffix,cap,modulus_tail),31n) == True{} : Bool},
  +capacity: {Nat.is_le(Laws.sized(suffix,cap,modulus_tail),Bits.word_range(Laws.depth(suffix,cap,modulus_tail))) == True{} : Bool},
  +zero: {mass(env,lift(0n)) == 0n : Nat},+width: {List.length(&2,Nat,values) == Laws.sized(suffix,cap,modulus_tail) : Nat},
  +within: {Nat.is_le(Nat.add(at,left),Laws.sized(suffix,cap,modulus_tail)) == True{} : Bool},
  +known: Laws.Reads(~D,~E,~mass,env,values,0n,View.build(D,source))) ->
  Laws.Reads(~D,~E,~mass,env,Laws.row_values(left,at,suffix,cap,modulus_tail,row,values),at,Sweep.advance(~D,~add,~scale,~is_zero,Laws.sized(suffix,cap,modulus_tail),0n,Sweep.Limits{suffix,cap,1n+modulus_tail},row,
    (View.build(D,source),Array.new(D,Laws.depth(suffix,cap,modulus_tail),lift(0n))))):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +slots = Laws.sized(suffix,cap,modulus_tail)
      +depth = Laws.depth(suffix,cap,modulus_tail)
      +address = U32.from_nat(at)
      +after_head = GroupProof.next_opening_fits(k,at,0n,slots,within)
      +this = GroupProof.opening_fits(k,1n+at,0n,slots,after_head)
      +native_head = Advance.scan_count(~D,~is_zero,~E,~mass,env,slots,0n,suffix,cap,modulus_tail,row,source,address)
      -after = Sweep.advance(~D,~add,~scale,~is_zero,slots,0n,Sweep.Limits{suffix,cap,1n+modulus_tail},row,
        (View.build(D,source),Array.new(D,depth,lift(0n))))
      +model_head = Laws.dot(values,0n,suffix,cap,modulus_tail,row,address)
      (Equal.trans(Nat,Transfer.read(~D,~E,~mass,env,address,after),native_head,model_head,
        observed(~D,~E,~mass,env,depth,address,native_head,after,
          Advance.codec_row_sweep_fresh_layer_exact(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,env,suffix,cap,modulus_tail,row,source,address,
            scope,capacity,address_within(at,slots,depth,this,capacity,scope),zero)),
        matrix_reads(~D,~is_zero,~E,~mass,~sound,env,suffix,cap,modulus_tail,row,source,values,address,width,known)),
        row_reads(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,k,1n+at,suffix,cap,modulus_tail,row,source,values,
          scope,capacity,zero,width,after_head,known))

def scan_step(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,~E: Data,~mass: E -> D -> Nat,
  ~sum: Transfer.AdditiveAt(~D,~add,~E,~mass),~scaled: Groups.ScaledAt(~D,~scale,~E,~mass),~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass),+env: E,
  +rows: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,+values: +List<Nat>,
  -source: Array<D>,+scope: {Nat.is_le(Laws.depth(suffix,cap,modulus_tail),31n) == True{} : Bool},
  +capacity: {Nat.is_le(Laws.sized(suffix,cap,modulus_tail),Bits.word_range(Laws.depth(suffix,cap,modulus_tail))) == True{} : Bool},
  +zero: {mass(env,lift(0n)) == 0n : Nat},+width: {List.length(&2,Nat,values) == Laws.sized(suffix,cap,modulus_tail) : Nat},
  known: Laws.Reads(~D,~E,~mass,env,values,0n,source),view: View.Snapshot(D,source),
  resume: @+next_values: +List<Nat> -> @next: Array<D> ->
    {List.length(&2,Nat,next_values) == Laws.sized(suffix,cap,modulus_tail) : Nat} -> Laws.Reads(~D,~E,~mass,env,next_values,0n,next) ->
    Laws.Reads(~D,~E,~mass,env,Laws.scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,next_values),0n,Sweep.scan(~D,~add,~scale,~is_zero,~lift,rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,next))) ->
  Laws.Reads(~D,~E,~mass,env,Laws.scan(1n+rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,values),0n,Sweep.scan(~D,~add,~scale,~is_zero,~lift,1n+rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,source)):
  (+tree,+same) = view
  -copy = View.build(D,tree)
  +slots = Laws.sized(suffix,cap,modulus_tail)
  +depth = Laws.depth(suffix,cap,modulus_tail)
  +row = Free.row_masks(rows,ones,zeros,common,occupied)
  +model = Laws.row_values(slots,0n,suffix,cap,modulus_tail,row,values)
  known_copy : Laws.Reads(~D,~E,~mass,env,values,0n,copy) = (%Equal.sym(Array<D>,copy,source,same) : Laws.Reads(~D,~E,~mass,env,values,0n,_)
    known)
  %same : Laws.Reads(~D,~E,~mass,env,Laws.scan(rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,model),0n,Sweep.scan(~D,~add,~scale,~is_zero,~lift,1n+rows,Sweep.Limits{suffix,cap,1n+modulus_tail},ones,zeros,common,occupied,_))
  resume(model,Sweep.advance(~D,~add,~scale,~is_zero,slots,0n,Sweep.Limits{suffix,cap,1n+modulus_tail},row,
    (View.build(D,tree),Array.new(D,depth,lift(0n)))),row_values_length(slots,0n,suffix,cap,modulus_tail,row,values),
    row_reads(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,slots,0n,suffix,cap,modulus_tail,row,tree,values,
      scope,capacity,zero,width,A.le_refl(slots),known_copy))

def Laws.codec_row_sweep_scan_exact(D,add,scale,is_zero,lift,E,mass,sum,scaled,sound,env,rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,values,source,scope,capacity,zero,width,known):
  match rows:
    case 0n: known
    case 1n++k:
      scan_step(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,k,suffix,cap,modulus_tail,ones,zeros,common,occupied,values,source,
        scope,capacity,zero,width,known,View.snapshot(D,source),model => next => sized => reads =>
          Laws.codec_row_sweep_scan_exact(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,k,suffix,cap,modulus_tail,ones,zeros,common,occupied,
            model,next,scope,capacity,zero,sized,reads))


def seed_width(left: Nat,+at: Nat) -> {List.length(&2,Nat,Laws.seed_values(left,at)) == left : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Nat,Laws.seed_values(k,1n+at)),k,seed_width(k,1n+at))

def seed_reads(~D: Data,~lift: Nat -> D,~E: Data,~mass: E -> D -> Nat,+env: E,+left: Nat,+at: Nat,+suffix: Nat,+cap: Nat,+modulus_tail: Nat,
  +scope: {Nat.is_le(Laws.depth(suffix,cap,modulus_tail),31n) == True{} : Bool},
  +capacity: {Nat.is_le(Laws.sized(suffix,cap,modulus_tail),Bits.word_range(Laws.depth(suffix,cap,modulus_tail))) == True{} : Bool},
  within: {Nat.is_le(Nat.add(at,left),Laws.sized(suffix,cap,modulus_tail)) == True{} : Bool},
  +zero: {mass(env,lift(0n)) == 0n : Nat},+one: {mass(env,lift(1n)) == 1n : Nat}) ->
  Laws.Reads(~D,~E,~mass,env,Laws.seed_values(left,at),at,Laws.initial(~D,~lift,suffix,cap,modulus_tail)):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +slots = Laws.sized(suffix,cap,modulus_tail)
      +depth = Laws.depth(suffix,cap,modulus_tail)
      +address = U32.from_nat(at)
      +after_head = GroupProof.next_opening_fits(k,at,0n,slots,within)
      +this = GroupProof.opening_fits(k,1n+at,0n,slots,after_head)
      -table = Laws.initial(~D,~lift,suffix,cap,modulus_tail)
      +value = Seed.unit_mass(address)
      (Equal.trans(Nat,Transfer.read(~D,~E,~mass,env,address,table),value,Bool.pick(Nat,Nat.is_eq(0n,at),1n,0n),
        observed(~D,~E,~mass,env,depth,address,value,table,Seed.codec_row_sweep_initial_exact(~D,~lift,~E,~mass,env,
          Sweep.Limits{suffix,cap,1n+modulus_tail},address,scope,address_within(at,slots,depth,this,capacity,scope),zero,one)),
        Equal.cong(Nat,Nat,n => Bool.pick(Nat,Nat.is_eq(0n,n),1n,0n),U32.to_nat(address),at,address_exact(at,slots,depth,this,capacity,scope))),
        seed_reads(~D,~lift,~E,~mass,env,k,1n+at,suffix,cap,modulus_tail,scope,capacity,after_head,zero,one))

def Laws.codec_row_sweep_initialized_exact(D,add,scale,is_zero,lift,E,mass,sum,scaled,sound,env,rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,scope,capacity,zero,one):
  +slots = Laws.sized(suffix,cap,modulus_tail)
  Laws.codec_row_sweep_scan_exact(~D,~add,~scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,
    rows,suffix,cap,modulus_tail,ones,zeros,common,occupied,Laws.seed_values(slots,0n),Laws.initial(~D,~lift,suffix,cap,modulus_tail),
    scope,capacity,zero,seed_width(slots,0n),seed_reads(~D,~lift,~E,~mass,env,slots,0n,suffix,cap,modulus_tail,scope,capacity,A.le_refl(slots),zero,one))
