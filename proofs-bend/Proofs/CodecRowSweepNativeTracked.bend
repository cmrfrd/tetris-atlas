import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixCharge.bend as ChargeProof
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLiveAdmission.bend as Admission
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepMatrixLaws.bend as Matrix
import ./CodecRowSweepNativeCall.bend as CallProof
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeTrackedLaws.bend as Laws
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepProjection.bend as ProjectionProof
import ./CodecRowSweepProjectionLaws.bend as Projection
import ./CodecRowSweepReferenceCount.bend as ReferenceProof
import ./CodecRowSweepReferenceCountLaws.bend as Reference
import ./CodecRowSweepReferenceOccurrencesLaws.bend as Occurs
import ./CodecRowSweep.bend as SweepProof
import ./CodecRowSweepLaws.bend as SweepLaws
import ./CodecRowSweepScanLaws.bend as Scan
import ./CodecRowSweepTransferLaws.bend as Credit
import ./CodecRowSweepTrackedArithmetic.bend as Scalars
import ./CodecRowSweepWordPopulationLaws.bend as Words
import ./CodecSlotDepth.bend as DepthProof
import ./CodecSlotDepthLaws.bend as Depth
import ./CodecWide.bend as Div
import ./CodecWordPopulationLaws.bend as Ref
import ./Equality.bend as Eq

def suffix_inside(+rows: Nat,+suffix: Nat,+done: +List<Word(rows)>) ->
  {Nat.is_le(1n+suffix,Live.columns(rows,suffix,done)) == True{} : Bool}:
  +past = List.length(&2,Word(rows),done)
  A.le_right(1n+suffix,Nat.add(1n+suffix,past),Live.columns(rows,suffix,done),A.add_comm(1n+suffix,past),Div.le_append(1n+suffix,past))

def dimensions(+rows: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,
  +common: U32,+occupied: U32,+current: U32,+left: U32,+residue: U32,
  +valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}) == True{} : Bool},
  inside: {Nat.is_le(1n+suffix,columns) == True{} : Bool},
  enabled: {Call.tracks(rows,bottom,current,left,Call.factors(rows,bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},
    common,occupied,current,left,residue)) == True{} : Bool}) ->
  Laws.TableBounds(rows,suffix,Residue.quota(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}),
    Bound.restored_cap(Call.factors(rows,bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},
      common,occupied,current,left,residue))):
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +width_ok = ChargeProof.catalog_columns_fit(columns,playable,rows,cap,valid)
  +room = A.le_trans(1n+suffix,columns,14n,inside,width_ok)
  +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
  +budget = Bound.restored_cap(factors)
  +tracked = Sweep.tracks_holes(rows,suffix,budget)
  +pending = Sweep.tracks_pending_holes(rows,suffix,1n+bottom,U32.is_ne(current,0),U32.to_nat(left))
  (Natural.row_bound(columns,playable,rows,cap,valid),(room,
    (Natural.bounded_quota(Native.select(Native.catalog_remainder(key))),Eq.and_left(tracked,pending,enabled))))

def array_scope(+suffix: Nat,+budget: Nat,+quota: Nat,room: Depth.Allocates(Scan.sized(suffix,budget,quota),Scan.depth(suffix,budget,quota))) ->
  Laws.AllocationAt(suffix,budget,quota):
  (within,capacity) = room
  (A.le_trans(Scan.depth(suffix,budget,quota),16n,31n,within,{==}),capacity)

def allocation(+rows: Nat,+suffix: Nat,+quota: Nat,+budget: Nat,bounds: Laws.TableBounds(rows,suffix,quota,budget)) ->
  Laws.AllocationAt(suffix,budget,quota):
  (height,(width,(modulus,tracked))) = bounds
  +slots = Sweep.size(Sweep.Limits{suffix,budget,1n+quota})
  +bits = Nat.add(5n,Nat.add(9n,2n))
  +fits = SweepLaws.codec_row_sweep_tracked_table_bounded(rows,suffix,budget,1n+quota,height,width,modulus,tracked)
  array_scope(suffix,budget,quota,Depth.codec_slot_depth_bounded(slots,
    A.le_right(slots,Bits.word_range(bits),Bits.word_range(16n),Equal.cong(Nat,Nat,Bits.word_range,bits,16n,{==}),fits)))

def tracked_rows(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,~E: Data,
  ~mass: E -> D -> Nat,~sum: Credit.AdditiveAt(~D,~add,~E,~mass),~scaled: Groups.ScaledAt(~D,~scale,~E,~mass),~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass),+env: E,
  +rows: Nat,+quota: Nat,+bottom: Nat,+current: U32,+left: U32,+n: Nat,+cap: Nat,+need: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +cache: Factors.Cache,
  enabled: {Call.tracks(rows,bottom,current,left,Factored.TailFactors{1n+quota,n,cap,need,ones,zeros,common,occupied,cache}) == True{} : Bool},
  allocation: Laws.Allocation(quota,Factored.TailFactors{1n+quota,n,cap,need,ones,zeros,common,occupied,cache}),
  +need_ok: {Nat.is_le(need,quota) == True{} : Bool},zero: {mass(env,lift(0n)) == 0n : Nat},one: {mass(env,lift(1n)) == 1n : Nat}) ->
  {mass(env,Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),
      Factored.TailFactors{1n+quota,n,cap,need,ones,zeros,common,occupied,cache})) ==
    List.length(&2,Word(Nat.mul(1n+n,rows)),Occurs.encoded(rows,n,quota,Factored.TailFactors{1n+quota,n,cap,need,ones,zeros,common,occupied,cache})) : Nat}:
  (scope,capacity) = allocation
  +prefix : Factored.Prefix = Factored.TailFactors{1n+quota,n,cap,need,ones,zeros,common,occupied,cache}
  +actual = Call.tracks(rows,bottom,current,left,prefix)
  +native = Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,True{},rows,Sweep.Limits{n,cap,1n+quota},need,ones,zeros,common,occupied)
  +tally = Projection.physical_tally(rows,n,cap,quota,need,ones,zeros,common,occupied)
  +target = List.length(&2,Word(Nat.mul(1n+n,rows)),Occurs.encoded(rows,n,quota,prefix))
  Equal.trans(Nat,mass(env,Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),prefix)),
    mass(env,native),target,
    Equal.cong(Bool,Nat,b => mass(env,Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,b,rows,Sweep.Limits{n,cap,1n+quota},need,ones,zeros,common,occupied)),
      actual,True{},enabled),
    Equal.trans(Nat,mass(env,native),tally,target,
      Projection.codec_row_sweep_native_physical_tally(~D,~add,~scale,~free_scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,
        rows,n,cap,quota,need,ones,zeros,common,occupied,scope,capacity,need_ok,zero,one),
      Words.codec_row_sweep_encoded_length(rows,n,cap,quota,need,ones,zeros,common,occupied,need_ok)))

def from_live(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,~E: Data,
  ~mass: E -> D -> Nat,~sum: Credit.AdditiveAt(~D,~add,~E,~mass),~scaled: Groups.ScaledAt(~D,~scale,~E,~mass),~sound: Matrix.SoundZero(~D,~is_zero,~E,~mass),+env: E,
  +seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+prefix: +List<Bool>,state: Residual.State,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap}) == True{} : Bool},
  inside: {Nat.is_le(1n+suffix,columns) == True{} : Bool},
  reference: Reference.CountAt(seen,1n+bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,state),
  zero: {mass(env,lift(0n)) == 0n : Nat},one: {mass(env,lift(1n)) == 1n : Nat}) ->
  Laws.TrackedAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~E,~mass,env,Nat.add(seen,1n+bottom),bottom,suffix,
    Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +quota = Residue.quota(key)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +budget = Bound.restored_cap(factors)
      +need = Need.need(factors)
      +ones = Admission.fixed_ones(factors)
      +zeros = Admission.fixed_zeros(factors)
      +remaining = Call.remaining(rows,bottom,suffix)
      +actual = Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),remaining,state)
      +count = Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),factors)
      +length = List.length(&2,Word(Nat.mul(1n+suffix,rows)),Occurs.encoded(rows,suffix,quota,factors))
      +target = Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,Ref.seen(Route.grow(prefix,Ref.Root{}))))
      +enabled =>
        room = allocation(rows,suffix,quota,budget,dimensions(rows,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue,valid,inside,enabled))
        Equal.trans(Nat,mass(env,actual),mass(env,count),target,
          Equal.cong(D,Nat,mass(env),actual,count,Call.codec_row_sweep_typed_count_call(~D,~add,~scale,~free_scale,~is_zero,~lift,
            seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue)),
          Equal.trans(Nat,mass(env,count),length,target,
            tracked_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,
              rows,quota,bottom,current,left,suffix,budget,need,ones,zeros,common,occupied,Factors.OnDemand{},enabled,room,
              Div.division_remainder_fits(quota,Nat.sub(Nat.add(Cells.column_count(current),1n+quota),U32.to_nat(residue))),zero,one),
            reference))

def Laws.codec_row_sweep_native_tracked_reference(D,add,scale,free_scale,is_zero,lift,E,mass,sum,scaled,sound,env,seen,bottom,suffix,playable,cap,done,upper,valid,zero,one):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  from_live(~D,~add,~scale,~free_scale,~is_zero,~lift,~E,~mass,~sum,~scaled,~sound,env,seen,bottom,suffix,width,playable,cap,prefix,
    Native.reached(key,prefix),valid,suffix_inside(rows,suffix,done),
    Reference.codec_row_sweep_reference_replay_count(seen,bottom,suffix,playable,cap,done,upper,valid),zero,one)

def Laws.codec_row_sweep_native_tracked_scalar(seen,bottom,suffix,playable,cap,done,upper,valid):
  Laws.codec_row_sweep_native_tracked_reference(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,
    ~Unit,~(_ => Sweep.scalar),~(_ => Scalars.scalar_add),~(_ => Scalars.scalar_scale),~(_ => Scalars.scalar_zero),Unit{},seen,bottom,suffix,playable,cap,done,upper,valid,{==},{==})

def Laws.codec_row_sweep_native_tracked_dimensions(rows,bottom,suffix,playable,cap,done,common,occupied,current,left,residue,valid,enabled):
  +width = Live.columns(rows,suffix,done)
  dimensions(rows,bottom,suffix,width,playable,cap,common,occupied,current,left,residue,valid,suffix_inside(rows,suffix,done),enabled)
