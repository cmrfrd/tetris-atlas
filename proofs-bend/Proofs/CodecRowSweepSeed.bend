import Base
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecPacked.bend as Packed
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as AddressProof
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecHistogramLaws.bend as Histogram
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRowSweepTransfer.bend as TransferProof
import ./CodecRowSweepTransferLaws.bend as Transfer
import ./CodecRowSweepSeedLaws.bend as Laws

def initial_value(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,hit: Bool,+old: D,+one_value: D,
  zero: {mass(env,old) == 0n : Nat},one: {mass(env,one_value) == 1n : Nat}) ->
  {mass(env,Bool.pick(D,hit,one_value,old)) == Bool.pick(Nat,hit,1n,0n) : Nat}:
  match hit:
    case False{}: zero
    case True{}: one

def initial_read(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+depth: Nat,+at: U32,+one_value: D,-before: Array<D>,-after: Array<D>,
  fit: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  cleared: {Transfer.read(~D,~E,~mass,env,at,before) == 0n : Nat},one: {mass(env,one_value) == 1n : Nat},
  update: Mask.MaskedEffect(~D,~(_ => new => new),depth,before,after,0,at,one_value)) ->
  {Transfer.read(~D,~E,~mass,env,at,after) == Laws.unit_mass(at) : Nat}:
  (+old,(original,updated)) = update
  +hit = Mask.same_address(depth,0,at)
  +observed = Bool.pick(D,hit,one_value,old)
  +numeric = Bool.pick(Nat,hit,1n,0n)
  +known_zero = Equal.trans(Nat,mass(env,old),Transfer.read(~D,~E,~mass,env,at,before),0n,
    Equal.sym(Nat,Transfer.read(~D,~E,~mass,env,at,before),mass(env,old),TransferProof.read_value(~D,~E,~mass,env,at,before,old,original)),cleared)
  +at_zero = Mask.codec_histogram_in_range_mask_exact(depth,0,at,scope,AddressProof.positive_width(depth),fit)
  Equal.trans(Nat,Transfer.read(~D,~E,~mass,env,at,after),mass(env,observed),Laws.unit_mass(at),
    TransferProof.read_value(~D,~E,~mass,env,at,after,observed,updated),
    Equal.trans(Nat,mass(env,observed),numeric,Laws.unit_mass(at),initial_value(~D,~E,~mass,env,hit,old,one_value,known_zero,one),
      Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,1n,0n),hit,Nat.is_eq(0n,U32.to_nat(at)),at_zero)))

def initial_with_view(~D: Data,~E: Data,~mass: E -> D -> Nat,+env: E,+depth: Nat,+at: U32,+zero_value: D,+one_value: D,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},fit: {Nat.is_lt(U32.to_nat(at),Bits.word_range(depth)) == True{} : Bool},
  zero: {mass(env,zero_value) == 0n : Nat},one: {mass(env,one_value) == 1n : Nat},view: View.Snapshot(D,Array.new(D,depth,zero_value))) ->
  Transfer.At(~D,~E,~mass,env,depth,at,Laws.unit_mass(at),Array.set(D,Array.new(D,depth,zero_value),0,one_value)):
  (+tree,+same) = view
  -before = View.build(D,tree)
  -base = Array.new(D,depth,zero_value)
  -after = Array.set(D,before,0,one_value)
  +shape = AddressProof.transport_depth(D,depth,before,base,same,Address.codec_array_allocate_depth(D,depth,zero_value))
  +clear = Equal.trans(Nat,Transfer.read(~D,~E,~mass,env,at,before),Transfer.read(~D,~E,~mass,env,at,base),0n,
    Equal.cong(Array<D>,Nat,Transfer.read(~D,~E,~mass,env,at),before,base,same),
    Equal.trans(Nat,Transfer.read(~D,~E,~mass,env,at,base),mass(env,zero_value),0n,
      TransferProof.read_value(~D,~E,~mass,env,at,base,zero_value,Histogram.codec_histogram_uniform_read(D,depth,zero_value,at)),zero))
  %same : Transfer.At(~D,~E,~mass,env,depth,at,Laws.unit_mass(at),Array.set(D,_,0,one_value))
  (Address.codec_array_set_preserves_depth(~D,depth,View.build(D,tree),0,one_value,shape),
    initial_read(~D,~E,~mass,env,depth,at,one_value,before,after,fit,scope,clear,one,
      MaskProof.observe(~D,~(_ => new => new),depth,before,after,0,at,one_value,
        Update.codec_array_set_read_exact(~D,View.build(D,tree),0,at,one_value),
        MaskProof.match_masked(D,tree,depth,0,at,scope,shape))))

def Laws.codec_row_sweep_initial_exact(D,lift,E,mass,env,bounds,at,scope,fits,zero,one):
  +depth = Packed.slot_depth(Sweep.size(bounds))
  +zero_value = lift(0n)
  initial_with_view(~D,~E,~mass,env,depth,at,zero_value,lift(1n),scope,fits,zero,one,View.snapshot(D,Array.new(D,depth,zero_value)))
