import Base
import ../Tetris/CodecFreeRows.bend as Free

# 392. Per-lane invariants of the unrestricted row counter

def AddClosed(~E: Data,~D: Data,~ok: E -> D -> Data,~add: D -> D -> D) -> Type:
  @+env: E -> @+a: D -> @+b: D -> @_: ok(env,a) -> @_: ok(env,b) -> ok(env,add(a,b))

def ScaleClosed(~E: Data,~D: Data,~ok: E -> D -> Data,~scale: Nat -> D -> D,~allowed: E -> Nat -> Data) -> Type:
  @+env: E -> @+factor: Nat -> @+value: D -> @_: allowed(env,factor) ->
    @_: ok(env,value) -> ok(env,scale(factor,value))

def WeightsClosed(~E: Data,~allowed: E -> Nat -> Data) -> Type:
  @+env: E -> @+suffix: Nat -> @+modulus: Nat -> @+row: Free.Row -> @+residue: Nat ->
    @_:{Nat.is_le(suffix,13n) == True{} : Bool} ->
    allowed(env,Free.bin(~Nat,residue,Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n))))

# Guarantees: the full unrestricted scan preserves a per-count invariant under closed addition, bounded scaling and valid seeds.
# Why it matters: every residue lane of the real scan can carry canonical digit evidence.
law codec_free_row_count_closed:
  for ~E: Data
  for ~D: Data
  for ~ok: E -> D -> Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~lift: Nat -> D
  for ~add_ok: AddClosed(~E,~D,~ok,~add)
  for ~allowed: E -> Nat -> Data
  for ~scale_ok: ScaleClosed(~E,~D,~ok,~scale,~allowed)
  for ~weights_ok: WeightsClosed(~E,~allowed)
  for +env: E
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +width: {Nat.is_le(suffix,13n) == True{} : Bool}
  for +zero: ok(env,lift(0n))
  for +one: ok(env,lift(1n))
  ok(env,Free.count(~D,~add,~scale,~lift,rows,suffix,modulus,need,ones,zeros,common,occupied))
