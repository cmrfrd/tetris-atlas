import Base
import ../Tetris/CodecFreeRows.bend as Free

# 392. Per-lane invariants of the unrestricted row counter

def AddClosed(~D: Data,~ok: D -> Data,~add: D -> D -> D) -> Type:
  @+a: D -> @+b: D -> @_: ok(a) -> @_: ok(b) -> ok(add(a,b))

def ScaleClosed(~D: Data,~ok: D -> Data,~scale: Nat -> D -> D,~allowed: Nat -> Data) -> Type:
  @+factor: Nat -> @+value: D -> @_: allowed(factor) ->
    @_: ok(value) -> ok(scale(factor,value))

def WeightsClosed(~allowed: Nat -> Data) -> Type:
  @+suffix: Nat -> @+modulus: Nat -> @+row: Free.Row -> @+residue: Nat ->
    @_:{Nat.is_le(suffix,13n) == True{} : Bool} ->
    allowed(Free.bin(~Nat,residue,Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n))))

# Guarantees: the full unrestricted scan preserves a per-count invariant under closed addition, bounded scaling and valid seeds.
# Why it matters: every residue lane of the real scan can carry canonical digit evidence.
law codec_free_row_count_closed:
  for ~D: Data
  for ~ok: D -> Data
  for ~add: D -> D -> D
  for ~scale: Nat -> D -> D
  for ~lift: Nat -> D
  for ~add_ok: AddClosed(~D,~ok,~add)
  for ~allowed: Nat -> Data
  for ~scale_ok: ScaleClosed(~D,~ok,~scale,~allowed)
  for ~weights_ok: WeightsClosed(~allowed)
  for +rows: Nat
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for +width: {Nat.is_le(suffix,13n) == True{} : Bool}
  for +zero: ok(lift(0n))
  for +one: ok(lift(1n))
  ok(Free.count(~D,~add,~scale,~lift,rows,suffix,modulus,need,ones,zeros,common,occupied))
