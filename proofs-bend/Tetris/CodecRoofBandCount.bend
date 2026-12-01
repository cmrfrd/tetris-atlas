# Reuse the lower-row coefficients across all height-restricted roof classes
# compatible with the same prefix. Every column extends above the cut.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecFactors.bend as Factors
import ./CodecRoofCount.bend as Count

type Cache is Type:
  Cache{area: Nat, cap: Nat, modulus: Nat, coefficients: Array<Digits.Number>}

def consistent(+mask: U32, fixed: +List<Count.Fixed>) -> Bool:
  match fixed:
    case Nil{}: True{}
    case Con{Count.Fixed{ones, zeros}, rest}:
      Bool.and(U32.is_zero(U32.and(mask, U32.and(ones, zeros))), consistent(mask, rest))

def prepare(ready: Bool, +width: Nat, +rows: Nat, cap: Nat, fixed: +List<Count.Fixed>) -> Maybe<&1, Cache>:
  match ready:
    case False{}: None{}
    case True{}:
      +area = Nat.mul(width, rows)
      Some{Cache{area, cap, Catalog.cell_modulus(Nat.mod(width, 4n)), Count.coefficients(rows, width, area, fixed)}}

# Only constraints in the lower band apply here. The upper counter must
# enforce the same prefix in its own rows before emitting a term.
def build(+key: Catalog.Key, +rows: Nat, +fixed: +List<Count.Fixed>) -> Maybe<&1, Cache>:
  Catalog.CodecKey{Catalog.Dimensions{+width, _}, maximum, cap} = key
  +valid = Bool.and(Catalog.valid(key), Nat.is_le(rows, maximum))
  +fits = Bool.and(Nat.is_eq(List.length(&2, Count.Fixed, fixed), width), consistent(Factors.window(rows), fixed))
  prepare(Bool.and(valid, fits), width, rows, cap, fixed)

def keep_cache(area: Nat, cap: Nat, modulus: Nat, counted: Array<Digits.Number> & Digits.Number) -> Cache & Digits.Number:
  (weights, value) = counted
  (Cache{area, cap, modulus, weights}, value)

def required_lower(area: Nat, cap: Nat, upper_holes: Nat) -> Nat:
  Nat.sub(area, Nat.sub(cap, upper_holes))

def weight_if(accepted: Bool, +area: Nat, +cap: Nat, +modulus: Nat, holes: Nat, +cells: Nat,
  weights: Array<Digits.Number>) -> Cache & Digits.Number:
  match accepted:
    case False{}: (Cache{area, cap, modulus, weights}, Digits.NumberZero{})
    case True{}:
      +need = required_lower(area, cap, holes)
      keep_cache(area, cap, modulus, Count.total(Nat.sub(area, need), need, need, cells, modulus,
        Array.get(Digits.Number, weights, U32.from_nat(need)), Digits.NumberZero{}))

def weight(cache: Cache, +upper_holes: Nat, upper_cells: Nat) -> Cache & Digits.Number:
  Cache{area, +cap, modulus, weights} = cache
  weight_if(Nat.is_le(upper_holes, cap), area, cap, modulus, upper_holes, upper_cells, weights)

# Upper coefficients are grouped by their holes and occupied-cell residue
# before this dot product. Both coefficients may be wider than native Nat.
type Upper is Data:
  Upper{holes: Nat, cells: Nat, ways: Digits.Number}

# Native Nat has 48 immediate bits. Scale by at most 2^11 at a time
# so a product plus carry against a canonical 37-bit limb still fits.
def scale_chunk_parts(+lower: Nat, +upper: Nat, size: Nat, quotient: Nat, low: Nat, +value: Digits.Number,
  next: Nat -> Digits.Number) -> Digits.Number:
  match quotient:
    case 0n: Digits.scale_weight_at(lower, upper, low, value)
    case 1n+k:
      Digits.add_at(Digits.radix_at(upper, lower), Digits.scale_weight_at(lower, upper, low, value),
        Digits.scale_weight_at(lower, upper, size, next(1n+k)))

def scale_chunk(+lower: Nat, +upper: Nat, size: Nat, parts: Nat & Nat, +value: Digits.Number, next: Nat -> Digits.Number) -> Digits.Number:
  (quotient, low) = parts
  scale_chunk_parts(lower, upper, size, quotient, low, value, next)

def scale_limb_at(+lower: Nat, +upper: Nat, +chunk_quota: Nat, chunks: Nat, +factor: Nat, +value: Digits.Number) -> Digits.Number:
  match chunks:
    case 0n: Digits.scale_weight_at(lower, upper, factor, value)
    case 1n+k:
      scale_chunk(lower, upper, 1n+chunk_quota, Nat.divmod(factor, 1n+chunk_quota), value, q => scale_limb_at(lower, upper, chunk_quota, k, q, value))

def product_at(+lower: Nat, +upper: Nat, left: Digits.Number, +right: Digits.Number) -> Digits.Number:
  match left:
    case Digits.NumberZero{}: Digits.NumberZero{}
    case Digits.NumberDigit{low, high}:
      Digits.add_at(Digits.radix_at(upper, lower), scale_limb_at(lower, upper, 2047n, 3n, low, right),
        Digits.digit(0n, product_at(lower, upper, high, right)))

def product(left: Digits.Number, right: Digits.Number) -> Digits.Number:
  product_at(Digits.lower_quota(), Digits.upper_quota(), left, right)

def accumulate_at(+lower_factor: Nat, +upper_factor: Nat, prior: Digits.Number, upper: Digits.Number, lower: Digits.Number) -> Digits.Number:
  match prior:
    case Digits.NumberZero{}: product_at(lower_factor, upper_factor, upper, lower)
    case Digits.NumberDigit{low, high}:
      Digits.add_at(Digits.radix_at(upper_factor, lower_factor), Digits.NumberDigit{low, high}, product_at(lower_factor, upper_factor, upper, lower))

def combine_term(~step: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number,
  left: Cache & Digits.Number, upper: Digits.Number, prior: Digits.Number,
  more: Cache -> Digits.Number -> (Cache & Digits.Number)) -> Cache & Digits.Number:
  (cache, lower) = left
  more(cache, step(prior, upper, lower))

def sum_with(~step: Digits.Number -> Digits.Number -> Digits.Number -> Digits.Number,
  upper: +List<Upper>, cache: Cache, total: Digits.Number) -> Cache & Digits.Number:
  match upper:
    case Nil{}: (cache, total)
    case Con{Upper{holes, cells, ways}, rest}:
      combine_term(~step, weight(cache, holes, cells), ways, total, next => count => sum_with(~step, rest, next, count))

def sum(upper: +List<Upper>, cache: Cache, total: Digits.Number) -> Cache & Digits.Number:
  sum_with(~(prior => a => b => accumulate_at(Digits.lower_quota(), Digits.upper_quota(), prior, a, b)), upper, cache, total)
