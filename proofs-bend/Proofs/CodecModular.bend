import Base
import ./Arithmetic.bend as N
import ./CodecModularLaws.bend as Laws
import ../Examples/CodecModular.bend as Fixture
import ../Tetris/CodecModular.bend as M

def next_cycle(split: Nat & Nat) -> Nat & Nat:
  (cycles, tail) = split
  (1n+cycles, tail)

def div_one(+r: Nat, +q: Nat) ->
  {Nat.divmod.go(r, 0n, 1n+q, 0n) == next_cycle(Nat.divmod.go(r, 0n, q, 0n)) : Nat & Nat}:
  match r:
    case 0n: {==}
    case 1n+k: div_one(k, 1n+q)

def div_two(+r: Nat, +q: Nat) ->
  {Nat.divmod.go(r, 1n, 1n+q, 0n) == next_cycle(Nat.divmod.go(r, 1n, q, 0n)) : Nat & Nat}:
  match r:
    case 0n: {==}
    case 1n: {==}
    case 2n+k: div_two(k, 1n+q)

def div_four(+r: Nat, +q: Nat) ->
  {Nat.divmod.go(r, 3n, 1n+q, 0n) == next_cycle(Nat.divmod.go(r, 3n, q, 0n)) : Nat & Nat}:
  match r:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n+k: div_four(k, 1n+q)

def grouped_next(+weights: M.Bins, split: Nat & Nat) ->
  {M.grouped(weights, next_cycle(split)) == Nat.add(M.total(weights), M.grouped(weights, split)) : Nat}:
  (cycles, tail) = split
  N.add_assoc(M.total(weights), Nat.mul(cycles, M.total(weights)), M.prefix(weights, tail))

def full_group(+size: Nat, +r: Nat, +weights: M.Bins,
  divided: {Nat.divmod(Nat.add(size, r), M.modulus(weights)) == next_cycle(Nat.divmod(r, M.modulus(weights))) : Nat & Nat},
  scanned: {Nat.add(M.total(weights), Laws.scan(r, weights)) == Laws.scan(Nat.add(size, r), weights) : Nat},
  smaller: {M.positive_count(r, weights) == Laws.scan(r, weights) : Nat}) ->
  {M.positive_count(Nat.add(size, r), weights) == Laws.scan(Nat.add(size, r), weights) : Nat}:
  %Equal.sym(Nat & Nat, Nat.divmod(Nat.add(size, r), M.modulus(weights)), next_cycle(Nat.divmod(r, M.modulus(weights))), divided) :
    {M.grouped(weights, _) == Laws.scan(Nat.add(size, r), weights) : Nat}
  %scanned : {M.grouped(weights, next_cycle(Nat.divmod(r, M.modulus(weights)))) == _ : Nat}
  %smaller : {M.grouped(weights, next_cycle(Nat.divmod(r, M.modulus(weights)))) == Nat.add(M.total(weights), _) : Nat}
  grouped_next(weights, Nat.divmod(r, M.modulus(weights)))

def add_four(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +tail: Nat) ->
  {Nat.add(Nat.add(a, Nat.add(b, Nat.add(c, d))), tail) == Nat.add(a, Nat.add(b, Nat.add(c, Nat.add(d, tail)))) : Nat}:
  +inner = Nat.add(b, Nat.add(c, d))
  +last = Nat.add(c, d)
  %Equal.sym(Nat, Nat.add(Nat.add(a, inner), tail), Nat.add(a, Nat.add(inner, tail)), N.add_assoc(a, inner, tail)) :
    {_ == Nat.add(a, Nat.add(b, Nat.add(c, Nat.add(d, tail)))) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(b, last), tail), Nat.add(b, Nat.add(last, tail)), N.add_assoc(b, last, tail)) :
    {Nat.add(a, _) == Nat.add(a, Nat.add(b, Nat.add(c, Nat.add(d, tail)))) : Nat}
  %Equal.sym(Nat, Nat.add(last, tail), Nat.add(c, Nat.add(d, tail)), N.add_assoc(c, d, tail)) :
    {Nat.add(a, Nat.add(b, _)) == Nat.add(a, Nat.add(b, Nat.add(c, Nat.add(d, tail)))) : Nat}
  {==}

def Laws.codec_modular_grouped_exact(rows, weights):
  match rows weights:
    case 0n M.One{a}: {==}
    case 1n+k M.One{+a}:
      full_group(1n, k, M.One{a}, div_one(k, 0n), {==}, Laws.codec_modular_grouped_exact(k, M.One{a}))
    case 0n M.Two{a, b}: {==}
    case 1n M.Two{+a, b}: Equal.sym(Nat, Nat.add(a, 0n), a, N.add_zero(a))
    case 2n+k M.Two{+a, +b}:
      +pair = {M.Two{a, b} : M.Bins}
      full_group(2n, k, pair, div_two(k, 0n), N.add_assoc(a, b, Laws.scan(k, pair)), Laws.codec_modular_grouped_exact(k, pair))
    case 0n M.Four{a, b, c, d}: {==}
    case 1n M.Four{+a, b, c, d}: Equal.sym(Nat, Nat.add(a, 0n), a, N.add_zero(a))
    case 2n M.Four{a, +b, c, d}:
      Equal.cong(Nat, Nat, last => Nat.add(a, last), b, Nat.add(b, 0n), Equal.sym(Nat, Nat.add(b, 0n), b, N.add_zero(b)))
    case 3n M.Four{a, b, +c, d}:
      Equal.cong(Nat, Nat, last => Nat.add(a, Nat.add(b, last)), c, Nat.add(c, 0n), Equal.sym(Nat, Nat.add(c, 0n), c, N.add_zero(c)))
    case 4n+k M.Four{+a, +b, +c, +d}:
      +group = {M.Four{a, b, c, d} : M.Bins}
      full_group(4n, k, group, div_four(k, 0n), add_four(a, b, c, d, Laws.scan(k, group)), Laws.codec_modular_grouped_exact(k, group))
