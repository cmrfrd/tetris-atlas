# Zero-hole column-height codec with wide counts and IDs. Its small residue
# profiles cover the full catalog geometry without a 48-bit word-count guard.
import Base
import ./BoardCodec.bend as C
import ./CodecCatalog.bend as Catalog
import ./CodecModular.bend as Geometry
import ./CodecWideCount.bend as W

def Bins() -> Data:
  List<&2, W.Count>

type Counts is Data:
  Counts{free: Bins(), need_empty: Bins()}

def bins(counts: Counts, need: Bool) -> Bins():
  match counts need:
    case Counts{free, pending} False{}: free
    case Counts{free, pending} True{}: pending

def at(residue: Nat, counts: Bins()) -> W.Count:
  match residue counts:
    case _ Nil{}: W.zero()
    case 0n Con{value, rest}: value
    case 1n+r Con{value, rest}: at(r, rest)

def seed(left: Nat, value: W.Count) -> Bins():
  match left:
    case 0n: []
    case 1n+k: Con{value, seed(k, W.zero())}

def terminal(+m: Nat) -> Counts:
  Counts{seed(m, W.one()), seed(m, W.zero())}

def cycle(left: Nat, +m: Nat, +residue: Nat, +height: Nat, +counts: Bins()) -> Bins():
  match left:
    case 0n: []
    case 1n+k: Con{at(Geometry.after_height(m, residue, height), counts), cycle(k, m, residue, 1n+height, counts)}

def head_sum(length: Nat, values: Bins()) -> W.Count:
  match length values:
    case 0n _: W.zero()
    case 1n+k Nil{}: W.zero()
    case 1n+k Con{value, tail}: W.add(value, head_sum(k, tail))

type Weights is Data:
  Weights{mod: Nat, empty: W.Count, total: W.Count, positive: Bins()}

def schedule(+m: Nat, +prior: Counts, +residue: Nat, need: Bool) -> Weights:
  +wheel = cycle(m, m, residue, 1n, bins(prior, need))
  Weights{m, at(residue, bins(prior, False{})), head_sum(m, wheel), wheel}

def mass_at(empty: W.Count, total: W.Count, positive: Bins(), split: Nat & Nat) -> W.Count:
  (groups, tail) = split
  W.add(empty, W.add(W.scale(groups, total), head_sum(tail, positive)))

def through(height: Nat, weights: Weights) -> W.Count:
  Weights{mod, empty, total, positive} = weights
  mass_at(empty, total, positive, Nat.divmod(height, mod))

def boundary(left: Nat, +m: Nat, +rows: Nat, +prior: Counts, +residue: Nat, +need: Bool) -> Bins():
  match left:
    case 0n: []
    case 1n+k:
      Con{through(rows, schedule(m, prior, residue, need)), boundary(k, m, rows, prior, 1n+residue, need)}

type Layer<-columns: Nat> is Data:
  Layer{counts: Counts, lower: Suffixes(columns)}

def Suffixes(columns: Nat) -> Data:
  match columns:
    case 0n: Counts
    case 1n+k: Layer<k>

def top(+columns: Nat, suffix: Suffixes(columns)) -> Counts:
  match columns suffix:
    case 0n counts: counts
    case 1n+k Layer{counts, lower}: counts

def extend(+columns: Nat, +m: Nat, +rows: Nat, +lower: Suffixes(columns)) -> Suffixes(1n+columns):
  +prior = top(columns, lower)
  Layer{Counts{boundary(m, m, rows, prior, 0n, False{}), boundary(m, m, rows, prior, 0n, True{})}, lower}

def build_suffix(+columns: Nat, +m: Nat, +rows: Nat) -> Suffixes(columns):
  match columns:
    case 0n: terminal(m)
    case 1n+k: extend(k, m, rows, build_suffix(k, m, rows))

type Codec<-columns: Nat, -rows: Nat> is Data:
  Codec{mod: Nat, top: Suffixes(columns)}

def build(+columns: Nat, +rows: Nat) -> Codec<columns, rows>:
  +m = Catalog.cell_modulus(Nat.mod(columns, 4n))
  Codec{m, build_suffix(columns, m, rows)}

def size(+columns: Nat, -rows: Nat, codec: Codec<columns, rows>) -> W.Count:
  Codec{mod, levels} = codec
  at(0n, bins(top(columns, levels), True{}))

def offset(prefix: W.Count, rank: Maybe<&2, W.Count>) -> Maybe<&2, W.Count>:
  match rank:
    case None{}: None{}
    case Some{id}: Some{W.add(prefix, id)}

def rank_terminal(accepted: Bool) -> Maybe<&2, W.Count>:
  match accepted:
    case True{}: Some{W.zero()}
    case False{}: None{}

def rank_column(-n: Nat, +m: Nat, +residue: Nat, +need: Bool, prior: Counts, height: Maybe<&2, Geometry.Read<n>>,
  next: Nat -> Bool -> Word(n) -> Maybe<&2, W.Count>) -> Maybe<&2, W.Count>:
  match height:
    case None{}: None{}
    case Some{Geometry.Read{0n, rest}}: next(residue, False{}, rest)
    case Some{Geometry.Read{1n++h, rest}}:
      offset(through(h, schedule(m, prior, residue, need)), next(Geometry.after_height(m, residue, 1n+h), need, rest))

def rank_into(+columns: Nat, +rows: Nat, +m: Nat, residue: Nat, need: Bool, suffix: Suffixes(columns),
  word: Word(Nat.mul(columns, rows))) -> Maybe<&2, W.Count>:
  match columns suffix:
    case 0n values: rank_terminal(Geometry.terminal_accept(residue, need))
    case 1n+k Layer{values, +lower}:
      +n = Nat.mul(k, rows)
      rank_column(n, m, residue, need, top(k, lower), Geometry.read_height(rows, n, word),
        rem => empty => rest => rank_into(k, rows, m, rem, empty, lower, rest))

def rank(+columns: Nat, +rows: Nat, codec: Codec<columns, rows>, word: Word(Nat.mul(columns, rows))) -> Maybe<&2, W.Count>:
  Codec{mod, levels} = codec
  rank_into(columns, rows, mod, 0n, True{}, levels, word)

def move_range(overshoot: Bool, left: Nat, mid: Nat, right: Nat, next: Nat -> Nat -> Nat) -> Nat:
  match overshoot:
    case True{}: next(left, Nat.sub(mid, 1n))
    case False{}: next(mid, right)

def narrow(+left: Nat, +right: Nat, weight: W.Count, id: W.Count, different: Bool, next: Nat -> Nat -> Nat) -> Nat:
  match different:
    case False{}: left
    case True{}:
      +mid = Nat.div(1n+Nat.add(left, right), 2n)
      move_range(W.lt(id, W.scale(mid, weight)), left, mid, right, next)

def blocks(fuel: Nat, +weight: W.Count, +id: W.Count, +left: Nat, +right: Nat) -> Nat:
  match fuel:
    case 0n: left
    case 1n+k:
      narrow(left, right, weight, id, Nat.is_lt(left, right), lo => hi => blocks(k, weight, id, lo, hi))

def group_count(+limit: Nat, +weight: W.Count, +id: W.Count, narrow_weight: Maybe<&2, Nat>, narrow_id: Maybe<&2, Nat>) -> Nat:
  match narrow_weight narrow_id:
    case Some{w} Some{i}: Nat.div(i, w)
    case _ _: blocks(limit, weight, id, 0n, limit)

type Chosen is Data:
  Chosen{height: Nat, id: W.Count}

def in_weight(inside: Bool, height: Nat, id: W.Count, rest: W.Count -> Maybe<&2, Chosen>, weight: W.Count) ->
  Maybe<&2, Chosen>:
  match inside:
    case True{}: Some{Chosen{height, id}}
    case False{}: rest(W.difference(id, weight))

def within_group(values: Bins(), +height: Nat, +id: W.Count) -> Maybe<&2, Chosen>:
  match values:
    case Nil{}: None{}
    case Con{+weight, more}:
      in_weight(W.lt(id, weight), height, id, local => within_group(more, 1n+height, local), weight)

def positive(+rows: Nat, +m: Nat, +total: W.Count, values: Bins(), +id: W.Count) -> Maybe<&2, Chosen>:
  +cycles = group_count(Nat.div(rows, m), total, id, W.to_native(total), W.to_native(id))
  within_group(values, 1n+Nat.mul(cycles, m), W.difference(id, W.scale(cycles, total)))

def route_zero(rows: Nat, m: Nat, total: W.Count, values: Bins(), +empty: W.Count, +id: W.Count, inside: Bool) ->
  Maybe<&2, Chosen>:
  match inside:
    case True{}: Some{Chosen{0n, id}}
    case False{}: positive(rows, m, total, values, W.difference(id, empty))

def route(rows: Nat, weights: Weights, +id: W.Count) -> Maybe<&2, Chosen>:
  Weights{mod, +empty, total, positive} = weights
  route_zero(rows, mod, total, positive, empty, id, W.lt(id, empty))

def emit_valid(+rows: Nat, -n: Nat, m: Nat, residue: Nat, need: Bool, +height: Nat, id: W.Count, inside: Bool,
  next: Nat -> Bool -> W.Count -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(Nat.add(rows, n))>:
  match inside:
    case False{}: None{}
    case True{}: Geometry.emit_result(rows, n, height, next(Geometry.after_height(m, residue, height), need, id))

def restore_column(+rows: Nat, -n: Nat, m: Nat, residue: Nat, need: Bool, selection: Maybe<&2, Chosen>,
  next: Nat -> Bool -> W.Count -> Maybe<&2, Word(n)>) -> Maybe<&2, Word(Nat.add(rows, n))>:
  match selection:
    case None{}: None{}
    case Some{Chosen{0n, id}}: Geometry.emit_result(rows, n, 0n, next(residue, False{}, id))
    case Some{Chosen{1n++h, id}}:
      emit_valid(rows, n, m, residue, need, 1n+h, id, Nat.is_le(1n+h, rows), next)

def select_into(+columns: Nat, +rows: Nat, +m: Nat, +residue: Nat, +need: Bool, suffix: Suffixes(columns), id: W.Count) ->
  Maybe<&2, Word(Nat.mul(columns, rows))>:
  match columns suffix:
    case 0n values: C.leaf_select(Bool.and(W.is_zero(id), Geometry.terminal_accept(residue, need)), 0n)
    case 1n+k Layer{values, +lower}:
      restore_column(rows, Nat.mul(k, rows), m, residue, need, route(rows, schedule(m, top(k, lower), residue, need), id),
        rem => empty => local => select_into(k, rows, m, rem, empty, lower, local))

def select_if(+columns: Nat, +rows: Nat, codec: Codec<columns, rows>, id: W.Count, valid: Bool) ->
  Maybe<&2, Word(Nat.mul(columns, rows))>:
  match codec valid:
    case Codec{mod, top} False{}: None{}
    case Codec{mod, top} True{}: select_into(columns, rows, mod, 0n, True{}, top, id)

def select(+columns: Nat, +rows: Nat, +codec: Codec<columns, rows>, +id: W.Count) -> Maybe<&2, Word(Nat.mul(columns, rows))>:
  select_if(columns, rows, codec, id, Bool.and(W.canonical(id), W.lt(id, size(columns, rows, codec))))

def ForKey(key: Catalog.Key) -> Data:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Codec<columns, rows>

type Compiled<-key: Catalog.Key> is Data:
  Compiled{codec: ForKey(key)}

def compile_valid(+columns: Nat, +rows: Nat, -playable: Nat, -holes: Nat, valid: Bool) ->
  Maybe<&2, Compiled<Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes}>>:
  match valid:
    case False{}: None{}
    case True{}: Some{Compiled{build(columns, rows)}}

def compile(+key: Catalog.Key) -> Maybe<&2, Compiled<key>>:
  Catalog.CodecKey{Catalog.Dimensions{+columns, +playable}, +rows, +holes} = key
  compile_valid(columns, rows, playable, holes,
    Bool.and(Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes}), Nat.is_eq(holes, 0n)))

def capacity(+key: Catalog.Key, compiled: Compiled<key>) -> W.Count:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Compiled{codec} = compiled
  size(columns, rows, codec)

def encode(+key: Catalog.Key, compiled: Compiled<key>, board: Catalog.Board(key)) -> Maybe<&2, W.Count>:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Compiled{codec} = compiled
  rank(columns, rows, codec, board)

def decode(+key: Catalog.Key, compiled: Compiled<key>, id: W.Count) -> Maybe<&2, Catalog.Board(key)>:
  Catalog.CodecKey{Catalog.Dimensions{columns, playable}, rows, holes} = key
  Compiled{codec} = compiled
  select(columns, rows, codec, id)
