import Base
import ./Arithmetic.bend as A
import ./Equality.bend as E
import ../Tetris/CodecResidual.bend as R

def same_live(a: U32, b: U32, c: U32, d: U32, e: U32, p: U32, q: U32, r: U32, s: U32, t: U32) -> Bool:
  Bool.and(U32.is_eq(a, p), Bool.and(U32.is_eq(b, q), Bool.and(U32.is_eq(c, r), Bool.and(U32.is_eq(d, s), U32.is_eq(e, t)))))

def same(saved: R.State, requested: R.State) -> Bool:
  match saved requested:
    case R.Rejected{} R.Rejected{}: True{}
    case R.Live{a, b, c, d, e} R.Live{p, q, r, s, t}: same_live(a, b, c, d, e, p, q, r, s, t)
    case _ _: False{}

def live_sound(+a: U32, +b: U32, +c: U32, +d: U32, +e: U32, +p: U32, +q: U32, +r: U32, +s: U32, +t: U32,
  +proof: {same_live(a, b, c, d, e, p, q, r, s, t) == True{} : Bool}) ->
  {R.Live{a, b, c, d, e} == R.Live{p, q, r, s, t} : R.State}:
  +x = U32.is_eq(a, p)
  +y = U32.is_eq(b, q)
  +z = U32.is_eq(c, r)
  +u = U32.is_eq(d, s)
  +v = U32.is_eq(e, t)
  +last = Bool.and(u, v)
  +cde = Bool.and(z, last)
  +bcde = Bool.and(y, cde)
  +p0 = E.and_right(x, bcde, proof)
  +p1 = E.and_right(y, cde, p0)
  +p2 = E.and_right(z, last, p1)
  %E.column_sound(a, p, E.and_left(x, bcde, proof)) : {R.Live{a, b, c, d, e} == R.Live{_, q, r, s, t} : R.State}
  %E.column_sound(b, q, E.and_left(y, cde, p0)) : {R.Live{a, b, c, d, e} == R.Live{a, _, r, s, t} : R.State}
  %E.column_sound(c, r, E.and_left(z, last, p1)) : {R.Live{a, b, c, d, e} == R.Live{a, b, _, s, t} : R.State}
  %E.column_sound(d, s, E.and_left(u, v, p2)) : {R.Live{a, b, c, d, e} == R.Live{a, b, c, _, t} : R.State}
  %E.column_sound(e, t, E.and_right(u, v, p2)) : {R.Live{a, b, c, d, e} == R.Live{a, b, c, d, _} : R.State}
  {==}

def sound(+saved: R.State, +requested: R.State, proof: {same(saved, requested) == True{} : Bool}) ->
  {saved == requested : R.State}:
  match saved requested:
    case R.Rejected{} R.Rejected{}: {==}
    case R.Live{a, b, c, d, e} R.Live{p, q, r, s, t}: live_sound(a, b, c, d, e, p, q, r, s, t, proof)
    case R.Rejected{} R.Live{a, b, c, d, e}:
      Empty.absurd({R.Rejected{} == R.Live{a, b, c, d, e} : R.State}, A.false_true(proof))
    case R.Live{a, b, c, d, e} R.Rejected{}:
      Empty.absurd({R.Live{a, b, c, d, e} == R.Rejected{} : R.State}, A.false_true(proof))
