# Generic bit-vector lemmas, proved by structural induction, not sampled words.
import Base
import ./WordEquality.bend as WordEq

def and_ones(+n: Nat, +word: Word(n)) -> {Word.and(n, word, Word.not(n, Word.zero(n))) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          WordEq.cons(p,False{}, Word.and(p, tail, Word.not(p, Word.zero(p))), tail, and_ones(p, tail))
        case WCon{True{}, tail}:
          WordEq.cons(p,True{}, Word.and(p, tail, Word.not(p, Word.zero(p))), tail, and_ones(p, tail))

def and_zero_right(+n: Nat, +word: Word(n)) -> {Word.and(n, word, Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{}, tail}:
          WordEq.cons(p,False{}, Word.and(p, tail, Word.zero(p)), Word.zero(p), and_zero_right(p, tail))
        case WCon{True{}, tail}:
          WordEq.cons(p,False{}, Word.and(p, tail, Word.zero(p)), Word.zero(p), and_zero_right(p, tail))

def cleared(+n: Nat, a: Word(n), +b: Word(n)) -> Word(n):
  Word.and(n, Word.and(n, a, Word.not(n, b)), b)

def cleared_zero(n: Nat, a: Word(n), b: Word(n)) -> {cleared(n, a, b) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{False{}, at} WCon{False{}, bt}:
          %cleared_zero(p, at, bt) : {WCon{False{}, cleared(p, at, bt)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{False{}, at} WCon{True{}, bt}:
          %cleared_zero(p, at, bt) : {WCon{False{}, cleared(p, at, bt)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{True{}, at} WCon{False{}, bt}:
          %cleared_zero(p, at, bt) : {WCon{False{}, cleared(p, at, bt)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{True{}, at} WCon{True{}, bt}:
          %cleared_zero(p, at, bt) : {WCon{False{}, cleared(p, at, bt)} == WCon{False{}, _} : Word(1n+p)}
          {==}

def u32_cleared_zero(a: U32, +b: U32) -> {U32.and(U32.and(a, U32.not(b)), b) == 0 : U32}:
  match a b:
    case U32{aw} U32{bw}:
      %cleared_zero(32n, aw, bw) : {U32{cleared(32n, aw, bw)} == U32{_} : U32}
      {==}

def and_assoc(n: Nat, a: Word(n), b: Word(n), c: Word(n)) ->
  {Word.and(n, Word.and(n, a, b), c) == Word.and(n, a, Word.and(n, b, c)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b c:
        case WCon{False{}, at} WCon{False{}, bt} WCon{False{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{False{}, at} WCon{False{}, bt} WCon{True{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{False{}, at} WCon{True{}, bt} WCon{False{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{False{}, at} WCon{True{}, bt} WCon{True{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{True{}, at} WCon{False{}, bt} WCon{False{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{True{}, at} WCon{False{}, bt} WCon{True{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{True{}, at} WCon{True{}, bt} WCon{False{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{False{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{False{}, _} : Word(1n+p)}
          {==}
        case WCon{True{}, at} WCon{True{}, bt} WCon{True{}, ct}:
          %and_assoc(p, at, bt, ct) : {WCon{True{}, Word.and(p, Word.and(p, at, bt), ct)} == WCon{True{}, _} : Word(1n+p)}
          {==}

def u32_and_assoc(a: U32, b: U32, c: U32) ->
  {U32.and(U32.and(a, b), c) == U32.and(a, U32.and(b, c)) : U32}:
  match a b c:
    case U32{aw} U32{bw} U32{cw}:
      %and_assoc(32n, aw, bw, cw) : {U32{Word.and(32n, Word.and(32n, aw, bw), cw)} == U32{_} : U32}
      {==}

def or_true(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def or_shuffle(a: Bool, b: Bool, +c: Bool, d: Bool) ->
  {Bool.or(Bool.or(a, b), Bool.or(c, d)) == Bool.or(Bool.or(a, c), Bool.or(b, d)) : Bool}:
  match a b:
    case True{} _: {==}
    case False{} False{}: {==}
    case False{} True{}:
      Equal.sym(Bool, Bool.or(c, True{}), True{}, or_true(c))

def nonzero(n: Nat, w: Word(n)) -> Bool:
  match n:
    case 0n: False{}
    case 1n+p:
      match w:
        case WCon{b, t}: Bool.or(b, nonzero(p, t))

def nonzero_or(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {Bool.or(nonzero(n, a), nonzero(n, b)) == nonzero(n, Word.or(n, a, b)) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{ab, at} WCon{bb, bt}:
          %nonzero_or(p, at, bt) :
            {Bool.or(Bool.or(ab, nonzero(p, at)), Bool.or(bb, nonzero(p, bt))) == Bool.or(Bool.or(ab, bb), _) : Bool}
          Equal.sym(Bool,
            Bool.or(Bool.or(ab, bb), Bool.or(nonzero(p, at), nonzero(p, bt))),
            Bool.or(Bool.or(ab, nonzero(p, at)), Bool.or(bb, nonzero(p, bt))),
            or_shuffle(ab, bb, nonzero(p, at), nonzero(p, bt)))

def cmp_zero_step(b: Bool, tail: Bool) ->
  {Word.cmp.fin(b, False{}, Bool.pick(Cmp, tail, GT{}, EQ{})) == Bool.pick(Cmp, Bool.or(b, tail), GT{}, EQ{}) : Cmp}:
  match b tail:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def cmp_zero(+n: Nat, +w: Word(n)) ->
  {Word.cmp(n, w, Word.zero(n)) == Bool.pick(Cmp, nonzero(n, w), GT{}, EQ{}) : Cmp}:
  match n:
    case 0n: {==}
    case 1n+p:
      match w:
        case WCon{b, t}:
          %Equal.sym(Cmp, Word.cmp(p, t, Word.zero(p)), Bool.pick(Cmp, nonzero(p, t), GT{}, EQ{}), cmp_zero(p, t)) :
            {Word.cmp.fin(b, False{}, _) == Bool.pick(Cmp, Bool.or(b, nonzero(p, t)), GT{}, EQ{}) : Cmp}
          cmp_zero_step(b, nonzero(p, t))

def select_nonzero(b: Bool) -> {Bool.not(Cmp.is_eq(Bool.pick(Cmp, b, GT{}, EQ{}))) == b : Bool}:
  match b:
    case False{}: {==}
    case True{}: {==}

def u32_nonzero(+w: Word(32n)) -> {U32.is_ne(U32{w}, 0) == nonzero(32n, w) : Bool}:
  %Equal.sym(Cmp, Word.cmp(32n, w, Word.zero(32n)), Bool.pick(Cmp, nonzero(32n, w), GT{}, EQ{}), cmp_zero(32n, w)) :
    {Bool.not(Cmp.is_eq(_)) == nonzero(32n, w) : Bool}
  select_nonzero(nonzero(32n, w))

def u32_nonzero_or(+a: U32, +b: U32) ->
  {U32.is_ne(U32.or(a, b), 0) == Bool.or(U32.is_ne(a, 0), U32.is_ne(b, 0)) : Bool}:
  match a b:
    case U32{aw} U32{bw}:
      %Equal.sym(Bool, U32.is_ne(U32{Word.or(32n, aw, bw)}, 0), nonzero(32n, Word.or(32n, aw, bw)), u32_nonzero(Word.or(32n, aw, bw))) :
        {_ == Bool.or(U32.is_ne(U32{aw}, 0), U32.is_ne(U32{bw}, 0)) : Bool}
      %Equal.sym(Bool, U32.is_ne(U32{aw}, 0), nonzero(32n, aw), u32_nonzero(aw)) :
        {nonzero(32n, Word.or(32n, aw, bw)) == Bool.or(_, U32.is_ne(U32{bw}, 0)) : Bool}
      %Equal.sym(Bool, U32.is_ne(U32{bw}, 0), nonzero(32n, bw), u32_nonzero(bw)) :
        {nonzero(32n, Word.or(32n, aw, bw)) == Bool.or(nonzero(32n, aw), _) : Bool}
      Equal.sym(Bool, Bool.or(nonzero(32n, aw), nonzero(32n, bw)), nonzero(32n, Word.or(32n, aw, bw)), nonzero_or(32n, aw, bw))

def pad_or(n: Nat, a: Word(n), b: Word(n)) ->
  {Word.shr.pad(n, Word.or(n, a, b)) == Word.or(1n+n, Word.shr.pad(n, a), Word.shr.pad(n, b)) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{ab, at} WCon{bb, bt}:
          %pad_or(p, at, bt) :
            {WCon{Bool.or(ab, bb), Word.shr.pad(p, Word.or(p, at, bt))} == WCon{Bool.or(ab, bb), _} : Word(2n+p)}
          {==}

def shr_or(n: Nat, a: Word(n), b: Word(n)) ->
  {Word.shr(n, Word.or(n, a, b)) == Word.or(n, Word.shr(n, a), Word.shr(n, b)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{ab, at} WCon{bb, bt}: pad_or(p, at, bt)

def u32_shr_or(a: U32, b: U32) -> {U32.shr(U32.or(a, b)) == U32.or(U32.shr(a), U32.shr(b)) : U32}:
  match a b:
    case U32{aw} U32{bw}:
      %shr_or(32n, aw, bw) : {U32{Word.shr(32n, Word.or(32n, aw, bw))} == U32{_} : U32}
      {==}

def u32_shrn_or(+count: Nat, +a: U32, +b: U32) ->
  {U32.shrn(U32.or(a, b), count) == U32.or(U32.shrn(a, count), U32.shrn(b, count)) : U32}:
  match count:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(U32, U32.shrn(U32.or(a, b), p), U32.or(U32.shrn(a, p), U32.shrn(b, p)), u32_shrn_or(p, a, b)) :
        {U32.shr(_) == U32.or(U32.shr(U32.shrn(a, p)), U32.shr(U32.shrn(b, p))) : U32}
      u32_shr_or(U32.shrn(a, p), U32.shrn(b, p))
