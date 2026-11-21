import Base
import ../Rules/Cells.bend as C
import ../Rules/Potential.bend as P
import ./Potential.bend as Potential
import ./Arithmetic.bend as A
import ./Algebra.bend as Algebra
import ./Subset.bend as Subset

def Included(+n: Nat, left: Word(n), right: Word(n)) -> Data:
  {Word.and(n,left,Word.not(n,right)) == Word.zero(n) : Word(n)}

def reflexive(+n: Nat, +word: Word(n)) -> Included(n,word,word):
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},Word.and(p,tail,Word.not(p,tail)),Word.zero(p),reflexive(p,tail))
        case WCon{True{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},Word.and(p,tail,Word.not(p,tail)),Word.zero(p),reflexive(p,tail))

def column_refl(+word: U32) -> {U32.and(word,U32.not(word)) == 0 : U32}:
  match word:
    case U32{bits}:
      Equal.cong(Word(32n),U32,value => U32{value},Word.and(32n,bits,Word.not(32n,bits)),Word.zero(32n),reflexive(32n,bits))

def and_not_zero(+n: Nat, +word: Word(n)) ->
  {Word.and(n,word,Word.not(n,Word.zero(n))) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,tail,Word.not(p,Word.zero(p))),tail,and_not_zero(p,tail))
        case WCon{True{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},
            Word.and(p,tail,Word.not(p,Word.zero(p))),tail,and_not_zero(p,tail))

def zero_overhang(+n: Nat) -> {P.overhang_bits(n,Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p: {==}

def empty_old(+n: Nat, +old: Word(n), +new: Word(n), empty: {old == Word.zero(n) : Word(n)}) ->
  Included(n,P.overhang_bits(n,old),P.overhang_bits(n,new)):
  %Equal.sym(Word(n),old,Word.zero(n),empty) :
    Included(n,P.overhang_bits(n,_),P.overhang_bits(n,new))
  %Equal.sym(Word(n),P.overhang_bits(n,Word.zero(n)),Word.zero(n),zero_overhang(n)) :
    Included(n,_,P.overhang_bits(n,new))
  Algebra.and_zero(n,Word.not(n,P.overhang_bits(n,new)))

def or_includes(+n: Nat, +left: Word(n), +right: Word(n)) -> Included(n,left,Word.or(n,left,right)):
  match n:
    case 0n: {==}
    case 1n+p:
      match left right:
        case WCon{False{},+lt} WCon{rh,+rt}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,lt,Word.not(p,Word.or(p,lt,rt))),Word.zero(p),or_includes(p,lt,rt))
        case WCon{True{},+lt} WCon{rh,+rt}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,lt,Word.not(p,Word.or(p,lt,rt))),Word.zero(p),or_includes(p,lt,rt))

def ordered(+n: Nat, +old: Word(n), +sprite: Word(n), +cut: Nat,
  below: {Word.and(n,old,Word.not(n,C.low_mask(n,cut))) == Word.zero(n) : Word(n)},
  above: {Word.and(n,sprite,C.low_mask(n,cut)) == Word.zero(n) : Word(n)}) ->
  Included(n,P.overhang_bits(n,old),P.overhang_bits(n,Word.or(n,old,sprite))):
  match n:
    case 0n: {==}
    case 1n+p:
      match old sprite cut:
        case WCon{+oh,+ot} WCon{+sh,+st} 0n:
          empty_old(1n+p,WCon{oh,ot},Word.or(1n+p,WCon{oh,ot},WCon{sh,st}),
            Equal.trans(Word(1n+p),WCon{oh,ot},Word.and(1n+p,WCon{oh,ot},Word.not(1n+p,Word.zero(1n+p))),Word.zero(1n+p),
              Equal.sym(Word(1n+p),Word.and(1n+p,WCon{oh,ot},Word.not(1n+p,Word.zero(1n+p))),WCon{oh,ot},and_not_zero(1n+p,WCon{oh,ot})),below))
        case WCon{oh,ot} WCon{True{},st} 1n+k:
          Empty.absurd(Included(1n+p,P.overhang_bits(1n+p,WCon{oh,ot}),
            P.overhang_bits(1n+p,Word.or(1n+p,WCon{oh,ot},WCon{True{},st}))),
            A.false_true(Equal.sym(Bool,True{},False{},
              Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
                Word.and(1n+p,WCon{True{},st},C.low_mask(1n+p,1n+k)),Word.zero(1n+p),above))))
        case WCon{False{},+ot} WCon{False{},+st} 1n+k:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,ot,Word.not(p,Word.or(p,ot,st))),Word.zero(p),or_includes(p,ot,st))
        case WCon{True{},+ot} WCon{False{},+st} 1n+k:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,P.overhang_bits(p,ot),Word.not(p,P.overhang_bits(p,Word.or(p,ot,st)))),Word.zero(p),
            ordered(p,ot,st,k,
              Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
                Word.and(1n+p,WCon{True{},ot},Word.not(1n+p,C.low_mask(1n+p,1n+k))),Word.zero(1n+p),below),
              Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
                Word.and(1n+p,WCon{False{},st},C.low_mask(1n+p,1n+k)),Word.zero(1n+p),above)))

def column_spec(+old: U32, +sprite: U32, +cut: Nat,
  below: {U32.and(old,U32.not(U32{C.low_mask(32n,cut)})) == 0 : U32},
  above: {U32.and(sprite,U32{C.low_mask(32n,cut)}) == 0 : U32}) ->
  {U32.and(P.overhang_spec(old),U32.not(P.overhang_spec(U32.or(old,sprite)))) == 0 : U32}:
  match old sprite:
    case U32{+ow} U32{+sw}:
      Equal.cong(Word(32n),U32,value => U32{value},
        Word.and(32n,P.overhang_bits(32n,ow),Word.not(32n,P.overhang_bits(32n,Word.or(32n,ow,sw)))),Word.zero(32n),
        ordered(32n,ow,sw,cut,
          Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{ow},U32.not(U32{C.low_mask(32n,cut)})),0,below),
          Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{sw},U32{C.low_mask(32n,cut)}),0,above)))

def column(+old: U32, +sprite: U32, +cut: Nat,
  below: {U32.and(old,U32.not(U32{C.low_mask(32n,cut)})) == 0 : U32},
  above: {U32.and(sprite,U32{C.low_mask(32n,cut)}) == 0 : U32}) ->
  {U32.and(P.overhang(old),U32.not(P.overhang(U32.or(old,sprite)))) == 0 : U32}:
  %Equal.sym(U32,P.overhang(old),P.overhang_spec(old),Potential.overhang(old)) :
    {U32.and(_,U32.not(P.overhang(U32.or(old,sprite)))) == 0 : U32}
  %Equal.sym(U32,P.overhang(U32.or(old,sprite)),P.overhang_spec(U32.or(old,sprite)),Potential.overhang(U32.or(old,sprite))) :
    {U32.and(P.overhang_spec(old),U32.not(_)) == 0 : U32}
  column_spec(old,sprite,cut,below,above)
