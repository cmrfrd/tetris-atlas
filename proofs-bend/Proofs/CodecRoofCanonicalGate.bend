import Base
import ../Tetris/BoardCodec.bend as Board
import ./Arithmetic.bend as A
import ./Equality.bend as Eq

def eligible(+tall: Bool,+prefix: Bool,+roof: Bool,+structural: Bool) -> Bool:
  Bool.and(tall,Bool.and(prefix,Bool.and(roof,structural)))

def unavailable(tall: Bool,prefix: Bool,roof: Bool,+structural: Bool,+fits: Bool,
  geometry: {False{} == Bool.and(Bool.and(tall,fits),roof) : Bool},
  admits_upper: {prefix == True{} : Bool} -> {fits == True{} : Bool}) ->
  {eligible(tall,prefix,roof,structural) == False{} : Bool}:
  match tall prefix roof:
    case False{} _ _: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}:
      +impossible = Equal.trans(Bool,False{},Bool.and(fits,True{}),True{},geometry,
        Equal.cong(Bool,Bool,b => Bool.and(b,True{}),fits,True{},admits_upper({==})))
      Empty.absurd({structural == False{} : Bool},A.false_true(impossible))

def arrange(up: Bool,prefix: Bool,lo: Bool,+budget: Bool) ->
  {Bool.and(up,Bool.and(Bool.and(prefix,lo),budget)) ==
    Bool.and(prefix,Bool.and(Bool.and(lo,up),budget)) : Bool}:
  match up prefix lo:
    case False{} False{} _: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def read_canonical(+tall: Bool,+prefix: Bool,+roof: Bool,+structural: Bool,+up: Bool,+lo: Bool,+budget: Bool,
  height: {tall == True{} : Bool},gapped: {roof == True{} : Bool},
  rows: {structural == Bool.and(Bool.and(lo,up),budget) : Bool}) ->
  {eligible(tall,prefix,roof,structural) == Bool.and(prefix,Bool.and(Bool.and(lo,up),budget)) : Bool}:
  +x = eligible(tall,prefix,roof,structural)
  +a = eligible(True{},prefix,roof,structural)
  +b = eligible(True{},prefix,True{},structural)
  +c = Bool.and(prefix,Bool.and(Bool.and(lo,up),budget))
  Equal.trans(Bool,x,a,c,Equal.cong(Bool,Bool,k => eligible(k,prefix,roof,structural),tall,True{},height),
    Equal.trans(Bool,a,b,c,Equal.cong(Bool,Bool,k => eligible(True{},prefix,k,structural),roof,True{},gapped),
      Equal.cong(Bool,Bool,k => Bool.and(prefix,k),structural,Bool.and(Bool.and(lo,up),budget),rows)))

def exact(g: Bool,+tall: Bool,+fits: Bool,+prefix: Bool,+roof: Bool,+structural: Bool,+up: Bool,+lo: Bool,+budget: Bool,+lower: Bool,
  geometry: {g == Bool.and(Bool.and(tall,fits),roof) : Bool},
  admits_upper: {prefix == True{} : Bool} -> {fits == True{} : Bool},
  row_test: {roof == True{} : Bool} -> {structural == Bool.and(Bool.and(lo,up),budget) : Bool},
  pop_test: {fits == True{} : Bool} -> {tall == True{} : Bool} -> {lower == Bool.and(Bool.and(prefix,lo),budget) : Bool}) ->
  {Bool.and(g,Bool.and(up,lower)) == eligible(tall,prefix,roof,structural) : Bool}:
  match g:
    case False{}:
      Equal.sym(Bool,eligible(tall,prefix,roof,structural),False{},unavailable(tall,prefix,roof,structural,fits,geometry,admits_upper))
    case True{}:
      +active = Equal.sym(Bool,True{},Bool.and(Bool.and(tall,fits),roof),geometry)
      +upper = Eq.and_left(Bool.and(tall,fits),roof,active)
      +gapped = Eq.and_right(Bool.and(tall,fits),roof,active)
      +height = Eq.and_left(tall,fits,upper)
      +match_prefix = Eq.and_right(tall,fits,upper)
      +native = Bool.and(up,Bool.and(Bool.and(prefix,lo),budget))
      +canon = Bool.and(prefix,Bool.and(Bool.and(lo,up),budget))
      +want = eligible(tall,prefix,roof,structural)
      Equal.trans(Bool,Bool.and(up,lower),native,want,
        Equal.cong(Bool,Bool,b => Bool.and(up,b),lower,Bool.and(Bool.and(prefix,lo),budget),pop_test(match_prefix,height)),
        Equal.trans(Bool,native,canon,want,arrange(up,prefix,lo,budget),
          Equal.sym(Bool,want,canon,read_canonical(tall,prefix,roof,structural,up,lo,budget,height,gapped,row_test(gapped)))))
