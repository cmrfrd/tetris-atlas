# The first four bits of column zero are rows 19 through 16.
# Their all-zero interval has no candidates for the tall roof exclusion.
import Base
import ./CodecCatalog.bend as Catalog
import ./CodecDigits.bend as Digits
import ./CodecResidual.bend as Residual
import ./CodecRoofBound.bend as Bound
import ./CodecRowSweep.bend as Sweep
import ./CodecRowSweepWide.bend as Wide
import ./CodecRoofDense.bend as Dense

type Plan is Data:
  Plan{front: Dense.Plan<196n>, full: Maybe<&2,Dense.Plan<200n>>}

def prefix() -> +List<Bool>:
  [False{},False{},False{},False{}]

def front_cursor(+key: Catalog.Key) -> Sweep.Cursor:
  Dense.restrict(200n,Sweep.Cursor{Residual.rules(key),Residual.initial(key)},prefix())

def front_plan(+key: Catalog.Key, fuel: Nat) -> Dense.Plan<196n>:
  +cursor = front_cursor(key)
  Dense.Plan{key,fuel,Dense.Cursor{cursor,prefix(),Dense.Mass{Wide.mass(196n,cursor),Digits.NumberZero{}}}}

def open(+key: Catalog.Key, fuel: Nat) -> Dense.Outcome<Plan>:
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,_}: Dense.Found{Plan{front_plan(key,fuel),None{}}}
    case _: Dense.Unsupported{}

def full_plan(plan: Plan) -> Dense.Outcome<Dense.Plan<200n>>:
  match plan:
    case Plan{_,Some{full}}: Dense.Found{full}
    case Plan{Dense.Plan{key,fuel,_},None{}}: Dense.focus(200n,key,[],fuel)

# Prepare once if the caller expects repeated queries beyond the first interval.
def warm(+plan: Plan) -> Dense.Outcome<Plan>:
  Plan{front,_} = plan
  Dense.bind(Dense.Plan<200n>,Plan,full_plan(plan),+full => Dense.Found{Plan{front,Some{full}}})

def capacity(plan: Plan) -> Dense.Outcome<Digits.Number>:
  Dense.bind(Dense.Plan<200n>,Digits.Number,full_plan(plan),+full => Dense.Found{Dense.capacity(200n,full)})

def leading_capacity(plan: Plan) -> Digits.Number:
  Plan{front,_} = plan
  Dense.capacity(196n,front)

def attach(suffix: Word(196n)) -> Word(200n):
  WCon{False{},WCon{False{},WCon{False{},WCon{False{},suffix}}}}

def encode_from(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, base: Nat, front: Dense.Plan<196n>, word: Word(200n),
  other: Word(200n) -> Dense.Outcome<Digits.Number>) -> Dense.Outcome<Digits.Number>:
  match word:
    case WCon{False{},WCon{False{},WCon{False{},WCon{False{},tail}}}}: Dense.encode_with_at(~count,~weight,base,196n,front,tail)
    case _: other(word)

def encode(+plan: Plan, word: Word(200n)) -> Dense.Outcome<Digits.Number>:
  Plan{front,_} = plan
  encode_from(~Bound.exact,~Wide.mass,Digits.radix(),front,word,board => Dense.bind(Dense.Plan<200n>,Digits.Number,full_plan(plan),+full => Dense.encode(200n,full,board)))

# ID zero can use the all-zero suffix if the ordinary encoder confirms it.
# This avoids counting every zero branch of the empty-board path.
def recover_zero(rank: Dense.Outcome<Digits.Number>, otherwise: Unit -> Dense.Outcome<Word(196n)>) -> Dense.Outcome<Word(196n)>:
  match rank:
    case Dense.Found{Digits.NumberZero{}}: Dense.Found{Word.zero(196n)}
    case _: otherwise(Unit{})

def decode_front(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat,
  +front: Dense.Plan<196n>, id: Digits.Number) -> Dense.Outcome<Word(196n)>:
  match id:
    case Digits.NumberZero{}:
      recover_zero(Dense.encode_with_at(~count,~weight,base,196n,front,Word.zero(196n)),
        _ => Dense.decode_with_at(~count,~weight,base,196n,front,Digits.NumberZero{}))
    case _: Dense.decode_with_at(~count,~weight,base,196n,front,id)

def decode_branch(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, base: Nat, front: Dense.Plan<196n>, id: Digits.Number, inside: Bool,
  other: Digits.Number -> Dense.Outcome<Word(200n)>) -> Dense.Outcome<Word(200n)>:
  match inside:
    case False{}: other(id)
    case True{}: Dense.bind(Word(196n),Word(200n),decode_front(~count,~weight,base,front,id),+tail => Dense.Found{attach(tail)})

def decode_canonical(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +front: Dense.Plan<196n>, +id: Digits.Number, valid: Bool,
  other: Digits.Number -> Dense.Outcome<Word(200n)>) -> Dense.Outcome<Word(200n)>:
  match valid:
    case False{}: Dense.Missing{}
    case True{}: decode_branch(~count,~weight,base,front,id,Digits.lt(id,Dense.capacity_at(base,196n,front)),other)

def decode_from(~count: Dense.Counter(), ~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, front: Dense.Plan<196n>, +id: Digits.Number,
  other: Digits.Number -> Dense.Outcome<Word(200n)>) -> Dense.Outcome<Word(200n)>:
  decode_canonical(~count,~weight,base,front,id,Digits.valid_through_at(base,11n,id),other)

def decode(+plan: Plan, id: Digits.Number) -> Dense.Outcome<Word(200n)>:
  Plan{front,_} = plan
  decode_from(~Bound.exact,~Wide.mass,Digits.radix(),front,id,i => Dense.bind(Dense.Plan<200n>,Word(200n),full_plan(plan),+full => Dense.decode(200n,full,i)))
