# Independent closure and exclusion checks. Reconstruct the predicate from class IDs,
# then enumerate the entire domain again. Search nodes, placements and
# per-board membership arrays are never used to validate a certificate.
import Base
import ./Game.bend as G
import ./FamilySearch.bend as Set
import ./ViabilityPartition.bend as P
import ./ViabilityReplay.bend as R

# Store the three membership bits as the tag of an exact class ID.
type Certificate is Data:
  Certificate{rows: Set.BSet,classes: U32,refills: U32,shared: U32}

def insert(+id: U32,+entry: U32,cert: Certificate,used: Bool,accepted: Bool) -> Certificate:
  match cert used accepted:
    case c False{} _: c
    case Certificate{rows,n,k,s} True{} False{}: Certificate{rows,U32.inc(n),k,s}
    case Certificate{rows,n,k,s} True{} True{}:
      add = Bool.to_u32(Bool.and(U32.is_gt(P.population(entry),1),U32.is_ne(U32.and(entry,P.refill()),0)))
      Certificate{Set.insert(rows,Set.Pack{id,0,0,0,0},P.flags(entry)),U32.inc(n),U32.add(k,U32.and(entry,P.refill())),U32.add(s,add)}

def load(n: Nat,pair: Array<U32> & U32,cert: Certificate,more: Array<U32> -> Certificate -> Certificate) -> Certificate:
  (classes,+entry) = pair
  more(classes,insert(U32.from_nat(n),entry,cert,U32.is_ne(P.population(entry),0),U32.is_ne(P.flags(entry),0)))

def read(n: Nat,classes: Array<U32>,cert: Certificate) -> Certificate:
  match n:
    case 0n: cert
    case 1n++i:
      load(i,Array.get(U32,classes,U32.from_nat(i)),cert,table => acc => read(i,table,acc))

def extract(game: P.Game,f: P.Feature,classes: Array<U32>) -> Certificate:
  read(Nat.pow(2n,P.class_depth(game,f)),classes,Certificate{Set.Tip{},0,0,0})

# Tag zero means either absent from a proposed invariant or eliminated
# on round one of a proposed ranking. Replay never relies on the search.
type Region is Data:
  Region{feature: P.Feature,rows: Set.BSet}

def value(region: Region,+key: U32) -> U32:
  Region{f,rows} = region
  Set.find(rows,Set.Pack{P.feature(f,key,P.board(key)),0,0,0,0})

def has(bits: U32,bit: U32) -> Bool:
  U32.is_ne(U32.and(bits,bit),0)

def returns(+region: Region,+key: U32) -> Bool:
  has(value(region,key),P.refill())

type Target is Data:
  Target{region: Region,threshold_or_bit: U32}

def allowed(+test: Target,+key: U32) -> Bool:
  Target{region,bit} = test
  has(value(region,key),bit)

def response(+region: Region,+key: U32,+w: U32,+p: G.Piece,bit: U32) -> Bool:
  R.scan(~Target,~allowed,Target{region,bit},key,p,w,R.rotations(p))

def required(needed: Bool,test: Unit -> Bool) -> Bool:
  match needed:
    case False{}: True{}
    case True{}: test(Unit{})

def closed(t: P.Timing,+region: Region,+key: U32,+bits: U32,+w: U32) -> Bool:
  match t:
    case P.Refill{}: required(has(bits,P.refill()),u => R.recheck_with(~Region,~returns,region,key,w))
    case P.EveryDraw{}:
      +p = Bool.pick(G.Piece,U32.is_eq(w,4),G.I{},G.T{})
      opening = required(has(bits,P.refill()),_ =>
        Bool.and(response(region,key,w,G.O{},P.only_other()),response(region,key,w,p,P.only_square())))
      square = required(has(bits,P.only_square()),_ => response(region,key,w,G.O{},P.refill()))
      other = required(has(bits,P.only_other()),_ => response(region,key,w,p,P.refill()))
      Bool.and(opening,Bool.and(square,other))

type Condition is Data:
  Closure{timing: P.Timing}
  Exclusion{}

# This is a complete one-bag test against the source rank, not the rank
# of the intermediate board. The smaller rank is only required at refill.
def nondecreasing(+test: Target,+key: U32) -> Bool:
  Target{region,floor} = test
  U32.is_ge(value(region,key),floor)

type Audit is Data:
  Audit{boards: U32,singles: U32,errors: U32}

def count(audit: Audit,+bits: U32,passed: Bool) -> Audit:
  Audit{boards,singles,errors} = audit
  extra = U32.from_nat(U32.popcount(U32.and(bits,U32.or(P.only_square(),P.only_other()))))
  Audit{U32.add(boards,U32.and(bits,P.refill())),U32.add(singles,extra),U32.add(errors,Bool.to_u32(Bool.not(passed)))}

def visit(rule: Condition,+region: Region,+key: U32,w: U32,audit: Audit,valid: Bool) -> Audit:
  match rule valid:
    case _ False{}: audit
    case Closure{t} True{}:
      +bits = value(region,key)
      count(audit,bits,closed(t,region,key,bits,w))
    case Exclusion{} True{}:
      target: Target = Target{region,value(region,key)}
      count(audit,P.refill(),Bool.not(R.recheck_with(~Target,~nondecreasing,target,key,w)))

def verify(+rule: Condition,+region: Region,+w: U32,n: Nat,audit: Audit) -> Audit:
  match n:
    case 0n: audit
    case 1n++i:
      +key = U32.from_nat(i)
      verify(rule,region,w,i,visit(rule,region,key,w,audit,R.valid(key,w)))

def check(+game: P.Game,rule: Condition,region: Region) -> Audit:
  verify(rule,region,U32.from_nat(P.width(game)),P.slots(game),Audit{0,0,0})
