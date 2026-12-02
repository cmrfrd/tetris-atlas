import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofMemo.bend as Memo
import ../Tetris/CodecRowSweep.bend as Sweep

# 422. Reusable roof split receipts

def split(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,base: Nat,+remaining: Nat,
  key: Catalog.Key,fuel: Nat,cursor: Dense.Cursor) -> Dense.Outcome<Dense.Fork>:
  Dense.Cursor{state,reversed,whole} = cursor
  Dense.children_at(~count,~weight,base,remaining,key,fuel,Sweep.step(remaining,state,False{}),reversed,whole)

def Ready(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  tree: Memo.Tree,+base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+cursor: Dense.Cursor) -> Data:
  match tree:
    case Memo.Cold{}: Unit
    case Memo.Warm{+fork,left,right}:
      match n:
        case 0n: Empty
        case 1n+k:
          match cursor:
            case Dense.Cursor{_,_,Dense.Mass{_,Digits.NumberZero{}}}: Empty
            case Dense.Cursor{+state,+reversed,Dense.Mass{_,Digits.NumberDigit{_,_}}}:
              Sigma<&2,&2,{split(~count,~weight,base,k,key,fuel,cursor) == Dense.Found{fork} : Dense.Outcome<Dense.Fork>},_ =>
                Sigma<&2,&2,Ready(~count,~weight,left,base,k,key,fuel,Memo.next(k,state,reversed,False{},fork)),_ =>
                  Ready(~count,~weight,right,base,k,key,fuel,Memo.next(k,state,reversed,True{},fork))>>

def Prepared(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+cursor: Dense.Cursor,out: Dense.Outcome<Memo.Tree>) -> Data:
  match out:
    case Dense.Found{tree}: Ready(~count,~weight,tree,base,n,key,fuel,cursor)
    case _: Unit

# Guarantees: each successful warm operation preserves split receipts at their actual prefixes.
# Why it matters: arbitrary overlapping hints can reuse already verified nodes, and a deferred query cannot fabricate a split.
law codec_roof_memo_warm_valid:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +p: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +prefix: Word(p)
  for +tree: Memo.Tree
  for ready: Ready(~count,~weight,tree,base,Nat.add(p,n),key,fuel,cursor)
  Prepared(~count,~weight,base,Nat.add(p,n),key,fuel,cursor,Memo.warm_at(~count,~weight,base,p,n,key,fuel,cursor,prefix,tree))

# Guarantees: the cached encoder gives exactly the ordinary encoder's outcome, including its rank and any cutoff.
# Why it matters: warming never renumbers IDs or changes which boards are retained.
law codec_roof_memo_rank_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +tree: Memo.Tree
  for +base: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +word: Word(n)
  for +offset: Digits.Number
  for ready: Ready(~count,~weight,tree,base,n,key,fuel,cursor)
  {Memo.rank_at(~count,~weight,tree,base,n,key,fuel,cursor,word,offset) ==
    Dense.rank_at(~count,~weight,base,n,key,fuel,cursor,word,offset) : Dense.Outcome<Digits.Number>}

# Guarantees: the cached decoder gives exactly the ordinary decoder's outcome at every input rank.
# Why it matters: cold and already resolved paths share one reference order.
law codec_roof_memo_select_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +tree: Memo.Tree
  for +base: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +id: Digits.Number
  for ready: Ready(~count,~weight,tree,base,n,key,fuel,cursor)
  {Memo.select_at(~count,~weight,tree,base,n,key,fuel,cursor,id) ==
    Dense.select_at(~count,~weight,base,n,key,fuel,cursor,id) : Dense.Outcome<Word(n)>}

def PlanReady(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,plan: Memo.Plan<n>) -> Data:
  Memo.Plan{Dense.Plan{key,fuel,root},tree} = plan
  Ready(~count,~weight,tree,base,n,key,fuel,root)

def PlanPrepared(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,out: Dense.Outcome<Memo.Plan<n>>) -> Data:
  match out:
    case Dense.Found{plan}: PlanReady(~count,~weight,base,n,plan)
    case _: Unit

# Guarantees: a newly opened plan has a valid empty cache.
# Why it matters: warming can start with any ordinary plan and its actual backend.
law codec_roof_memo_open_valid:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +plan: Dense.Plan<n>
  PlanReady(~count,~weight,base,n,Memo.open(n,plan))

# Guarantees: every successful public warm preserves readiness for the enclosing plan.
# Why it matters: subsequent hints and queries use the same backend and root.
law codec_roof_memo_plan_warm_valid:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +p: Nat
  for +n: Nat
  for +prefix: Word(p)
  for +plan: Memo.Plan<Nat.add(p,n)>
  for ready: PlanReady(~count,~weight,base,Nat.add(p,n),plan)
  PlanPrepared(~count,~weight,base,Nat.add(p,n),Memo.warm_with_at(~count,~weight,base,p,n,prefix,plan))

# Guarantees: the public cached encoder agrees with the matching ordinary encoder.
# Why it matters: an ID in the enclosing codec keeps the same meaning after warming.
law codec_roof_memo_encode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +dense: Dense.Plan<n>
  for +tree: Memo.Tree
  for +word: Word(n)
  for ready: PlanReady(~count,~weight,base,n,Memo.Plan{dense,tree})
  {Memo.encode_with_at(~count,~weight,base,n,Memo.Plan{dense,tree},word) ==
    Dense.encode_with_at(~count,~weight,base,n,dense,word) : Dense.Outcome<Digits.Number>}

# Guarantees: the public cached decoder agrees with the matching ordinary decoder, including rejected IDs.
# Why it matters: cached splits leave capacity and canonical digit checks intact.
law codec_roof_memo_decode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +dense: Dense.Plan<n>
  for +tree: Memo.Tree
  for +id: Digits.Number
  for ready: PlanReady(~count,~weight,base,n,Memo.Plan{dense,tree})
  {Memo.decode_with_at(~count,~weight,base,n,Memo.Plan{dense,tree},id) ==
    Dense.decode_with_at(~count,~weight,base,n,dense,id) : Dense.Outcome<Word(n)>}
