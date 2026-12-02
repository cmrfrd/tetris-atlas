import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Sparse
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecRoofDenseBudgetLaws.bend as Budget
import ./CodecDigitSubtract.bend as Sub
import ./BoardCodecLaws.bend as Table
import ./CodecWideSelectLaws.bend as Wide

# 424. Roof rank with a query only at a one bit

def Leaf(~count: Dense.Counter(),+key: Catalog.Key,+fuel: Nat,+rev: +List<Bool>,structural: Bool,retained: Bool) -> Data:
  match structural retained:
    case False{} False{}: Unit
    case False{} True{}: Empty
    case True{} False{}:
      {Dense.query(~count,key,rev,fuel,False{}) == Upper.Exact{Digits.NumberDigit{1n,Digits.NumberZero{}}} : Upper.Receipt}
    case True{} True{}:
      {Dense.query(~count,key,rev,fuel,False{}) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}

def Ready(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+cursor: Sweep.Cursor,+rev: +List<Bool>,
  table: Codec.Table<n>,word: Word(n)) -> Data:
  match n table word:
    case 0n Codec.Table{_,retained} WNil{}:
      Leaf(~count,key,fuel,rev,Sweep.accepts(cursor),retained)
    case 1n+k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},tail}:
      Ready(~count,~weight,base,k,key,fuel,Sweep.step(k,cursor,False{}),Con{False{},rev},zero,tail)
    case 1n++k Codec.Table{_,Codec.Fork{zero,one}} WCon{True{},tail}:
      +all = weight(k,Sweep.step(k,cursor,False{}))
      +query = Dense.query(~count,key,Con{False{},rev},fuel,Digits.is_zero(all))
      Sigma<&2,&2,Nat,removed =>
        Sigma<&2,&2,Digits.Number,loss =>
          Sigma<&2,&2,{query == Upper.Exact{loss} : Upper.Receipt},_ =>
            Sigma<&2,&2,Wide.Weight(base,11n,all,Nat.add(Codec.count(k,zero),removed)),_ =>
              Sigma<&2,&2,Wide.Weight(base,11n,loss,removed),_ =>
                Ready(~count,~weight,base,k,key,fuel,Sweep.step(k,cursor,True{}),Con{True{},rev},one,tail)>>>>>

# Guarantees: an exact canonical zero-child count partition produces the exact retained rank increment under the native guards.
# Why it matters: encoding can skip the unneeded right-child count and the parent count entirely.
law codec_roof_sparse_shift_exact:
  for +quota: Nat
  for +all: Digits.Number
  for +loss: Digits.Number
  for +offset: Digits.Number
  for +kept: Nat
  for +removed: Nat
  for +all_ok: Wide.Weight(1n+quota,11n,all,Nat.add(kept,removed))
  for +loss_ok: Wide.Weight(1n+quota,11n,loss,removed)
  {Sparse.shift(1n+quota,all,offset,Upper.Exact{loss}) ==
    Dense.Found{Digits.add_at(1n+quota,offset,Dense.kept(1n+quota,Dense.Mass{all,loss}))} : Dense.Outcome<Digits.Number>}

# Guarantees: with exact weights on just the skipped zero intervals and an exact leaf test, the native sparse walk returns the retained reference rank.
# Why it matters: neither the root exclusion count nor any skip query for a zero bit is a premise of encoding.
law codec_roof_sparse_rank_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Sweep.Cursor
  for +rev: +List<Bool>
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +offset: Digits.Number
  for ready: Ready(~count,~weight,1n+quota,n,key,fuel,cursor,rev,table,word)
  {Rank.value(1n+quota,Sparse.rank_at(~count,~weight,1n+quota,n,key,fuel,cursor,rev,word,offset)) ==
    Dense.lift(Nat,Codec.offset(Values.value(1n+quota,offset),Codec.rank(n,table,word))) : Dense.Outcome<Nat>}

# Guarantees: a fitting public suffix uses the same exact rank after replaying the fixed prefix.
# Why it matters: the API can assign the same IDs as the dense suffix codec without building its expensive root exclusion count.
law codec_roof_sparse_encode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +table: Codec.Table<n>
  for +word: Word(n)
  for fits: {Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n) == True{} : Bool}
  for ready: Ready(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fuel,
    Sparse.root(Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix),List.reverse(&2,Bool,prefix),table,word)
  {Rank.value(1n+quota,Sparse.encode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,word)) ==
    Dense.lift(Nat,Codec.rank(n,table,word)) : Dense.Outcome<Nat>}

# Guarantees: exact skipped interval weights preserve canonical digits under a budget growing by at most one digit per bit.
# Why it matters: widening the arithmetic while walking allows a final bound from the actual retained reference rank.
law codec_roof_sparse_rank_wide_budget:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +extra: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Sweep.Cursor
  for +rev: +List<Bool>
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +offset: Digits.Number
  for +enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for offset_ok: Sub.Valid(1n+quota,11n+extra,offset)
  for ready: Ready(~count,~weight,1n+quota,n,key,fuel,cursor,rev,table,word)
  Budget.Valid(1n+quota,1n+Nat.add(n,11n+extra),Sparse.rank_at(~count,~weight,1n+quota,n,key,fuel,cursor,rev,word,offset))

# Guarantees: under the reference capacity bound, a successful public sparse encode yields a canonical ID within eleven digits.
# Why it matters: the numeric rank fits the same representation as the dense decoder.
law codec_roof_sparse_encode_budget:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +capacity: Digits.Number
  for enough: {Nat.is_le(1n,quota) == True{} : Bool}
  for +fits: {Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n) == True{} : Bool}
  for +ready: Ready(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fuel,
    Sparse.root(Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix),List.reverse(&2,Bool,prefix),table,word)
  for counted: Table.Counted(n,table)
  for exact: Wide.Weight(1n+quota,11n,capacity,Codec.count(n,table))
  Budget.Valid(1n+quota,11n,Sparse.encode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,word))
