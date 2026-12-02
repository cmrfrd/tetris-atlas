import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSelect.bend as Sparse
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecDigitsLaws.bend as Values
import ./BoardCodecLaws.bend as Table
import ./CodecDigitSubtract.bend as Sub
import ./CodecRoofRankLaws.bend as RankLaws
import ./CodecWideSelectLaws.bend as Wide

# 425. Roof selection from its zero interval alone

def Ready(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  clean: Bool,+base: Nat,+n: Nat,+key: Catalog.Key,+fuel: Nat,+cursor: Sweep.Cursor,+rev: +List<Bool>,
  table: Codec.Table<n>) -> Data:
  match clean:
    case True{}: Wide.Ready(~weight,base,11n,n,cursor,table)
    case False{}:
      match n table:
        case 0n Codec.Table{_,retained}:
          RankLaws.Leaf(~count,key,fuel,rev,Sweep.accepts(cursor),retained)
        case 1n++k Codec.Table{_,Codec.Fork{zero,one}}:
          +z = Sweep.step(k,cursor,False{})
          +all = weight(k,z)
          +query = Dense.query(~count,key,Con{False{},rev},fuel,Digits.is_zero(all))
          Sigma<&2,&2,Nat,removed =>
            Sigma<&2,&2,Digits.Number,loss =>
              Sigma<&2,&2,{query == Upper.Exact{loss} : Upper.Receipt},_ =>
                Sigma<&2,&2,Wide.Weight(base,11n,all,Nat.add(Codec.count(k,zero),removed)),_ =>
                  Sigma<&2,&2,Wide.Weight(base,11n,loss,removed),_ =>
                    Sigma<&2,&2,Ready(~count,~weight,Digits.is_zero(loss),base,k,key,fuel,z,Con{False{},rev},zero),_ =>
                      Ready(~count,~weight,False{},base,k,key,fuel,Sweep.step(k,cursor,True{}),Con{True{},rev},one)>>>>>>

# Guarantees: exact zero-interval receipts and leaf membership give reference selection of every canonical rank.
# Why it matters: the selected path can reject an out-of-range rank without first counting the entire retained root.
law codec_roof_sparse_select_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Sweep.Cursor
  for +rev: +List<Bool>
  for +table: Codec.Table<n>
  for +id: Digits.Number
  for id_ok: Sub.Valid(1n+quota,11n,id)
  for ready: Ready(~count,~weight,False{},1n+quota,n,key,fuel,cursor,rev,table)
  {Sparse.select_at(~count,~weight,1n+quota,n,key,fuel,cursor,rev,id) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}

# Guarantees: the public decoder replays a fitting prefix and returns the exact reference selection at every canonical ID.
# Why it matters: public decoding shares the sparse encoder's numbering, with neither operation requiring a counted root.
law codec_roof_sparse_decode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +table: Codec.Table<n>
  for +id: Digits.Number
  for fits: {Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n) == True{} : Bool}
  for +id_ok: Sub.Valid(1n+quota,11n,id)
  for ready: Ready(~count,~weight,False{},1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},fuel,
    Rank.root(Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix),List.reverse(&2,Bool,prefix),table)
  {Sparse.decode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,id) ==
    Dense.lift(Word(n),Codec.select(n,table,Values.value(1n+quota,id))) : Dense.Outcome<Word(n)>}

# The inverse laws share the public key, prefix and the same counted tree.
def Shared(~count: Dense.Counter(),~weight: Nat -> Sweep.Cursor -> Digits.Number,
  +quota: Nat,+n: Nat,+cap: Nat,+prefix: +List<Bool>,+fuel: Nat,+table: Codec.Table<n>,
  +word: Word(n),+capacity: Digits.Number) -> Data:
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}
  +cursor = Rank.root(key,prefix)
  +rev = List.reverse(&2,Bool,prefix)
  Sigma<&2,&2,{Nat.is_le(1n,quota) == True{} : Bool},_ =>
    Sigma<&2,&2,{Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n) == True{} : Bool},_ =>
      Sigma<&2,&2,RankLaws.Ready(~count,~weight,1n+quota,n,key,fuel,cursor,rev,table,word),_ =>
        Sigma<&2,&2,Ready(~count,~weight,False{},1n+quota,n,key,fuel,cursor,rev,table),_ =>
          Sigma<&2,&2,Table.Counted(n,table),_ => Wide.Weight(1n+quota,11n,capacity,Codec.count(n,table))>>>>>

# Guarantees: a successful sparse encode decodes to the original board with the same exact reference receipts.
# Why it matters: the complete board round trip works before either operation has counted the enclosing root.
law codec_roof_sparse_round_trip_word:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +id: Digits.Number
  for +capacity: Digits.Number
  for shared: Shared(~count,~weight,quota,n,cap,prefix,fuel,table,word,capacity)
  for +encoded: {Rank.encode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,word) ==
    Dense.Found{id} : Dense.Outcome<Digits.Number>}
  {Sparse.decode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,id) ==
    Dense.Found{word} : Dense.Outcome<Word(n)>}

# Guarantees: a successful decode of a canonical ID re-encodes to the identical canonical digits.
# Why it matters: the two operations agree on every dense index under their shared reference contracts.
law codec_roof_sparse_round_trip_id:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +n: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +table: Codec.Table<n>
  for +word: Word(n)
  for +id: Digits.Number
  for +capacity: Digits.Number
  for shared: Shared(~count,~weight,quota,n,cap,prefix,fuel,table,word,capacity)
  for +id_ok: Sub.Valid(1n+quota,11n,id)
  for decoded: {Sparse.decode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,id) ==
    Dense.Found{word} : Dense.Outcome<Word(n)>}
  {Rank.encode_at(~count,~weight,1n+quota,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,word) ==
    Dense.Found{id} : Dense.Outcome<Digits.Number>}

# Guarantees: a noncanonical ID in a supported suffix is rejected before selection.
# Why it matters: malformed digits cannot trigger a count or alias a valid dense ID.
law codec_roof_sparse_decode_bad_id:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +n: Nat
  for +cap: Nat
  for +prefix: +List<Bool>
  for +fuel: Nat
  for +id: Digits.Number
  for fits: {Nat.is_eq(Nat.add(List.length(&2,Bool,prefix),n),200n) == True{} : Bool}
  for malformed: {Digits.valid_through_at(base,11n,id) == False{} : Bool}
  {Sparse.decode_at(~count,~weight,base,n,Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap},prefix,fuel,id) ==
    Dense.Missing{} : Dense.Outcome<Word(n)>}
