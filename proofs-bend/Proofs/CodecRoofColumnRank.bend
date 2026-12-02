import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofColumnRankLaws.bend as Laws

def zero(value: Maybe<&2,Nat>) -> {Codec.offset(0n,value) == value : Maybe<&2,Nat>}:
  match value:
    case None{}: {==}
    case Some{_}: {==}

def offsets(+before: Nat,+later: Nat,value: Maybe<&2,Nat>) ->
  {Codec.offset(Nat.add(before,later),value) == Codec.offset(before,Codec.offset(later,value)) : Maybe<&2,Nat>}:
  match value:
    case None{}: {==}
    case Some{n}:
      Equal.cong(Nat,Maybe<&2,Nat>,v => Some{v},Nat.add(Nat.add(before,later),n),Nat.add(before,Nat.add(later,n)),A.add_assoc(before,later,n))

def charged(+left: Nat,+suffix: Word(left),+before: Nat,route: Laws.Read<left>) ->
  {Laws.finish(left,suffix,Laws.charge(left,before,route)) ==
    Codec.offset(before,Laws.finish(left,suffix,route)) : Maybe<&2,Nat>}:
  match route:
    case Laws.Read{later,rest}: offsets(before,later,Codec.rank(left,rest,suffix))

def Laws.codec_roof_prefix_block_rank(left,width,table,prefix,suffix):
  match width table prefix:
    case 0n _ WNil{}: zero(Codec.rank(left,table,suffix))
    case 1n+k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},tail}:
      Laws.codec_roof_prefix_block_rank(left,k,zero,tail,suffix)
    case 1n++k Codec.Table{_,Codec.Fork{zero,+one}} WCon{True{},+tail}:
      +earlier = Codec.count(Nat.add(k,left),zero)
      +next = Laws.read(left,k,one,tail)
      +rest = Codec.rank(Nat.add(k,left),one,Laws.append(left,k,tail,suffix))
      Equal.trans(Maybe<&2,Nat>,Laws.finish(left,suffix,Laws.charge(left,earlier,next)),
        Codec.offset(earlier,Laws.finish(left,suffix,next)),Codec.offset(earlier,rest),charged(left,suffix,earlier,next),
        Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,Codec.offset(earlier),Laws.finish(left,suffix,next),rest,
          Laws.codec_roof_prefix_block_rank(left,k,one,tail,suffix)))

def Laws.codec_roof_prefix_block_compare(left,width,prefix,bound,suffix,limit):
  match width prefix bound:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},a} WCon{False{},b}: Laws.codec_roof_prefix_block_compare(left,k,a,b,suffix,limit)
    case 1n+_ WCon{False{},_} WCon{True{},_}: {==}
    case 1n+_ WCon{True{},_} WCon{False{},_}: {==}
    case 1n+k WCon{True{},a} WCon{True{},b}: Laws.codec_roof_prefix_block_compare(left,k,a,b,suffix,limit)
