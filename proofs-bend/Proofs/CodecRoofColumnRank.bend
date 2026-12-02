import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofColumnRankLaws.bend as Laws
import ./CodecDifference.bend as DifferenceProof
import ./CodecDifferenceLaws.bend as Difference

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

def counted_charge(+left: Nat,+count: Nat,+route: Laws.Read<left>) ->
  {Laws.skipped(left,Laws.charge(left,count,route)) == Nat.add(count,Laws.skipped(left,route)) : Nat}:
  match route:
    case Laws.Read{_,_}: {==}

def skipped_step(~D: Data,~rule: D -> +List<Bool> -> Bool,+left: Nat,+width: Nat,+data: D,
  +visited: +List<Bool>,+word: Word(width)) ->
  {Laws.before(~D,~rule,left,1n+width,data,visited,WCon{True{},word}) ==
    Nat.add(Codec.count(Nat.add(width,left),Codec.build(~D,~rule,Nat.add(width,left),data,Con{False{},visited})),
      Laws.before(~D,~rule,left,width,data,Con{True{},visited},word)) : Nat}:
  +n = Nat.add(width,left)
  counted_charge(left,Codec.count(n,Codec.build(~D,~rule,n,data,Con{False{},visited})),
    Laws.read(left,width,Codec.build(~D,~rule,n,data,Con{True{},visited}),word))

def partition_sum(+a: Nat,+b: Nat,+c: Nat,+d: Nat,+u: Nat,+v: Nat,+x: Nat,+y: Nat,+z: Nat,
  h: {u == Nat.add(a,b) : Nat},t: {v == Nat.add(c,d) : Nat},
  l: {x == Nat.add(a,c) : Nat},r: {y == Nat.add(b,d) : Nat},same: {z == Nat.add(u,v) : Nat}) ->
  {z == Nat.add(x,y) : Nat}:
  %Equal.sym(Nat,z,Nat.add(u,v),same) : {_ == Nat.add(x,y) : Nat}
  %Equal.sym(Nat,u,Nat.add(a,b),h) : {Nat.add(_,v) == Nat.add(x,y) : Nat}
  %Equal.sym(Nat,v,Nat.add(c,d),t) : {Nat.add(Nat.add(a,b),_) == Nat.add(x,y) : Nat}
  %Equal.sym(Nat,x,Nat.add(a,c),l) : {Nat.add(Nat.add(a,b),Nat.add(c,d)) == Nat.add(_,y) : Nat}
  %Equal.sym(Nat,y,Nat.add(b,d),r) : {Nat.add(Nat.add(a,b),Nat.add(c,d)) == Nat.add(Nat.add(a,c),_) : Nat}
  DifferenceProof.regroup(a,b,c,d)

def Laws.codec_roof_prefix_block_partition(D,base,exclude,left,width,context,visited,prefix):
  match width prefix:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}:
      Laws.codec_roof_prefix_block_partition(~D,~base,~exclude,left,k,context,Con{False{},visited},tail)
    case 1n++k WCon{True{},+tail}:
      +lo : +List<Bool> = Con{False{},visited}
      +hi : +List<Bool> = Con{True{},visited}
      +word : Word(1n+k) = WCon{True{},tail}
      +n = Nat.add(k,left)
      +a = Difference.removed(~D,~base,~exclude,n,context,lo)
      +b = Difference.kept(~D,~base,~exclude,n,context,lo)
      +c = Laws.before(~D,~(+d => +bits => Bool.and(base(d,bits),exclude(d,bits))),left,k,context,hi,tail)
      +d = Laws.before(~D,~(+d => +bits => Bool.and(base(d,bits),Bool.not(exclude(d,bits)))),left,k,context,hi,tail)
      partition_sum(a,b,c,d,Codec.count(n,Codec.build(~D,~base,n,context,lo)),Laws.before(~D,~base,left,k,context,hi,tail),
        Laws.before(~D,~(+d => +bits => Bool.and(base(d,bits),exclude(d,bits))),left,1n+k,context,visited,word),
        Laws.before(~D,~(+d => +bits => Bool.and(base(d,bits),Bool.not(exclude(d,bits)))),left,1n+k,context,visited,word),
        Laws.before(~D,~base,left,1n+k,context,visited,word),
        Difference.codec_difference_partition(~D,~base,~exclude,n,context,lo),
        Laws.codec_roof_prefix_block_partition(~D,~base,~exclude,left,k,context,hi,tail),
        skipped_step(~D,~(+d => +bits => Bool.and(base(d,bits),exclude(d,bits))),left,k,context,visited,tail),
        skipped_step(~D,~(+d => +bits => Bool.and(base(d,bits),Bool.not(exclude(d,bits)))),left,k,context,visited,tail),
        skipped_step(~D,~base,left,k,context,visited,tail))

def charge_before(+left: Nat,+suffix: Word(left),+before: Nat,route: Laws.Read<left>) ->
  {Laws.complete_before(left,suffix,Laws.charge(left,before,route)) ==
    Nat.add(before,Laws.complete_before(left,suffix,route)) : Nat}:
  match route:
    case Laws.Read{later,rest}: A.add_assoc(before,later,Laws.before_word(left,rest,suffix))

def Laws.codec_roof_prefix_block_complete_before(left,width,table,prefix,suffix):
  match width table prefix:
    case 0n _ WNil{}: {==}
    case 1n+k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},tail}:
      Laws.codec_roof_prefix_block_complete_before(left,k,zero,tail,suffix)
    case 1n++k Codec.Table{_,Codec.Fork{zero,+one}} WCon{True{},+tail}:
      +earlier = Codec.count(Nat.add(k,left),zero)
      +next = Laws.read(left,k,one,tail)
      +later = Laws.before_word(Nat.add(k,left),one,Laws.append(left,k,tail,suffix))
      Equal.trans(Nat,Laws.complete_before(left,suffix,Laws.charge(left,earlier,next)),
        Nat.add(earlier,Laws.complete_before(left,suffix,next)),Nat.add(earlier,later),charge_before(left,suffix,earlier,next),
        Equal.cong(Nat,Nat,Nat.add(earlier),Laws.complete_before(left,suffix,next),later,
          Laws.codec_roof_prefix_block_complete_before(left,k,one,tail,suffix)))
