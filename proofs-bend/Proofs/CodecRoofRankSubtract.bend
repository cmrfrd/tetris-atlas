import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecDifferenceLaws.bend as Difference
import ./CodecRoofColumnRank.bend as BlockProof
import ./CodecRoofColumnRankLaws.bend as Block
import ./CodecRoofRankSubtractLaws.bend as Laws

def gate(accepts: Bool,id: Nat) -> Maybe<&2,Nat>:
  match accepts:
    case False{}: None{}
    case True{}: Some{id}

def shift_gate(accepts: Bool,+a: Nat,+b: Nat) ->
  {Codec.offset(a,gate(accepts,b)) == gate(accepts,Nat.add(a,b)) : Maybe<&2,Nat>}:
  match accepts:
    case False{}: {==}
    case True{}: {==}

def leaf_gate(accepts: Bool) -> {Codec.leaf_rank(accepts) == gate(accepts,0n) : Maybe<&2,Nat>}:
  match accepts:
    case False{}: {==}
    case True{}: {==}

def rank_gate(~D: Data,~rule: D -> +List<Bool> -> Bool,+n: Nat,+context: D,+seen: +List<Bool>,word: Word(n)) ->
  {Codec.rank(n,Codec.build(~D,~rule,n,context,seen),word) ==
    gate(rule(context,Codec.collect(n,seen,word)),Block.before_word(n,Codec.build(~D,~rule,n,context,seen),word)) : Maybe<&2,Nat>}:
  match n word:
    case 0n WNil{}: leaf_gate(rule(context,seen))
    case 1n+k WCon{False{},tail}: rank_gate(~D,~rule,k,context,Con{False{},seen},tail)
    case 1n++k WCon{True{},+tail}:
      +zero = Codec.build(~D,~rule,k,context,Con{False{},seen})
      +one = Codec.build(~D,~rule,k,context,Con{True{},seen})
      +earlier = Codec.count(k,zero)
      +next = Block.before_word(k,one,tail)
      +legal = rule(context,Codec.collect(k,Con{True{},seen},tail))
      Equal.trans(Maybe<&2,Nat>,Codec.offset(earlier,Codec.rank(k,one,tail)),Codec.offset(earlier,gate(legal,next)),gate(legal,Nat.add(earlier,next)),
        Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,Codec.offset(earlier),Codec.rank(k,one,tail),gate(legal,next),
          rank_gate(~D,~rule,k,context,Con{True{},seen},tail)),shift_gate(legal,earlier,next))

def split(~D: Data,~base: D -> +List<Bool> -> Bool,~exclude: D -> +List<Bool> -> Bool,
  +n: Nat,+context: D,+seen: +List<Bool>,word: Word(n)) ->
  {Block.before_word(n,Codec.build(~D,~base,n,context,seen),word) ==
    Nat.add(Block.before_word(n,Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),exclude(d,raw))),n,context,seen),word),
      Block.before_word(n,Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),Bool.not(exclude(d,raw)))),n,context,seen),word)) : Nat}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: split(~D,~base,~exclude,k,context,Con{False{},seen},tail)
    case 1n++k WCon{True{},+tail}:
      +lo : +List<Bool> = Con{False{},seen}
      +hi : +List<Bool> = Con{True{},seen}
      +a = Difference.removed(~D,~base,~exclude,k,context,lo)
      +b = Difference.kept(~D,~base,~exclude,k,context,lo)
      +c = Block.before_word(k,Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),exclude(d,raw))),k,context,hi),tail)
      +d = Block.before_word(k,Codec.build(~D,~(+x => +raw => Bool.and(base(x,raw),Bool.not(exclude(x,raw)))),k,context,hi),tail)
      +u = Codec.count(k,Codec.build(~D,~base,k,context,lo))
      +v = Block.before_word(k,Codec.build(~D,~base,k,context,hi),tail)
      BlockProof.partition_sum(a,b,c,d,u,v,Nat.add(a,c),Nat.add(b,d),Nat.add(u,v),
        Difference.codec_difference_partition(~D,~base,~exclude,k,context,lo),
        split(~D,~base,~exclude,k,context,hi,tail),{==},{==},{==})

def correction(legal: Bool,+retained: Bool,+all: Nat,+removed: Nat,+kept: Nat,
  sum: {all == Nat.add(removed,kept) : Nat}) ->
  {Laws.retained_rank(Bool.and(legal,retained),gate(legal,all),removed) == gate(Bool.and(legal,retained),kept) : Maybe<&2,Nat>}:
  match legal retained:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}:
      +left = Nat.sub(all,removed)
      +right = Nat.sub(Nat.add(removed,kept),removed)
      Equal.cong(Nat,Maybe<&2,Nat>,n => Some{n},left,kept,
        Equal.trans(Nat,left,right,kept,Equal.cong(Nat,Nat,n => Nat.sub(n,removed),all,Nat.add(removed,kept),sum),
          Equal.trans(Nat,right,Nat.sub(Nat.add(kept,removed),removed),kept,
            Equal.cong(Nat,Nat,n => Nat.sub(n,removed),Nat.add(removed,kept),Nat.add(kept,removed),A.add_comm(removed,kept)),
            A.subtract_added(kept,removed))))

def Laws.codec_roof_rank_subtract_earlier(D,base,exclude,width,context,visited,word):
  +bits = Codec.collect(width,visited,word)
  +allowed = base(context,bits)
  +retained = Bool.not(exclude(context,bits))
  +base_table = Codec.build(~D,~base,width,context,visited)
  +gone_table = Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),exclude(d,raw))),width,context,visited)
  +kept_table = Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),Bool.not(exclude(d,raw)))),width,context,visited)
  +all = Block.before_word(width,base_table,word)
  +gone = Block.before_word(width,gone_table,word)
  +kept = Block.before_word(width,kept_table,word)
  +legal = Bool.and(allowed,retained)
  +original = Codec.rank(width,base_table,word)
  +goal = Codec.rank(width,kept_table,word)
  Equal.trans(Maybe<&2,Nat>,Laws.retained_rank(legal,original,gone),Laws.retained_rank(legal,gate(allowed,all),gone),goal,
    Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,rank => Laws.retained_rank(legal,rank,gone),original,gate(allowed,all),
      rank_gate(~D,~base,width,context,visited,word)),
    Equal.trans(Maybe<&2,Nat>,Laws.retained_rank(legal,gate(allowed,all),gone),gate(legal,kept),goal,
      correction(allowed,retained,all,gone,kept,split(~D,~base,~exclude,width,context,visited,word)),
      Equal.sym(Maybe<&2,Nat>,goal,gate(legal,kept),rank_gate(~D,~(+d => +raw => Bool.and(base(d,raw),Bool.not(exclude(d,raw)))),
        width,context,visited,word))))
