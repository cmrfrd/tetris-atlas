import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofPrefixMass.bend as MassProof
import ./CodecRoofPrefixMassLaws.bend as Mass
import ./CodecRoofPrefixMassTransportLaws.bend as Laws
import ./CodecRoofRangeAligned.bend as AlignedProof
import ./CodecRoofRangeAlignedLaws.bend as Aligned
import ./CodecRoofWordInterval.bend as IntervalProof
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecRoofWordPrefixLaws.bend as Prefix
import ./CodecWordPopulationLaws.bend as Words

def Restores(+route: Words.Route,+left: Nat,+word: Word(Words.full_size(route,left)),view: Maybe<&2,Word(left)>) -> Type:
  match view:
    case None{}: Unit
    case Some{suffix}: {Words.fill(route,left,suffix) == word : Word(Words.full_size(route,left))}

def restore_pop(+route: Words.Route,+left: Nat,bit: Bool,+word: Word(Words.full_size(route,1n+left)),
  view: Maybe<&2,Word(1n+left)>,known: Restores(route,1n+left,word,view)) ->
  Restores(Words.Branch{bit,route},left,word,IntervalProof.pop(left,bit,view)):
  match bit view:
    case _ None{}: Unit{}
    case False{} Some{WCon{False{},_}}: known
    case False{} Some{WCon{True{},_}}: Unit{}
    case True{} Some{WCon{False{},_}}: Unit{}
    case True{} Some{WCon{True{},_}}: known

def restores(route: Words.Route,+left: Nat,+word: Word(Words.full_size(route,left))) ->
  Restores(route,left,word,IntervalProof.project(route,left,word)):
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      restore_pop(parent,left,bit,word,IntervalProof.project(parent,1n+left,word),restores(parent,1n+left,word))

def count_head(+route: Words.Route,+left: Nat,+offset: Nat,+bound: Word(8n),
  +word: Word(Words.full_size(route,8n+left)),view: Maybe<&2,Word(8n+left)>,
  +tail: +List<Word(8n+left)>,aligned: {offset == Aligned.bits(route,0n) : Nat},
  seen: {IntervalProof.projected_observes(8n+left,view,[]) == True{} : Bool},
  restored: Restores(route,8n+left,word,view)) ->
  {Nat.add(Codec.size(Aligned.after(Words.full_size(route,8n+left),offset,bound,word)),Mass.before(left,8n,bound,tail)) ==
    Mass.before(left,8n,bound,IntervalProof.cons_if(8n+left,view,tail)) : Nat}:
  match view:
    case None{}:
      Empty.absurd({Nat.add(Codec.size(Aligned.after(Words.full_size(route,8n+left),offset,bound,word)),Mass.before(left,8n,bound,tail)) ==
        Mass.before(left,8n,bound,tail) : Nat},A.false_true(seen))
    case Some{+suffix}:
      +n : Nat = 8n+left
      +full = Words.full_size(route,n)
      +whole = Words.fill(route,n,suffix)
      +actual = Aligned.after(full,offset,bound,word)
      +expected = Aligned.earlier(left,bound,suffix)
      +same = Equal.trans(Bool,actual,Aligned.after(full,offset,bound,whole),expected,
        Equal.cong(Word(full),Bool,value => Aligned.after(full,offset,bound,value),word,whole,
          Equal.sym(Word(full),whole,word,restored)),
        Aligned.codec_roof_range_route_aligned(route,left,offset,bound,suffix,aligned))
      Equal.cong(Bool,Nat,flag => Nat.add(Codec.size(flag),Mass.before(left,8n,bound,tail)),actual,expected,same)

def Laws.codec_roof_prefix_mass_transport(route,left,offset,bound,items,aligned,observed):
  match items:
    case Nil{}:
      +n : Nat = 8n+left
      Equal.cong(+List<Word(n)>,Nat,Mass.before(left,8n,bound),[],Words.follow(route,n,[]),
        Equal.sym(+List<Word(n)>,Words.follow(route,n,[]),[],IntervalProof.no_items(route,n)))
    case Con{+head,+tail}:
      (seen,rest) = observed
      +n : Nat = 8n+left
      +full = Words.full_size(route,n)
      +view = IntervalProof.project(route,n,head)
      +kept = Words.follow(route,n,tail)
      +one = Codec.size(Aligned.after(full,offset,bound,head))
      +start = Nat.add(one,Laws.count(full,offset,bound,tail))
      +after = Nat.add(one,Mass.before(left,8n,bound,kept))
      +joined = IntervalProof.cons_if(n,view,kept)
      +next = Words.follow(route,n,Con{head,tail})
      +known = Equal.trans(Bool,IntervalProof.projected_observes(n,view,[]),
        Prefix.observe(full,head,Interval.forward(route,[])),True{},
        Equal.sym(Bool,Prefix.observe(full,head,Interval.forward(route,[])),IntervalProof.projected_observes(n,view,[]),
          IntervalProof.same_observation(route,n,head,[])),seen)
      Equal.trans(Nat,start,after,Mass.before(left,8n,bound,next),
        Equal.cong(Nat,Nat,Nat.add(one),Laws.count(full,offset,bound,tail),Mass.before(left,8n,bound,kept),
          Laws.codec_roof_prefix_mass_transport(route,left,offset,bound,tail,aligned,rest)),
        Equal.trans(Nat,after,Mass.before(left,8n,bound,joined),Mass.before(left,8n,bound,next),
          count_head(route,left,offset,bound,head,view,kept,aligned,known,restores(route,n,head)),
          Equal.cong(+List<Word(n)>,Nat,Mass.before(left,8n,bound),joined,next,
            Equal.sym(+List<Word(n)>,next,joined,IntervalProof.follow_cons(route,n,head,tail)))))
