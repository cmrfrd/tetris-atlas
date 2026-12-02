import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofColumnRank.bend as RankProof
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofPrefixMassLaws.bend as Laws
import ./CodecWordPopulation.bend as PopulationProof
import ./CodecWordPopulationLaws.bend as Words

def Laws.codec_roof_prefix_mass_zero(left,width,bound,items):
  match items:
    case Nil{}: {==}
    case Con{WCon{False{},+word},+tail}:
      +head = Laws.admitted(left,width,bound,word)
      +before = Laws.before(left,1n+width,WCon{False{},bound},tail)
      +passed = Laws.before(left,width,bound,Words.drop_head(Nat.add(width,left),False{},tail))
      Equal.cong(Nat,Nat,Nat.add(head),before,passed,Laws.codec_roof_prefix_mass_zero(left,width,bound,tail))
    case Con{WCon{True{},_},tail}: Laws.codec_roof_prefix_mass_zero(left,width,bound,tail)

def Laws.codec_roof_prefix_mass_one(left,width,bound,items):
  match items:
    case Nil{}: {==}
    case Con{WCon{False{},_},+tail}:
      +n = Nat.add(width,left)
      +before = Laws.before(left,1n+width,WCon{True{},bound},tail)
      +zero = List.length(&2,Word(n),Words.drop_head(n,False{},tail))
      +one = Laws.before(left,width,bound,Words.drop_head(n,True{},tail))
      Equal.cong(Nat,Nat,n => 1n+n,before,Nat.add(zero,one),Laws.codec_roof_prefix_mass_one(left,width,bound,tail))
    case Con{WCon{True{},+word},+tail}:
      +n = Nat.add(width,left)
      +head = Laws.admitted(left,width,bound,word)
      +before = Laws.before(left,1n+width,WCon{True{},bound},tail)
      +zero = List.length(&2,Word(n),Words.drop_head(n,False{},tail))
      +one = Laws.before(left,width,bound,Words.drop_head(n,True{},tail))
      Equal.trans(Nat,Nat.add(head,before),Nat.add(head,Nat.add(zero,one)),Nat.add(zero,Nat.add(head,one)),
        Equal.cong(Nat,Nat,Nat.add(head),before,Nat.add(zero,one),Laws.codec_roof_prefix_mass_one(left,width,bound,tail)),
        A.add_swap(head,zero,one))

def none(+left: Nat,items: +List<Word(left)>) -> {Laws.before(left,0n,WNil{},items) == 0n : Nat}:
  match items:
    case Nil{}: {==}
    case Con{_,tail}: none(left,tail)

def Laws.codec_roof_prefix_mass_exact(D,total,rule,boards,known,left,width,route,context,bound,fits):
  match width bound:
    case 0n WNil{}: none(left,Words.follow(route,left,boards(Words.full_size(route,left),context)))
    case 1n++k WCon{False{},+limit}:
      +n = Nat.add(k,left)
      +items = Words.follow(route,1n+n,boards(Words.full_size(route,1n+n),context))
      +zero : Words.Route = Words.Branch{False{},route}
      Equal.trans(Nat,Laws.before(left,1n+k,WCon{False{},limit},items),
        Laws.before(left,k,limit,Words.drop_head(n,False{},items)),
        Rank.before(~D,~rule,left,k,context,Words.seen(zero),limit),
        Laws.codec_roof_prefix_mass_zero(left,k,limit,items),
        Laws.codec_roof_prefix_mass_exact(~D,~total,~rule,~boards,~known,left,k,zero,context,limit,fits))
    case 1n++k WCon{True{},+limit}:
      +n = Nat.add(k,left)
      +items = Words.follow(route,1n+n,boards(Words.full_size(route,1n+n),context))
      +zero : Words.Route = Words.Branch{False{},route}
      +one : Words.Route = Words.Branch{True{},route}
      +length = List.length(&2,Word(n),Words.drop_head(n,False{},items))
      +lexical = Laws.before(left,k,limit,Words.drop_head(n,True{},items))
      +count = Codec.count(n,Codec.build(~D,~rule,n,context,Words.seen(zero)))
      +rank = Rank.before(~D,~rule,left,k,context,Words.seen(one),limit)
      %Equal.sym(Nat,Rank.before(~D,~rule,left,1n+k,context,Words.seen(route),WCon{True{},limit}),Nat.add(count,rank),
          RankProof.skipped_step(~D,~rule,left,k,context,Words.seen(route),limit)) :
        {Laws.before(left,1n+k,WCon{True{},limit},items) == _ : Nat}
      Equal.trans(Nat,Laws.before(left,1n+k,WCon{True{},limit},items),Nat.add(length,lexical),Nat.add(count,rank),
        Laws.codec_roof_prefix_mass_one(left,k,limit,items),
        Equal.trans(Nat,Nat.add(length,lexical),Nat.add(count,lexical),Nat.add(count,rank),
          Equal.cong(Nat,Nat,number => Nat.add(number,lexical),length,count,
            Words.codec_word_population_count(~D,~total,~rule,~boards,~known,n,zero,context,fits)),
          Equal.cong(Nat,Nat,Nat.add(count),lexical,rank,
            Laws.codec_roof_prefix_mass_exact(~D,~total,~rule,~boards,~known,left,k,one,context,limit,fits))))
