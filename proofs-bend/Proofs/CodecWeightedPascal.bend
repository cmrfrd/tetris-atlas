import Base
import ./Arithmetic.bend as A
import ./CodecBinomial.bend as Choice
import ./CodecBinomialLaws.bend as Binomial
import ./CodecFactorOrder.bend as Factor
import ./CodecFiniteSum.bend as SumProof
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecQuery.bend as Eq
import ./CodecRowWordList.bend as WordsProof
import ./CodecRowWordListLaws.bend as Words
import ./CodecWide.bend as Wide
import ./CodecWeightedPascalLaws.bend as Laws
import ../Tetris/Cells.bend as Cells

def pascal_head(~C: Data,~weight: C -> Nat -> Nat,+spare: Nat,+picked: Nat,+filled: Nat,+context: C) ->
  {Laws.grouped(~C,~weight,1n+spare,1n+picked,filled,context) ==
    Nat.add(Laws.grouped(~C,~weight,1n+spare,picked,filled,context),
      Laws.grouped(~C,~weight,spare,1n+picked,filled,context)) : Nat}:
  match spare:
    case 0n:
      +w = weight(context,filled)
      +left = Nat.mul(w,Binomial.choices(picked,1n))
      +right = Nat.mul(w,1n)
      +rest = Nat.mul(weight(context,1n+filled),1n)
      +head = Nat.mul(w,Nat.add(Binomial.choices(picked,1n),1n))
      Equal.trans(Nat,Nat.add(head,rest),Nat.add(Nat.add(left,right),rest),Nat.add(Nat.add(left,rest),right),
        Equal.cong(Nat,Nat,x => Nat.add(x,rest),head,Nat.add(left,right),
          Wide.mul_right_sum(w,Binomial.choices(picked,1n),1n)),
        Equal.trans(Nat,Nat.add(Nat.add(left,right),rest),Nat.add(left,Nat.add(right,rest)),Nat.add(Nat.add(left,rest),right),
          A.add_assoc(left,right,rest),
          Equal.trans(Nat,Nat.add(left,Nat.add(right,rest)),Nat.add(left,Nat.add(rest,right)),Nat.add(Nat.add(left,rest),right),
            Equal.cong(Nat,Nat,Nat.add(left),Nat.add(right,rest),Nat.add(rest,right),A.add_comm(right,rest)),
            Equal.sym(Nat,Nat.add(Nat.add(left,rest),right),Nat.add(left,Nat.add(rest,right)),A.add_assoc(left,rest,right)))))
    case 1n++k:
      +w = weight(context,filled)
      +a = Binomial.choices(picked,2n+k)
      +b = Binomial.choices(1n+picked,1n+k)
      +left = Nat.mul(w,a)
      +right = Nat.mul(w,b)
      +x = Laws.grouped(~C,~weight,1n+k,1n+picked,1n+filled,context)
      +y = Laws.grouped(~C,~weight,k,2n+picked,1n+filled,context)
      +front = Nat.mul(w,Nat.add(a,b))
      +tail = Laws.grouped(~C,~weight,1n+k,2n+picked,1n+filled,context)
      +combined = Nat.add(Nat.add(left,right),Nat.add(x,y))
      Equal.trans(Nat,Nat.add(front,tail),combined,Nat.add(Nat.add(left,x),Nat.add(right,y)),
        Eq.sum_exact(front,tail,Nat.add(left,right),Nat.add(x,y),
          Wide.mul_right_sum(w,a,b),pascal_head(~C,~weight,k,1n+picked,1n+filled,context)),
        A.regroup(left,right,x,y))

def expand(~C: Data,~weight: C -> Nat -> Nat,+free: Nat,+filled: Nat,+context: C) ->
  {Laws.grouped(~C,~weight,1n+free,0n,filled,context) ==
    Nat.add(Laws.grouped(~C,~weight,free,0n,filled,context),Laws.grouped(~C,~weight,free,0n,1n+filled,context)) : Nat}:
  match free:
    case 0n: {==}
    case 1n++k:
      +a = Nat.mul(weight(context,filled),1n)
      +left = Laws.grouped(~C,~weight,k,1n,1n+filled,context)
      +right = Laws.grouped(~C,~weight,1n+k,0n,1n+filled,context)
      +tail = Laws.grouped(~C,~weight,1n+k,1n,1n+filled,context)
      Equal.trans(Nat,Nat.add(a,tail),Nat.add(a,Nat.add(right,left)),Nat.add(Nat.add(a,left),right),
        Equal.cong(Nat,Nat,Nat.add(a),tail,Nat.add(right,left),pascal_head(~C,~weight,k,0n,1n+filled,context)),
        Equal.trans(Nat,Nat.add(a,Nat.add(right,left)),Nat.add(a,Nat.add(left,right)),Nat.add(Nat.add(a,left),right),
          Equal.cong(Nat,Nat,Nat.add(a),Nat.add(right,left),Nat.add(left,right),A.add_comm(right,left)),
          Equal.sym(Nat,Nat.add(Nat.add(a,left),right),Nat.add(a,Nat.add(left,right)),A.add_assoc(a,left,right))))

def Laws.codec_weighted_pascal_binary(C,weight,free,filled,context):
  match free:
    case 0n: Factor.mul_one(weight(context,filled))
    case 1n++k:
      +a = Laws.grouped(~C,~weight,k,0n,filled,context)
      +b = Laws.grouped(~C,~weight,k,0n,1n+filled,context)
      Equal.trans(Nat,Laws.grouped(~C,~weight,1n+k,0n,filled,context),Nat.add(a,b),Laws.binary(~C,~weight,1n+k,filled,context),
        expand(~C,~weight,k,filled,context),
        Eq.sum_exact(a,b,Laws.binary(~C,~weight,k,filled,context),Laws.binary(~C,~weight,k,1n+filled,context),
          Laws.codec_weighted_pascal_binary(~C,~weight,k,filled,context),Laws.codec_weighted_pascal_binary(~C,~weight,k,1n+filled,context)))

def next_filled(bit: Bool, +filled: Nat) -> Nat:
  match bit:
    case False{}: filled
    case True{}: 1n+filled

def score_head(~C: Data,~weight: C -> Nat -> Nat,+width: Nat,+filled: Nat,+context: C,+bits: Words.Bits(),bit: Bool) ->
  {Laws.score(~C,~weight,Laws.Position{1n+width,filled,context},Con{bit,bits}) ==
    Laws.score(~C,~weight,Laws.Position{width,next_filled(bit,filled),context},bits) : Nat}:
  match bit:
    case False{}: {==}
    case True{}:
      +count = Cells.count(width,Words.read(width,bits))
      Equal.cong(Nat,Nat,weight(context),1n+Nat.add(count,filled),Nat.add(count,1n+filled),
        Equal.sym(Nat,Nat.add(count,1n+filled),1n+Nat.add(count,filled),A.add_succ(count,filled)))

def prefix_sum(~C: Data,~weight: C -> Nat -> Nat,+width: Nat,+filled: Nat,+context: C,+bit: Bool,rows: +List<Words.Bits()>) ->
  {Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.tag(bit,rows),Laws.Position{1n+width,filled,context}) ==
    Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),rows,Laws.Position{width,next_filled(bit,filled),context}) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +a : Laws.Position<C> = Laws.Position{1n+width,filled,context}
      +b : Laws.Position<C> = Laws.Position{width,next_filled(bit,filled),context}
      Eq.sum_exact(Laws.score(~C,~weight,a,Con{bit,head}),
        Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.tag(bit,tail),a),
        Laws.score(~C,~weight,b,head),Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),tail,b),
        score_head(~C,~weight,width,filled,context,head,bit),prefix_sum(~C,~weight,width,filled,context,bit,tail))

def binary_words(~C: Data,~weight: C -> Nat -> Nat,+free: Nat,+filled: Nat,+context: C) ->
  {Laws.binary(~C,~weight,free,filled,context) ==
    Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.words(free),Laws.Position{free,filled,context}) : Nat}:
  match free:
    case 0n:
      +mass = weight(context,filled)
      Equal.sym(Nat,Nat.add(mass,0n),mass,A.add_zero(mass))
    case 1n++k:
      +rows = Words.words(k)
      +pos : Laws.Position<C> = Laws.Position{1n+k,filled,context}
      +zero : Laws.Position<C> = Laws.Position{k,filled,context}
      +one : Laws.Position<C> = Laws.Position{k,1n+filled,context}
      +before = Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),rows,zero)
      +after = Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),rows,one)
      +no = Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.tag(False{},rows),pos)
      +yes = Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.tag(True{},rows),pos)
      +words = Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.words(1n+k),pos)
      Equal.trans(Nat,Laws.binary(~C,~weight,1n+k,filled,context),Nat.add(before,after),words,
        Eq.sum_exact(Laws.binary(~C,~weight,k,filled,context),Laws.binary(~C,~weight,k,1n+filled,context),before,after,
          binary_words(~C,~weight,k,filled,context),binary_words(~C,~weight,k,1n+filled,context)),
        Equal.sym(Nat,words,Nat.add(before,after),
          Equal.trans(Nat,words,Nat.add(no,yes),Nat.add(before,after),
            Sum.codec_finite_sum_append(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),
              Words.tag(False{},rows),Words.tag(True{},rows),pos),
            Eq.sum_exact(no,yes,before,after,prefix_sum(~C,~weight,k,filled,context,False{},rows),
              prefix_sum(~C,~weight,k,filled,context,True{},rows)))))

def Laws.codec_weighted_pascal_words(C,weight,free,filled,context):
  Equal.trans(Nat,Laws.grouped(~C,~weight,free,0n,filled,context),Laws.binary(~C,~weight,free,filled,context),
    Sum.sum(~Words.Bits(),~Laws.Position<C>,~Laws.score(~C,~weight),Words.words(free),Laws.Position{free,filled,context}),
    Laws.codec_weighted_pascal_binary(~C,~weight,free,filled,context),binary_words(~C,~weight,free,filled,context))
