import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBinGate.bend as GateProof
import ./CodecRoofBinGateLaws.bend as Gate
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofLayoutWeightLaws.bend as Layouts
import ./CodecRoofPairLabels.bend as LabelProof
import ./CodecRoofPairLabelsLaws.bend as Labels
import ./CodecRoofPairMembershipLaws.bend as Laws
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofUpperMembershipLaws.bend as Upper
import ./CodecRoofUpperOptions.bend as NatProof
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ./Equality.bend as Eq
import ./ParityResidue.bend as Residue

def same_bit(+a: Bool,+b: Bool,proof: {Bool.not(Bool.xor(a,b)) == True{} : Bool}) -> {a == b : Bool}:
  match a b:
    case False{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: Empty.absurd({False{} == True{} : Bool},A.false_true(proof))
    case True{} False{}: Empty.absurd({True{} == False{} : Bool},A.false_true(proof))

def label_lower(+area: Nat,+cap: Nat,+modulus: Nat,+wanted: Nat,+odd: Bool,+h: Nat,+bit: Bool,+pop: Maybe<&2,Nat>,
  +match_key: {Bool.and(Nat.is_eq(wanted,h),Bool.not(Bool.xor(bit,odd))) == True{} : Bool}) ->
  {Pairs.lower_hit(area,h,Terms.parity(bit),cap,modulus,pop) == Pairs.lower_hit(area,wanted,Terms.parity(odd),cap,modulus,pop) : Nat}:
  +holes = Nat.is_eq(wanted,h)
  +parity = Bool.not(Bool.xor(bit,odd))
  +same_h = NatProof.nat_equal(wanted,h,Eq.and_left(holes,parity,match_key))
  +same_p = same_bit(bit,odd,Eq.and_right(holes,parity,match_key))
  +from = Pairs.lower_hit(area,h,Terms.parity(bit),cap,modulus,pop)
  +mid = Pairs.lower_hit(area,wanted,Terms.parity(bit),cap,modulus,pop)
  +out = Pairs.lower_hit(area,wanted,Terms.parity(odd),cap,modulus,pop)
  Equal.trans(Nat,from,mid,out,
    Equal.cong(Nat,Nat,n => Pairs.lower_hit(area,n,Terms.parity(bit),cap,modulus,pop),h,wanted,Equal.sym(Nat,wanted,h,same_h)),
    Equal.cong(Bool,Nat,b => Pairs.lower_hit(area,wanted,Terms.parity(b),cap,modulus,pop),bit,odd,same_p))

def move_gate(ok: Bool,key: Bool,+raw: Nat,+want: Nat,hit: {key == True{} : Bool} -> {raw == want : Nat}) ->
  {Nat.mul(Bool.pick(Nat,Bool.and(ok,key),1n,0n),raw) ==
    Bool.pick(Nat,key,Nat.mul(Board.size(ok),want),0n) : Nat}:
  match ok key:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: Equal.cong(Nat,Nat,n => Nat.mul(1n,n),raw,want,hit({==}))

def count_at(+prefix: +List<Bool>,+top: Words.Layout(),+bins: Assembly.Bins,+area: Nat,+cap: Nat,+modulus: Nat,
  +h: Nat,+bit: Bool,measure: Options.Metrics,target: Sweep.Target,+roof: Bool,
  lower: Pairs.LabelOccurrences(prefix,top,target,bins,area,cap,modulus,h,bit),
  upper: {Upper.copies(top,Layouts.layouts(prefix,cap,h,bit)) ==
    Gate.accepted(Physical.bin(cap,h,bit,Frontier.compile()),measure,Gate.rows(top),roof) : Nat}) ->
  {Pairs.copies(Laws.pair(target,top),Labels.at(Labels.PairScan{prefix,bins,area,cap,modulus},h,bit)) ==
    Labels.pick(h,bit,Labels.LabelWeight{Laws.holes(measure),Laws.parity(measure),
      Nat.mul(Board.size(Laws.upper_pass(cap,Laws.holes(measure),Gate.rows(top),roof)),
        Pairs.lower_hit(area,Laws.holes(measure),Terms.parity(Laws.parity(measure)),cap,modulus,Laws.population(target)))}) : Nat}:
  match measure target:
    case Options.Metrics{+wanted,+cells} Sweep.Target{+layout,+pop}:
      +valid = Laws.upper_pass(cap,wanted,Gate.rows(top),roof)
      +odd = Residue.bit(cells)
      +same = Bool.and(Nat.is_eq(wanted,h),Bool.not(Bool.xor(bit,odd)))
      +found = Upper.copies(top,Layouts.layouts(prefix,cap,h,bit))
      +classified = Bin.indicator(valid,Nat.is_eq(wanted,h),bit,odd)
      +l = Pairs.lower_hit(area,h,Terms.parity(bit),cap,modulus,pop)
      +r = Pairs.lower_hit(area,wanted,Terms.parity(odd),cap,modulus,pop)
      +target_pair : Pairs.BandPair = Pairs.BandPair{layout,top}
      +before = Pairs.copies(target_pair,Pairs.label(prefix,bins,area,cap,modulus,h,bit))
      Equal.trans(Nat,before,Nat.mul(found,l),Bool.pick(Nat,same,Nat.mul(Board.size(valid),r),0n),lower,
        Equal.trans(Nat,Nat.mul(found,l),Nat.mul(classified,l),Bool.pick(Nat,same,Nat.mul(Board.size(valid),r),0n),
          Equal.cong(Nat,Nat,n => Nat.mul(n,l),found,classified,upper),
          move_gate(valid,same,l,r,hit => label_lower(area,cap,modulus,wanted,odd,h,bit,pop,hit))))

def known_upper(+prefix: +List<Bool>,+top: Words.Layout(),+cap: Nat,+holes: Nat,+odd: Bool,
  +within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  {Upper.copies(top,Layouts.layouts(prefix,cap,holes,odd)) ==
    Gate.accepted(Physical.bin(cap,holes,odd,Frontier.compile()),Laws.metrics(top),Gate.rows(top),Laws.geometry(prefix,top)) : Nat}:
  +top_h = Terms.max_holes(cap)
  Gate.codec_roof_upper_bin_physical_gates(prefix,cap,holes,odd,Frontier.compile(),top,
    A.le_trans(holes,top_h,70n,within,A.min_le_l(70n,cap)),
    A.le_trans(holes,top_h,cap,within,A.min_le_r(70n,cap)))

def labels(+prefix: +List<Bool>,+top: Words.Layout(),+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+words: Sweep.Rows(rows,fixed),+cap: Nat,
  +holes: Nat,+odd: Bool,within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  {Pairs.copies(Laws.pair(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words),top),
    Labels.at(Labels.PairScan{prefix,Assembly.assemble(rows,width,1n+Join.area(rows,width),fixed,Assembly.Seed{}),Join.area(rows,width),cap,Join.modulus(width)},holes,odd)) ==
    Labels.pick(holes,odd,Labels.LabelWeight{Laws.holes(Laws.metrics(top)),Laws.parity(Laws.metrics(top)),
      Nat.mul(Board.size(Laws.upper_pass(cap,Laws.holes(Laws.metrics(top)),Gate.rows(top),Laws.geometry(prefix,top))),
        Pairs.lower_hit(Join.area(rows,width),Laws.holes(Laws.metrics(top)),Terms.parity(Laws.parity(Laws.metrics(top))),cap,Join.modulus(width),
          Laws.population(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words))))}) : Nat}:
  +area = Join.area(rows,width)
  +bins = Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})
  count_at(prefix,top,bins,area,cap,Join.modulus(width),holes,odd,Laws.metrics(top),Sweep.inspected(rows,1n+area,width,fixed,words),
    Laws.geometry(prefix,top),Pairs.codec_roof_labeled_pair_occurrences(prefix,top,rows,width,fixed,words,holes,odd,cap),
    known_upper(prefix,top,cap,holes,odd,within))

def observations(+prefix: +List<Bool>,+top: Words.Layout(),+rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+words: Sweep.Rows(rows,fixed),+cap: Nat,
  count: Nat,+first: Nat,+range: {Nat.is_le(Nat.add(count,first),1n+Terms.max_holes(cap)) == True{} : Bool}) ->
  Labels.Exact(Labels.PairScan{prefix,Assembly.assemble(rows,width,1n+Join.area(rows,width),fixed,Assembly.Seed{}),Join.area(rows,width),cap,Join.modulus(width)},
    Laws.pair(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words),top),
    Labels.LabelWeight{Laws.holes(Laws.metrics(top)),Laws.parity(Laws.metrics(top)),
      Nat.mul(Board.size(Laws.upper_pass(cap,Laws.holes(Laws.metrics(top)),Gate.rows(top),Laws.geometry(prefix,top))),
        Pairs.lower_hit(Join.area(rows,width),Laws.holes(Laws.metrics(top)),Terms.parity(Laws.parity(Laws.metrics(top))),cap,Join.modulus(width),
          Laws.population(Sweep.inspected(rows,1n+Join.area(rows,width),width,fixed,words))))},count,first):
  match count:
    case 0n: Unit{}
    case 1n++k:
      +maximum = Terms.max_holes(cap)
      +inside = A.le_trans(first,Nat.add(k,first),maximum,A.add_right(0n,k,first,A.zero_le(k)),range)
      +next = A.le_left(1n+Nat.add(k,first),Nat.add(k,1n+first),1n+maximum,
        Equal.sym(Nat,Nat.add(k,1n+first),1n+Nat.add(k,first),A.add_succ(k,first)),range)
      (labels(prefix,top,rows,width,fixed,words,cap,first,False{},inside),
        (labels(prefix,top,rows,width,fixed,words,cap,first,True{},inside),
          observations(prefix,top,rows,width,fixed,words,cap,k,1n+first,next)))

def lower_number(+area: Nat,+cap: Nat,+modulus: Nat,+holes: Nat,odd: Bool,population: Maybe<&2,Nat>) ->
  {Pairs.lower_hit(area,holes,Terms.parity(odd),cap,modulus,population) ==
    Board.size(Laws.lower_pass(area,cap,modulus,holes,odd,population)) : Nat}:
  match population:
    case None{}: {==}
    case Some{_}: {==}

def indicator(bounded: Bool,upper: Bool,lower: Bool) ->
  {Bool.pick(Nat,bounded,Nat.mul(Board.size(upper),Board.size(lower)),0n) ==
    Board.size(Bool.and(bounded,Bool.and(upper,lower))) : Nat}:
  match bounded upper lower:
    case False{} _ _: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def count_gate(+area: Nat,+cap: Nat,+modulus: Nat,+h: Nat,+parity: Bool,+upper: Bool,+pop: Maybe<&2,Nat>) ->
  {Bool.pick(Nat,Nat.is_le(h,Terms.max_holes(cap)),Nat.mul(Board.size(upper),Pairs.lower_hit(area,h,Terms.parity(parity),cap,modulus,pop)),0n) ==
    Board.size(Bool.and(Nat.is_le(h,Terms.max_holes(cap)),Bool.and(upper,Laws.lower_pass(area,cap,modulus,h,parity,pop)))) : Nat}:
  +scope = Nat.is_le(h,Terms.max_holes(cap))
  +low = Laws.lower_pass(area,cap,modulus,h,parity,pop)
  +raw = Pairs.lower_hit(area,h,Terms.parity(parity),cap,modulus,pop)
  +a = Bool.pick(Nat,scope,Nat.mul(Board.size(upper),raw),0n)
  +b = Bool.pick(Nat,scope,Nat.mul(Board.size(upper),Board.size(low)),0n)
  Equal.trans(Nat,a,b,Board.size(Bool.and(scope,Bool.and(upper,low))),
    Equal.cong(Nat,Nat,n => Bool.pick(Nat,scope,Nat.mul(Board.size(upper),n),0n),raw,Board.size(low),lower_number(area,cap,modulus,h,parity,pop)),
    indicator(scope,upper,low))

def Laws.codec_roof_physical_pair_occurrences(prefix,top,rows,width,fixed,words,cap):
  +area = Join.area(rows,width)
  +modulus = Join.modulus(width)
  +m = Laws.metrics(top)
  +h = Laws.holes(m)
  +parity = Laws.parity(m)
  +target = Sweep.inspected(rows,1n+area,width,fixed,words)
  +bins = Assembly.assemble(rows,width,1n+area,fixed,Assembly.Seed{})
  +scan : Labels.PairScan = Labels.PairScan{prefix,bins,area,cap,modulus}
  +roof = Laws.geometry(prefix,top)
  +upper = Laws.upper_pass(cap,h,Gate.rows(top),roof)
  +pop = Laws.population(target)
  +amount = Nat.mul(Board.size(upper),Pairs.lower_hit(area,h,Terms.parity(parity),cap,modulus,pop))
  +ours = Laws.pair(target,top)
  +bound : Nat = 1n+Terms.max_holes(cap)
  +range = A.le_left(bound,Nat.add(bound,0n),bound,Equal.sym(Nat,Nat.add(bound,0n),bound,A.add_zero(bound)),A.le_refl(bound))
  Equal.trans(Nat,Pairs.copies(ours,Pairs.all_pairs(prefix,rows,width,cap,fixed)),Bool.pick(Nat,Nat.is_le(h,Terms.max_holes(cap)),amount,0n),
    Laws.expected(area,cap,modulus,top,target,roof),
    Labels.codec_roof_reserved_pair_occurrences(scan,ours,h,parity,amount,observations(prefix,top,rows,width,fixed,words,cap,bound,0n,range)),
    count_gate(area,cap,modulus,h,parity,upper,pop))
