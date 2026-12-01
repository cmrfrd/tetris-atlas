import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecRoofMerge.bend as GeometryProof
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofWeighted.bend as WeightProof
import ./CodecRoofWeightedLaws.bend as Weight
import ./CodecRoofLabelScore.bend as LayerProof
import ./CodecRoofLabelScoreLaws.bend as Layer
import ./CodecRoofChoiceMass.bend as ChoiceProof
import ./CodecRoofChoiceMassLaws.bend as Choice
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofStageScoreLaws.bend as Laws

def open_byte(~C: Data,~mass: Digits.Number -> Nat,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,
  +source: Choice.Source<C>,+column: U32,+byte: Upper.Byte,+bins: +List<Weights.Bin>) ->
  {Choice.shifted(~C,~Layer.measure(~C,~mass,~score),~project,Choice.View{source,bins},column,byte) ==
    Weight.weight(~Unit,~(_ => mass),~(_ => h => o => Laws.open_score(~C,~score,~project,column,byte,source,h,o)),Unit{},bins) : Nat}:
  match source byte:
    case Choice.Source{+context,+cap,+cursor,_} Upper.Byte{_,+cost,+cells}:
      +flip = Nat.is_eq(Nat.mod(cells,2n),1n)
      +actual = Choice.shifted(~C,~Layer.measure(~C,~mass,~score),~project,Choice.View{source,bins},column,byte)
      +prior = Layer.pullback(~C,~mass,~score,~project,context,cap,cursor,column,byte,bins)
      +source_weight = Weight.weight(~Unit,~(_ => mass),~(_ => h => o => Laws.open_score(~C,~score,~project,column,byte,source,h,o)),Unit{},bins)
      Equal.trans(Nat,actual,prior,source_weight,
        Layer.codec_roof_byte_weight_pullback(~C,~mass,~score,~project,context,cap,cursor,column,byte,bins),
        Equal.sym(Nat,source_weight,prior,Weight.codec_roof_weight_context(~Unit,~Layer.AtKey<C>,
          ~(_ => Laws.destination(~C,~project,column,byte,source)),~(_ => mass),
          ~Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,flip,cap),Unit{},bins)))

def gated_byte(~C: Data,~mass: Digits.Number -> Nat,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,
  blocked: Bool,+source: Choice.Source<C>,+column: U32,+byte: Upper.Byte,+bins: +List<Weights.Bin>) ->
  {Bool.pick(Nat,blocked,0n,Choice.shifted(~C,~Layer.measure(~C,~mass,~score),~project,Choice.View{source,bins},column,byte)) ==
    Weight.weight(~Unit,~(_ => mass),~(_ => h => o => Laws.gate(~C,~score,~project,blocked,column,byte,source,h,o)),Unit{},bins) : Nat}:
  match blocked:
    case False{}: open_byte(~C,~mass,~score,~project,source,column,byte,bins)
    case True{}:
      +observed = Weight.weight(~Unit,~(_ => mass),~(_ => _ => _ => 0n),Unit{},bins)
      Equal.sym(Nat,observed,0n,Weight.codec_roof_zero_score(~Unit,~(_ => mass),Unit{},bins))

def original_amount(~C: Data,~mass: Digits.Number -> Nat,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +source: Choice.Source<C>,+bins: +List<Weights.Bin>,raw: +List<Upper.Byte>) -> Nat:
  G.original(~Choice.View<C>,~represent,~Choice.guarded(~C,~Layer.measure(~C,~mass,~score),~project),Choice.View{source,bins},raw)

def original_folds(~D: Data,~column: Upper.Byte -> U32,
  ~observed: @+context: D -> @+at: U32 -> @+byte: Upper.Byte -> Nat,
  ~mass: Digits.Number -> Nat,
  ~score: @+unit: Unit -> @+byte: Upper.Byte -> @+holes: Nat -> @+odd: Bool -> Nat,
  ~context: @+bins: +List<Weights.Bin> -> D,
  ~agree: @+bins: +List<Weights.Bin> -> @+byte: Upper.Byte -> {observed(context(bins),column(byte),byte) ==
    Weight.weight(~Unit,~(_ => mass),~(u => h => o => score(u,byte,h,o)),Unit{},bins) : Nat},
  +bins: +List<Weights.Bin>,raw: +List<Upper.Byte>) ->
  {G.original(~D,~column,~observed,context(bins),raw) ==
    Weight.score_totals(~Unit,~Upper.Byte,~(_ => mass),~score,raw,Unit{},bins) : Nat}:
  match raw:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +one = observed(context(bins),column(head),head)
      +more = G.original(~D,~column,~observed,context(bins),tail)
      +first = Weight.weight(~Unit,~(_ => mass),~(u => h => o => score(u,head,h,o)),Unit{},bins)
      +rest = Weight.score_totals(~Unit,~Upper.Byte,~(_ => mass),~score,tail,Unit{},bins)
      Equal.trans(Nat,Nat.add(one,more),Nat.add(first,more),Nat.add(first,rest),
        Equal.cong(Nat,Nat,n => Nat.add(n,more),one,first,agree(bins,head)),
        Equal.cong(Nat,Nat,n => Nat.add(first,n),more,rest,original_folds(~D,~column,~observed,~mass,~score,~context,~agree,bins,tail)))

def original_score(~C: Data,~mass: Digits.Number -> Nat,~score: Layer.Score(~C),~project: Upper.Cursor -> Merge.Key,~represent: Upper.Byte -> U32,
  +source: Choice.Source<C>,+raw: +List<Upper.Byte>,+bins: +List<Weights.Bin>) ->
  {original_amount(~C,~mass,~score,~project,~represent,source,bins,raw) ==
    Weight.score_totals(~Unit,~Upper.Byte,~(_ => mass),~Laws.fixed_byte(~C,~score,~project,~represent,source),raw,Unit{},bins) : Nat}:
  original_folds(~Choice.View<C>,~represent,~Choice.guarded(~C,~Layer.measure(~C,~mass,~score),~project),~mass,
    ~Laws.fixed_byte(~C,~score,~project,~represent,source),~(bs => Choice.View{source,bs}),
    ~(bs => byte => gated_byte(~C,~mass,~score,~project,Choice.blocked(~C,source,represent(byte)),source,represent(byte),byte,bs)),
    bins,raw)

def Laws.codec_roof_grouped_source_score(C,mass,score,project,represent,source,raw,bins):
  +grouped = Choice.grouped(~C,~Layer.measure(~C,~mass,~score),~project,Choice.View{source,bins},Groups.choices(~represent,raw))
  +original = original_amount(~C,~mass,~score,~project,~represent,source,bins,raw)
  +weighted = Laws.weighted_source(~C,~mass,~score,~project,~represent,source,raw,bins)
  +sum = Weight.score_totals(~Unit,~Upper.Byte,~(_ => mass),~Laws.fixed_byte(~C,~score,~project,~represent,source),raw,Unit{},bins)
  Equal.trans(Nat,grouped,original,weighted,
    Choice.codec_roof_group_amount_from_bytes(~C,~Layer.measure(~C,~mass,~score),~project,~represent,Choice.View{source,bins},raw),
    Equal.trans(Nat,original,sum,weighted,original_score(~C,~mass,~score,~project,~represent,source,raw,bins),
      Equal.sym(Nat,weighted,sum,
        Weight.codec_roof_sum_scores(~Unit,~Upper.Byte,~(_ => mass),~Laws.fixed_byte(~C,~score,~project,~represent,source),raw,Unit{},bins))))

def equal_prior(~C: Data,~score: Layer.Score(~C),+context: C,+cap: Nat,+cost: Nat,+holes: Nat,+odd: Bool,
  +first: Merge.Key,+second: Merge.Key,+flip: Bool,+other: Bool,
  keys: {first == second : Merge.Key},parity: {flip == other : Bool}) ->
  {Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,flip,cap,Layer.AtKey{context,first},holes,odd) ==
    Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,other,cap,Layer.AtKey{context,second},holes,odd) : Nat}:
  +before = Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,flip,cap,Layer.AtKey{context,first},holes,odd)
  +after_flip = Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,other,cap,Layer.AtKey{context,first},holes,odd)
  +after_key = Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,other,cap,Layer.AtKey{context,second},holes,odd)
  Equal.trans(Nat,before,after_flip,after_key,
    Equal.cong(Bool,Nat,bit => Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,bit,cap,Layer.AtKey{context,first},holes,odd),
      flip,other,parity),
    Equal.cong(Merge.Key,Nat,key => Weight.prior_score(~Layer.AtKey<C>,~Layer.at_key(~C,~score),cost,other,cap,Layer.AtKey{context,key},holes,odd),
      first,second,keys))

def same_charge(~C: Data,~score: Layer.Score(~C),
  blocked: Bool,+source: Choice.Source<C>,+column: U32,+a: U32,+b: U32,+cost: Nat,+cells: Nat,+other: Nat,+holes: Nat,+odd: Bool,
  ceiling: {Cells.cell(U32.shln(a,12n),19n) == Cells.cell(U32.shln(b,12n),19n) : Bool},
  parity: {Nat.is_eq(Nat.mod(cells,2n),1n) == Nat.is_eq(Nat.mod(other,2n),1n) : Bool}) ->
  {Laws.gate(~C,~score,~Merge.relaxed_key,blocked,column,Upper.Byte{a,cost,cells},source,holes,odd) ==
    Laws.gate(~C,~score,~Merge.relaxed_key,blocked,column,Upper.Byte{b,cost,other},source,holes,odd) : Nat}:
  match blocked source:
    case True{} _: {==}
    case False{} Choice.Source{context,cap,+cursor,_}:
      +left : Upper.Byte = Upper.Byte{a,cost,cells}
      +right : Upper.Byte = Upper.Byte{b,cost,other}
      equal_prior(~C,~score,context,cap,cost,holes,odd,
        Merge.relaxed_key(Upper.with_column(cursor,column,left)),Merge.relaxed_key(Upper.with_column(cursor,column,right)),
        Nat.is_eq(Nat.mod(cells,2n),1n),Nat.is_eq(Nat.mod(other,2n),1n),
        Geometry.codec_roof_relaxed_same_ceiling_step(cursor,column,left,right,ceiling),parity)

def Laws.codec_roof_relaxed_charge_score(C,score,source,column,a,b,cost,cells,other,holes,odd,ceiling,parity):
  same_charge(~C,~score,Choice.blocked(~C,source,column),source,column,a,b,cost,cells,other,holes,odd,ceiling,parity)
