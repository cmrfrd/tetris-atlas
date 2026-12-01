import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Query
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyMembersLaws.bend as LowerEq
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofGridPopulationLaws.bend as Laws
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofPairCarrierLaws.bend as Carrier
import ./CodecRoofPairMembership.bend as MemberProof
import ./CodecRoofPairMembershipLaws.bend as Membership
import ./CodecRoofProjectedPair.bend as ProjectProof
import ./CodecRoofProjectedPairLaws.bend as Project
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperMembershipLaws.bend as UpperEq
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ./Equality.bend as Eq

def bits_cons(+bit: Bool,+a: +List<Bool>,+b: +List<Bool>,proof: {a == b : +List<Bool>}) ->
  {Con{bit,a} == Con{bit,b} : +List<Bool>}:
  Equal.cong(+List<Bool>,+List<Bool>,next => Con{bit,next},a,b,proof)

def bits_sound(+a: +List<Bool>,+b: +List<Bool>,proof: {Assembly.same_word(a,b) == True{} : Bool}) ->
  {a == b : +List<Bool>}:
  match a b:
    case Nil{} Nil{}: {==}
    case Con{False{},+x} Con{False{},+y}: bits_cons(False{},x,y,bits_sound(x,y,proof))
    case Con{True{},+x} Con{True{},+y}: bits_cons(True{},x,y,bits_sound(x,y,proof))
    case Nil{} Con{bit,tail}: Empty.absurd({[] == Con{bit,tail} : +List<Bool>},A.false_true(proof))
    case Con{bit,tail} Nil{}: Empty.absurd({Con{bit,tail} == [] : +List<Bool>},A.false_true(proof))
    case Con{False{},x} Con{True{},y}: Empty.absurd({Con{False{},x} == Con{True{},y} : +List<Bool>},A.false_true(proof))
    case Con{True{},x} Con{False{},y}: Empty.absurd({Con{True{},x} == Con{False{},y} : +List<Bool>},A.false_true(proof))

def bits_self(word: +List<Bool>) -> {Assembly.same_word(word,word) == True{} : Bool}:
  match word:
    case Nil{}: {==}
    case Con{False{},tail}: bits_self(tail)
    case Con{True{},tail}: bits_self(tail)

def layout_sound(+a: Assembly.Layout,+b: Assembly.Layout,+proof: {LowerEq.same(a,b) == True{} : Bool}) ->
  {a == b : Assembly.Layout}:
  match a b:
    case Assembly.Ground{} Assembly.Ground{}: {==}
    case Assembly.Ground{} Assembly.RowLayout{word,tail}:
      Empty.absurd({Assembly.Ground{} == Assembly.RowLayout{word,tail} : Assembly.Layout},A.false_true(proof))
    case Assembly.RowLayout{word,tail} Assembly.Ground{}:
      Empty.absurd({Assembly.RowLayout{word,tail} == Assembly.Ground{} : Assembly.Layout},A.false_true(proof))
    case Assembly.RowLayout{+x,+xs} Assembly.RowLayout{+y,+ys}:
      +bits = Assembly.same_word(x,y)
      +tail = LowerEq.same(xs,ys)
      +rows = bits_sound(x,y,Eq.and_left(bits,tail,proof))
      +depths = layout_sound(xs,ys,Eq.and_right(bits,tail,proof))
      Equal.trans(Assembly.Layout,Assembly.RowLayout{x,xs},Assembly.RowLayout{y,xs},Assembly.RowLayout{y,ys},
        Equal.cong(+List<Bool>,Assembly.Layout,word => Assembly.RowLayout{word,xs},x,y,rows),
        Equal.cong(Assembly.Layout,Assembly.Layout,next => Assembly.RowLayout{y,next},xs,ys,depths))

def both_true(+a: Bool,+b: Bool,left: {a == True{} : Bool},right: {b == True{} : Bool}) ->
  {Bool.and(a,b) == True{} : Bool}:
  Equal.trans(Bool,Bool.and(a,b),b,True{},Equal.cong(Bool,Bool,flag => Bool.and(flag,b),a,True{},left),right)

def layout_self(layout: Assembly.Layout) -> {LowerEq.same(layout,layout) == True{} : Bool}:
  match layout:
    case Assembly.Ground{}: {==}
    case Assembly.RowLayout{+word,+tail}:
      both_true(Assembly.same_word(word,word),LowerEq.same(tail,tail),bits_self(word),layout_self(tail))

def pair_sound(+a: Pairs.BandPair,+b: Pairs.BandPair,+proof: {Pairs.same(a,b) == True{} : Bool}) -> {a == b : Pairs.BandPair}:
  match a b:
    case Pairs.BandPair{+x,+u} Pairs.BandPair{+y,+v}:
      +top = UpperEq.same_word(u,v)
      +lower = LowerEq.same(x,y)
      +a_eq = layout_sound(x,y,Eq.and_right(top,lower,proof))
      +b_eq = UpperEq.codec_roof_upper_word_equality_sound(u,v,Eq.and_left(top,lower,proof))
      Equal.trans(Pairs.BandPair,Pairs.BandPair{x,u},Pairs.BandPair{y,u},Pairs.BandPair{y,v},
        Equal.cong(Assembly.Layout,Pairs.BandPair,part => Pairs.BandPair{part,u},x,y,a_eq),
        Equal.cong(Words.Layout(),Pairs.BandPair,part => Pairs.BandPair{y,part},u,v,b_eq))

def pair_self(pair: Pairs.BandPair) -> {Pairs.same(pair,pair) == True{} : Bool}:
  Pairs.BandPair{+lower,+upper} = pair
  both_true(UpperEq.same_word(upper,upper),LowerEq.same(lower,lower),
    UpperEq.codec_roof_upper_word_equality_self(upper),layout_self(lower))

def Laws.codec_roof_grid_same_sound(rows,width,a,b,checked):
  +left = Carrier.project(rows,width,a)
  +right = Carrier.project(rows,width,b)
  +first = Carrier.reconstruct(rows,width,left)
  +second = Carrier.reconstruct(rows,width,right)
  Equal.trans(Laws.FullGrid(rows,width),a,first,b,
    Equal.sym(Laws.FullGrid(rows,width),first,a,Carrier.codec_roof_pair_board_roundtrip(rows,width,a)),
    Equal.trans(Laws.FullGrid(rows,width),first,second,b,
      Equal.cong(Pairs.BandPair,Laws.FullGrid(rows,width),Carrier.reconstruct(rows,width),left,right,pair_sound(left,right,checked)),
      Carrier.codec_roof_pair_board_roundtrip(rows,width,b)))

def Laws.codec_roof_grid_same_self(rows,width,board):
  pair_self(Carrier.project(rows,width,board))

def list_length(+rows: Nat,+width: Nat,pairs: +List<Pairs.BandPair>) ->
  {List.length(&2,Laws.FullGrid(rows,width),Laws.restore_all(rows,width,pairs)) == List.length(&2,Pairs.BandPair,pairs) : Nat}:
  match pairs:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,k => 1n+k,List.length(&2,Laws.FullGrid(rows,width),Laws.restore_all(rows,width,rest)),
        List.length(&2,Pairs.BandPair,rest),list_length(rows,width,rest))

def Laws.codec_roof_grid_population_length(prefix,rows,cap):
  +fixed = Upper.masks(10n,prefix)
  +area = Join.area(rows,10n)
  +pairs = Pairs.all_pairs(prefix,rows,10n,cap,fixed)
  +expected = Weighted.layout_total(prefix,Assembly.assembled_model(rows,10n,fixed),area,cap,Join.modulus(10n),1n+Terms.max_holes(cap),0n,0n)
  Equal.trans(Nat,List.length(&2,Laws.FullGrid(rows,10n),Laws.restore_all(rows,10n,pairs)),List.length(&2,Pairs.BandPair,pairs),expected,
    list_length(rows,10n,pairs),Pairs.codec_roof_paired_prefix_length(prefix,rows,10n,cap,fixed))

def restore_copies(+rows: Nat,+width: Nat,+board: Laws.FullGrid(rows,width),pairs: +List<Pairs.BandPair>,
  represented: Lower.All(~Lower.Size,~Pairs.BandPair,~Carrier.Reconstructed,Lower.Size{rows,width},pairs)) ->
  {Laws.copies(rows,width,board,Laws.restore_all(rows,width,pairs)) == Pairs.copies(Carrier.project(rows,width,board),pairs) : Nat}:
  match pairs:
    case Nil{}: {==}
    case Con{+head,+rest}:
      (known,remaining) = represented
      +wanted = Carrier.project(rows,width,board)
      +actual = Carrier.project(rows,width,Carrier.reconstruct(rows,width,head))
      +seen = Bool.pick(Nat,Pairs.same(wanted,actual),1n,0n)
      +there = Bool.pick(Nat,Pairs.same(wanted,head),1n,0n)
      +tail = Laws.copies(rows,width,board,Laws.restore_all(rows,width,rest))
      +later = Pairs.copies(wanted,rest)
      +same = Carrier.codec_roof_pair_raw_roundtrip(rows,width,head,known)
      Query.sum_exact(seen,tail,there,later,
        Equal.cong(Pairs.BandPair,Nat,pair => Bool.pick(Nat,Pairs.same(wanted,pair),1n,0n),actual,head,same),
        restore_copies(rows,width,board,rest,remaining))

def pair_target(target: Sweep.Target,+upper: Words.Layout()) ->
  {Pairs.BandPair{Eligible.layout(target),upper} == Membership.pair(target,upper) : Pairs.BandPair}:
  match target:
    case Sweep.Target{_,_}: {==}

def Laws.codec_roof_grid_population_occurrences(prefix,rows,cap,board,inside):
  +fixed = Upper.masks(10n,prefix)
  +columns = Grid.native_columns(10n,Nat.add(rows,8n),board)
  +area = Join.area(rows,10n)
  +slots : Nat = 1n+area
  +recipe = Sweep.native_rows(rows,fixed,columns)
  +target = Sweep.inspected(rows,slots,10n,fixed,recipe)
  +upper = Upper.shifted_layout(rows,columns)
  +pairs = Pairs.all_pairs(prefix,rows,10n,cap,fixed)
  +projected = Carrier.project(rows,10n,board)
  +native = Project.native_pair(rows,slots,10n,fixed,columns)
  +actual = Membership.pair(target,upper)
  +known = Project.codec_roof_native_pair_projection(rows,10n,slots,10n,board,fixed,Width.masks_length(10n,prefix),inside)
  +same = Equal.trans(Pairs.BandPair,projected,native,actual,known,pair_target(target,upper))
  +expected = Laws.accepted(prefix,rows,cap,board)
  Equal.trans(Nat,Laws.copies(rows,10n,board,Laws.population(prefix,rows,cap)),Pairs.copies(projected,pairs),expected,
    restore_copies(rows,10n,board,pairs,Carrier.codec_roof_full_pair_carriers(prefix,rows,cap)),
    Equal.trans(Nat,Pairs.copies(projected,pairs),Pairs.copies(actual,pairs),expected,
      Equal.cong(Pairs.BandPair,Nat,pair => Pairs.copies(pair,pairs),projected,actual,same),
      Membership.codec_roof_physical_pair_occurrences(prefix,upper,rows,10n,fixed,recipe,cap)))

def Laws.codec_roof_grid_population_receipt(mass,prefix,rows,cap,fuel,spectrum,report,weighted,native):
  +fixed = Upper.masks(10n,prefix)
  +pairs = Pairs.all_pairs(prefix,rows,10n,cap,fixed)
  +boards = List.length(&2,Laws.FullGrid(rows,10n),Laws.population(prefix,rows,cap))
  +raw = List.length(&2,Pairs.BandPair,pairs)
  %Equal.sym(Nat,boards,raw,list_length(rows,10n,pairs)) : Weighted.Receipt(~mass,_,fuel,spectrum,report)
  Pairs.codec_roof_paired_prefix_receipt(~mass,prefix,rows,10n,cap,fixed,fuel,spectrum,report,weighted,native)
