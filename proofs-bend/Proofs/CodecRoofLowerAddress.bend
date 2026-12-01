import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./Equality.bend as Logic
import ./Bits.bend as Bits
import ./CodecArrayUpdate.bend as View
import ./CodecConvolution.bend as Conv
import ./CodecRoofLowerLayer.bend as LayerProof
import ./CodecRoofLowerLayerLaws.bend as Layer
import ./CodecArrayAddress.bend as Address
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRoofLowerScatter.bend as ScatterProof
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerAddressLaws.bend as Laws

def converted(+depth: Nat,+label: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  fit: {Nat.is_le(1n+label,Bits.word_range(depth)) == True{} : Bool}) ->
  {U32.to_nat(U32.from_nat(label)) == label : Nat}:
  Bits.u32_from_nat_exact(label,A.le_trans(1n+label,Bits.word_range(depth),Bits.word_range(32n),fit,
    Address.range_monotone(depth,32n,A.le_step(depth,31n,scope))))

def read_match(+depth: Nat,+write: Nat,+read: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +write_fit: {Nat.is_le(1n+write,Bits.word_range(depth)) == True{} : Bool},
  +read_fit: {Nat.is_le(1n+read,Bits.word_range(depth)) == True{} : Bool}) ->
  {Mask.same_address(depth,U32.from_nat(write),U32.from_nat(read)) == Nat.is_eq(write,read) : Bool}:
  +limit = Bits.word_range(depth)
  +a = U32.from_nat(write)
  +b = U32.from_nat(read)
  +x = U32.to_nat(a)
  +y = U32.to_nat(b)
  +exact_a = converted(depth,write,scope,write_fit)
  +exact_b = converted(depth,read,scope,read_fit)
  +left = A.le_left(1n+write,1n+x,limit,
    Equal.cong(Nat,Nat,n => 1n+n,write,x,Equal.sym(Nat,x,write,exact_a)),write_fit)
  +right = A.le_left(1n+read,1n+y,limit,
    Equal.cong(Nat,Nat,n => 1n+n,read,y,Equal.sym(Nat,y,read,exact_b)),read_fit)
  Equal.trans(Bool,Mask.same_address(depth,a,b),Nat.is_eq(x,y),Nat.is_eq(write,read),
    Mask.codec_histogram_in_range_mask_exact(depth,a,b,scope,Address.successor_le_lt(x,limit,left),Address.successor_le_lt(y,limit,right)),
    Equal.trans(Bool,Nat.is_eq(x,y),Nat.is_eq(write,y),Nat.is_eq(write,read),
      Equal.cong(Nat,Bool,n => Nat.is_eq(n,y),x,write,exact_a),Equal.cong(Nat,Bool,n => Nat.is_eq(write,n),y,read,exact_b)))

def replace_pair(+a: Nat,+b: Nat,+c: Nat,+d: Nat,first: {a == c : Nat},second: {b == d : Nat}) ->
  {Nat.add(a,b) == Nat.add(c,d) : Nat}:
  Equal.trans(Nat,Nat.add(a,b),Nat.add(c,b),Nat.add(c,d),
    Equal.cong(Nat,Nat,n => Nat.add(n,b),a,c,first),Equal.cong(Nat,Nat,n => Nat.add(c,n),b,d,second))

def unmasked(+depth: Nat,+wanted: Nat,+index: Nat,+amount: Nat,terms: +List<Count.Term>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool},
  fits: Laws.Fits(Bits.word_range(depth),index,terms)) ->
  {Scatter.count(depth,U32.from_nat(wanted),index,amount,terms) == Laws.count(wanted,index,amount,terms) : Nat}:
  match terms:
    case Nil{}: {==}
    case Con{Count.Term{+cells,0n},+rest}:
      +label = Nat.add(index,cells)
      +a = Scatter.contribution(depth,U32.from_nat(wanted),index,cells,0n,amount)
      +b = Laws.term(wanted,index,cells,0n,amount)
      +first = Equal.trans(Nat,a,0n,b,
        ScatterProof.zero_choice(Mask.same_address(depth,U32.from_nat(label),U32.from_nat(wanted))),
        Equal.sym(Nat,b,0n,ScatterProof.zero_choice(Nat.is_eq(label,wanted))))
      replace_pair(a,Scatter.count(depth,U32.from_nat(wanted),index,amount,rest),b,Laws.count(wanted,index,amount,rest),
        first,unmasked(depth,wanted,index,amount,rest,scope,inside,fits))
    case Con{Count.Term{+cells,1n++w},+rest}:
      (valid,more) = fits
      +label = Nat.add(index,cells)
      +weighted = Nat.mul(1n+w,amount)
      +a = Scatter.contribution(depth,U32.from_nat(wanted),index,cells,1n+w,amount)
      +b = Laws.term(wanted,index,cells,1n+w,amount)
      +first = Equal.cong(Bool,Nat,hit => Bool.pick(Nat,hit,weighted,0n),
        Mask.same_address(depth,U32.from_nat(label),U32.from_nat(wanted)),Nat.is_eq(label,wanted),
        read_match(depth,label,wanted,scope,valid,inside))
      replace_pair(a,Scatter.count(depth,U32.from_nat(wanted),index,amount,rest),b,Laws.count(wanted,index,amount,rest),
        first,unmasked(depth,wanted,index,amount,rest,scope,inside,more))

def Laws.codec_roof_lower_scatter_unmasked(mass,sum,scale,terms,index,amount,table,depth,wanted,initial,scope,inside,fits,ready):
  +at = U32.from_nat(wanted)
  +before = Scatter.count(depth,at,index,mass(amount),terms)
  +after = Laws.count(wanted,index,mass(amount),terms)
  ScatterProof.change_count(~mass,depth,at,Nat.add(initial,before),Nat.add(initial,after),Count.scatter(terms,index,amount,table),
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),before,after,unmasked(depth,wanted,index,mass(amount),terms,scope,inside,fits)),
    Scatter.codec_roof_lower_scatter_exact(~mass,~sum,~scale,terms,index,amount,table,depth,at,initial,scope,ready))

def logical_empty(+wanted: Nat,+index: Nat,terms: +List<Count.Term>) -> {Laws.count(wanted,index,0n,terms) == 0n : Nat}:
  match terms:
    case Nil{}: {==}
    case Con{Count.Term{+cells,+weight},+rest}:
      +hit = Nat.is_eq(Nat.add(index,cells),wanted)
      +head = Laws.term(wanted,index,cells,weight,0n)
      +tail = Laws.count(wanted,index,0n,rest)
      replace_pair(head,tail,0n,0n,
        Equal.trans(Nat,head,Bool.pick(Nat,hit,0n,0n),0n,
          Equal.cong(Nat,Nat,n => Bool.pick(Nat,hit,n,0n),Nat.mul(weight,0n),0n,Conv.mul_zero(weight)),
          ScatterProof.zero_choice(hit)),logical_empty(wanted,index,rest))

def live_unmasked(+depth: Nat,+wanted: Nat,+index: Nat,amount: Nat,+terms: +List<Count.Term>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool},
  fit: Laws.LiveFits(Bits.word_range(depth),index,amount,terms)) ->
  {Scatter.count(depth,U32.from_nat(wanted),index,amount,terms) == Laws.count(wanted,index,amount,terms) : Nat}:
  match amount:
    case 0n:
      +at = U32.from_nat(wanted)
      +b = Laws.count(wanted,index,0n,terms)
      Equal.trans(Nat,Scatter.count(depth,at,index,0n,terms),0n,b,LayerProof.empty_bin(depth,at,index,terms),
        Equal.sym(Nat,b,0n,logical_empty(wanted,index,terms)))
    case 1n+k: unmasked(depth,wanted,index,1n+k,terms,scope,inside,fit)

def layer_unmasked(~mass: Digits.Number -> Nat,+depth: Nat,+wanted: Nat,left: Nat,+index: Nat,+source: View.Tree<Digits.Number>,
  +terms: +List<Count.Term>,+scope: {Nat.is_le(depth,31n) == True{} : Bool},+inside: {Nat.is_le(1n+wanted,Bits.word_range(depth)) == True{} : Bool},
  fit: Laws.LayerFits(~mass,Bits.word_range(depth),left,index,source,terms)) ->
  {Layer.count(~mass,depth,U32.from_nat(wanted),left,index,source,terms) ==
    Laws.layer_count(~mass,wanted,left,index,source,terms) : Nat}:
  match left:
    case 0n: {==}
    case 1n++k:
      (here,rest) = fit
      +at = U32.from_nat(wanted)
      +amount = Layer.coefficient(source,index)
      replace_pair(Scatter.count(depth,at,index,mass(amount),terms),Layer.count(~mass,depth,at,k,1n+index,source,terms),
        Laws.count(wanted,index,mass(amount),terms),Laws.layer_count(~mass,wanted,k,1n+index,source,terms),
        live_unmasked(depth,wanted,index,mass(amount),terms,scope,inside,here),
        layer_unmasked(~mass,depth,wanted,k,1n+index,source,terms,scope,inside,rest))

def Laws.codec_roof_lower_layer_unmasked(mass,sum,scale,terms,left,index,source,target,depth,wanted,initial,scope,inside,zero,fit,ready):
  +at = U32.from_nat(wanted)
  +before = Layer.count(~mass,depth,at,left,index,source,terms)
  +after = Laws.layer_count(~mass,wanted,left,index,source,terms)
  ScatterProof.change_count(~mass,depth,at,Nat.add(initial,before),Nat.add(initial,after),
    Count.layer(left,index,terms,(View.build(Digits.Number,source),target)),
    Equal.cong(Nat,Nat,n => Nat.add(initial,n),before,after,layer_unmasked(~mass,depth,wanted,left,index,source,terms,scope,inside,fit)),
    LayerProof.layered(~mass,~sum,~scale,terms,left,index,source,target,depth,at,initial,scope,zero,ready))

def gate_fit(accepted: Bool,+capacity: Nat,+index: Nat,+cells: Nat,weight: Nat,+rest: +List<Count.Term>,
  safe: {accepted == True{} : Bool} -> {Nat.is_le(1n+Nat.add(index,cells),capacity) == True{} : Bool},
  tail: Laws.Fits(capacity,index,rest)) ->
  Laws.Fits(capacity,index,Con{Count.Term{cells,Count.keep_weight(accepted,weight)},rest}):
  match accepted weight:
    case False{} _: tail
    case True{} 0n: tail
    case True{} 1n+k: (safe({==}),tail)

def allowed_shift(+capacity: Nat,+index: Nat,+width: Nat,+filled: Nat,+chosen: Nat,
  bound: {Nat.is_le(Nat.add(index,width),capacity) == True{} : Bool},
  legal: {Count.allowed(width,filled,chosen) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.add(index,Nat.add(filled,chosen)),capacity) == True{} : Bool}:
  +cells = Nat.add(filled,chosen)
  +limit = capacity
  +fewer = Logic.and_right(Nat.is_lt(0n,cells),Nat.is_lt(cells,width),legal)
  +between = A.add_left(index,1n+cells,width,A.lt_succ_le(cells,width,fewer))
  A.le_left(Nat.add(index,1n+cells),1n+Nat.add(index,cells),limit,A.add_succ(index,cells),
    A.le_trans(Nat.add(index,1n+cells),Nat.add(index,width),limit,between,bound))

def factor_terms(+capacity: Nat,+index: Nat,+width: Nat,+filled: Nat,terms: +List<Factors.Term>,
  +bound: {Nat.is_le(Nat.add(index,width),capacity) == True{} : Bool}) ->
  Laws.Fits(capacity,index,Count.row_terms(width,filled,terms)):
  match terms:
    case Nil{}: Unit{}
    case Con{Factors.Monomial{+chosen,_,weight},+rest}:
      gate_fit(Count.allowed(width,filled,chosen),capacity,index,Nat.add(filled,chosen),weight,Count.row_terms(width,filled,rest),
        legal => allowed_shift(capacity,index,width,filled,chosen,bound,legal),factor_terms(capacity,index,width,filled,rest,bound))

def Laws.codec_roof_lower_row_factor_fits(capacity,index,width,row,bound):
  Count.Row{fixed,+free} = row
  factor_terms(capacity,index,width,fixed,Factors.write_terms(free,0n,free,0n,1n,[]),bound)

def supported_factor(+capacity: Nat,+limit: Nat,+index: Nat,+width: Nat,+row: Count.Row,amount: Nat,
  room: {Nat.is_le(Nat.add(limit,width),capacity) == True{} : Bool},
  supported: Laws.SupportAt(limit,index,amount)) ->
  Laws.LiveFits(capacity,index,amount,Count.factor(width,row)):
  match amount:
    case 0n: Unit{}
    case 1n+k:
      Laws.codec_roof_lower_row_factor_fits(capacity,index,width,row,
        A.le_trans(Nat.add(index,width),Nat.add(limit,width),capacity,A.add_right(index,limit,width,supported),room))

def Laws.codec_roof_lower_layer_fits_from_support(mass,capacity,limit,left,index,source,width,row,room,supported):
  match left:
    case 0n: Unit{}
    case 1n++k:
      (here,rest) = supported
      (supported_factor(capacity,limit,index,width,row,mass(Layer.coefficient(source,index)),room,here),
        Laws.codec_roof_lower_layer_fits_from_support(~mass,capacity,limit,k,1n+index,source,width,row,room,rest))
