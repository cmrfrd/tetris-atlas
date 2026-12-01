import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as ArrayProof
import ./CodecArrayAddressLaws.bend as ArrayModel
import ./CodecArrayUpdate.bend as View
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofLowerAddressLaws.bend as Address
import ./CodecRoofLowerLayer.bend as LayerProof
import ./CodecRoofLowerLayerLaws.bend as Layer
import ./CodecRoofLowerScatter.bend as ScatterProof
import ./CodecRoofLowerScatterLaws.bend as Scatter
import ./CodecRoofLowerSupport.bend as SupportProof
import ./CodecRoofLowerSupportLaws.bend as Support
import ./CodecRoofLowerSweepLaws.bend as Laws

def index_fits(+index: Nat,+left: Nat,+capacity: Nat,
  fits: {Nat.is_le(1n+Nat.add(left,index),capacity) == True{} : Bool}) ->
  {Nat.is_le(1n+index,capacity) == True{} : Bool}:
  A.le_trans(1n+index,1n+Nat.add(left,index),capacity,A.add_right(0n,left,index,A.zero_le(left)),fits)

def remaining_fits(+index: Nat,+left: Nat,+capacity: Nat,
  fits: {Nat.is_le(1n+Nat.add(left,index),capacity) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(left,1n+index),capacity) == True{} : Bool}:
  A.le_left(1n+Nat.add(left,index),Nat.add(left,1n+index),capacity,
    Equal.sym(Nat,Nat.add(left,1n+index),1n+Nat.add(left,index),A.add_succ(left,index)),fits)

def coefficient_read(~mass: Digits.Number -> Nat,+tree: View.Tree<Digits.Number>,+wanted: Nat,-table: Array<Digits.Number>,-expected: Nat,
  same: {View.build(Digits.Number,tree) == table : Array<Digits.Number>},
  observed: {Scatter.read(~mass,U32.from_nat(wanted),table) == expected : Nat}) ->
  {mass(Layer.coefficient(tree,wanted)) == expected : Nat}:
  +at = U32.from_nat(wanted)
  +width = Update.extent(Digits.Number,View.build(Digits.Number,tree))
  -copy = View.build(Digits.Number,tree)
  +actual = LayerProof.source_read(tree,wanted,View.native_read_at_known_size(Digits.Number,View.build(Digits.Number,tree),width,
    at,View.size_matches(Digits.Number,View.build(Digits.Number,tree))))
  +native = ScatterProof.known_read(~mass,at,copy,Layer.coefficient(tree,wanted),actual)
  Equal.trans(Nat,mass(Layer.coefficient(tree,wanted)),Scatter.read(~mass,at,copy),expected,
    Equal.sym(Nat,Scatter.read(~mass,at,copy),mass(Layer.coefficient(tree,wanted)),native),
    Equal.trans(Nat,Scatter.read(~mass,at,copy),Scatter.read(~mass,at,table),expected,
      Equal.cong(Array<Digits.Number>,Nat,Scatter.read(~mass,at),copy,table,same),observed))

def from_observed(~mass: Digits.Number -> Nat,+tree: View.Tree<Digits.Number>,+depth: Nat,+limit: Nat,+wanted: Nat,
  -table: Array<Digits.Number>,-expected: Nat,
  same: {View.build(Digits.Number,tree) == table : Array<Digits.Number>},
  measured: Scatter.Ready(~mass,depth,U32.from_nat(wanted),expected,table),
  supported: Address.SupportAt(limit,wanted,expected)) ->
  Address.SupportAt(limit,wanted,mass(Layer.coefficient(tree,wanted))):
  (_,value) = measured
  %Equal.sym(Nat,mass(Layer.coefficient(tree,wanted)),expected,coefficient_read(~mass,tree,wanted,table,expected,same,value)) :
    Address.SupportAt(limit,wanted,_)
  supported

def seed_support_at(index: Nat) -> Address.SupportAt(0n,index,Support.empty_coefficient(index)):
  match index:
    case 0n: {==}
    case 1n+k: Unit{}

def seed_support(~mass: Digits.Number -> Nat,+depth: Nat,left: Nat,+index: Nat,+tree: View.Tree<Digits.Number>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+fits: {Nat.is_le(Nat.add(left,index),Bits.word_range(depth)) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},+one: {mass(Digits.single(1n)) == 1n : Nat},
  +same: {View.build(Digits.Number,tree) == Support.seed(depth) : Array<Digits.Number>}) ->
  Address.SourceSupport(~mass,0n,left,index,tree):
  match left:
    case 0n: Unit{}
    case 1n++k:
      (from_observed(~mass,tree,depth,0n,index,Support.seed(depth),Support.empty_coefficient(index),same,
        Support.codec_roof_lower_seed_exact(~mass,depth,index,scope,index_fits(index,k,Bits.word_range(depth),fits),zero,one),seed_support_at(index)),
        seed_support(~mass,depth,k,1n+index,tree,scope,remaining_fits(index,k,Bits.word_range(depth),fits),zero,one,same))

def allowed_amount(+limit: Nat,+index: Nat,amount: Nat,fit: {Nat.is_le(index,limit) == True{} : Bool}) ->
  Address.SupportAt(limit,index,amount):
  match amount:
    case 0n: Unit{}
    case 1n+k: fit

def order_reverse(+a: Nat,+b: Nat,failed: {Nat.is_le(a,b) == False{} : Bool}) ->
  {Nat.is_le(b,a) == True{} : Bool}:
  match a b:
    case 0n k: Empty.absurd({Nat.is_le(k,0n) == True{} : Bool},
      A.false_true(Equal.trans(Bool,False{},Nat.is_le(0n,k),True{},Equal.sym(Bool,Nat.is_le(0n,k),False{},failed),A.zero_le(k))))
    case 1n+k 0n: {==}
    case 1n++a 1n++b: order_reverse(a,b,failed)

def from_bound(within: Bool,+limit: Nat,+wanted: Nat,+amount: Nat,
  check: {Nat.is_le(wanted,limit) == within : Bool},
  outside: {Nat.is_le(limit,wanted) == True{} : Bool} -> {amount == 0n : Nat}) ->
  Address.SupportAt(limit,wanted,amount):
  match within:
    case True{}: allowed_amount(limit,wanted,amount,check)
    case False{}:
      %Equal.sym(Nat,amount,0n,outside(order_reverse(wanted,limit,check))) :
        Address.SupportAt(limit,wanted,_)
      Unit{}

def next_support(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +depth: Nat,+slots: Nat,+limit: Nat,+width: Nat,+row: Count.Row,+source: View.Tree<Digits.Number>,
  left: Nat,+index: Nat,+target: View.Tree<Digits.Number>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},+fits: {Nat.is_le(Nat.add(left,index),Bits.word_range(depth)) == True{} : Bool},
  +room: {Nat.is_le(Nat.add(limit,width),Bits.word_range(depth)) == True{} : Bool},+zero: {mass(Digits.NumberZero{}) == 0n : Nat},
  +supported: Address.SourceSupport(~mass,limit,slots,0n,source),
  +same: {View.build(Digits.Number,target) == Support.row_table(depth,slots,width,row,View.build(Digits.Number,source)) : Array<Digits.Number>}) ->
  Address.SourceSupport(~mass,Nat.add(limit,width),left,index,target):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +bound = Nat.add(limit,width)
      +expected = Address.layer_count(~mass,index,slots,0n,source,Count.factor(width,row))
      +inside = index_fits(index,k,Bits.word_range(depth),fits)
      (from_observed(~mass,target,depth,bound,index,Support.row_table(depth,slots,width,row,View.build(Digits.Number,source)),expected,same,
        Support.codec_roof_lower_fresh_row_exact(~mass,~sum,~scale,depth,limit,slots,source,width,row,index,scope,inside,room,zero,supported),
        from_bound(Nat.is_le(index,bound),bound,index,expected,{==},
          outside => Support.codec_roof_lower_row_count_past_support(~mass,limit,slots,0n,source,width,row,index,outside,supported))),
        next_support(~mass,~sum,~scale,depth,slots,limit,width,row,source,k,1n+index,target,scope,
          remaining_fits(index,k,Bits.word_range(depth),fits),room,zero,supported,same))

def observed_depth(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,-expected: Nat,-table: Array<Digits.Number>,
  proof: Scatter.Ready(~mass,depth,at,expected,table)) -> ArrayModel.AtDepth(Digits.Number,depth,table):
  (shape,_) = proof
  shape

def row_supported(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +width: Nat,+slots: Nat,+limit: Nat,+row: Count.Row,+source: View.Tree<Digits.Number>,
  +scope: {Nat.is_le(Packed.slot_depth(slots),31n) == True{} : Bool},
  +slots_fit: {Nat.is_le(slots,Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  +row_room: {Nat.is_le(Nat.add(limit,width),Bits.word_range(Packed.slot_depth(slots))) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},+supported: Address.SourceSupport(~mass,limit,slots,0n,source),
  saved: View.Snapshot(Digits.Number,Support.row_table(Packed.slot_depth(slots),slots,width,row,View.build(Digits.Number,source)))) ->
  Laws.Supported(~mass,slots,Nat.add(limit,width),Support.row_table(Packed.slot_depth(slots),slots,width,row,View.build(Digits.Number,source))):
  (+tree,+same) = saved
  +depth = Packed.slot_depth(slots)
  +initial = Nat.add(slots,0n)
  +fit = A.le_left(slots,initial,Bits.word_range(depth),Equal.sym(Nat,initial,slots,A.add_zero(slots)),slots_fit)
  -table = Support.row_table(depth,slots,width,row,View.build(Digits.Number,source))
  +shape = observed_depth(~mass,depth,0,Address.layer_count(~mass,0n,slots,0n,source,Count.factor(width,row)),table,
    Support.codec_roof_lower_fresh_row_exact(~mass,~sum,~scale,depth,limit,slots,source,width,row,0n,scope,
      A.lt_succ_le(0n,Bits.word_range(depth),ArrayProof.positive_width(depth)),row_room,zero,supported))
  (tree,(same,(shape,next_support(~mass,~sum,~scale,depth,slots,limit,width,row,source,slots,0n,tree,scope,fit,row_room,zero,supported,same))))

def advance(~mass: Digits.Number -> Nat,
  +rows: Nat,+width: Nat,+slots: Nat,+limit: Nat,+columns: +List<Count.Fixed>,+source: View.Tree<Digits.Number>,
  ready: Laws.Supported(~mass,slots,Nat.add(limit,width),
    Support.row_table(Packed.slot_depth(slots),slots,width,Count.row_at(columns,rows),View.build(Digits.Number,source))),
  resume: @+tree: View.Tree<Digits.Number> -> ArrayModel.AtDepth(Digits.Number,Packed.slot_depth(slots),View.build(Digits.Number,tree)) ->
    Address.SourceSupport(~mass,Nat.add(limit,width),slots,0n,tree) ->
    Laws.Supported(~mass,slots,Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),Count.sweep(rows,width,slots,columns,View.build(Digits.Number,tree)))) ->
  Laws.Supported(~mass,slots,Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),
    Count.sweep(1n+rows,width,slots,columns,View.build(Digits.Number,source))):
  (+tree,(+same,(shape,supported))) = ready
  +depth = Packed.slot_depth(slots)
  +budget = Nat.add(Nat.add(limit,width),Nat.mul(rows,width))
  -table = Support.row_table(depth,slots,width,Count.row_at(columns,rows),View.build(Digits.Number,source))
  %same : Laws.Supported(~mass,slots,budget,Count.sweep(rows,width,slots,columns,_))
  resume(tree,ArrayProof.transport_depth(Digits.Number,depth,View.build(Digits.Number,tree),table,same,shape),supported)

def row_budgets(+limit: Nat,+width: Nat,+rows: Nat,+capacity: Nat,
  room: {Nat.is_le(Nat.add(limit,Nat.mul(1n+rows,width)),capacity) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(limit,width),capacity) == True{} : Bool} &
    {Nat.is_le(Nat.add(Nat.add(limit,width),Nat.mul(rows,width)),capacity) == True{} : Bool}:
  +tail = Nat.mul(rows,width)
  +next = Nat.add(limit,width)
  +left = Nat.add(next,tail)
  +right = Nat.add(limit,Nat.add(width,tail))
  +remaining = A.le_left(right,left,capacity,Equal.sym(Nat,left,right,A.add_assoc(limit,width,tail)),room)
  (A.le_trans(next,left,capacity,
    A.le_left(Nat.add(next,0n),next,left,A.add_zero(next),A.add_left(next,0n,tail,A.zero_le(tail))),remaining),remaining)

def Laws.codec_roof_lower_sweep_support(mass,sum,scale,rows,width,slots,limit,columns,source,scope,slots_fit,room,zero,shape,supported):
  match rows:
    case 0n:
      %Equal.sym(Nat,Nat.add(limit,0n),limit,A.add_zero(limit)) :
        Laws.Supported(~mass,slots,_,View.build(Digits.Number,source))
      (source,({==},(shape,supported)))
    case 1n++k:
      +depth = Packed.slot_depth(slots)
      +capacity = Bits.word_range(depth)
      +tail = Nat.mul(k,width)
      +next = Nat.add(limit,width)
      +left = Nat.add(next,tail)
      +right = Nat.add(limit,Nat.add(width,tail))
      +same = A.add_assoc(limit,width,tail)
      +remaining = A.le_left(right,left,capacity,Equal.sym(Nat,left,right,same),room)
      +row_room = A.le_trans(next,left,capacity,
        A.le_left(Nat.add(next,0n),next,left,A.add_zero(next),A.add_left(next,0n,tail,A.zero_le(tail))),remaining)
      %same : Laws.Supported(~mass,slots,_,Count.sweep(1n+k,width,slots,columns,View.build(Digits.Number,source)))
      advance(~mass,k,width,slots,limit,columns,source,
        row_supported(~mass,~sum,~scale,width,slots,limit,Count.row_at(columns,k),source,scope,slots_fit,row_room,zero,supported,
          View.snapshot(Digits.Number,Support.row_table(depth,slots,width,Count.row_at(columns,k),View.build(Digits.Number,source)))),
        tree => depth_ok => ready => Laws.codec_roof_lower_sweep_support(~mass,~sum,~scale,k,width,slots,next,columns,tree,scope,slots_fit,remaining,zero,depth_ok,ready))

def seeded(~mass: Digits.Number -> Nat,~sum: Scatter.Additive(~mass,~Digits.add),~scale: Scatter.Scaled(~mass,~Digits.scale_weight),
  +rows: Nat,+width: Nat,+area: Nat,+columns: +List<Count.Fixed>,
  +scope: {Nat.is_le(Packed.slot_depth(1n+area),31n) == True{} : Bool},
  +slots_fit: {Nat.is_le(1n+area,Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool},
  +room: {Nat.is_le(Nat.mul(rows,width),Bits.word_range(Packed.slot_depth(1n+area))) == True{} : Bool},
  +zero: {mass(Digits.NumberZero{}) == 0n : Nat},+one: {mass(Digits.single(1n)) == 1n : Nat},
  saved: View.Snapshot(Digits.Number,Support.seed(Packed.slot_depth(1n+area)))) ->
  Laws.Supported(~mass,1n+area,Nat.mul(rows,width),Count.coefficients(rows,width,area,columns)):
  (+source,+same) = saved
  +slots : Nat = 1n+area
  +depth = Packed.slot_depth(slots)
  +fit = A.le_left(slots,Nat.add(slots,0n),Bits.word_range(depth),
    Equal.sym(Nat,Nat.add(slots,0n),slots,A.add_zero(slots)),slots_fit)
  %same : Laws.Supported(~mass,slots,Nat.mul(rows,width),Count.sweep(rows,width,slots,columns,_))
  Laws.codec_roof_lower_sweep_support(~mass,~sum,~scale,rows,width,slots,0n,columns,source,scope,slots_fit,room,zero,
    ArrayProof.transport_depth(Digits.Number,depth,View.build(Digits.Number,source),Support.seed(depth),same,
      ArrayModel.codec_array_set_preserves_depth(~Digits.Number,depth,Support.zeroes(depth),0,Digits.single(1n),
        ArrayModel.codec_array_allocate_depth(Digits.Number,depth,Digits.NumberZero{}))),
    seed_support(~mass,depth,slots,0n,source,scope,fit,zero,one,same))

def Laws.codec_roof_lower_coefficients_support(mass,sum,scale,rows,width,area,columns,scope,slots_fit,room,zero,one):
  seeded(~mass,~sum,~scale,rows,width,area,columns,scope,slots_fit,room,zero,one,
    View.snapshot(Digits.Number,Support.seed(Packed.slot_depth(1n+area))))

def Laws.codec_roof_lower_standard_support(mass,sum,scale,columns,zero,one):
  Laws.codec_roof_lower_coefficients_support(~mass,~sum,~scale,12n,10n,120n,columns,{==},{==},{==},zero,one)
