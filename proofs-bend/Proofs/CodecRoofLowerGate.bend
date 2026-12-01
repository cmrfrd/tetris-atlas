import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./Capacity.bend as Capacity
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofLowerGateLaws.bend as Laws
import ./CodecRoofNativeEligibility.bend as NativeProof
import ./CodecRoofNativeEligibilityLaws.bend as Native
import ./CodecRoofWeightedPolynomial.bend as JoinProof
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def row_bound_step(bit: Bool,+cells: Nat,+width: Nat,within: {Nat.is_le(cells,width) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(Bool.pick(Nat,bit,1n,0n),cells),1n+width) == True{} : Bool}:
  match bit:
    case False{}: A.le_step(cells,width,within)
    case True{}: within

def row_bound(+row: Nat,columns: +List<U32>) ->
  {Nat.is_le(Native.row_cells(row,columns),List.length(&2,U32,columns)) == True{} : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{head,+tail}:
      row_bound_step(Cells.cell(head,row),Native.row_cells(row,tail),List.length(&2,U32,tail),row_bound(row,tail))

def area_bound(rows: Nat,+columns: +List<U32>) ->
  {Nat.is_le(Laws.population(rows,columns),Join.area(rows,List.length(&2,U32,columns))) == True{} : Bool}:
  match rows:
    case 0n: A.zero_le(Join.area(0n,List.length(&2,U32,columns)))
    case 1n++k:
      +width = List.length(&2,U32,columns)
      +area = Join.area(k,width)
      +front = Native.row_cells(k,columns)
      +rest = Laws.population(k,columns)
      +within = A.le_trans(Nat.add(front,rest),Nat.add(width,rest),Nat.add(width,area),
        A.add_right(front,width,rest,row_bound(k,columns)),A.add_left(width,rest,area,area_bound(k,columns)))
      A.le_right(Nat.add(front,rest),Nat.add(width,area),Join.area(1n+k,width),
        Equal.sym(Nat,Join.area(1n+k,width),Nat.add(width,area),Capacity.mul_succ(width,k)),within)

def row_ok(+row: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Bool:
  Bool.and(Native.matches(row,fixed,columns),Native.proper(width,Native.row_cells(row,columns)))

def eligible(rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) -> Bool:
  match rows:
    case 0n: True{}
    case 1n++k: Bool.and(row_ok(k,width,fixed,columns),eligible(k,width,fixed,columns))

def gates_reorder(a: Bool,b: Bool,m: Bool,r: Bool) ->
  {Bool.and(Bool.and(a,b),Bool.and(m,r)) == Bool.and(Bool.and(m,a),Bool.and(b,r)) : Bool}:
  match a b m:
    case False{} _ False{}: {==}
    case False{} _ True{}: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def gates_split(rows: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) ->
  {eligible(rows,width,fixed,columns) == Bool.and(Native.row_masks(rows,fixed,columns),Laws.proper_rows(rows,width,columns)) : Bool}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +front = Native.matches(k,fixed,columns)
      +proper = Native.proper(width,Native.row_cells(k,columns))
      +masks = Native.row_masks(k,fixed,columns)
      +others = Laws.proper_rows(k,width,columns)
      +remaining = eligible(k,width,fixed,columns)
      Equal.trans(Bool,Bool.and(Bool.and(front,proper),remaining),Bool.and(Bool.and(front,proper),Bool.and(masks,others)),
        Bool.and(Bool.and(masks,front),Bool.and(proper,others)),
        Equal.cong(Bool,Bool,good => Bool.and(Bool.and(front,proper),good),remaining,Bool.and(masks,others),gates_split(k,width,fixed,columns)),
        gates_reorder(front,proper,masks,others))

def empty(rows: Nat,+slots: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) ->
  {Native.lower_total(rows,slots,width,fixed,columns,None{}) == None{} : Maybe<&2,Nat>}:
  match rows:
    case 0n: {==}
    case 1n+k: empty(k,slots,width,fixed,columns)

def start_bound(+initial: Nat,+row: Nat,+rest: Nat,+cap: Nat,bound: {Nat.is_le(Nat.add(initial,Nat.add(row,rest)),cap) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(Nat.add(initial,row),rest),cap) == True{} : Bool}:
  A.le_left(Nat.add(initial,Nat.add(row,rest)),Nat.add(Nat.add(initial,row),rest),cap,
    Equal.sym(Nat,Nat.add(Nat.add(initial,row),rest),Nat.add(initial,Nat.add(row,rest)),A.add_assoc(initial,row,rest)),bound)

def advance(+initial: Nat,+row: Nat,+rest: Nat,+cap: Nat,within: {Nat.is_le(Nat.add(Nat.add(initial,row),rest),cap) == True{} : Bool}) ->
  {Native.append_population(1n+cap,Some{initial},Some{row}) == Some{Nat.add(initial,row)} : Maybe<&2,Nat>}:
  +next = Nat.add(initial,row)
  +total = Nat.add(next,rest)
  +ge = A.le_left(Nat.add(next,0n),next,total,A.add_zero(next),A.add_left(next,0n,rest,A.zero_le(rest)))
  +fit = A.le_trans(next,total,cap,ge,within)
  Equal.cong(Bool,Maybe<&2,Nat>,ok => Sweep.clip_at(ok,next),Nat.is_le(next,cap),True{},fit)

def step(good: Bool,+rows: Nat,+cap: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+initial: Nat,+row: Nat,
  +within: {Nat.is_le(Nat.add(Nat.add(initial,row),Laws.population(rows,columns)),cap) == True{} : Bool},
  next: {Native.lower_total(rows,1n+cap,width,fixed,columns,Some{Nat.add(initial,row)}) ==
    Choices.keep(eligible(rows,width,fixed,columns),Nat.add(Nat.add(initial,row),Laws.population(rows,columns))) : Maybe<&2,Nat>}) ->
  {Native.lower_total(rows,1n+cap,width,fixed,columns,Native.append_population(1n+cap,Some{initial},Choices.keep(good,row))) ==
    Choices.keep(Bool.and(good,eligible(rows,width,fixed,columns)),Nat.add(initial,Nat.add(row,Laws.population(rows,columns)))) : Maybe<&2,Nat>}:
  match good:
    case False{}: empty(rows,1n+cap,width,fixed,columns)
    case True{}:
      +src = Native.append_population(1n+cap,Some{initial},Some{row})
      +dst : Maybe<&2,Nat> = Some{Nat.add(initial,row)}
      +partial = Native.lower_total(rows,1n+cap,width,fixed,columns,dst)
      +tail = Laws.population(rows,columns)
      +before = Nat.add(Nat.add(initial,row),tail)
      +after = Nat.add(initial,Nat.add(row,tail))
      +pass = eligible(rows,width,fixed,columns)
      Equal.trans(Maybe<&2,Nat>,Native.lower_total(rows,1n+cap,width,fixed,columns,src),partial,Choices.keep(pass,after),
        Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,mass => Native.lower_total(rows,1n+cap,width,fixed,columns,mass),
          src,dst,advance(initial,row,tail,cap,within)),
        Equal.trans(Maybe<&2,Nat>,partial,Choices.keep(pass,before),Choices.keep(pass,after),next,
          Equal.cong(Nat,Maybe<&2,Nat>,mass => Choices.keep(pass,mass),before,after,A.add_assoc(initial,row,tail))))

def normalize(rows: Nat,+cap: Nat,+width: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+initial: Nat,
  within: {Nat.is_le(Nat.add(initial,Laws.population(rows,columns)),cap) == True{} : Bool}) ->
  {Native.lower_total(rows,1n+cap,width,fixed,columns,Some{initial}) ==
    Choices.keep(eligible(rows,width,fixed,columns),Nat.add(initial,Laws.population(rows,columns))) : Maybe<&2,Nat>}:
  match rows:
    case 0n: Equal.cong(Nat,Maybe<&2,Nat>,n => Some{n},initial,Nat.add(initial,0n),Equal.sym(Nat,Nat.add(initial,0n),initial,A.add_zero(initial)))
    case 1n++k:
      +row = Native.row_cells(k,columns)
      +next = start_bound(initial,row,Laws.population(k,columns),cap,within)
      step(row_ok(k,width,fixed,columns),k,cap,width,fixed,columns,initial,row,next,
        normalize(k,cap,width,fixed,columns,Nat.add(initial,row),next))

def Laws.codec_roof_lower_gate_population(rows,width,fixed,columns,inside,sized,aligned):
  +area = Join.area(rows,width)
  +slots : Nat = 1n+area
  +pop = Laws.population(rows,columns)
  +front = Native.total(Sweep.inspected(rows,slots,width,fixed,Sweep.native_rows(rows,fixed,columns)))
  +fold = Native.lower_total(rows,slots,width,fixed,columns,Some{0n})
  +tested = eligible(rows,width,fixed,columns)
  +row_masks = Native.row_masks(rows,fixed,columns)
  +col_masks = Native.column_masks(rows,fixed,columns)
  +proper = Laws.proper_rows(rows,width,columns)
  +space = A.le_right(pop,Join.area(rows,List.length(&2,U32,columns)),area,
    Equal.cong(Nat,Nat,w => Join.area(rows,w),List.length(&2,U32,columns),width,sized),area_bound(rows,columns))
  +gate = Equal.trans(Bool,tested,Bool.and(row_masks,proper),Laws.lower_gate(rows,width,fixed,columns),
    gates_split(rows,width,fixed,columns),
    Equal.cong(Bool,Bool,satisfies => Bool.and(satisfies,proper),row_masks,col_masks,
      Equal.sym(Bool,col_masks,row_masks,Native.codec_roof_native_lower_masks_exact(rows,fixed,columns,aligned))))
  Equal.trans(Maybe<&2,Nat>,front,fold,Choices.keep(Laws.lower_gate(rows,width,fixed,columns),pop),
    Native.codec_roof_native_lower_total_exact(rows,slots,width,fixed,columns,inside,aligned),
    Equal.trans(Maybe<&2,Nat>,fold,Choices.keep(tested,pop),Choices.keep(Laws.lower_gate(rows,width,fixed,columns),pop),
      normalize(rows,area,width,fixed,columns,0n,space),
      Equal.cong(Bool,Maybe<&2,Nat>,accept => Choices.keep(accept,pop),tested,Laws.lower_gate(rows,width,fixed,columns),gate)))
