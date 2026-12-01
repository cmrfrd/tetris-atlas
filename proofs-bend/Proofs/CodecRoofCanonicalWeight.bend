import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Eq
import ./CodecRoofDot.bend as Dot
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRelaxedWeight.bend as Budget
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofStageBudget.bend as Fit
import ./Equality.bend as Logic
import ./CodecRoofCanonicalWeightLeaf.bend as Leaf
import ./CodecRoofCanonicalWeightLaws.bend as Laws
import ./CodecRoofCorrectionCountLaws.bend as Schedule

def view(+scan: Laws.Scan) -> Laws.Leaf:
  Laws.Scan{leaf,_,_} = scan
  leaf

def leaf_scan(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,
  +options: +List<Upper.Byte>) -> Laws.Scan:
  Laws.Scan{Laws.Leaf{model,cap,border,cursor},[],options}

def leaf_weight(+scan: Laws.Scan,+h: Nat,+p: Bool) -> {Laws.scan_weight(scan,h,p) == Laws.weight(view(scan),h,p) : Nat}:
  Laws.Scan{_,_,_} = scan
  {==}

def leaf_bin(+scan: Laws.Scan,+h: Nat,+p: Bool) -> Nat:
  Laws.label(view(scan),h,p)

def leaf_reads(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,
  +options: +List<Upper.Byte>,size: Nat) ->
  {Laws.total(leaf_scan(model,cap,border,cursor,options),size) ==
    Dot.dot(~Laws.Scan,~leaf_bin,~Laws.scan_weight,leaf_scan(model,cap,border,cursor,options),size) : Nat}:
  match size:
    case 0n: {==}
    case 1n++k:
      Dot.dot_step(~Laws.Scan,~Laws.count,~leaf_bin,~Laws.scan_weight,leaf_scan(model,cap,border,cursor,options),k,{==},{==},
        leaf_reads(model,cap,border,cursor,options,k))

def sum_leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+cursor: Upper.Cursor,
  +options: +List<Upper.Byte>,fit: Fit.Fits(Forward.holes(cursor),[])) ->
  {Laws.total(leaf_scan(model,cap,border,cursor,options),1n+Nat.min(70n,cap)) ==
    Schedule.weighted_leaf(model,cap,border,cursor) : Nat}:
  +scan = leaf_scan(model,cap,border,cursor,options)
  +size : Nat = 1n+Nat.min(70n,cap)
  +observed = Dot.dot(~Laws.Scan,~leaf_bin,~Laws.scan_weight,scan,size)
  +selected = Dot.dot(~Laws.Leaf,~Laws.label,~Laws.weight,view(scan),size)
  +holes = Forward.holes(cursor)
  +target = Schedule.weighted_leaf(model,cap,border,cursor)
  Equal.trans(Nat,Laws.total(scan,size),observed,target,leaf_reads(model,cap,border,cursor,options,size),
    Equal.trans(Nat,observed,selected,target,Dot.project(~Laws.Scan,~Laws.Leaf,~view,~Laws.label,~Laws.scan_weight,~Laws.weight,~leaf_weight,scan,size),
      Leaf.canonical_leaf(model,cap,border,cursor,A.le_left(Nat.add(holes,0n),holes,70n,A.add_zero(holes),fit))))

def empty_options(+leaf: Laws.Leaf,+stage: Upper.Stage,+tail: +List<Upper.Stage>,size: Nat) ->
  {Laws.total(Laws.Scan{leaf,Con{stage,tail},[]},size) == 0n : Nat}:
  match leaf stage size:
    case Laws.Leaf{_,_,_,_} Upper.Stage{_,_} 0n: {==}
    case Laws.Leaf{_,_,_,_} Upper.Stage{_,_} 1n+k: empty_options(leaf,stage,tail,k)

type Step is Data:
  Step{model: Polynomial.Polynomial,cap: Nat,border: Frontier.Border,cursor: Upper.Cursor,
    all: +List<Upper.Byte>,shapes: +List<Game.Shape>,tail: +List<Upper.Stage>,head: Upper.Byte,later: +List<Upper.Byte>}

def starts(+step: Step) -> Laws.Scan:
  Step{model,cap,border,cursor,all,shapes,tail,head,later} = step
  Laws.Scan{Laws.Leaf{model,cap,border,cursor},Con{Upper.Stage{all,shapes},tail},Con{head,later}}

def children(+step: Step) -> Laws.Scan:
  Step{model,cap,border,cursor,_,_,tail,head,_} = step
  Laws.Scan{Laws.Leaf{model,cap,border,Upper.join(cursor,head)},tail,Upper.head_options(tail)}

def siblings(+step: Step) -> Laws.Scan:
  Step{model,cap,border,cursor,all,shapes,tail,_,later} = step
  Laws.Scan{Laws.Leaf{model,cap,border,cursor},Con{Upper.Stage{all,shapes},tail},later}

def open_child(+step: Step) -> Bool:
  Step{_,_,_,cursor,_,shapes,_,head,_} = step
  Bool.not(Frontier.possible(Upper.window(cursor,head),shapes))

def step_weight(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Step{model,cap,border,cursor,_,_,_,_,_} = step
  Laws.weight(Laws.Leaf{model,cap,border,cursor},h,p)

def start_weight(+step: Step,+h: Nat,+p: Bool) -> {step_weight(step,h,p) == Laws.scan_weight(starts(step),h,p) : Nat}:
  Step{_,_,_,_,_,_,_,_,_} = step
  {==}

def child_weight(+step: Step,+h: Nat,+p: Bool) -> {step_weight(step,h,p) == Laws.scan_weight(children(step),h,p) : Nat}:
  Step{_,_,_,_,_,_,_,_,_} = step
  {==}

def sibling_weight(+step: Step,+h: Nat,+p: Bool) -> {step_weight(step,h,p) == Laws.scan_weight(siblings(step),h,p) : Nat}:
  Step{_,_,_,_,_,_,_,_,_} = step
  {==}

def child_bin(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Laws.count(children(step),h,p)

def keep_child(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Leaf.keep(open_child(step),child_bin(step,h,p))

def sibling_bin(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Laws.count(siblings(step),h,p)

def start_bin(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Laws.count(starts(step),h,p)

def branch_keep(blocked: Bool,+value: Nat) ->
  {Raw.branch(blocked,_ => value) == Leaf.keep(Bool.not(blocked),value) : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: {==}

def start_bins(+step: Step,+h: Nat,+p: Bool) ->
  {start_bin(step,h,p) == Nat.add(keep_child(step,h,p),sibling_bin(step,h,p)) : Nat}:
  Step{+model,+cap,+border,+cursor,+all,+shapes,+tail,+head,+later} = step
  +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
  +a = child_bin(step,h,p)
  +b = sibling_bin(step,h,p)
  Equal.cong(Nat,Nat,n => Nat.add(n,b),Raw.branch(blocked,_ => a),Leaf.keep(Bool.not(blocked),a),branch_keep(blocked,a))

def split_total(+step: Step,+size: Nat) ->
  {Laws.total(starts(step),size) == Nat.add(Leaf.keep(open_child(step),Laws.total(children(step),size)),Laws.total(siblings(step),size)) : Nat}:
  +from = Laws.total(starts(step),size)
  +start = Dot.dot(~Step,~start_bin,~step_weight,step,size)
  +left = Dot.dot(~Step,~keep_child,~step_weight,step,size)
  +right = Dot.dot(~Step,~sibling_bin,~step_weight,step,size)
  +sum = Dot.dot(~Step,~(s => h => p => Nat.add(keep_child(s,h,p),sibling_bin(s,h,p))),~step_weight,step,size)
  +gate = open_child(step)
  +child = Laws.total(children(step),size)
  +sibling = Laws.total(siblings(step),size)
  +child_dot = Dot.dot(~Step,~child_bin,~step_weight,step,size)
  +result = Nat.add(Leaf.keep(gate,child),sibling)
  Equal.trans(Nat,from,start,result,
    Equal.sym(Nat,start,from,Dot.project(~Step,~Laws.Scan,~starts,~Laws.count,~step_weight,~Laws.scan_weight,~start_weight,step,size)),
    Equal.trans(Nat,start,sum,result,
      Dot.congruent(~Step,~start_bin,~(s => h => p => Nat.add(keep_child(s,h,p),sibling_bin(s,h,p))),~step_weight,~start_bins,step,size),
      Equal.trans(Nat,sum,Nat.add(left,right),result,Dot.add_dot(~Step,~keep_child,~sibling_bin,~step_weight,step,size),
        Eq.sum_exact(left,right,Leaf.keep(gate,child),sibling,
          Equal.trans(Nat,left,Leaf.keep(gate,child_dot),Leaf.keep(gate,child),
            Leaf.keep_dot(~Step,~child_bin,~step_weight,~open_child,step,size),
            Equal.cong(Nat,Nat,n => Leaf.keep(gate,n),child_dot,child,
              Dot.project(~Step,~Laws.Scan,~children,~Laws.count,~step_weight,~Laws.scan_weight,~child_weight,step,size))),
          Dot.project(~Step,~Laws.Scan,~siblings,~Laws.count,~step_weight,~Laws.scan_weight,~sibling_weight,step,size)))))

def weighted_at(+scan: Laws.Scan) -> Nat:
  Laws.Scan{Laws.Leaf{model,cap,border,cursor},stages,options} = scan
  Schedule.weighted(model,cap,border,stages,options,cursor)

def weighted_step(+step: Step) ->
  {Nat.add(Leaf.keep(open_child(step),weighted_at(children(step))),weighted_at(siblings(step))) ==
    weighted_at(starts(step)) : Nat}:
  Step{+model,+cap,+border,+cursor,+all,+shapes,+tail,+head,+later} = step
  +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
  +left = weighted_at(children(step))
  +right = weighted_at(siblings(step))
  +a = Raw.branch(blocked,_ => left)
  +b = Leaf.keep(Bool.not(blocked),left)
  Equal.cong(Nat,Nat,n => Nat.add(n,right),b,a,Equal.sym(Nat,a,b,branch_keep(blocked,left)))

def stitch(+step: Step,+size: Nat,checked: {Laws.total(children(step),size) == weighted_at(children(step)) : Nat},
  remaining: {Laws.total(siblings(step),size) == weighted_at(siblings(step)) : Nat}) ->
  {Laws.total(starts(step),size) == weighted_at(starts(step)) : Nat}:
  +gate = open_child(step)
  +left = Laws.total(children(step),size)
  +right = Laws.total(siblings(step),size)
  +paid = weighted_at(children(step))
  +other = weighted_at(siblings(step))
  +part = Nat.add(Leaf.keep(gate,left),right)
  +recombined = Nat.add(Leaf.keep(gate,paid),other)
  +goal = weighted_at(starts(step))
  Equal.trans(Nat,Laws.total(starts(step),size),part,goal,split_total(step,size),
    Equal.trans(Nat,part,recombined,goal,Eq.sum_exact(Leaf.keep(gate,left),right,Leaf.keep(gate,paid),other,
      Equal.cong(Nat,Nat,n => Leaf.keep(gate,n),left,paid,checked),remaining),weighted_step(step)))

def sum_bins(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,
  +options: +List<Upper.Byte>,+cursor: Upper.Cursor,+fit: Fit.Fits(Forward.holes(cursor),stages),
  +stages_fit: Fit.StageFit(stages), +bounded: {Upper.bytes_bounded(options) == True{} : Bool}) ->
  {Laws.total(Laws.Scan{Laws.Leaf{model,cap,border,cursor},stages,options},1n+Nat.min(70n,cap)) ==
    Schedule.weighted(model,cap,border,stages,options,cursor) : Nat}:
  match stages options:
    case Nil{} _: sum_leaf(model,cap,border,cursor,options,fit)
    case Con{+stage,+tail} Nil{}: empty_options(Laws.Leaf{model,cap,border,cursor},stage,tail,1n+Nat.min(70n,cap))
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+cost,+cells},+later}:
      (_,+child_fit) = stages_fit
      +head : Upper.Byte = Upper.Byte{bits,cost,cells}
      +step : Step = Step{model,cap,border,cursor,all,shapes,tail,head,later}
      +cost_fits = Nat.is_le(cost,7n)
      +later_fit = Upper.bytes_bounded(later)
      +room = Budget.spend(cursor,head,Upper.Stage{all,shapes},tail,Logic.and_left(cost_fits,later_fit,bounded),fit)
      stitch(step,1n+Nat.min(70n,cap),
        sum_bins(model,cap,border,tail,Upper.head_options(tail),Upper.join(cursor,head),room,child_fit,Budget.head_bound(tail,child_fit)),
        sum_bins(model,cap,border,Con{Upper.Stage{all,shapes},tail},later,cursor,fit,stages_fit,Logic.and_right(cost_fits,later_fit,bounded)))

def Laws.codec_roof_canonical_histogram_weight_exact(model,cap,border,stages,fit,bounded):
  sum_bins(model,cap,border,stages,Upper.head_options(stages),Upper.initial(),fit,bounded,Budget.head_bound(stages,bounded))
