import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecQuery.bend as Eq
import ./CodecRoofDot.bend as Dot
import ./CodecRoofForwardCount.bend as Charge
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofRelaxedBudget.bend as Coefficient
import ./CodecRoofRelaxedFold.bend as Fold
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRelaxedWeightLaws.bend as Laws
import ./CodecRoofScheduleBytes.bend as BytesProof
import ./CodecRoofScheduleBytesLaws.bend as Bytes
import ./CodecRoofStageBudget.bend as Fit
import ./CodecRoofTerminalBin.bend as Bin
import ./Equality.bend as Logic
import ./ParityResidue.bend as Residue

def zero_contribution(denied: Bool) -> {Fold.contribution(denied,0n) == 0n : Nat}:
  match denied:
    case True{}: {==}
    case False{}: {==}

def masked_zero(allowed: Bool,layout: +List<U32>) -> {Relaxed.mass(Relaxed.record(allowed,layout,0n,[])) == 0n : Nat}:
  match allowed layout:
    case False{} _: {==}
    case True{} Nil{}: {==}
    case True{} Con{_,_}: {==}

def over_leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,cursor: Upper.Cursor,+reversed: +List<U32>,
  over: {Nat.is_le(Forward.holes(cursor),cap) == False{} : Bool}) ->
  {Fold.count(Relaxed.Query{model,cap,border},[],[],cursor,reversed) == 0n : Nat}:
  Upper.Cursor{+shaft,+runs,+common,+occupied,+holes,+cells} = cursor
  +ready = Geometry.roof_only(cursor,border)
  +layout = List.reverse(&2,U32,reversed)
  +value = Budget.every(model,120n,120n,0n,holes,cells,cap,2n)
  Equal.trans(Nat,Relaxed.mass(Relaxed.record(ready,layout,value,[])),Relaxed.mass(Relaxed.record(ready,layout,0n,[])),0n,
    Equal.cong(Nat,Nat,n => Relaxed.mass(Relaxed.record(ready,layout,n,[])),value,0n,
      Coefficient.rejected_total(model,120n,120n,0n,holes,cells,cap,over)),masked_zero(ready,layout))

def zero_choice(+denied: Bool,+amount: Nat,empty: {amount == 0n : Nat}) -> {Fold.contribution(denied,amount) == 0n : Nat}:
  Equal.trans(Nat,Fold.contribution(denied,amount),Fold.contribution(denied,0n),0n,
    Equal.cong(Nat,Nat,n => Fold.contribution(denied,n),amount,0n,empty),zero_contribution(denied))

def over_cap(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+reversed: +List<U32>,+over: {Nat.is_le(Forward.holes(cursor),cap) == False{} : Bool}) ->
  {Fold.count(Relaxed.Query{model,cap,border},stages,options,cursor,reversed) == 0n : Nat}:
  match stages options:
    case Nil{} _: over_leaf(model,cap,border,cursor,reversed,over)
    case Con{Upper.Stage{_,_},_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+cost,+cells},+later}:
      +query : Relaxed.Query = Relaxed.Query{model,cap,border}
      +byte : Upper.Byte = Upper.Byte{bits,cost,cells}
      +path : +List<U32> = Con{bits,reversed}
      +child = Upper.join(cursor,byte)
      +child_options = Upper.head_options(tail)
      +denied = Relaxed.blocked(query,cursor,byte,shapes)
      +part = Fold.count(query,tail,child_options,child,path)
      +rest = Fold.count(query,stages,later,cursor,reversed)
      +expanded = Nat.add(Fold.contribution(denied,part),rest)
      Equal.trans(Nat,Fold.count(query,stages,options,cursor,reversed),expanded,0n,
        Fold.expanded(query,all,shapes,tail,bits,cost,cells,later,cursor,reversed),
        Eq.sum_exact(Fold.contribution(denied,part),rest,0n,0n,
          zero_choice(denied,part,over_cap(model,cap,border,tail,child_options,child,path,Charge.child_over(cursor,byte,cap,over))),
          over_cap(model,cap,border,stages,later,cursor,reversed,over)))

def within_terminal(+holes: Nat,+cap: Nat,+valid: {Nat.is_le(holes,70n) == True{} : Bool},
  +allowed: {Nat.is_le(holes,cap) == True{} : Bool}) ->
  {Nat.is_lt(holes,Laws.reserved(cap)) == True{} : Bool}:
  A.le_lt(holes,Nat.min(70n,cap),A.min_lower(holes,70n,cap,valid,allowed))

def picked_zero(test: Bool) -> {Bool.pick(Nat,test,0n,0n) == 0n : Nat}:
  match test:
    case False{}: {==}
    case True{}: {==}

def full_point(+model: Polynomial.Polynomial,+cap: Nat,+holes: Nat,+cells: Nat,fit: Bool,
  valid: {Nat.is_le(holes,70n) == True{} : Bool},+bounded: {Nat.is_le(holes,cap) == fit : Bool}) ->
  {Budget.every(model,120n,120n,0n,holes,cells,cap,2n) ==
    Bool.pick(Nat,Nat.is_lt(holes,Laws.reserved(cap)),Laws.lower(model,cap,holes,Residue.bit(cells)),0n) : Nat}:
  match fit:
    case True{}:
      +lower = Laws.lower(model,cap,holes,Residue.bit(cells))
      +result = Bool.pick(Nat,Nat.is_lt(holes,Laws.reserved(cap)),lower,0n)
      Equal.trans(Nat,Budget.every(model,120n,120n,0n,holes,cells,cap,2n),lower,result,
        Coefficient.parity_total(model,120n,120n,0n,holes,cells,cap),
        Equal.cong(Bool,Nat,ok => Bool.pick(Nat,ok,lower,0n),True{},Nat.is_lt(holes,Laws.reserved(cap)),
          Equal.sym(Bool,Nat.is_lt(holes,Laws.reserved(cap)),True{},within_terminal(holes,cap,valid,bounded))))
    case False{}:
      +test = Nat.is_lt(holes,Laws.reserved(cap))
      +lower = Laws.lower(model,cap,holes,Residue.bit(cells))
      +result = Bool.pick(Nat,test,lower,0n)
      +bit = Bool.pick(Nat,Residue.bit(cells),1n,0n)
      Equal.trans(Nat,Budget.every(model,120n,120n,0n,holes,cells,cap,2n),0n,result,
        Coefficient.rejected_total(model,120n,120n,0n,holes,cells,cap,bounded),
        Equal.sym(Nat,result,0n,Equal.trans(Nat,result,Bool.pick(Nat,test,0n,0n),0n,
          Equal.cong(Nat,Nat,n => Bool.pick(Nat,test,n,0n),lower,0n, Coefficient.rejected_total(model,120n,120n,0n,holes,bit,cap,bounded)),
          picked_zero(test))))

def guarded_value(denied: Bool,fit: Bool,+whole: Nat,+labelled: Nat,
  +same: {whole == labelled : Nat},over: {fit == False{} : Bool} -> {whole == 0n : Nat}) ->
  {Fold.contribution(denied,whole) == Fold.contribution(Bool.or(denied,Bool.not(fit)),labelled) : Nat}:
  match denied fit:
    case True{} _: {==}
    case False{} True{}: same
    case False{} False{}: over({==})

def head_bound(stages: +List<Upper.Stage>,checked: Fit.StageFit(stages)) ->
  {Upper.bytes_bounded(Upper.head_options(stages)) == True{} : Bool}:
  match stages:
    case Nil{}: {==}
    case Con{Upper.Stage{_,_},_}:
      (head,_) = checked
      head

def next_holes(cursor: Upper.Cursor,byte: Upper.Byte) ->
  {Nat.add(Forward.holes(cursor),Upper.byte_cost(byte)) == Forward.holes(Upper.join(cursor,byte)) : Nat}:
  match cursor byte:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} Upper.Byte{_,_,_}: {==}

def spend(+cursor: Upper.Cursor,+byte: Upper.Byte,+stage: Upper.Stage,+tail: +List<Upper.Stage>,
  cost: {Nat.is_le(Upper.byte_cost(byte),7n) == True{} : Bool},fit: Fit.Fits(Forward.holes(cursor),Con{stage,tail})) ->
  Fit.Fits(Forward.holes(Upper.join(cursor,byte)),tail):
  +before = Forward.holes(cursor)
  +extra = Upper.byte_cost(byte)
  +spent = Nat.add(before,extra)
  +next = Forward.holes(Upper.join(cursor,byte))
  +rest = Fit.charge(tail)
  +charged = Nat.add(before,7n)
  +bound = A.add_right(spent,charged,rest,A.add_left(before,extra,7n,cost))
  +room = A.le_trans(Nat.add(spent,rest),Nat.add(charged,rest),70n,bound,Fit.after_charge(before,stage,tail,fit))
  A.le_left(Nat.add(spent,rest),Nat.add(next,rest),70n,
    Equal.cong(Nat,Nat,n => Nat.add(n,rest),spent,next,next_holes(cursor,byte)),room)


def recorded(+ready: Bool,layout: +List<U32>,value: Nat) -> Nat:
  Relaxed.mass(Relaxed.record(ready,layout,value,[]))

def record_dot(ready: Bool,layout: +List<U32>,+even: Nat,+odd: Nat,+tail: Nat,+we: Nat,+wo: Nat) ->
  {Nat.add(Nat.mul(recorded(ready,layout,even),we),Nat.add(Nat.mul(recorded(ready,layout,odd),wo),recorded(ready,layout,tail))) ==
    recorded(ready,layout,Nat.add(Nat.mul(even,we),Nat.add(Nat.mul(odd,wo),tail))) : Nat}:
  match ready layout:
    case False{} _: {==}
    case True{} Nil{}: {==}
    case True{} Con{_,_}:
      +a = Nat.mul(even,we)
      +b = Nat.mul(odd,wo)
      +c = Nat.add(tail,0n)
      +sum = Nat.add(a,Nat.add(b,tail))
      Equal.trans(Nat,Nat.add(Nat.mul(Nat.add(even,0n),we),Nat.add(Nat.mul(Nat.add(odd,0n),wo),c)),sum,Nat.add(sum,0n),
        Eq.sum_exact(Nat.mul(Nat.add(even,0n),we),Nat.add(Nat.mul(Nat.add(odd,0n),wo),c),a,Nat.add(b,tail),
          Equal.cong(Nat,Nat,n => Nat.mul(n,we),Nat.add(even,0n),even,A.add_zero(even)),
          Eq.sum_exact(Nat.mul(Nat.add(odd,0n),wo),c,b,tail,
            Equal.cong(Nat,Nat,n => Nat.mul(n,wo),Nat.add(odd,0n),odd,A.add_zero(odd)),A.add_zero(tail))),
        Equal.sym(Nat,Nat.add(sum,0n),sum,A.add_zero(sum)))

def at_leaf(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+options: +List<Upper.Byte>,+cursor: Upper.Cursor,+reversed: +List<U32>) -> Laws.Input:
  Laws.Input{model,cap,border,[],options,cursor,reversed}

def upper_parity(cursor: Upper.Cursor) -> Bool:
  Upper.Cursor{_,_,_,_,_,cells} = cursor
  Residue.bit(cells)

def last_dot(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+options: +List<Upper.Byte>,size: Nat,cursor: Upper.Cursor,+reversed: +List<U32>) ->
  {Laws.total(at_leaf(model,cap,border,options,cursor,reversed),size) ==
    recorded(Geometry.roof_only(cursor,border),List.reverse(&2,U32,reversed),
      Dot.picked(~Laws.Input,~Laws.lower_for,at_leaf(model,cap,border,options,cursor,reversed),size,Forward.holes(cursor),upper_parity(cursor))) : Nat}:
  match size cursor:
    case 0n _: Equal.sym(Nat,recorded(Geometry.roof_only(cursor,border),List.reverse(&2,U32,reversed),0n),0n,
      masked_zero(Geometry.roof_only(cursor,border),List.reverse(&2,U32,reversed)))
    case 1n++k Upper.Cursor{+shaft,+runs,+common,+occupied,+holes,+cells}:
      +input = at_leaf(model,cap,border,options,cursor,reversed)
      +ready = Geometry.roof_only(cursor,border)
      +layout = List.reverse(&2,U32,reversed)
      +bit = Residue.bit(cells)
      +even = Dot.delta(holes,bit,k,False{})
      +odd = Dot.delta(holes,bit,k,True{})
      +we = Laws.lower_for(input,k,False{})
      +wo = Laws.lower_for(input,k,True{})
      +me = Nat.mul(recorded(ready,layout,even),we)
      +mo = Nat.mul(recorded(ready,layout,odd),wo)
      +tail = Dot.picked(~Laws.Input,~Laws.lower_for,input,k,holes,bit)
      Equal.trans(Nat,Laws.total(input,1n+k),Nat.add(me,Nat.add(mo,recorded(ready,layout,tail))),
        recorded(ready,layout,Dot.picked(~Laws.Input,~Laws.lower_for,input,1n+k,holes,bit)),
        Equal.cong(Nat,Nat,n => Nat.add(me,Nat.add(mo,n)),Laws.total(input,k),recorded(ready,layout,tail),
          last_dot(model,cap,border,options,k,cursor,reversed)),
        record_dot(ready,layout,even,odd,tail,we,wo))

def leaf_total(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+options: +List<Upper.Byte>,cursor: Upper.Cursor,+reversed: +List<U32>,
  valid: Fit.Fits(Forward.holes(cursor),[])) ->
  {Fold.count(Relaxed.Query{model,cap,border},[],options,cursor,reversed) == Laws.total(at_leaf(model,cap,border,options,cursor,reversed),Laws.reserved(cap)) : Nat}:
  Upper.Cursor{+shaft,+runs,+common,+occupied,+holes,+cells} = cursor
  +input = at_leaf(model,cap,border,options,cursor,reversed)
  +size = Laws.reserved(cap)
  +allowed = Geometry.roof_only(cursor,border)
  +layout = List.reverse(&2,U32,reversed)
  +odd = Residue.bit(cells)
  +selected = Dot.picked(~Laws.Input,~Laws.lower_for,input,size,holes,odd)
  +weighted = Budget.every(model,120n,120n,0n,holes,cells,cap,2n)
  +result = Bool.pick(Nat,Nat.is_lt(holes,size),Laws.lower_for(input,holes,odd),0n)
  +fit = A.le_left(Nat.add(holes,0n),holes,70n,A.add_zero(holes),valid)
  +eq = Equal.trans(Nat,weighted,result,selected,full_point(model,cap,holes,cells,Nat.is_le(holes,cap),fit,{==}),
    Equal.sym(Nat,selected,result,Dot.point(~Laws.Input,~Laws.lower_for,input,size,holes,odd)))
  Equal.trans(Nat,recorded(allowed,layout,weighted),recorded(allowed,layout,selected),Laws.total(input,size),
    Equal.cong(Nat,Nat,n => recorded(allowed,layout,n),weighted,selected,eq),
    Equal.sym(Nat,Laws.total(input,size),recorded(allowed,layout,selected),last_dot(model,cap,border,options,size,cursor,reversed)))

type Step is Data:
  Step{model: Polynomial.Polynomial,cap: Nat,border: Frontier.Border,all: +List<Upper.Byte>,shapes: +List<Game.Shape>,
    tail: +List<Upper.Stage>,head: Upper.Byte,later: +List<Upper.Byte>,cursor: Upper.Cursor,reversed: +List<U32>}

def root(+step: Step) -> Laws.Input:
  Step{model,cap,border,all,shapes,tail,head,later,cursor,reversed} = step
  Laws.Input{model,cap,border,Con{Upper.Stage{all,shapes},tail},Con{head,later},cursor,reversed}

def children(+step: Step) -> Laws.Input:
  Step{model,cap,border,_,_,tail,+head,_,cursor,reversed} = step
  Upper.Byte{bits,_,_} = head
  Laws.Input{model,cap,border,tail,Upper.head_options(tail),Upper.join(cursor,head),Con{bits,reversed}}

def siblings_of(+step: Step) -> Laws.Input:
  Step{model,cap,border,all,shapes,tail,_,later,cursor,reversed} = step
  Laws.Input{model,cap,border,Con{Upper.Stage{all,shapes},tail},later,cursor,reversed}

def blocked_branch(+step: Step) -> Bool:
  Step{_,cap,border,_,shapes,_,head,_,cursor,_} = step
  Relaxed.blocked(Relaxed.Label{Bin.Bin{cap,border,0n,False{}}},cursor,head,shapes)

def weight_of(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Laws.lower_for(children(step),h,p)

def left_bin(+step: Step,+h: Nat,+p: Bool) -> Nat:
  Fold.contribution(blocked_branch(step),Laws.bins(children(step),h,p))

def row_step(+step: Step,+h: Nat,+p: Bool) ->
  {Laws.bins(root(step),h,p) == Nat.add(left_bin(step,h,p),Laws.bins(siblings_of(step),h,p)) : Nat}:
  Step{_,cap,border,all,shapes,tail,Upper.Byte{bits,cost,cells},later,cursor,reversed} = step
  Fold.expanded(Relaxed.Label{Bin.Bin{cap,border,h,p}},all,shapes,tail,bits,cost,cells,later,cursor,reversed)

def gate_sum(gate: Bool,+e: Nat,+o: Nat,+prior: Nat,+even: Nat,+odd: Nat) ->
  {Nat.add(Nat.mul(Fold.contribution(gate,e),even),
      Nat.add(Nat.mul(Fold.contribution(gate,o),odd),Fold.contribution(gate,prior))) ==
    Fold.contribution(gate,Nat.add(Nat.mul(e,even),Nat.add(Nat.mul(o,odd),prior))) : Nat}:
  match gate:
    case True{}: {==}
    case False{}: {==}

def gated_dot(+step: Step,size: Nat) ->
  {Dot.dot(~Step,~left_bin,~weight_of,step,size) == Fold.contribution(blocked_branch(step),Laws.total(children(step),size)) : Nat}:
  match size:
    case 0n: Equal.sym(Nat,Fold.contribution(blocked_branch(step),0n),0n,zero_contribution(blocked_branch(step)))
    case 1n++k:
      +input = children(step)
      +gate = blocked_branch(step)
      +e = Laws.bins(input,k,False{})
      +o = Laws.bins(input,k,True{})
      +we = weight_of(step,k,False{})
      +wo = weight_of(step,k,True{})
      +even = Nat.mul(left_bin(step,k,False{}),we)
      +odd = Nat.mul(left_bin(step,k,True{}),wo)
      +prior = Laws.total(input,k)
      Equal.trans(Nat,Dot.dot(~Step,~left_bin,~weight_of,step,1n+k),Nat.add(even,Nat.add(odd,Fold.contribution(gate,prior))),
        Fold.contribution(gate,Laws.total(input,1n+k)),
        Equal.cong(Nat,Nat,n => Nat.add(even,Nat.add(odd,n)),Dot.dot(~Step,~left_bin,~weight_of,step,k),
          Fold.contribution(gate,prior),gated_dot(step,k)),
        gate_sum(gate,e,o,prior,we,wo))

def root_weight(+step: Step,+h: Nat,+p: Bool) ->
  {weight_of(step,h,p) == Laws.lower_for(root(step),h,p) : Nat}:
  Step{_,_,_,_,_,_,Upper.Byte{_,_,_},_,_,_} = step
  {==}

def sibling_weight(+step: Step,+h: Nat,+p: Bool) ->
  {weight_of(step,h,p) == Laws.lower_for(siblings_of(step),h,p) : Nat}:
  Step{_,_,_,_,_,_,Upper.Byte{_,_,_},_,_,_} = step
  {==}

def sum_bins(+step: Step,+size: Nat) ->
  {Laws.total(root(step),size) ==
    Nat.add(Fold.contribution(blocked_branch(step),Laws.total(children(step),size)),Laws.total(siblings_of(step),size)) : Nat}:
  +root_sum = Laws.total(root(step),size)
  +lifted = Dot.dot(~Step,~(s => h => p => Laws.bins(root(s),h,p)),~weight_of,step,size)
  +combined = Dot.dot(~Step,~(s => h => p => Nat.add(left_bin(s,h,p),Laws.bins(siblings_of(s),h,p))),~weight_of,step,size)
  +a = Dot.dot(~Step,~left_bin,~weight_of,step,size)
  +b = Dot.dot(~Step,~(s => h => p => Laws.bins(siblings_of(s),h,p)),~weight_of,step,size)
  +weighted_child = Fold.contribution(blocked_branch(step),Laws.total(children(step),size))
  +other = Laws.total(siblings_of(step),size)
  Equal.trans(Nat,root_sum,lifted,Nat.add(weighted_child,other),
    Equal.sym(Nat,lifted,root_sum,Dot.project(~Step,~Laws.Input,~root,~Laws.bins,~weight_of,~Laws.lower_for,~root_weight,step,size)),
    Equal.trans(Nat,lifted,combined,Nat.add(weighted_child,other),
      Dot.congruent(~Step,~(s => h => p => Laws.bins(root(s),h,p)),~(s => h => p => Nat.add(left_bin(s,h,p),Laws.bins(siblings_of(s),h,p))),
        ~weight_of,~row_step,step,size),
      Equal.trans(Nat,combined,Nat.add(a,b),Nat.add(weighted_child,other),
        Dot.add_dot(~Step,~left_bin,~(s => h => p => Laws.bins(siblings_of(s),h,p)),~weight_of,step,size),
        Eq.sum_exact(a,b,weighted_child,other,gated_dot(step,size),Dot.project(~Step,~Laws.Input,~siblings_of,~Laws.bins,~weight_of,~Laws.lower_for,~sibling_weight,step,size)))))

def at_input(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,+options: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+reversed: +List<U32>) -> Laws.Input:
  Laws.Input{model,cap,border,stages,options,cursor,reversed}

def no_options(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stage: Upper.Stage,
  +tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+reversed: +List<U32>,size: Nat) ->
  {Laws.total(Laws.Input{model,cap,border,Con{stage,tail},[],cursor,reversed},size) == 0n : Nat}:
  match stage size:
    case Upper.Stage{_,_} 0n: {==}
    case Upper.Stage{_,_} 1n+k: no_options(model,cap,border,stage,tail,cursor,reversed,k)

def related(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,
  +cursor: Upper.Cursor,+reversed: +List<U32>,+fit: Fit.Fits(Forward.holes(cursor),stages),+checked: Fit.StageFit(stages),
  +bounded: {Upper.bytes_bounded(options) == True{} : Bool}) ->
  {Fold.count(Relaxed.Query{model,cap,border},stages,options,cursor,reversed) ==
    Laws.total(at_input(model,cap,border,stages,options,cursor,reversed),Laws.reserved(cap)) : Nat}:
  match stages options:
    case Nil{} _: leaf_total(model,cap,border,options,cursor,reversed,fit)
    case Con{Upper.Stage{+all,+shapes},+tail} Nil{}:
      +input = at_input(model,cap,border,stages,options,cursor,reversed)
      +size = Laws.reserved(cap)
      Equal.sym(Nat,Laws.total(input,size),0n,no_options(model,cap,border,Upper.Stage{all,shapes},tail,cursor,reversed,size))
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+cost,+cells},+later}:
      (_,+child_checked) = checked
      +stage : Upper.Stage = Upper.Stage{all,shapes}
      +byte : Upper.Byte = Upper.Byte{bits,cost,cells}
      +step : Step = Step{model,cap,border,all,shapes,tail,byte,later,cursor,reversed}
      +query : Relaxed.Query = Relaxed.Query{model,cap,border}
      +next = Upper.join(cursor,byte)
      +options_next = Upper.head_options(tail)
      +path : +List<U32> = Con{bits,reversed}
      +blocked = Relaxed.blocked(query,cursor,byte,shapes)
      +within = Nat.is_le(Nat.add(Forward.holes(cursor),cost),cap)
      +size = Laws.reserved(cap)
      +physical = Fold.count(query,tail,options_next,next,path)
      +child = Laws.total(children(step),size)
      +siblings = Fold.count(query,stages,later,cursor,reversed)
      +rest = Laws.total(siblings_of(step),size)
      +costs = Nat.is_le(cost,7n)
      +remaining = Upper.bytes_bounded(later)
      +next_fit = spend(cursor,byte,stage,tail,Logic.and_left(costs,remaining,bounded),fit)
      +other = related(model,cap,border,stages,later,cursor,reversed,fit,checked,Logic.and_right(costs,remaining,bounded))
      +kept = related(model,cap,border,tail,options_next,next,path,next_fit,child_checked,head_bound(tail,child_checked))
      +weighted = Nat.add(Fold.contribution(blocked,physical),siblings)
      +recombined = Nat.add(Fold.contribution(blocked_branch(step),child),rest)
      Equal.trans(Nat,Fold.count(query,stages,options,cursor,reversed),weighted,Laws.total(root(step),size),
        Fold.expanded(query,all,shapes,tail,bits,cost,cells,later,cursor,reversed),
        Equal.trans(Nat,weighted,recombined,Laws.total(root(step),size),
          Eq.sum_exact(Fold.contribution(blocked,physical),siblings,Fold.contribution(blocked_branch(step),child),rest,
            guarded_value(blocked,within,physical,child,kept,
              miss => over_cap(model,cap,border,tail,options_next,next,path,
                Equal.trans(Bool,Nat.is_le(Forward.holes(next),cap),within,False{},
                  Equal.cong(Nat,Bool,n => Nat.is_le(n,cap),Forward.holes(next),Nat.add(Forward.holes(cursor),cost),
                    Equal.sym(Nat,Nat.add(Forward.holes(cursor),cost),Forward.holes(next),next_holes(cursor,byte))),miss))),
            other),
          Equal.sym(Nat,Laws.total(root(step),size),recombined,sum_bins(step,size))))

def Laws.codec_roof_relaxed_weighted_bins(schedule,model,cap,border,fits,small):
  related(model,cap,border,schedule,Upper.head_options(schedule),Upper.initial(),[],fits,small,head_bound(schedule,small))

def Laws.codec_roof_relaxed_masked_weighted_bins(fixed,ones,zeros,plans,model,cap,border,width):
  Laws.codec_roof_relaxed_weighted_bins(Upper.stages(Bound.columns(fixed,ones,zeros),plans),model,cap,border,
    Fit.masked_budget(fixed,ones,zeros,plans,width),Bytes.codec_roof_masked_schedule_bytes_bounded(fixed,ones,zeros,plans))

def Laws.codec_roof_relaxed_weighted_readout_order(model,cap,border,schedule):
  +input : Laws.Input = Laws.Input{model,cap,border,schedule,Upper.head_options(schedule),Upper.initial(),[]}
  +size = Laws.reserved(cap)
  Equal.trans(Nat,Laws.native_order(model,cap,border,schedule),Laws.total(input,Nat.add(size,0n)),Laws.dot(model,cap,border,schedule),
    Dot.readout_exact(~Laws.Input,~Laws.bins,~Laws.lower_for,input,size,0n,0n,{==}),
    Equal.cong(Nat,Nat,n => Laws.total(input,n),Nat.add(size,0n),size,A.add_zero(size)))
