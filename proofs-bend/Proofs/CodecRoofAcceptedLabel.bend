import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Native
import ./Arithmetic.bend as A
import ./CodecRoofAcceptedLabelLaws.bend as Laws
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBinGateLaws.bend as Upper
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofPairMembership.bend as MemberProof
import ./CodecRoofPairMembershipLaws.bend as Member
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperPhysicalBinLaws.bend as Physical
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq

def bounded_result(+border: Frontier.Border,result: Maybe<&2,Native.Cursor>,+metrics: Options.Metrics,
  measured: Trace.Measured(result,metrics),active: {Upper.geometry(border,result) == True{} : Bool}) ->
  {Nat.is_le(Member.holes(metrics),70n) == True{} : Bool}:
  match result metrics:
    case None{} Options.Metrics{holes,cells}: Empty.absurd({Nat.is_le(holes,70n) == True{} : Bool},A.false_true(active))
    case Some{+cursor} Options.Metrics{+h,_}:
      ((holes,_),within) = measured
      A.le_left(Cursor.spent(cursor),h,70n,holes,within)

def border_of(plan: Frontier.Plan) -> Frontier.Border:
  Frontier.Plan{_,border} = plan
  border

def plan_bound(+prefix: +List<Bool>,plan: Frontier.Plan,+top: Words.Layout(),
  active: {Upper.geometry(border_of(plan),Physical.trace(prefix,plan,top)) == True{} : Bool}) ->
  {Nat.is_le(Member.holes(Member.metrics(top)),70n) == True{} : Bool}:
  Frontier.Plan{+layers,+border} = plan
  +source : Frontier.Plan = Frontier.Plan{layers,border}
  bounded_result(border,Physical.trace(prefix,source,top),Member.metrics(top),
    Trace.codec_roof_prefix_upper_trace_metrics(prefix,source,top),active)

def capped(+area: Nat,+holes: Nat,+count: Nat,+parity: Nat,+cap: Nat,+modulus: Nat,
  accepted: {Budget.accepts(area,holes,count,parity,cap,modulus) == True{} : Bool}) ->
  {Nat.is_le(holes,cap) == True{} : Bool}:
  +vacancies = Nat.sub(area,count)
  +sum = Nat.add(holes,vacancies)
  +owns = A.le_left(Nat.add(holes,0n),holes,sum,A.add_zero(holes),A.add_left(holes,0n,vacancies,A.zero_le(vacancies)))
  A.le_trans(holes,sum,cap,owns,Eq.and_left(Nat.is_le(sum,cap),Nat.is_eq(Nat.mod(Nat.add(parity,count),modulus),0n),accepted))

def inactive(+area: Nat,+holes: Nat,+odd: Bool,+cap: Nat,+modulus: Nat,+pop: Maybe<&2,Nat>,bound: Bool) ->
  {Board.size(Bool.and(bound,Bool.and(False{},Member.lower_pass(area,cap,modulus,holes,odd,pop)))) == 0n : Nat}:
  match bound:
    case False{}: {==}
    case True{}: {==}

def none_allowed(bound: Bool,rows: Bool,+inside: Bool) ->
  {Board.size(Bool.and(bound,Bool.and(Bool.and(rows,inside),False{}))) == Board.size(Bool.and(rows,False{})) : Nat}:
  match bound rows inside:
    case False{} False{} _: {==}
    case False{} True{} _: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def keep_twice(rows: Bool) ->
  {Board.size(Bool.and(Bool.and(rows,True{}),True{})) == Board.size(Bool.and(rows,True{})) : Nat}:
  match rows:
    case False{}: {==}
    case True{}: {==}

def accepting(+holes: Nat,+cap: Nat,+rows: Bool,lower: Bool,
  geometric: {Nat.is_le(holes,70n) == True{} : Bool},
  budget: {lower == True{} : Bool} -> {Nat.is_le(holes,cap) == True{} : Bool}) ->
  {Board.size(Bool.and(Nat.is_le(holes,Terms.max_holes(cap)),Bool.and(Bool.and(rows,Nat.is_le(holes,cap)),lower))) ==
    Board.size(Bool.and(rows,lower)) : Nat}:
  match lower:
    case False{}: none_allowed(Nat.is_le(holes,Terms.max_holes(cap)),rows,Nat.is_le(holes,cap))
    case True{}:
      +cap_ok = budget({==})
      +within = A.min_lower(holes,70n,cap,geometric,cap_ok)
      %Equal.sym(Bool,Nat.is_le(holes,Terms.max_holes(cap)),True{},within) :
        {Board.size(Bool.and(_,Bool.and(Bool.and(rows,Nat.is_le(holes,cap)),True{}))) == Board.size(Bool.and(rows,True{})) : Nat}
      Equal.trans(Nat,Board.size(Bool.and(Bool.and(rows,Nat.is_le(holes,cap)),True{})),
        Board.size(Bool.and(Bool.and(rows,True{}),True{})),Board.size(Bool.and(rows,True{})),
        Equal.cong(Bool,Nat,flag => Board.size(Bool.and(Bool.and(rows,flag),True{})),Nat.is_le(holes,cap),True{},cap_ok),keep_twice(rows))

def active_pop(+area: Nat,+holes: Nat,+odd: Bool,+cap: Nat,+modulus: Nat,+rows: Bool,pop: Maybe<&2,Nat>,
  geometric: {Nat.is_le(holes,70n) == True{} : Bool}) ->
  {Board.size(Bool.and(Nat.is_le(holes,Terms.max_holes(cap)),Bool.and(Bool.and(rows,Nat.is_le(holes,cap)),Member.lower_pass(area,cap,modulus,holes,odd,pop)))) ==
    Board.size(Bool.and(rows,Member.lower_pass(area,cap,modulus,holes,odd,pop))) : Nat}:
  match pop:
    case None{}: none_allowed(Nat.is_le(holes,Terms.max_holes(cap)),rows,Nat.is_le(holes,cap))
    case Some{+count}:
      +parity = Terms.parity(odd)
      accepting(holes,cap,rows,Budget.accepts(area,holes,count,parity,cap,modulus),
        geometric,valid => capped(area,holes,count,parity,cap,modulus,valid))

def reduce(+area: Nat,+cap: Nat,+modulus: Nat,+prefix: +List<Bool>,+top: Words.Layout(),target: Sweep.Target,g: Bool,
  same: {Member.geometry(prefix,top) == g : Bool}) ->
  {Member.expected(area,cap,modulus,top,target,g) ==
    Board.size(Bool.and(g,Bool.and(Upper.rows(top),Member.lower_pass(area,cap,modulus,Member.holes(Member.metrics(top)),
      Member.parity(Member.metrics(top)),Member.population(target))))) : Nat}:
  match g:
    case False{}:
      +metric = Member.metrics(top)
      +h = Member.holes(metric)
      inactive(area,h,Member.parity(metric),cap,modulus,Member.population(target),Nat.is_le(h,Terms.max_holes(cap)))
    case True{}:
      +metric = Member.metrics(top)
      active_pop(area,Member.holes(metric),Member.parity(metric),cap,modulus,Upper.rows(top),Member.population(target),
        plan_bound(prefix,Frontier.compile(),top,same))

def Laws.codec_roof_expected_label_gate(area,cap,modulus,prefix,top,target):
  reduce(area,cap,modulus,prefix,top,target,Member.geometry(prefix,top),{==})
