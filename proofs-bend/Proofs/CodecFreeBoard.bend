import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Factor
import ./CodecFreeBoardLaws.bend as Laws
import ./CodecFreeGeometry.bend as GeometryProof
import ./CodecFreeGeometryLaws.bend as Geometry
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRoofBandRows.bend as Band
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepBoardReplay.bend as BoardProof
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepOccurrence.bend as MatchProof
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepRowGateLaws.bend as RowGate
import ./CodecRowSweepRowPlane.bend as PlaneProof
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepSplitStepLaws.bend as Step
import ./CodecRowSweepTraceLaws.bend as Trace
import ./Equality.bend as Eq

def false_from_not(b: Bool,proof: {Bool.not(b) == True{} : Bool}) -> {b == False{} : Bool}:
  match b:
    case False{}: {==}
    case True{}: Equal.sym(Bool,False{},True{},proof)

def other_current(+n: Nat,+here: Bool,+word: Word(1n+n)) -> Bool:
  Bool.or(here,Masks.reduce(False{},1n+n,word))

def may_start(+n: Nat,+fill: Bool,+cells: Word(n),+enabled: Bool,+full: Bool,+here: Bool,
  checked: {Bool.and(enabled,Free.allows_row(1n+n,Cells.count(1n+n,WCon{fill,cells}),full,here,True{})) == True{} : Bool}) ->
  {other_current(n,here,WCon{fill,cells}) == True{} : Bool}:
  +word : Word(1n+n) = WCon{fill,cells}
  +count = Cells.count(1n+n,word)
  +test = Free.allows_row(1n+n,count,full,here,True{})
  +not_full = Bool.not(Bool.and(full,Nat.is_eq(count,1n+n)))
  +present = Bool.or(here,Nat.is_lt(0n,count))
  +before = Bool.or(present,False{})
  +next = other_current(n,here,word)
  Equal.trans(Bool,next,present,True{},
    Equal.cong(Bool,Bool,Bool.or(here),Masks.reduce(False{},1n+n,word),Nat.is_lt(0n,count),Band.row_nonempty(1n+n,word)),
    Equal.trans(Bool,present,before,True{},Equal.sym(Bool,before,present,PlaneProof.or_right_false(present)),
      Eq.and_right(not_full,before,Eq.and_right(enabled,test,checked))))

def may_keep(+n: Nat,+word: Word(1n+n),+allow_zero: Bool,+allow_one: Bool,+full: Bool,+here: Bool,+above: Bool,
  +accepted: {Replay.keep_zero(n,Free.Row{allow_zero,allow_one,full,here,above},word) == True{} : Bool}) ->
  {other_current(n,here,word) == False{} : Bool}:
  +may = Bool.and(allow_zero,Bool.not(here))
  +same = Match.same_word(1n+n,word,Word.zero(1n+n))
  +zero_word = MatchProof.word_sound(1n+n,word,Word.zero(1n+n),Eq.and_right(may,same,accepted))
  +empty_here = false_from_not(here,Eq.and_right(allow_zero,Bool.not(here),Eq.and_left(may,same,accepted)))
  +empty_pending = Equal.trans(Bool,Masks.reduce(False{},1n+n,word),Masks.reduce(False{},1n+n,Word.zero(1n+n)),False{},
    Equal.cong(Word(1n+n),Bool,w => Masks.reduce(False{},1n+n,w),word,Word.zero(1n+n),zero_word),PlaneProof.empty_reduce(1n+n))
  PlaneProof.or_cong(here,Masks.reduce(False{},1n+n,word),False{},False{},empty_here,empty_pending)

def selected_start(+n: Nat,fill: Bool,+cells: Word(n),+zero: Bool,+one: Bool,+full: Bool,+here: Bool,+above: Bool,
  checked: {Copies.started_test(n,Free.Row{zero,one,full,here,above},fill,cells) == True{} : Bool}) ->
  {other_current(n,here,WCon{fill,cells}) == True{} : Bool}:
  match fill:
    case False{}: may_start(n,False{},cells,zero,full,here,checked)
    case True{}: may_start(n,True{},cells,one,full,here,checked)

def phase_model(prior: Replay.Status,+above: Bool,+now: Bool,+start: Bool,+keep: Bool,+next: Nat,
  check_prior: {Laws.phase(prior,above) == True{} : Bool},
  started: {start == True{} : Bool} -> {now == True{} : Bool},
  leading: {keep == True{} : Bool} -> {now == False{} : Bool}) ->
  {Laws.phase(Replay.step(prior,start,keep,next),Bool.or(now,above)) == True{} : Bool}:
  match prior start keep:
    case Replay.Rejected{} _ _: {==}
    case Replay.Started{_} False{} _: {==}
    case Replay.Leading{} False{} False{}: {==}
    case Replay.Started{_} True{} _:
      Equal.cong(Bool,Bool,b => Bool.or(b,above),now,True{},started({==}))
    case Replay.Leading{} True{} _:
      Equal.cong(Bool,Bool,b => Bool.or(b,above),now,True{},started({==}))
    case Replay.Leading{} False{} True{}:
      Equal.cong(Bool,Bool,Bool.not,Bool.or(now,above),False{},
        PlaneProof.or_cong(now,above,False{},False{},leading({==}),false_from_not(above,check_prior)))

def row_phase(+n: Nat,+quota: Nat,+fill: Bool,+cells: Word(n),+prior: Replay.Status,+above: Bool,
  +zero: Bool,+one: Bool,+full: Bool,+here: Bool,+closed_above: Bool,known: {Laws.phase(prior,above) == True{} : Bool}) ->
  {Laws.phase(Replay.row_step(n,quota,Free.Row{zero,one,full,here,closed_above},fill,cells,prior),
    Bool.or(other_current(n,here,WCon{fill,cells}),above)) == True{} : Bool}:
  +word : Word(1n+n) = WCon{fill,cells}
  +options : Free.Row = Free.Row{zero,one,full,here,closed_above}
  +now = other_current(n,here,word)
  +start = Copies.started_test(n,options,fill,cells)
  +keep = Replay.keep_zero(n,options,word)
  +new = Nat.mod(Nat.add(Replay.residue(prior),Cells.count(1n+n,word)),1n+quota)
  phase_model(prior,above,now,start,keep,new,known,
    admitted => selected_start(n,fill,cells,zero,one,full,here,closed_above,admitted),
    empty => may_keep(n,word,zero,one,full,here,closed_above,empty))

def occupancy_step(+height: Nat,+done: Nat,+n: Nat,+closed: Word(done),+open: Word(1n+n),
  +above: Grid.Grid(height,done),+pending: Grid.Grid(height,1n+n)) ->
  {Laws.occupied(1n+height,done,n,Grid.Line{closed,above},Grid.Line{open,pending}) ==
    Bool.or(other_current(n,Masks.reduce(False{},done,closed),open),Laws.occupied(height,done,n,above,pending)) : Bool}:
  +a = Masks.reduce(False{},done,closed)
  +b = Plane.occupied(height,done,above)
  +c = Masks.reduce(False{},1n+n,open)
  +d = Plane.occupied(height,1n+n,pending)
  +physical = Laws.occupied(1n+height,done,n,Grid.Line{closed,above},Grid.Line{open,pending})
  Equal.trans(Bool,physical,Bool.or(Bool.or(a,b),Bool.or(c,d)),Bool.or(Bool.or(a,c),Bool.or(b,d)),
    PlaneProof.or_cong(Plane.occupied(1n+height,done,Grid.Line{closed,above}),Plane.occupied(1n+height,1n+n,Grid.Line{open,pending}),
      Bool.or(a,b),Bool.or(c,d),PlaneProof.occupied_lower(height,done,closed,above),PlaneProof.occupied_lower(height,1n+n,open,pending)),
    PlaneProof.or_cross(a,b,c,d))

def Laws.codec_free_board_phase(height,done,n,closed,pending,radix,context,at,aligned):
  match height closed pending:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+base,+higher} Grid.Line{WCon{+fill,+cells},+over}:
      (row,rest) = aligned
      +above = Laws.occupied(k,done,n,higher,over)
      +word : Word(1n+n) = WCon{fill,cells}
      +quota = Residue.quota(radix)
      +prior = Replay.replay(n,radix,context,Grid.row_words(k,1n+n,over),1n+at)
      +native = Trace.row(context,at)
      +zero = Fixed.allowed(native,False{})
      +one = Fixed.allowed(native,True{})
      +full = Masks.reduce(True{},done,base)
      +here = Masks.reduce(False{},done,base)
      +closed_above = Plane.occupied(k,done,higher)
      +decoded = Board.physical_row(done,k,base,higher,native)
      +actual = Replay.row_step(n,quota,native,fill,cells,prior)
      +logical = Replay.row_step(n,quota,decoded,fill,cells,prior)
      +occupied = Laws.occupied(1n+k,done,n,Grid.Line{base,higher},Grid.Line{word,over})
      +flags = Bool.or(other_current(n,here,word),above)
      Equal.trans(Bool,Laws.phase(actual,occupied),Laws.phase(logical,occupied),True{},
        Equal.cong(Free.Row,Bool,r => Laws.phase(Replay.row_step(n,quota,r,fill,cells,prior),occupied),native,decoded,row),
        Equal.trans(Bool,Laws.phase(logical,occupied),Laws.phase(logical,flags),True{},
          Equal.cong(Bool,Bool,Laws.phase(logical),occupied,flags,occupancy_step(k,done,n,base,word,higher,over)),
          row_phase(n,quota,fill,cells,prior,above,zero,one,full,here,closed_above,
            Laws.codec_free_board_phase(k,done,n,higher,over,radix,context,1n+at,rest))))

def phase_claim(prior: Replay.Status,+above: Bool,phase: {Laws.phase(prior,above) == True{} : Bool},live: {Replay.mass(prior) == 1n : Nat}) ->
  {Replay.leading(prior) == Bool.not(above) : Bool}:
  match prior:
    case Replay.Rejected{}: Empty.absurd({False{} == Bool.not(above) : Bool},Factor.impossible_zero(0n,live))
    case Replay.Leading{}: Equal.sym(Bool,Bool.not(above),True{},phase)
    case Replay.Started{_}:
      Equal.cong(Bool,Bool,Bool.not,True{},above,Equal.sym(Bool,above,True{},phase))

def native_phase(+height: Nat,+done: Nat,+n: Nat,+base: Word(done),+higher: Grid.Grid(height,done),+pending: Grid.Grid(height,1n+n),
  +native: Free.Row,+prior: Replay.Status,
  +aligned: {native == Board.physical_row(done,height,base,higher,native) : Free.Row},
  phase: {Laws.phase(prior,Laws.occupied(height,done,n,higher,pending)) == True{} : Bool}) ->
  Geometry.Phase(native,Plane.occupied(height,1n+n,pending),prior):
  +pend = Plane.occupied(height,1n+n,pending)
  +above = Laws.occupied(height,done,n,higher,pending)
  +decoded = Board.physical_row(done,height,base,higher,native)
  +actual = Geometry.occupied_before(native,pend)
  live =>
    Equal.trans(Bool,Replay.leading(prior),Bool.not(above),Bool.not(actual),phase_claim(prior,above,phase,live),
      Equal.cong(Free.Row,Bool,r => Bool.not(Geometry.occupied_before(r,pend)),decoded,native,
        Equal.sym(Free.Row,native,decoded,aligned)))

def full_gate(+n: Nat,+done: Nat,+height: Nat,+base: Word(done),+fill: Bool,+cells: Word(n),
  +higher: Grid.Grid(height,done),+pending: Grid.Grid(height,1n+n),+native: Free.Row,
  +aligned: {native == Board.physical_row(done,height,base,higher,native) : Free.Row}) ->
  {Geometry.with_above(n,native,fill,cells,Plane.occupied(height,1n+n,pending)) ==
    Bool.and(Fixed.allowed(native,fill),Step.physical(done,n,height,base,WCon{fill,cells},higher,pending)) : Bool}:
  +word : Word(1n+n) = WCon{fill,cells}
  +decoded = Board.physical_row(done,height,base,higher,native)
  +pend = Plane.occupied(height,1n+n,pending)
  +fixed = Fixed.allowed(native,fill)
  +logical_fixed = Fixed.allowed(decoded,fill)
  +above = Laws.occupied(height,done,n,higher,pending)
  +all = Masks.reduce(True{},done,base)
  +here = Masks.reduce(False{},done,base)
  +wide = Nat.add(done,1n+n)
  +joined = Prefix.join(done,1n+n,base,word)
  +occupied = Plane.occupied(height,wide,Plane.join_rows(height,done,1n+n,higher,pending))
  +actual = Geometry.with_above(n,native,fill,cells,pend)
  +middle = Geometry.with_above(n,decoded,fill,cells,pend)
  +split = Free.allows_row(1n+n,Cells.count(1n+n,word),all,here,above)
  +combined = Free.allows_row(wide,Cells.count(wide,joined),True{},False{},above)
  +target = Step.physical(done,n,height,base,word,higher,pending)
  +equal = Equal.trans(Bool,split,combined,target,RowGate.codec_row_sweep_split_row_gate(done,1n+n,base,word,above),
    Equal.cong(Bool,Bool,v => Free.allows_row(wide,Cells.count(wide,joined),True{},False{},v),above,occupied,
      Equal.sym(Bool,occupied,above,Plane.codec_row_sweep_split_occupancy(height,done,1n+n,higher,pending))))
  Equal.trans(Bool,actual,middle,Bool.and(fixed,target),
    Equal.cong(Free.Row,Bool,r => Geometry.with_above(n,r,fill,cells,pend),native,decoded,aligned),
    Band.and_cong(logical_fixed,split,fixed,target,
      Equal.cong(Free.Row,Bool,r => Fixed.allowed(r,fill),decoded,native,Equal.sym(Free.Row,native,decoded,aligned)),equal))

def flag_step(+fixed: Bool,+test: Bool,+geometry: Bool,+prior: Bool) ->
  {Bool.pick(Nat,Bool.and(fixed,test),Free.flag(Bool.and(geometry,prior)),0n) ==
    Free.flag(Bool.and(Bool.and(test,geometry),Bool.and(fixed,prior))) : Nat}:
  match fixed test geometry:
    case False{} False{} _: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def Laws.codec_free_board_admission(height,done,n,closed,pending,radix,context,at,aligned):
  match height closed pending:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+base,+higher} Grid.Line{WCon{+fill,+cells},+over}:
      (+row,+rest) = aligned
      +word : Word(1n+n) = WCon{fill,cells}
      +quota = Residue.quota(radix)
      +prior = Replay.replay(n,radix,context,Grid.row_words(k,1n+n,over),1n+at)
      +native = Trace.row(context,at)
      +pending_above = Plane.occupied(k,1n+n,over)
      +gate = Geometry.with_above(n,native,fill,cells,pending_above)
      +check = Step.physical(done,n,k,base,word,higher,over)
      +fixed = Fixed.allowed(native,fill)
      +before = Replay.mass(prior)
      +geometry = Board.board_geometry(k,done,n,higher,over)
      +prior_fixed = Fixed.fixed_cells(k,n,over,context,1n+at)
      +current = Replay.mass(Replay.row_step(n,quota,native,fill,cells,prior))
      +physical = Bool.and(fixed,check)
      +reference = Free.flag(Bool.and(geometry,prior_fixed))
      +target = Free.flag(Bool.and(Bool.and(check,geometry),Bool.and(fixed,prior_fixed)))
      +phase = Laws.codec_free_board_phase(k,done,n,higher,over,radix,context,1n+at,rest)
      Equal.trans(Nat,current,Bool.pick(Nat,gate,before,0n),target,
        Geometry.codec_free_replay_aligned_step(n,quota,native,fill,cells,pending_above,prior,native_phase(k,done,n,base,higher,over,native,prior,row,phase)),
        Equal.trans(Nat,Bool.pick(Nat,gate,before,0n),Bool.pick(Nat,physical,before,0n),target,
          Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,before,0n),gate,physical,full_gate(n,done,k,base,fill,cells,higher,over,native,row)),
          Equal.trans(Nat,Bool.pick(Nat,physical,before,0n),Bool.pick(Nat,physical,reference,0n),target,
            Equal.cong(Nat,Nat,v => Bool.pick(Nat,physical,v,0n),before,reference,
              Laws.codec_free_board_admission(k,done,n,higher,over,radix,context,1n+at,rest)),
            flag_step(fixed,check,geometry,prior_fixed))))
