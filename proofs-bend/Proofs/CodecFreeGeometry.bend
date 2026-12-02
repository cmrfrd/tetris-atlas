import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecFreeGeometryLaws.bend as Laws
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeReplay.bend as ReplayProof
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecFreeRowsLaws.bend as FreeLaws
import ./CodecResidual.bend as ResidualProof
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowSweepReplayLaws.bend as Tracked

def zero_match(+n: Nat,+word: Word(n)) ->
  {Match.same_word(n,word,Word.zero(n)) == Nat.is_eq(Cells.count(n,word),0n) : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},tail}: zero_match(k,tail)
    case 1n++k WCon{True{},_}: ResidualProof.reject_language(k,Word.zero(k))

def keep_empty(+n: Nat,+zero: Bool,+one: Bool,+full: Bool,+here: Bool,+above: Bool,fill: Bool,+cells: Word(n)) ->
  {Replay.keep_zero(n,Free.Row{zero,one,full,here,above},WCon{fill,cells}) ==
    Bool.and(Bool.and(Tracked.allowed(Free.Row{zero,one,full,here,above},fill),Bool.not(here)),
      Nat.is_eq(Cells.count(1n+n,WCon{fill,cells}),0n)) : Bool}:
  match fill:
    case False{}:
      +allow = Bool.and(zero,Bool.not(here))
      +word : Word(1n+n) = WCon{False{},cells}
      Equal.cong(Bool,Bool,Bool.and(allow),Match.same_word(1n+n,word,Word.zero(1n+n)),
        Nat.is_eq(Cells.count(n,cells),0n),zero_match(1n+n,word))
    case True{}:
      +options : Free.Row = Free.Row{zero,one,full,here,above}
      +same = Match.same_word(1n+n,WCon{True{},cells},Word.zero(1n+n))
      +gate = Free.may_be_empty(options)
      +wanted = Bool.and(one,Bool.not(here))
      Equal.trans(Bool,Bool.and(gate,same),Bool.and(gate,False{}),Bool.and(wanted,False{}),
        Equal.cong(Bool,Bool,Bool.and(gate),same,False{},zero_match(1n+n,WCon{True{},cells})),
        Equal.trans(Bool,Bool.and(gate,False{}),False{},Bool.and(wanted,False{}),
          Equal.sym(Bool,False{},Bool.and(gate,False{}),A.and_false(gate)),A.and_false(wanted)))

def distribute(+test: Bool,+active: Bool,+above: Bool,+here: Bool,+empty: Bool) ->
  {Bool.and(test,Bool.or(active,Bool.and(Bool.not(above),Bool.and(Bool.not(here),empty)))) ==
    Bool.or(Bool.and(test,active),Bool.and(Bool.not(above),Bool.and(Bool.and(test,Bool.not(here)),empty))) : Bool}:
  match test above:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def physical(+n: Nat,+row: Free.Row,+fill: Bool,+cells: Word(n),+above: Bool,+full: Bool,+here: Bool,
  aligned: {Copies.started_test(n,row,fill,cells) ==
    Bool.and(Tracked.allowed(row,fill),Free.allows_row(1n+n,Cells.count(1n+n,WCon{fill,cells}),full,here,True{})) : Bool},
  empty_gate: {Replay.keep_zero(n,row,WCon{fill,cells}) ==
    Bool.and(Bool.and(Tracked.allowed(row,fill),Bool.not(here)),Nat.is_eq(Cells.count(1n+n,WCon{fill,cells}),0n)) : Bool}) ->
  {Bool.and(Tracked.allowed(row,fill),Free.allows_row(1n+n,Cells.count(1n+n,WCon{fill,cells}),full,here,above)) ==
    Bool.or(Copies.started_test(n,row,fill,cells),Bool.and(Bool.not(above),Replay.keep_zero(n,row,WCon{fill,cells}))) : Bool}:
  +count = Cells.count(1n+n,WCon{fill,cells})
  +allow = Tracked.allowed(row,fill)
  +solid = Free.allows_row(1n+n,count,full,here,True{})
  +empty = Nat.is_eq(count,0n)
  +entry = Bool.and(allow,Free.allows_row(1n+n,count,full,here,above))
  +split = Bool.and(allow,Bool.or(solid,Bool.and(Bool.not(above),Bool.and(Bool.not(here),empty))))
  +start = Copies.started_test(n,row,fill,cells)
  +keep = Replay.keep_zero(n,row,WCon{fill,cells})
  +not_above = Bool.not(above)
  +zero = Bool.and(Bool.and(allow,Bool.not(here)),empty)
  +started = Bool.and(allow,solid)
  +distributed = Bool.or(started,Bool.and(not_above,zero))
  +expected = Bool.or(start,Bool.and(not_above,keep))
  Equal.trans(Bool,entry,split,expected,
    Equal.cong(Bool,Bool,Bool.and(allow),Free.allows_row(1n+n,count,full,here,above),
      Bool.or(solid,Bool.and(not_above,Bool.and(Bool.not(here),empty))),FreeLaws.codec_free_row_gate_exact(n,count,full,here,above)),
    Equal.trans(Bool,split,distributed,expected,distribute(allow,solid,above,here,empty),
      Equal.trans(Bool,distributed,Bool.or(start,Bool.and(not_above,zero)),expected,
        Equal.cong(Bool,Bool,b => Bool.or(b,Bool.and(not_above,zero)),started,start,Equal.sym(Bool,start,started,aligned)),
        Equal.cong(Bool,Bool,b => Bool.or(start,Bool.and(not_above,b)),zero,keep,Equal.sym(Bool,keep,zero,empty_gate)))))

def Laws.codec_free_replay_geometry_gate(n,options,fill,cells,pending_above):
  match options fill:
    case Free.Row{+zero,+one,+full,+here,+above} False{}:
      physical(n,Free.Row{zero,one,full,here,above},False{},cells,Bool.or(above,pending_above),full,here,{==},
        keep_empty(n,zero,one,full,here,above,False{},cells))
    case Free.Row{+zero,+one,+full,+here,+above} True{}:
      physical(n,Free.Row{zero,one,full,here,above},True{},cells,Bool.or(above,pending_above),full,here,{==},
        keep_empty(n,zero,one,full,here,above,True{},cells))

def transition_mass(prior: Replay.Status,+start: Bool,+keep: Bool,+next: Nat) ->
  {Replay.mass(Replay.step(prior,start,keep,next)) ==
    Bool.pick(Nat,Bool.or(start,Bool.and(Replay.leading(prior),keep)),Replay.mass(prior),0n) : Nat}:
  match prior start keep:
    case Replay.Rejected{} _ _:
      +test = Bool.or(start,False{})
      Equal.sym(Nat,Bool.pick(Nat,test,0n,0n),0n,ReplayProof.pick_zero(test))
    case Replay.Leading{} True{} _: {==}
    case Replay.Leading{} False{} True{}: {==}
    case Replay.Leading{} False{} False{}: {==}
    case Replay.Started{_} True{} _: {==}
    case Replay.Started{_} False{} _: {==}

def align_phase(+options: Free.Row,+pending_above: Bool,prior: Replay.Status,+start: Bool,+keep: Bool,aligned: Laws.Phase(options,pending_above,prior)) ->
  {Bool.pick(Nat,Bool.or(start,Bool.and(Replay.leading(prior),keep)),Replay.mass(prior),0n) ==
    Bool.pick(Nat,Bool.or(start,Bool.and(Bool.not(Laws.occupied_before(options,pending_above)),keep)),Replay.mass(prior),0n) : Nat}:
  match prior:
    case Replay.Rejected{}:
      +common = Bool.not(Laws.occupied_before(options,pending_above))
      +a = Bool.or(start,False{})
      +b = Bool.or(start,Bool.and(common,keep))
      Equal.trans(Nat,Bool.pick(Nat,a,0n,0n),0n,Bool.pick(Nat,b,0n,0n),
        ReplayProof.pick_zero(a),Equal.sym(Nat,Bool.pick(Nat,b,0n,0n),0n,ReplayProof.pick_zero(b)))
    case Replay.Leading{}:
      +common = Bool.not(Laws.occupied_before(options,pending_above))
      Equal.cong(Bool,Nat,b => Bool.pick(Nat,Bool.or(start,Bool.and(b,keep)),1n,0n),True{},common,aligned({==}))
    case Replay.Started{_}:
      +common = Bool.not(Laws.occupied_before(options,pending_above))
      Equal.cong(Bool,Nat,b => Bool.pick(Nat,Bool.or(start,Bool.and(b,keep)),1n,0n),False{},common,aligned({==}))

def Laws.codec_free_replay_aligned_step(n,quota,options,fill,cells,pending_above,prior,aligned):
  +word : Word(1n+n) = WCon{fill,cells}
  +start = Copies.started_test(n,options,fill,cells)
  +keep = Replay.keep_zero(n,options,word)
  +next = Nat.mod(Nat.add(Replay.residue(prior),Cells.count(1n+n,word)),1n+quota)
  +mass = Replay.mass(prior)
  +original = Bool.or(start,Bool.and(Replay.leading(prior),keep))
  +physical = Bool.or(start,Bool.and(Bool.not(Laws.occupied_before(options,pending_above)),keep))
  +checked = Laws.with_above(n,options,fill,cells,pending_above)
  +expected = Bool.pick(Nat,checked,mass,0n)
  Equal.trans(Nat,Replay.mass(Replay.row_step(n,quota,options,fill,cells,prior)),Bool.pick(Nat,original,mass,0n),expected,
    transition_mass(prior,start,keep,next),
    Equal.trans(Nat,Bool.pick(Nat,original,mass,0n),Bool.pick(Nat,physical,mass,0n),expected,
      align_phase(options,pending_above,prior,start,keep,aligned),
      Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,mass,0n),physical,checked,
        Equal.sym(Bool,checked,physical,Laws.codec_free_replay_geometry_gate(n,options,fill,cells,pending_above)))))
