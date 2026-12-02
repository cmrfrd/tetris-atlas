import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeBoard.bend as BoardProof
import ./CodecFreeBoardLaws.bend as Board
import ./CodecFreeBoardResidueLaws.bend as Laws
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeReplay.bend as ReplayProof
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecFactorOrder.bend as Factor
import ./CodecQuery.bend as Q
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepBoardReplayLaws.bend as Geometry
import ./CodecRowSweepOccurrence.bend as MatchProof
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepResidue.bend as CountProof
import ./CodecRowSweepResidueLaws.bend as Count
import ./CodecRowSweepTraceLaws.bend as Trace
import ./Equality.bend as Eq

def empty_count(+n: Nat,+options: Free.Row,+word: Word(1n+n),
  empty: {Replay.keep_zero(n,options,word) == True{} : Bool}) -> {Cells.count(1n+n,word) == 0n : Nat}:
  +zero = Word.zero(1n+n)
  +test = Match.same_word(1n+n,word,zero)
  Equal.trans(Nat,Cells.count(1n+n,word),Cells.count(1n+n,zero),0n,
    Equal.cong(Word(1n+n),Nat,w => Cells.count(1n+n,w),word,zero,
      MatchProof.word_sound(1n+n,word,zero,Eq.and_right(Free.may_be_empty(options),test,empty))),
    ReplayProof.count_zero(1n+n))

def zero_residue(+quota: Nat,+cells: Nat,zero: {cells == 0n : Nat}) ->
  {0n == Nat.mod(cells,1n+quota) : Nat}:
  Equal.cong(Nat,Nat,n => Nat.mod(n,1n+quota),0n,cells,Equal.sym(Nat,cells,0n,zero))

def new_residue(+quota: Nat,+prior: Nat,+cells: Nat,+recorded: Nat,
  exact: {recorded == Nat.mod(prior,1n+quota) : Nat}) ->
  {Nat.mod(Nat.add(recorded,cells),1n+quota) == Nat.mod(Nat.add(prior,cells),1n+quota) : Nat}:
  +mod = {1n+quota : Nat}
  +read = Nat.mod(prior,mod)
  Equal.trans(Nat,Nat.mod(Nat.add(recorded,cells),mod),Nat.mod(Nat.add(read,cells),mod),Nat.mod(Nat.add(prior,cells),mod),
    Equal.cong(Nat,Nat,r => Nat.mod(Nat.add(r,cells),mod),recorded,read,exact),
    Equal.sym(Nat,Nat.mod(Nat.add(prior,cells),mod),Nat.mod(Nat.add(read,cells),mod),CountProof.remainder_add(quota,prior,cells)))

def remember(prior: Replay.Status,start: Bool,keep: Bool,+quota: Nat,+cells: Nat,+previous: Nat,
  known: Laws.Records(prior,quota,previous),zero: {keep == True{} : Bool} -> {cells == 0n : Nat}) ->
  Laws.Records(Replay.step(prior,start,keep,Nat.mod(Nat.add(Replay.residue(prior),cells),1n+quota)),quota,Nat.add(previous,cells)):
  match prior start keep:
    case Replay.Rejected{} _ _: Unit{}
    case Replay.Started{residue} True{} _: new_residue(quota,previous,cells,residue,known)
    case Replay.Started{_} False{} _: Unit{}
    case Replay.Leading{} True{} _: new_residue(quota,previous,cells,0n,zero_residue(quota,previous,known))
    case Replay.Leading{} False{} True{}:
      Q.sum_exact(previous,cells,0n,0n,known,zero({==}))
    case Replay.Leading{} False{} False{}: Unit{}

def Laws.codec_free_replay_cells(n,radix,context,layout,at):
  match layout:
    case Nil{}: {==}
    case Con{WCon{+fill,+cells},+prior}:
      +word : Word(1n+n) = WCon{fill,cells}
      +state = Replay.replay(n,radix,context,prior,1n+at)
      +options = Trace.row(context,at)
      remember(state,Copies.started_test(n,options,fill,cells),Replay.keep_zero(n,options,word),Residue.quota(radix),
        Cells.count(1n+n,word),Count.cells(1n+n,prior),Laws.codec_free_replay_cells(n,radix,context,prior,1n+at),
        empty => empty_count(n,options,word,empty))

def pick_flag(flag: Bool) -> {Bool.pick(Nat,flag,1n,0n) == Free.flag(flag) : Nat}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def flag_filter(+accepted: Bool,+test: Bool,+filtered: Bool,
  check: {test == filtered : Bool}) ->
  {Bool.pick(Nat,test,Free.flag(accepted),0n) == Free.flag(Bool.and(accepted,filtered)) : Nat}:
  match accepted:
    case False{}: ReplayProof.pick_zero(test)
    case True{}:
      Equal.trans(Nat,Bool.pick(Nat,test,1n,0n),Free.flag(test),Free.flag(filtered),pick_flag(test),
        Equal.cong(Bool,Nat,Free.flag,test,filtered,check))

def select_remainder(status: Replay.Status,+need: Nat,+whole: Nat,+quota: Nat,+accepted: Bool,
  known: Laws.Records(status,quota,whole),exact: {Replay.mass(status) == Free.flag(accepted) : Nat}) ->
  {Bool.pick(Nat,Nat.is_eq(need,Replay.residue(status)),Replay.mass(status),0n) ==
    Free.flag(Bool.and(accepted,Nat.is_eq(need,Nat.mod(whole,1n+quota)))) : Nat}:
  match status accepted:
    case Replay.Rejected{} False{}: ReplayProof.pick_zero(Nat.is_eq(need,0n))
    case Replay.Rejected{} True{}:
      Empty.absurd({Bool.pick(Nat,Nat.is_eq(need,0n),0n,0n) == Free.flag(Nat.is_eq(need,Nat.mod(whole,1n+quota))) : Nat},
        Factor.impossible_zero(0n,exact))
    case Replay.Leading{} False{}:
      Empty.absurd({Bool.pick(Nat,Nat.is_eq(need,0n),1n,0n) == 0n : Nat},Factor.impossible_zero(0n,Equal.sym(Nat,1n,0n,exact)))
    case Replay.Started{+residue} False{}:
      Empty.absurd({Bool.pick(Nat,Nat.is_eq(need,residue),1n,0n) == 0n : Nat},Factor.impossible_zero(0n,Equal.sym(Nat,1n,0n,exact)))
    case Replay.Leading{} True{}:
      flag_filter(True{},Nat.is_eq(need,0n),Nat.is_eq(need,Nat.mod(whole,1n+quota)),
        Equal.cong(Nat,Bool,Nat.is_eq(need),0n,Nat.mod(whole,1n+quota),zero_residue(quota,whole,known)))
    case Replay.Started{+residue} True{}:
      flag_filter(True{},Nat.is_eq(need,residue),Nat.is_eq(need,Nat.mod(whole,1n+quota)),
        Equal.cong(Nat,Bool,Nat.is_eq(need),residue,Nat.mod(whole,1n+quota),known))

def Laws.codec_free_board_filter(height,done,n,closed,pending,radix,context,at,need,aligned):
  +layout = Grid.row_words(height,1n+n,pending)
  +status = Replay.replay(n,radix,context,layout,at)
  +allowed = Bool.and(Geometry.board_geometry(height,done,n,closed,pending),Fixed.fixed_cells(height,n,pending,context,at))
  select_remainder(status,need,Count.cells(1n+n,layout),Residue.quota(radix),allowed,
    Laws.codec_free_replay_cells(n,radix,context,layout,at),
    Board.codec_free_board_admission(height,done,n,closed,pending,radix,context,at,aligned))
