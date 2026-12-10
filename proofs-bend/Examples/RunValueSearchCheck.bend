import Base
import ../Training/Actor.bend as Actor
import ../Training/BoardEnvelope.bend as Envelope
import ../Training/Candidates.bend as Candidates
import ../Training/Train.bend as Train
import ../Tetris/Equality.bend as Equality
import ../Training/Model.bend as Model
import ../Training/Search.bend as Search
import ../Training/Reward.bend as Reward
import ../Training/Prior.bend as Prior
import ../Tetris/Game.bend as Game
import ../Tetris/Policy.bend as Policy

def check(ok: Bool, label: String) -> IO(Unit):
  match ok:
    case True{}: IO.print(label)
    case False{}:
      do IO<Unit>:
        Unit <- IO.print_err(String.append("failed: ",label))
        IO.exit(1)

def survives(outcome: Game.Outcome) -> Bool:
  match outcome:
    case Game.Played{state,lines}: True{}
    case _: False{}

def verify_opening(+turn: Game.Turn,result: Search.SearchResult) -> IO(Unit):
  match result:
    case Search.SearchResult{eval,seed,Some{move},+target,visits,True{}}:
      do IO<Unit>:
        Unit <- check(Nat.is_eq(visits,64n),"PUCT completed 64 simulations")
        Unit <- check(survives(Policy.play_move(turn,move)),"PUCT selected a successful placement")
        check(Bool.and(F32.is_ge(target,0.01),F32.is_le(target,1.0)),"PUCT backed up a bounded survival target")
    case _:
      check(False{},"opening prediction available")

def compare_backup(value: F32, reward: F32, forward: Model.Forward) -> IO(Unit):
  Model.Forward{weights,buffer,logit,active} = forward
  expected = F32.add(F32.mul(F32.sub(1.0,0.99),reward),F32.mul(0.99,Model.sigmoid(logit)))
  check(F32.is_le(F32.abs(F32.sub(value,expected)),0.000001),"one simulation backs up the placement reward and sole-draw child value")

def expected_child(turn: Maybe<&2,Game.Turn>, value: F32, reward: F32) -> IO(Unit):
  match turn:
    case Some{child}: compare_backup(value,reward,Model.forward(Model.init(19),child,Model.scratch()))
    case None{}: check(False{},"the sole remaining draw is available")

def verify_single_play(outcome: Game.Outcome, value: F32, reward: F32) -> IO(Unit):
  match outcome:
    case Game.Played{state,lines}: expected_child(Game.draw(state,Game.T{}),value,reward)
    case _: check(False{},"one simulation selected a successful move")

def verify_single_edge(turn: Game.Turn, reward: F32, result: Search.SearchResult) -> IO(Unit):
  match result:
    case Search.SearchResult{eval,seed,Some{move},value,1n,True{}}:
      verify_single_play(Policy.play_move(turn,move),value,reward)
    case _: check(False{},"one simulation completed")

def verify_backup(+turn: Game.Turn, objective: Reward.Objective, reward: F32) -> IO(Unit):
  verify_single_edge(turn,reward,Search.search(Search.Uniform{},1n,1n,turn,Search.Evaluation{Model.init(19),Model.scratch(),objective},215))

def verify_bag_quality() -> IO(Unit):
  +board : Game.Board = Game.Board{0,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575,1048575}
  check(F32.is_gt(Reward.quality(Game.State{board,2}),Reward.quality(Game.State{board,1})),
    "a narrow well keeps more options with an I draw than an O draw")

def check_observed_targets(targets: +List<Train.Sample>) -> Bool:
  match targets:
    case Con{Train.Sample{a,first},Con{Train.Sample{b,last},Con{Train.Sample{c,loss},Nil{}}}}:
      +step = F32.sub(1.0,0.99)
      +expected_last = F32.mul(step,0.98)
      expected_first = F32.add(F32.mul(step,0.95),F32.mul(0.99,expected_last))
      Bool.and(F32.is_eq(loss,0.0),Bool.and(F32.is_eq(last,expected_last),F32.is_eq(first,expected_first)))
    case _: False{}

def verify_observed_targets(+turn: Game.Turn) -> IO(Unit):
  +reverse_episode : +List<Train.Sample> = [Train.Sample{turn,0.0},Train.Sample{turn,0.98},Train.Sample{turn,0.95}]
  check(check_observed_targets(Actor.observed_returns(reverse_episode,0.0,[])),
    "quality targets discount future rewards and set top-out to zero")

def verify_placement_prior() -> IO(Unit):
  empty_o : Game.Turn = Game.Turn{Game.empty(),126,Game.O{}}
  floor_o : Game.State = Game.State{Game.Board{3,3,0,0,0,0,0,0,0,0},126}
  well_i : Game.Turn = Game.Turn{Game.Board{0,15,15,15,15,15,15,15,15,15},125,Game.I{}}
  do IO<Unit>:
    Unit <- check(Nat.is_eq(Prior.cost(empty_o,Policy.AtlasMove{Game.R0{},0n},floor_o,0n),133n),
      "placement prior counts a floor O and both board boundaries")
    check(Nat.is_eq(Prior.cost(well_i,Policy.AtlasMove{Game.R90{},0n},Game.State{Game.empty(),125},4n),103n),
      "placement prior credits all four eroded I cells in a four-line clear")

def verify_lines(episode: Actor.Episode) -> IO(Unit):
  Actor.Episode{seed,end,pieces,visits,samples,quality,lines} = episode
  check(Bool.and(Nat.is_eq(pieces,1n),Nat.is_eq(lines,4n)),"the final placement reports all four cleared lines")

def verify_final_clear() -> IO(Unit):
  +turn : Game.Turn = Game.Turn{Game.Board{0,15,15,15,15,15,15,15,15,15},125,Game.I{}}
  move : Policy.AtlasMove = Policy.AtlasMove{Game.R90{},0n}
  eval : Search.Evaluation = Search.Evaluation{Model.init(19),Model.scratch(),Reward.Survival{}}
  verify_lines(Actor.advance(Actor.Heuristic{},215,turn,1.0,0n,Policy.play_move(turn,move),eval,Actor.Streams{0,0},
    Actor.Statistics{0n,0n,[],None{},0n},state => scorer => rng => stats => Actor.finish(215,Actor.Horizon{},stats)))

def verify_terminal(result: Search.SearchResult) -> IO(Unit):
  match result:
    case Search.SearchResult{eval,seed,None{},target,0n,True{}}:
      check(F32.is_eq(target,0.0),"genuine terminal turn is zero without simulations")
    case _: check(False{},"terminal turn")

def verify_draws(draws: +List<Game.Turn>) -> Bool:
  match draws:
    case Con{Game.Turn{board,64,Game.T{}},Con{Game.Turn{last,16,Game.J{}},Nil{}}}: True{}
    case _: False{}

def starts() -> Game.Turn:
  Game.Turn{Game.empty(),126,Game.O{}}

def terminal() -> Game.Turn:
  Game.Turn{Game.Board{524288,262144,524288,262144,524288,262144,524288,262144,524288,262144},0,Game.O{}}

def turn_same(left: Game.Turn, right: Game.Turn) -> Bool:
  Game.Turn{a,am,ap} = left
  Game.Turn{b,bm,bp} = right
  Bool.and(Equality.state_same(Game.State{a,am},Game.State{b,bm}),
    U32.is_eq(Game.piece_mask(ap),Game.piece_mask(bp)))

def samples_same(left: +List<Train.Sample>, right: +List<Train.Sample>) -> Bool:
  match left right:
    case Nil{} Nil{}: True{}
    case Con{Train.Sample{a,x},xs} Con{Train.Sample{b,y},ys}:
      Bool.and(turn_same(a,b),Bool.and(U32.is_eq(F32.bits(x),F32.bits(y)),samples_same(xs,ys)))
    case _ _: False{}

def end_same(a: Actor.End, b: Actor.End) -> Bool:
  match a b:
    case Actor.TopOut{} Actor.TopOut{}: True{}
    case Actor.Horizon{} Actor.Horizon{}: True{}
    case Actor.Unknown{} Actor.Unknown{}: True{}
    case _ _: False{}

def quality_same(left: Maybe<&2,F32>, right: Maybe<&2,F32>) -> Bool:
  match left right:
    case None{} None{}: True{}
    case Some{a} Some{b}: U32.is_eq(F32.bits(a),F32.bits(b))
    case _ _: False{}

def episodes_same(left: +List<Actor.Episode>, right: +List<Actor.Episode>) -> Bool:
  match left right:
    case Nil{} Nil{}: True{}
    case Con{Actor.Episode{seed_a,end_a,pieces_a,sims_a,sa,qa,lines_a},tail_a} Con{Actor.Episode{seed_b,end_b,pieces_b,sims_b,sb,qb,lines_b},tail_b}:
      Bool.and(U32.is_eq(seed_a,seed_b),Bool.and(end_same(end_a,end_b),Bool.and(Nat.is_eq(pieces_a,pieces_b),
        Bool.and(Nat.is_eq(sims_a,sims_b),Bool.and(Nat.is_eq(lines_a,lines_b),
          Bool.and(quality_same(qa,qb),Bool.and(samples_same(sa,sb),episodes_same(tail_a,tail_b))))))))
    case _ _: False{}

def verify_actors(+mode: Actor.PolicyMode, label: String) -> IO(Unit):
  a = Actor.group(2n,False{},mode,8n,279,Model.init(19))
  b = Actor.group(2n,True{},mode,8n,279,Model.init(19))
  check(episodes_same(a,b),label)

def fixture_outcome(board: Game.Board) -> Game.Outcome:
  Game.Played{Game.State{board,0},0n}

def verify_board_limits() -> IO(Unit):
  +limits : Envelope.Limits = Envelope.Bounded{4n,2n}
  +post_clear : Game.Turn = Game.Turn{Game.Board{1,3,3,3,3,3,3,3,3,2},0,Game.I{}}
  +vertical : Policy.AtlasMove = Policy.AtlasMove{Game.R90{},0n}
  do IO<Unit>:
    Unit <- check(survives(Envelope.restrict(limits,fixture_outcome(Game.Board{15,2,2,0,0,0,0,0,0,0}))),
      "height four and two holes across columns fit inclusive caps")
    Unit <- check(Bool.not(survives(Envelope.restrict(limits,fixture_outcome(Game.Board{31,0,0,0,0,0,0,0,0,0})))),
      "height five exceeds the height cap")
    Unit <- check(Bool.not(survives(Envelope.restrict(limits,fixture_outcome(Game.Board{8,0,0,0,0,0,0,0,0,0})))),
      "three holes in a column exceed the total hole cap")
    Unit <- check(Bool.not(survives(Envelope.play(Envelope.Bounded{3n,2n},post_clear,vertical))),
      "the vertical I still exceeds three rows after clearing")
    check(survives(Envelope.play(limits,post_clear,vertical)),
      "a drop that reaches five rows can clear down to four before filtering")

def verify_teacher_label(result: Search.SearchResult) -> IO(Unit):
  match result:
    case Search.SearchResult{eval,seed,Some{move},value,visits,True{}}:
      check(F32.is_eq(value,0.25),"teacher guarantees only the current I before the sole legal O draw")
    case _:
      check(False{},"teacher found the lone-row horizontal I")

def verify_teacher() -> IO(Unit):
  verify_teacher_label(Search.search_with_teacher(Envelope.Bounded{1n,0n},Search.Dellacherie{},16n,4n,
    Game.Turn{Game.empty(),Game.piece_mask(Game.O{}),Game.I{}},
    Search.Evaluation{Model.init(19),Model.scratch(),Reward.Quality{}},215))

def main() -> IO(Unit):
  do IO<Unit>:
    Unit <- check(verify_draws(Search.legal_draws(Game.pieces(),Game.State{Game.empty(),80})),"draws consume exactly the selected available piece")
    Unit <- check(Nat.is_eq(List.length(&2,Game.Turn,Search.legal_draws(Game.pieces(),Game.State{Game.empty(),0})),7n),"exhausted bag exposes all seven legal draws")
    Unit <- check(Bool.not(Candidates.verified(Candidates.propose(0.0,[starts()],Model.init(19)))),"exact verifier rejected a high-scoring incomplete support")
    Unit <- verify_backup(Game.Turn{Game.empty(),16,Game.O{}},Reward.Survival{},1.0)
    Unit <- verify_backup(Game.Turn{Game.empty(),16,Game.O{}},Reward.Quality{},0.998)
    Unit <- verify_bag_quality()
    Unit <- verify_observed_targets(starts())
    Unit <- verify_placement_prior()
    Unit <- verify_final_clear()
    Unit <- verify_terminal(Search.search(Search.Uniform{},64n,4n,terminal(),Search.Evaluation{Model.init(19),Model.scratch(),Reward.Survival{}},215))
    Unit <- verify_opening(starts(),Search.search(Search.Uniform{},64n,4n,starts(),Search.Evaluation{Model.init(19),Model.scratch(),Reward.Survival{}},215))
    Unit <- verify_actors(Actor.Puct{16n,2n},"four serial and parallel uniform actors produced identical replay records")
    Unit <- verify_actors(Actor.Guided{16n,2n},"four serial and parallel guided actors produced identical replay records")
    Unit <- verify_actors(Actor.Quality{16n,2n,Search.HeightAndHoles{},Envelope.Unbounded{}},"four serial and parallel quality actors produced identical replay records")
    Unit <- verify_actors(Actor.Quality{16n,2n,Search.Dellacherie{},Envelope.Unbounded{}},"four serial and parallel Dellacherie actors produced identical replay records")
    Unit <- verify_board_limits()
    Unit <- verify_actors(Actor.Quality{16n,2n,Search.Dellacherie{},Envelope.Bounded{4n,2n}},
      "four serial and parallel bounded actors produced identical replay records")
    verify_teacher()
