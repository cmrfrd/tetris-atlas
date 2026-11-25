import Base
import ../Tetris/Game.bend as G
import ../Tetris/ReturnSearch.bend as S
import ../Tetris/ReturnSchedule.bend as Q
import ../Tetris/ReturnDiagnostics.bend as D
import ./ReturnSearch.bend as Search
import ./ReturnTerminal.bend as Terminal

def fallback(+fuel: Nat, +beam: Nat, +picked: S.Answer, +rest: +List<S.Placement>) ->
  {Q.first_answer(S.solve(1n+fuel, beam, S.Fallback{[], picked, S.placement_cap()}),
      S.solve(fuel, beam, S.Moves{rest, S.placement_cap()})) ==
    S.solve(1n+fuel, beam, S.Fallback{rest, picked, S.placement_cap()}) : S.Answer}:
  match fuel picked:
    case 0n S.Missing{}: {==}
    case 0n S.Tree{tree}: {==}
    case 0n S.Edge{edge}: {==}
    case 1n+more S.Missing{}: {==}
    case 1n+more S.Tree{tree}: {==}
    case 1n+more S.Edge{edge}: {==}

def partition(+fuel: Nat, +beam: Nat, +choices: +List<S.Placement>) ->
  {Q.resolve(Q.reference_list(beam, Q.jobs(fuel, choices))) ==
    S.solve(fuel, beam, S.Moves{choices, S.placement_cap()}) : S.Answer}:
  match fuel choices:
    case 0n _: {==}
    case 1n _: Equal.sym(S.Answer, S.solve(1n, beam, S.Moves{choices, S.placement_cap()}),
      S.Missing{}, Search.one_move_budget(beam, choices, S.placement_cap()))
    case 2n+more Nil{}: {==}
    case 2n+ +more Con{S.Placement{+move, +state, lines}, +rest}:
      +picked = S.solve(1n+more, beam, S.Wrap{move, state,
        S.solve(1n+more, beam, S.Node{state, True{}, Nat.sub(S.placement_cap(), 1n)})})
      %Equal.sym(S.Answer, Q.resolve(Q.reference_list(beam, Q.jobs(more, rest))),
        S.solve(more, beam, S.Moves{rest, S.placement_cap()}), partition(more, beam, rest)) :
        {Q.first_answer(S.solve(1n+more, beam, S.Fallback{[], picked, S.placement_cap()}), _) ==
          S.solve(1n+more, beam, S.Fallback{rest, picked, S.placement_cap()}) : S.Answer}
      fallback(more, beam, picked, rest)

def from_draw(+fuel: Nat, +beam: Nat, +piece: G.Piece, +draw: Maybe<&2, G.Turn>) ->
  {Q.reference_plan(beam, Q.draw_plan(fuel, beam, piece, draw)) ==
    S.solve(1n+fuel, beam, S.Drawn{piece, draw, S.placement_cap()}) : S.Answer}:
  match draw:
    case None{}: {==}
    case Some{G.Turn{board, bag, actual}}:
      partition(fuel, beam, S.draw_choices(fuel, beam, G.Turn{board, bag, actual}, piece, S.placement_cap()))

def opening(+fuel: Nat, +beam: Nat, +piece: G.Piece, +state: G.State) ->
  {Q.reference_plan(beam, Q.plan(fuel, beam, piece, state)) ==
    S.solve(Nat.sub(fuel, 1n), beam, S.Drawn{piece, G.draw(state, piece), S.placement_cap()}) : S.Answer}:
  match fuel:
    case 0n: {==}
    case 1n: {==}
    case 2n+more: from_draw(more, beam, piece, G.draw(state, piece))

def seeded(+beam: Nat, position: D.Position, +job: Q.Job) ->
  {Terminal.pending_answer(beam, Q.seed(position, job)) == Q.reference(beam, job) : S.Answer}:
  match job:
    case Q.Job{fuel, placement}: {==}

def Aligned(reports: +List<Maybe<&2, S.Answer>>, baseline: +List<S.Answer>) -> Type:
  match reports baseline:
    case Nil{} Nil{}: Unit
    case Con{None{}, tail} Con{answer, rest}: Aligned(tail, rest)
    case Con{Some{reported}, tail} Con{answer, rest}: {reported == answer : S.Answer} & Aligned(tail, rest)
    case _ _: Empty

def Publication(ordered: Maybe<&2, S.Answer>, answer: S.Answer) -> Data:
  match ordered:
    case None{}: Unit
    case Some{published}: {published == answer : S.Answer}

def known_head(+reported: S.Answer, +baseline: S.Answer, +tail: +List<Maybe<&2, S.Answer>>,
  +rest: +List<S.Answer>, same: {reported == baseline : S.Answer},
  previous: Publication(Q.ordered(tail), Q.resolve(rest))) ->
  Publication(Q.ordered(Con{Some{reported}, tail}), Q.resolve(Con{baseline, rest})):
  match reported:
    case S.Edge{edge}:
      %same : {S.Edge{edge} == Q.first_answer(_, Q.resolve(rest)) : S.Answer}
      {==}
    case S.Missing{}:
      %same : Publication(Q.ordered(tail), Q.first_answer(_, Q.resolve(rest)))
      previous
    case S.Tree{tree}:
      %same : Publication(Q.ordered(tail), Q.first_answer(_, Q.resolve(rest)))
      previous

def publication(+reports: +List<Maybe<&2, S.Answer>>, +baseline: +List<S.Answer>, aligned: Aligned(reports, baseline)) ->
  Publication(Q.ordered(reports), Q.resolve(baseline)):
  match reports baseline:
    case Nil{} Nil{}: {==}
    case Con{None{}, tail} Con{answer, rest}: Unit{}
    case Con{Some{reported}, +tail} Con{answer, +rest}:
      (same, previous) = aligned
      known_head(reported, answer, tail, rest, same, publication(tail, rest, previous))
    case Nil{} Con{answer, rest}: Empty.absurd(Publication(Q.ordered(reports), Q.resolve(baseline)), aligned)
    case Con{report, tail} Nil{}: Empty.absurd(Publication(Q.ordered(reports), Q.resolve(baseline)), aligned)

def schedule(+fuel: Nat, +beam: Nat, +choices: +List<S.Placement>, +reports: +List<Maybe<&2, S.Answer>>,
  aligned: Aligned(reports, Q.reference_list(beam, Q.jobs(fuel, choices)))) ->
  Publication(Q.ordered(reports), S.solve(fuel, beam, S.Moves{choices, S.placement_cap()})):
  %partition(fuel, beam, choices) : Publication(Q.ordered(reports), _)
  publication(reports, Q.reference_list(beam, Q.jobs(fuel, choices)), aligned)
