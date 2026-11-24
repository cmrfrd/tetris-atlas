import Base
import ../Tetris/Game.bend as Game
import ../Rules/Policy.bend as Policy
import ../Rules/InversePartition.bend as Partition

def extend_split(+state: Game.State, +head: Game.State, +tail: +List<Game.State>, +right: +List<Game.State>,
  part: Either<&2, &2, Policy.Member(state, tail), Policy.Member(state, right)>) ->
  Either<&2, &2, Policy.Member(state, Con{head, tail}), Policy.Member(state, right)>:
  match part:
    case Inl{near}: Inl{Inr{near}}
    case Inr{far}: Inr{far}

def split_member(+state: Game.State, +left: +List<Game.State>, +right: +List<Game.State>,
  found: Policy.Member(state, Partition.append(left, right))) ->
  Either<&2, &2, Policy.Member(state, left), Policy.Member(state, right)>:
  match left:
    case Nil{}: Inr{found}
    case Con{+head, +tail}:
      match found:
        case Inl{same}: Inl{Inl{same}}
        case Inr{more}: extend_split(state, head, tail, right, split_member(state, tail, right, more))

def join_member(+state: Game.State, +left: +List<Game.State>, +right: +List<Game.State>,
  found: Either<&2, &2, Policy.Member(state, left), Policy.Member(state, right)>) ->
  Policy.Member(state, Partition.append(left, right)):
  match left:
    case Nil{}:
      match found:
        case Inl{impossible}: Empty.absurd(Policy.Member(state, right), impossible)
        case Inr{far}: far
    case Con{+head, +tail}:
      match found:
        case Inl{hit}:
          match hit:
            case Inl{same}: Inl{same}
            case Inr{near}: Inr{join_member(state, tail, right, Inl{near})}
        case Inr{far}: Inr{join_member(state, tail, right, Inr{far})}

def split_outcome(+actual: Game.Outcome, +left: +List<Game.State>, +right: +List<Game.State>,
  found: Partition.Into(Partition.append(left, right), actual)) ->
  Either<&2, &2, Partition.Into(left, actual), Partition.Into(right, actual)>:
  match actual:
    case Game.Invalid{}: Empty.absurd(Either<&2, &2, Empty, Empty>, found)
    case Game.TopOut{}: Empty.absurd(Either<&2, &2, Empty, Empty>, found)
    case Game.Played{state, lines}: split_member(state, left, right, found)

def join_outcome(+actual: Game.Outcome, +left: +List<Game.State>, +right: +List<Game.State>,
  found: Either<&2, &2, Partition.Into(left, actual), Partition.Into(right, actual)>) ->
  Partition.Into(Partition.append(left, right), actual):
  match actual:
    case Game.Invalid{}:
      match found:
        case Inl{impossible}: impossible
        case Inr{impossible}: impossible
    case Game.TopOut{}:
      match found:
        case Inl{impossible}: impossible
        case Inr{impossible}: impossible
    case Game.Played{state, lines}: join_member(state, left, right, found)

def select_reply(+turn: Game.Turn, +move: Policy.AtlasMove, +left: +List<Game.State>, +right: +List<Game.State>,
  +rest: Bool, other: {rest == True{} : Bool},
  part: Either<&2, &2, Partition.Into(left, Policy.play_move(turn, move)),
    Partition.Into(right, Policy.play_move(turn, move))>) ->
  Either<&2, &2, Partition.Guarded(turn, left, rest), Partition.Guarded(turn, right, rest)>:
  match part:
    case Inl{near}: Inl{(other, (move, near))}
    case Inr{far}: Inr{(other, (move, far))}

def split(+turn: Game.Turn, +left: +List<Game.State>, +right: +List<Game.State>, +rest: Bool,
  checked: Partition.Guarded(turn, Partition.append(left, right), rest)) ->
  Either<&2, &2, Partition.Guarded(turn, left, rest), Partition.Guarded(turn, right, rest)>:
  (other, (+move, found)) = checked
  select_reply(turn, move, left, right, rest, other, split_outcome(Policy.play_move(turn, move), left, right, found))

def join(+turn: Game.Turn, +left: +List<Game.State>, +right: +List<Game.State>, +rest: Bool,
  checked: Either<&2, &2, Partition.Guarded(turn, left, rest), Partition.Guarded(turn, right, rest)>) ->
  Partition.Guarded(turn, Partition.append(left, right), rest):
  match checked:
    case Inl{pair}:
      (other, (+move, near)) = pair
      (other, (move, join_outcome(Policy.play_move(turn, move), left, right, Inl{near})))
    case Inr{pair}:
      (other, (+move, far)) = pair
      (other, (move, join_outcome(Policy.play_move(turn, move), left, right, Inr{far})))

def no_target(actual: Game.Outcome, impossible: Partition.Into([], actual)) -> Empty:
  match actual:
    case Game.Invalid{}: impossible
    case Game.TopOut{}: impossible
    case Game.Played{state, lines}: impossible

def lift_part(+turn: Game.Turn, +first: +List<Game.State>, +later: +List<+List<Game.State>>, +rest: Bool,
  checked: Either<&2, &2, Partition.Guarded(turn, first, rest), Partition.Guarded(turn, Partition.merged(later), rest)>,
  recurse: Partition.Guarded(turn, Partition.merged(later), rest) -> Partition.PartReply(turn, later, rest)) ->
  Partition.PartReply(turn, Con{first, later}, rest):
  match checked:
    case Inl{near}: Inl{near}
    case Inr{far}: Inr{recurse(far)}

def split_chunks(+turn: Game.Turn, +chunks: +List<+List<Game.State>>, +rest: Bool,
  checked: Partition.Guarded(turn, Partition.merged(chunks), rest)) ->
  Partition.PartReply(turn, chunks, rest):
  match chunks:
    case Nil{}:
      (other, (move, impossible)) = checked
      no_target(Policy.play_move(turn, move), impossible)
    case Con{+first, +later}:
      lift_part(turn, first, later, rest, split(turn, first, Partition.merged(later), rest, checked),
        far => split_chunks(turn, later, rest, far))

def join_chunks(+turn: Game.Turn, +chunks: +List<+List<Game.State>>, +rest: Bool,
  checked: Partition.PartReply(turn, chunks, rest)) ->
  Partition.Guarded(turn, Partition.merged(chunks), rest):
  match chunks:
    case Nil{}: Empty.absurd(Partition.Guarded(turn, [], rest), checked)
    case Con{+first, +later}:
      match checked:
        case Inl{near}: join(turn, first, Partition.merged(later), rest, Inl{near})
        case Inr{far}: join(turn, first, Partition.merged(later), rest, Inr{join_chunks(turn, later, rest, far)})

def tag_reply(+turn: Game.Turn, +move: Policy.AtlasMove, +baseline: +List<Game.State>, +added: +List<Game.State>,
  found: Either<&2, &2, Partition.Into(baseline, Policy.play_move(turn, move)),
    Partition.Into(added, Policy.play_move(turn, move))>) ->
  Either<&2, &2, Partition.Reply(turn, baseline), Partition.Reply(turn, added)>:
  match found:
    case Inl{old}: Inl{(move, old)}
    case Inr{new}: Inr{(move, new)}

def split_reply(+turn: Game.Turn, +baseline: +List<Game.State>, +added: +List<Game.State>,
  checked: Partition.Reply(turn, Partition.append(baseline, added))) ->
  Either<&2, &2, Partition.Reply(turn, baseline), Partition.Reply(turn, added)>:
  (+move, found) = checked
  tag_reply(turn, move, baseline, added, split_outcome(Policy.play_move(turn, move), baseline, added, found))

def join_reply(+turn: Game.Turn, +baseline: +List<Game.State>, +added: +List<Game.State>,
  checked: Either<&2, &2, Partition.Reply(turn, baseline), Partition.Reply(turn, added)>) ->
  Partition.Reply(turn, Partition.append(baseline, added)):
  match checked:
    case Inl{reply}:
      (+move, old) = reply
      (move, join_outcome(Policy.play_move(turn, move), baseline, added, Inl{old}))
    case Inr{reply}:
      (+move, new) = reply
      (move, join_outcome(Policy.play_move(turn, move), baseline, added, Inr{new}))

def split_rest(+turn: Game.Turn, +baseline: +List<Game.State>, +added: +List<Game.State>,
  +rest: +List<Partition.DrawLayer>, reply: Partition.Reply(turn, baseline),
  remainder: Partition.ReusedReplies(rest)) ->
  Partition.ReusedReplies(Con{Partition.DrawLayer{turn, baseline, added}, rest}):
  match remainder:
    case Inl{olds}: Inl{(reply, olds)}
    case Inr{new}:
      Inr{Inr{(join_reply(turn, baseline, added, Inl{reply}), new)}}

def split_draw(+turn: Game.Turn, +baseline: +List<Game.State>, +added: +List<Game.State>,
  +rest: +List<Partition.DrawLayer>, remaining: Partition.ExpandedReplies(rest),
  reply: Either<&2, &2, Partition.Reply(turn, baseline), Partition.Reply(turn, added)>,
  recurse: Partition.ExpandedReplies(rest) -> Partition.ReusedReplies(rest)) ->
  Partition.ReusedReplies(Con{Partition.DrawLayer{turn, baseline, added}, rest}):
  match reply:
    case Inl{old}: split_rest(turn, baseline, added, rest, old, recurse(remaining))
    case Inr{new}: Inr{Inl{(new, remaining)}}

def split_draw_layers(+draws: +List<Partition.DrawLayer>,
  checked: Partition.ExpandedReplies(draws)) -> Partition.ReusedReplies(draws):
  match draws:
    case Nil{}: Inl{checked}
    case Con{Partition.DrawLayer{+turn, +baseline, +added}, +rest}:
      (reply, tail) = checked
      split_draw(turn, baseline, added, rest, tail, split_reply(turn, baseline, added, reply),
        later => split_draw_layers(rest, later))

def expand_old(+draws: +List<Partition.DrawLayer>,
  checked: Partition.BaselineReplies(draws)) -> Partition.ExpandedReplies(draws):
  match draws:
    case Nil{}: checked
    case Con{Partition.DrawLayer{+turn, +baseline, +added}, +rest}:
      (reply, tail) = checked
      (join_reply(turn, baseline, added, Inl{reply}), expand_old(rest, tail))

def expand_added(+draws: +List<Partition.DrawLayer>,
  checked: Partition.AddedReply(draws)) -> Partition.ExpandedReplies(draws):
  match draws:
    case Nil{}: Empty.absurd(Unit, checked)
    case Con{Partition.DrawLayer{+turn, +baseline, +added}, +rest}:
      match checked:
        case Inl{hit}:
          (reply, tail) = hit
          (join_reply(turn, baseline, added, Inr{reply}), tail)
        case Inr{later}:
          (reply, tail) = later
          (reply, expand_added(rest, tail))

def join_draw_layers(+draws: +List<Partition.DrawLayer>,
  checked: Partition.ReusedReplies(draws)) -> Partition.ExpandedReplies(draws):
  match checked:
    case Inl{old}: expand_old(draws, old)
    case Inr{added}: expand_added(draws, added)
