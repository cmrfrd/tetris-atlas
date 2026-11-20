import Base
import ../Tetris/Game.bend as G
import ../Rules/History.bend as H
import ../Rules/BagHistory.bend as B
import ../Rules/BagRun.bend as R

def refill_draw(+piece: G.Piece) ->
  {G.draw(G.State{G.empty(), 0}, piece) == G.draw(G.State{G.empty(), 127}, piece) : Maybe<&2, G.Turn>}:
  {==}

def epoch_append(+records: +List<H.BagDraw>, +start: U32, +stop: U32, +suffix: +List<H.BagDraw>, +end: U32,
  epoch: H.Epoch(start, records, stop), suffix_run: R.Run(suffix, stop, end)) -> R.Run(R.append(records, suffix), start, end):
  match records:
    case Nil{}:
      %Equal.sym(U32, start, stop, epoch) : R.Run(suffix, _, end)
      suffix_run
    case Con{H.BagDraw{+piece, +remaining}, +tail}:
      (nonempty, accepted, rest) = epoch
      (accepted, epoch_append(tail, remaining, stop, suffix, end, rest, suffix_run))

def rebase(+records: +List<H.BagDraw>, run: R.Run(records, 127, 0)) -> R.Run(records, 0, 0):
  match records:
    case Nil{}: {==}
    case Con{H.BagDraw{+piece, +remaining}, +tail}:
      (accepted, rest) = run
      (Equal.trans(Maybe<&2, G.Turn>, G.draw(G.State{G.empty(), 0}, piece), G.draw(G.State{G.empty(), 127}, piece),
        Some{G.Turn{G.empty(), remaining, piece}}, refill_draw(piece), accepted), rest)

def after_first(+first: +List<H.BagDraw>, +rest: +List<+List<H.BagDraw>>, epoch: H.Epoch(127, first, 0),
  child: R.Run(R.flatten(rest), 127, R.end_mask(rest))) -> R.Run(R.append(first, R.flatten(rest)), 127, 0):
  match rest:
    case Nil{}: epoch_append(first, 127, 0, [], 0, epoch, {==})
    case Con{+head, +tail}:
      epoch_append(first, 127, 0, R.flatten(Con{head, tail}), 0, epoch, rebase(R.flatten(Con{head, tail}), child))

def continuous(+batches: +List<+List<H.BagDraw>>, history: B.Batches(batches)) ->
  R.Run(R.flatten(batches), 127, R.end_mask(batches)):
  match batches:
    case Nil{}: {==}
    case Con{+first, +rest}:
      (epoch, later) = history
      after_first(first, rest, epoch, continuous(rest, later))
