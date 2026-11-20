import Base
import ../Tetris/Game.bend as G
import ../Rules/State.bend as S
import ../Rules/History.bend as H
import ../Rules/BagHistory.bend as B
import ../Rules/BagRun.bend as R
import ../Rules/BagPartition.bend as P
import ./BagCount.bend as BagCount
import ./FullClear.bend as FullClear
import ./MaskHistory.bend as MaskHistory

def append_assoc(+a: +List<H.BagDraw>, +b: +List<H.BagDraw>, +c: +List<H.BagDraw>) ->
  {R.append(R.append(a, b), c) == R.append(a, R.append(b, c)) : +List<H.BagDraw>}:
  match a:
    case Nil{}: {==}
    case Con{+head, +tail}:
      Equal.cong(+List<H.BagDraw>, +List<H.BagDraw>, value => Con{head, value}, R.append(R.append(tail, b), c), R.append(tail, R.append(b, c)), append_assoc(tail, b, c))

def append_nil(+records: +List<H.BagDraw>) -> {R.append(records, []) == records : +List<H.BagDraw>}:
  match records:
    case Nil{}: {==}
    case Con{+head, +tail}:
      Equal.cong(+List<H.BagDraw>, +List<H.BagDraw>, value => Con{head, value}, R.append(tail, []), tail, append_nil(tail))

def epoch_cat(+a: +List<H.BagDraw>, +b: +List<H.BagDraw>, +start: U32, +middle: U32, +end: U32,
  first: H.Epoch(start, a, middle), second: H.Epoch(middle, b, end)) -> H.Epoch(start, R.append(a, b), end):
  match a:
    case Nil{}:
      %Equal.sym(U32, start, middle, first) : H.Epoch(_, b, end)
      second
    case Con{H.BagDraw{+piece, +after}, +tail}:
      (nonempty, accepted, rest) = first
      (nonempty, accepted, epoch_cat(tail, b, after, middle, end, rest, second))

def epoch_end(+records: +List<H.BagDraw>, +before: U32, +after: U32, equal: {before == after : U32}, epoch: H.Epoch(127, records, before)) -> H.Epoch(127, records, after):
  %equal : H.Epoch(127, records, _)
  epoch

def refill_false(+mask: U32, nonempty: {U32.is_zero(mask) == False{} : Bool}) -> {P.effective(mask) == mask : U32}:
  %Equal.sym(Bool, U32.is_zero(mask), False{}, nonempty) : {G.refill(mask, _) == mask : U32}
  {==}

def refill_true(+mask: U32, zero: {U32.is_zero(mask) == True{} : Bool}) -> {P.effective(mask) == 127 : U32}:
  %Equal.sym(Bool, U32.is_zero(mask), True{}, zero) : {G.refill(mask, _) == 127 : U32}
  {==}

def effective_draw(+mask: U32, +piece: G.Piece) ->
  {G.draw(G.State{G.empty(), mask}, piece) == G.draw(G.State{G.empty(), P.effective(mask)}, piece) : Maybe<&2, G.Turn>}:
  +nonempty = BagCount.refill_nonempty(mask, U32.is_zero(mask), {==})
  %Equal.sym(Bool, U32.is_zero(P.effective(mask)), False{}, nonempty) :
    {G.draw(G.State{G.empty(), mask}, piece) == S.draw_flags(G.empty(), P.effective(mask), piece, _) : Maybe<&2, G.Turn>}
  {==}

def cover_open(+acc: +List<H.BagDraw>, +head: H.BagDraw, +tail: +List<H.BagDraw>, +end: U32,
  child: P.BagPartition<R.append(R.append(acc, [head]), tail), end>) -> P.BagPartition<R.append(acc, Con{head, tail}), end>:
  match child:
    case P.BagPartition{+bags, +partial, cover, complete, remainder}:
      P.BagPartition{bags, partial,
        Equal.trans(+List<H.BagDraw>, R.append(acc, Con{head, tail}), R.append(R.append(acc, [head]), tail), R.append(R.flatten(bags), partial),
          Equal.sym(+List<H.BagDraw>, R.append(R.append(acc, [head]), tail), R.append(acc, Con{head, tail}), append_assoc(acc, [head], tail)), cover),
        complete, remainder}

def cover_closed(+acc: +List<H.BagDraw>, +head: H.BagDraw, +tail: +List<H.BagDraw>, +end: U32,
  epoch: H.Epoch(127, R.append(acc, [head]), 0), child: P.BagPartition<tail, end>) -> P.BagPartition<R.append(acc, Con{head, tail}), end>:
  match child:
    case P.BagPartition{+bags, +partial, cover, complete, remainder}:
      P.BagPartition{Con{R.append(acc, [head]), bags}, partial,
        Equal.trans(+List<H.BagDraw>, R.append(acc, Con{head, tail}), R.append(R.append(acc, [head]), tail), R.append(R.append(R.append(acc, [head]), R.flatten(bags)), partial),
          Equal.sym(+List<H.BagDraw>, R.append(R.append(acc, [head]), tail), R.append(acc, Con{head, tail}), append_assoc(acc, [head], tail)),
          Equal.trans(+List<H.BagDraw>, R.append(R.append(acc, [head]), tail), R.append(R.append(acc, [head]), R.append(R.flatten(bags), partial)), R.append(R.append(R.append(acc, [head]), R.flatten(bags)), partial),
            Equal.cong(+List<H.BagDraw>, +List<H.BagDraw>, value => R.append(R.append(acc, [head]), value), tail, R.append(R.flatten(bags), partial), cover),
            Equal.sym(+List<H.BagDraw>, R.append(R.append(R.append(acc, [head]), R.flatten(bags)), partial), R.append(R.append(acc, [head]), R.append(R.flatten(bags), partial)), append_assoc(R.append(acc, [head]), R.flatten(bags), partial)))),
        (epoch, complete), remainder}

def choose(+acc: +List<H.BagDraw>, +piece: G.Piece, +after: U32, +tail: +List<H.BagDraw>, +end: U32, zero: Bool,
  +aligned: {U32.is_zero(after) == zero : Bool}, grown: H.Epoch(127, R.append(acc, [H.BagDraw{piece, after}]), after),
  recurse: @prefix: +List<H.BagDraw> -> H.Epoch(127, prefix, P.effective(after)) -> P.BagPartition<R.append(prefix, tail), end>) ->
  P.BagPartition<R.append(acc, Con{H.BagDraw{piece, after}, tail}), end>:
  match zero:
    case False{}:
      cover_open(acc, H.BagDraw{piece, after}, tail, end,
        recurse(R.append(acc, [H.BagDraw{piece, after}]), epoch_end(R.append(acc, [H.BagDraw{piece, after}]), after, P.effective(after),
          Equal.sym(U32, P.effective(after), after, refill_false(after, aligned)), grown)))
    case True{}:
      cover_closed(acc, H.BagDraw{piece, after}, tail, end,
        epoch_end(R.append(acc, [H.BagDraw{piece, after}]), after, 0, FullClear.zero_true(after, aligned), grown),
        recurse([], Equal.sym(U32, P.effective(after), 127, refill_true(after, aligned))))

def build(+records: +List<H.BagDraw>, +current: U32, +end: U32, +acc: +List<H.BagDraw>,
  epoch: H.Epoch(127, acc, P.effective(current)), run: R.Run(records, current, end)) -> P.BagPartition<R.append(acc, records), end>:
  match records:
    case Nil{}:
      P.BagPartition{[], acc, append_nil(acc), Unit{},
        epoch_end(acc, P.effective(current), P.effective(end), Equal.cong(U32, U32, value => P.effective(value), current, end, run), epoch)}
    case Con{H.BagDraw{+piece, +after}, +tail}:
      (accepted, rest) = run
      choose(acc, piece, after, tail, end, U32.is_zero(after), {==},
        epoch_cat(acc, [H.BagDraw{piece, after}], 127, P.effective(current), after, epoch,
          (BagCount.refill_nonempty(current, U32.is_zero(current), {==}),
           Equal.trans(Maybe<&2, G.Turn>, G.draw(G.State{G.empty(), P.effective(current)}, piece), G.draw(G.State{G.empty(), current}, piece), Some{G.Turn{G.empty(), after, piece}},
             Equal.sym(Maybe<&2, G.Turn>, G.draw(G.State{G.empty(), current}, piece), G.draw(G.State{G.empty(), P.effective(current)}, piece), effective_draw(current, piece)), accepted), {==})),
        prefix => proof => build(tail, after, end, prefix, proof, rest))

def partition(+records: +List<H.BagDraw>, +end: U32, run: R.Run(records, 127, end)) -> P.BagPartition<records, end>:
  build(records, 127, end, [], {==}, run)

def actual(+records: +List<H.PlayRecord>, +end: G.State, history: H.GameHistory(records, G.init(), end)) ->
  P.BagPartition<R.project(records), S.state_bag(end)>:
  partition(R.project(records), S.state_bag(end), MaskHistory.extract(records, G.init(), end, history))
