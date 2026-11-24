import Base
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Policy.bend as P
import ../Tetris/FiveBag.bend as F
import ./Arithmetic.bend as A

def append_follows(+records: +List<H.PlayRecord>, +suffix: +List<H.PlayRecord>, +policy: +List<P.AtlasRule>, +start: G.State, +middle: G.State, +end: G.State,
  first: P.Follows(records, policy, start, middle), continuation: P.Follows(suffix, policy, middle, end)) ->
  P.Follows(F.append_records(records, suffix), policy, start, end):
  match records:
    case Nil{}:
      %Equal.sym(G.State, start, middle, first) : P.Follows(suffix, policy, _, end)
      continuation
    case Con{H.PlayRecord{+piece, rotation, column, +next, +lines}, +tail}:
      (accepted, rest) = first
      (accepted, append_follows(tail, suffix, policy, next, middle, end, rest, continuation))

def rebase(+records: +List<H.PlayRecord>, +policy: +List<P.AtlasRule>, +end: G.State,
  cycle: P.Follows(records, policy, G.State{G.empty(), 0}, end),
  nonempty: {Nat.is_eq(H.plays(records), 0n) == False{} : Bool}) -> P.Follows(records, policy, G.init(), end):
  match records:
    case Nil{}:
      Empty.absurd({G.init() == end : G.State}, A.false_true(Equal.sym(Bool, True{}, False{}, nonempty)))
    case Con{H.PlayRecord{piece, rotation, column, next, lines}, tail}: cycle

def repeat_cycle(+n: Nat, +records: +List<H.PlayRecord>, +policy: +List<P.AtlasRule>, +boundary: G.State,
  +cycle: P.Follows(records, policy, boundary, boundary)) -> P.Follows(F.repeat_records(n, records), policy, boundary, boundary):
  match n:
    case 0n: {==}
    case 1n+p:
      append_follows(records, F.repeat_records(p, records), policy, boundary, boundary, boundary, cycle, repeat_cycle(p, records, policy, boundary, cycle))

def repeat_from_init(+n: Nat, +records: +List<H.PlayRecord>, +policy: +List<P.AtlasRule>,
  +certificate: P.AtlasCycle<policy, records>) -> P.Follows(F.repeat_records(n, records), policy, G.init(), F.end_state(n)):
  match n:
    case 0n: {==}
    case 1n+p:
      match certificate:
        case P.AtlasCycle{+cycle, nonempty}:
          append_follows(records, F.repeat_records(p, records), policy, G.init(), G.State{G.empty(), 0}, G.State{G.empty(), 0},
            rebase(records, policy, G.State{G.empty(), 0}, cycle, nonempty), repeat_cycle(p, records, policy, G.State{G.empty(), 0}, cycle))

def canonical_certificate() -> P.AtlasCycle<F.trace_policy(), F.canonical_records()>:
  +cycle = {({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, {==}))))))))))))))))))))))))))))))))))) : P.Follows(F.canonical_records(), F.trace_policy(), G.State{G.empty(), 0}, G.State{G.empty(), 0})}
  P.AtlasCycle{cycle, {==}}

def reverse_certificate() -> P.AtlasCycle<F.trace_policy(), F.reverse_records()>:
  +cycle = {({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, {==}))))))))))))))))))))))))))))))))))) : P.Follows(F.reverse_records(), F.trace_policy(), G.State{G.empty(), 0}, G.State{G.empty(), 0})}
  P.AtlasCycle{cycle, {==}}

def fixed_order(reverse: Bool, n: Nat) -> P.Follows(F.repeat_records(n, F.records(reverse)), F.trace_policy(), G.init(), F.end_state(n)):
  match reverse:
    case False{}: repeat_from_init(n, F.canonical_records(), F.trace_policy(), canonical_certificate())
    case True{}: repeat_from_init(n, F.reverse_records(), F.trace_policy(), reverse_certificate())

def plays_append(+records: +List<H.PlayRecord>, +suffix: +List<H.PlayRecord>) ->
  {H.plays(F.append_records(records, suffix)) == Nat.add(H.plays(records), H.plays(suffix)) : Nat}:
  match records:
    case Nil{}: {==}
    case Con{head, tail}:
      Equal.cong(Nat, Nat, value => 1n+value, H.plays(F.append_records(tail, suffix)), Nat.add(H.plays(tail), H.plays(suffix)), plays_append(tail, suffix))

def lines_append(+records: +List<H.PlayRecord>, +suffix: +List<H.PlayRecord>) ->
  {H.cleared(F.append_records(records, suffix)) == Nat.add(H.cleared(records), H.cleared(suffix)) : Nat}:
  match records:
    case Nil{}: {==}
    case Con{H.PlayRecord{piece, rotation, column, next, +lines}, +tail}:
      Equal.trans(Nat, Nat.add(lines, H.cleared(F.append_records(tail, suffix))), Nat.add(lines, Nat.add(H.cleared(tail), H.cleared(suffix))),
        Nat.add(Nat.add(lines, H.cleared(tail)), H.cleared(suffix)),
        Equal.cong(Nat, Nat, value => Nat.add(lines, value), H.cleared(F.append_records(tail, suffix)), Nat.add(H.cleared(tail), H.cleared(suffix)), lines_append(tail, suffix)),
        Equal.sym(Nat, Nat.add(Nat.add(lines, H.cleared(tail)), H.cleared(suffix)), Nat.add(lines, Nat.add(H.cleared(tail), H.cleared(suffix))), A.add_assoc(lines, H.cleared(tail), H.cleared(suffix))))

def stats_lift(+n: Nat, +records: +List<H.PlayRecord>,
  child: {H.plays(F.repeat_records(n, records)) == Nat.mul(n, H.plays(records)) : Nat} &
    {H.cleared(F.repeat_records(n, records)) == Nat.mul(n, H.cleared(records)) : Nat}) ->
  {H.plays(F.repeat_records(1n+n, records)) == Nat.mul(1n+n, H.plays(records)) : Nat} &
  {H.cleared(F.repeat_records(1n+n, records)) == Nat.mul(1n+n, H.cleared(records)) : Nat}:
  match child:
    case (pieces, lines):
      (Equal.trans(Nat, H.plays(F.repeat_records(1n+n, records)), Nat.add(H.plays(records), H.plays(F.repeat_records(n, records))), Nat.add(H.plays(records), Nat.mul(n, H.plays(records))),
        plays_append(records, F.repeat_records(n, records)), Equal.cong(Nat, Nat, value => Nat.add(H.plays(records), value), H.plays(F.repeat_records(n, records)), Nat.mul(n, H.plays(records)), pieces)),
       Equal.trans(Nat, H.cleared(F.repeat_records(1n+n, records)), Nat.add(H.cleared(records), H.cleared(F.repeat_records(n, records))), Nat.add(H.cleared(records), Nat.mul(n, H.cleared(records))),
        lines_append(records, F.repeat_records(n, records)), Equal.cong(Nat, Nat, value => Nat.add(H.cleared(records), value), H.cleared(F.repeat_records(n, records)), Nat.mul(n, H.cleared(records)), lines)))

def repeat_stats(+n: Nat, +records: +List<H.PlayRecord>) ->
  {H.plays(F.repeat_records(n, records)) == Nat.mul(n, H.plays(records)) : Nat} &
  {H.cleared(F.repeat_records(n, records)) == Nat.mul(n, H.cleared(records)) : Nat}:
  match n:
    case 0n: ({==}, {==})
    case 1n+p: stats_lift(p, records, repeat_stats(p, records))

def stats(reverse: Bool, n: Nat) ->
  {H.plays(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 35n) : Nat} &
  {H.cleared(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 14n) : Nat}:
  match reverse:
    case False{}: repeat_stats(n, F.canonical_records())
    case True{}: repeat_stats(n, F.reverse_records())

def package(+reverse: Bool, +n: Nat,
  follows: P.Follows(F.repeat_records(n, F.records(reverse)), F.trace_policy(), G.init(), F.end_state(n)),
  stats: {H.plays(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 35n) : Nat} &
    {H.cleared(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 14n) : Nat}) ->
  P.Follows(F.repeat_records(n, F.records(reverse)), F.trace_policy(), G.init(), F.end_state(n)) &
  {H.plays(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 35n) : Nat} &
  {H.cleared(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 14n) : Nat}:
  match stats:
    case (pieces, lines): (follows, pieces, lines)

def full(+reverse: Bool, +n: Nat) ->
  P.Follows(F.repeat_records(n, F.records(reverse)), F.trace_policy(), G.init(), F.end_state(n)) &
  {H.plays(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 35n) : Nat} &
  {H.cleared(F.repeat_records(n, F.records(reverse))) == Nat.mul(n, 14n) : Nat}:
  package(reverse, n, fixed_order(reverse, n), stats(reverse, n))
