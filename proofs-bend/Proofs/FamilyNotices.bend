import Base
import ../Tetris/Reflection.bend as Mirror
import ../Tetris/FamilyStream.bend as R
import ../Tetris/FamilyInput.bend as I
import ../Tetris/FamilyVerifier.bend as V
import ../Tetris/FamilyCertificate.bend as Cert
import ./FamilyVerifier.bend as P

# 08. Online policies and entry

# A protocol failure survives every later header, including a trailer.
def failed_tag(+why: String, tag: I.Header) ->
  {I.track(I.Failed{why}, tag) == I.Failed{why} : I.Progress}:
  match tag:
    case I.Invalid{}: {==}
    case I.Trailer{count}: {==}
    case I.Moves{board, size}: {==}

def failed_scan(+why: String, frames: +List<I.Frame>) ->
  {P.scan(frames, I.Failed{why}) == I.Failed{why} : I.Progress}:
  match frames:
    case Nil{}: {==}
    case Con{+frame, +tail}:
      Equal.trans(I.Progress, P.scan(tail, I.track(I.Failed{why}, I.decode(frame))),
        P.scan(tail, I.Failed{why}), I.Failed{why},
        Equal.cong(I.Progress, I.Progress, p => P.scan(tail, p),
          I.track(I.Failed{why}, I.decode(frame)), I.Failed{why}, failed_tag(why, I.decode(frame))),
        failed_scan(why, tail))

def result(n: Nat, cols: Nat, rest: +List<I.Frame>, state: V.State) -> Bool:
  V.accepted(V.close(cols, V.run(n, rest, state)))

def failed(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, +why: String, batch: Cert.Batch) ->
  {result(n, cols, rest, V.State{I.Failed{why}, batch}) == False{} : Bool}:
  -state = {V.State{I.Failed{why}, batch} : V.State}
  %Equal.sym(V.State, V.run(n, rest, state), P.separate(n, rest, state),
    P.stream_state(n, rest, V.State{I.Failed{why}, batch})) :
    {V.accepted(V.close(cols, _)) == False{} : Bool}
  %Equal.sym(I.Progress, P.scan(rest, I.Failed{why}), I.Failed{why}, failed_scan(why, rest)) :
    {V.accepted(V.complete(cols, _, Cert.replay(n, P.project(rest), batch))) == False{} : Bool}
  {==}

def invalid(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, +why: String, batch: Cert.Batch) ->
  {result(n, cols, rest, V.next(V.report(I.Failed{why}, None{}, 0, batch))) == False{} : Bool}:
  match batch:
    case Cert.Rejected{}: failed(n, cols, rest, why, Cert.Rejected{})
    case Cert.Collected{t, r, s}: failed(n, cols, rest, why, Cert.Collected{t, r, s})

def bad_header(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, progress: I.Progress, batch: Cert.Batch) ->
  {result(n, cols, rest, V.next(V.report(I.track(progress, I.Invalid{}), None{}, 0, batch))) == False{} : Bool}:
  match progress:
    case I.Failed{why}: invalid(n, cols, rest, why, batch)
    case I.Tracking{mode, bits, left, size, total, count}: invalid(n, cols, rest, "bad header", batch)

# Guarantees: a frame that fails decoding prevents full acceptance for every suffix.
# Why it matters: projecting invalid input to EndFile cannot silently repair the stream.
law malformed_frame_rejected:
  for +n: Nat
  for +cols: Nat
  for +frame: I.Frame
  for +rest: +List<I.Frame>
  for state: V.State
  for bad: {I.decode(frame) == I.Invalid{} : I.Header}
  {V.accepted(V.close(cols, V.run(n, Con{frame, rest}, state))) == False{} : Bool}
def malformed_frame_rejected(n, cols, frame, rest, state, bad):
  V.State{progress, batch} = state
  %Equal.sym(I.Header, I.decode(frame), I.Invalid{}, bad) :
    {result(n, cols, rest, V.next(V.submit(n, _, V.payload(frame), I.track(progress, _), batch))) == False{} : Bool}
  bad_header(n, cols, rest, progress, Cert.add(n, Cert.EndFile{}, batch))

# Even a correctly terminated file cannot rescue a failed game replay.
def rejected_ready(+cols: Nat, covered: Bool, ended: Bool, mode: I.Mode,
  left: U32, size: U32, total: U32) ->
  {False{} == V.accepted(V.ready(cols, mode, covered, ended, left, size, total, Cert.Rejected{})) : Bool}:
  match covered ended mode:
    case False{} False{} I.Full{}: {==}
    case False{} True{} I.Full{}: {==}
    case True{} False{} I.Full{}: {==}
    case True{} True{} I.Full{}: {==}
    case False{} False{} I.Part{family}: {==}
    case False{} True{} I.Part{family}: {==}
    case True{} False{} I.Part{family}: {==}
    case True{} True{} I.Part{family}: {==}

def rejected_finish(+cols: Nat, progress: I.Progress) ->
  {False{} == V.accepted(V.complete(cols, progress, Cert.Rejected{})) : Bool}:
  match progress:
    case I.Failed{why}: {==}
    case I.Tracking{mode, bits, +left, size, +total, count}:
      rejected_ready(cols, U32.is_zero(left), Bool.and(U32.is_ne(total, 0), U32.is_zero(count)),
        mode, left, size, total)

def next_rejected(n: Nat, cols: Nat, rest: +List<I.Frame>, tag: I.Header, bytes: +List<U32>,
  progress: I.Progress, later: @p: I.Progress -> {False{} == result(n, cols, rest, V.State{p, Cert.Rejected{}}) : Bool}) ->
  {False{} == result(n, cols, rest, V.next(V.submit(n, tag, bytes, progress, Cert.Rejected{}))) : Bool}:
  match tag:
    case I.Invalid{}: later(progress)
    case I.Trailer{count}: later(progress)
    case I.Moves{board, size}: later(progress)

def rejected(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, progress: I.Progress) ->
  {False{} == result(n, cols, rest, V.State{progress, Cert.Rejected{}}) : Bool}:
  match rest:
    case Nil{}: rejected_finish(cols, progress)
    case Con{+frame, +tail}:
      +tag = I.decode(frame)
      next_rejected(n, cols, tail, tag, V.payload(frame), I.track(progress, tag),
        p => rejected(n, cols, tail, p))

# This is the driver's only early exit. A receipt continues in the next file.
def continued(n: Nat, cols: Nat, rest: +List<I.Frame>, step: V.Step) -> Bool:
  match step:
    case V.Step{state, V.Stop{why}}: False{}
    case V.Step{state, V.More{}}: result(n, cols, rest, state)
    case V.Step{state, V.Receipt{size, count, stats}}: result(n, cols, rest, state)

def final_notice(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, progress: I.Progress, prev: Maybe<&2, R.Stats>,
  count: U32, batch: Cert.Batch) ->
  {continued(n, cols, rest, V.emit(V.message(progress, prev, count), batch)) ==
    result(n, cols, rest, V.next(V.emit(V.message(progress, prev, count), batch))) : Bool}:
  match progress prev:
    case I.Failed{+why} Some{stats}:
      Equal.sym(Bool, result(n, cols, rest, V.State{I.Failed{why}, batch}), False{}, failed(n, cols, rest, why, batch))
    case I.Failed{+why} None{}:
      Equal.sym(Bool, result(n, cols, rest, V.State{I.Failed{why}, batch}), False{}, failed(n, cols, rest, why, batch))
    case I.Tracking{mode, bits, left, size, total, open} Some{stats}: {==}
    case I.Tracking{mode, bits, left, size, total, open} None{}: {==}

def stop(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, progress: I.Progress, prev: Maybe<&2, R.Stats>,
  count: U32, batch: Cert.Batch) ->
  {continued(n, cols, rest, V.report(progress, prev, count, batch)) ==
    result(n, cols, rest, V.next(V.report(progress, prev, count, batch))) : Bool}:
  match batch:
    case Cert.Rejected{}: rejected(n, cols, rest, progress)
    case Cert.Collected{bits, roots, stats}:
      final_notice(n, cols, rest, progress, prev, count, Cert.Collected{bits, roots, stats})

def submit(+n: Nat, +cols: Nat, +rest: +List<I.Frame>, tag: I.Header, bytes: +List<U32>,
  progress: I.Progress, batch: Cert.Batch) ->
  {continued(n, cols, rest, V.submit(n, tag, bytes, progress, batch)) ==
    result(n, cols, rest, V.next(V.submit(n, tag, bytes, progress, batch))) : Bool}:
  match tag batch:
    case I.Trailer{count} Cert.Collected{bits, roots, stats}:
      stop(n, cols, rest, progress, Some{stats}, count, Cert.Collected{bits, roots, R.initial()})
    case I.Trailer{count} Cert.Rejected{}: rejected(n, cols, rest, progress)
    case I.Invalid{} prior: stop(n, cols, rest, progress, None{}, 0, Cert.add(n, Cert.EndFile{}, prior))
    case I.Moves{board, size} prior: stop(n, cols, rest, progress, None{}, 0, Cert.add(n, Cert.Record{board, bytes}, prior))

# Guarantees: returning false immediately on Stop preserves the final decision for any unread suffix.
# Why it matters: the native reader can stop before reading the remaining files.
law stop_is_final:
  for +n: Nat
  for +cols: Nat
  for +frame: I.Frame
  for +rest: +List<I.Frame>
  for state: V.State
  {continued(n, cols, rest, V.push(n, frame, state)) ==
    V.accepted(V.close(cols, V.run(n, Con{frame, rest}, state))) : Bool}
def stop_is_final(n, cols, frame, rest, state):
  V.State{progress, batch} = state
  +tag = I.decode(frame)
  submit(n, cols, rest, tag, V.payload(frame), I.track(progress, tag), batch)

# A single-file check can fail or stay partial. It cannot switch to full
# verification, even if the caller supplies the entire family as roots.
def Part(-p: I.Progress) -> Type:
  @-Post: (I.Progress -> Type) ->
  (@+why: String -> Post(I.Failed{why})) ->
  (@family: Array<U32> -> @bits: Array<U32> -> @+left: U32 -> @size: U32 -> @total: U32 -> @+count: U32 ->
    Post(I.Tracking{I.Part{family}, bits, left, size, total, count})) -> Post(p)

def failure(why: String) -> Part(I.Failed{why}):
  Post => no => yes => no(why)

def tracking(family: Array<U32>, bits: Array<U32>, left: U32, size: U32, total: U32, count: U32) ->
  Part(I.Tracking{I.Part{family}, bits, left, size, total, count}):
  Post => no => yes => yes(family, bits, left, size, total, count)

def removed(pair: Array<U32> & Bool, family: Array<U32>, left: U32, size: U32, total: U32, count: U32) ->
  Part(I.removed(pair, I.Part{family}, left, size, total, count)):
  match pair:
    case (bits, False{}): failure("duplicate or unexpected root")
    case (bits, True{}): tracking(family, bits, U32.sub(left, 1), size, total, count)

def single(member: Array<U32> & Bool, bits: Array<U32>, rank: U32, left: U32, size: U32, total: U32, count: U32) ->
  Part(I.single_root(member, bits, rank, left, size, total, count)):
  match member:
    case (family, False{}): failure("root outside the family")
    case (family, True{}): removed(R.toggle(bits, rank), family, left, size, total, count)

def claim(rank: Maybe<&2, U32>, mirror: Maybe<&2, U32>, bounded: Bool, family: Array<U32>,
  bits: Array<U32>, left: U32, size: U32, total: U32, count: U32) ->
  Part(I.claim(rank, mirror, bounded, I.Part{family}, bits, left, size, total, count)):
  match rank mirror bounded:
    case Some{+r} Some{m} True{}: single(R.has(family, r), bits, r, left, size, total, count)
    case Some{r} Some{m} False{}: failure("invalid strategy record")
    case Some{r} None{} _: failure("invalid strategy record")
    case None{} _ _: failure("invalid strategy record")

def trailer(ok: Bool, covered: Bool, family: Array<U32>, bits: Array<U32>,
  left: U32, size: U32, total: U32) ->
  Part(I.trailer(ok, covered, I.Part{family}, bits, left, size, total)):
  match ok covered:
    case False{} False{}: failure("incorrect end record")
    case False{} True{}: failure("incorrect end record")
    case True{} False{}: failure("missing roots")
    case True{} True{}: tracking(family, bits, left, size, total, 0)

def advance(tag: I.Header, family: Array<U32>, bits: Array<U32>, +left: U32, size: U32, total: U32, +count: U32) ->
  Part(I.track(I.Tracking{I.Part{family}, bits, left, size, total, count}, tag)):
  match tag:
    case I.Invalid{}: failure("bad header")
    case I.Trailer{records}:
      ok = Bool.and(U32.is_ne(count, 0), U32.is_eq(count, records))
      trailer(ok, U32.is_zero(left), family, bits, left, size, total)
    case I.Moves{+board, n}:
      claim(R.key(board), R.key(Mirror.board(board)), U32.is_lt(count, I.record_limit()),
        family, bits, left, size, U32.inc(total), U32.inc(count))

def failed_part(+tag: I.Header, +why: String) -> Part(I.track(I.Failed{why}, tag)):
  %Equal.sym(I.Progress, I.track(I.Failed{why}, tag), I.Failed{why}, failed_tag(why, tag)) : Part(_)
  failure(why)

def tracked(+tag: I.Header, -p: I.Progress, prior: Part(p)) -> Part(I.track(p, tag)):
  prior(q => Part(I.track(q, tag)),
    +why => failed_part(tag, why),
    family => bits => +left => size => total => +count => advance(tag, family, bits, left, size, total, count))

def scan(frames: +List<I.Frame>, -p: I.Progress, prior: Part(p)) -> Part(P.scan(frames, p)):
  match frames:
    case Nil{}: prior
    case Con{+frame, tail}: scan(tail, I.track(p, I.decode(frame)), tracked(I.decode(frame), p, prior))

def partial_finish(+cols: Nat, -p: I.Progress, prior: Part(p), batch: Cert.Batch) ->
  {V.accepted(V.complete(cols, p, batch)) == False{} : Bool}:
  prior(q => {V.accepted(V.complete(cols, q, batch)) == False{} : Bool},
    +why => {==},
    family => bits => +left => size => total => +count =>
      P.finished(cols, I.Tracking{I.Part{family}, bits, left, size, total, count}, batch))

def progress(state: V.State) -> I.Progress:
  V.State{p, batch} = state
  p

def batch(state: V.State) -> Cert.Batch:
  V.State{p, b} = state
  b

def fragment(pair: Array<U32> & Array<U32>, bits: Array<U32>, count: U32, size: U32) ->
  Part(progress(V.fragment(pair, bits, count, size))):
  (table, family) = pair
  tracking(family, bits, count, size, 0, 0)

def start(input: I.BoardList, roots: I.BoardList) -> Part(progress(V.single(input, roots))):
  I.BoardList{family, size} = input
  I.BoardList{bits, count} = roots
  fragment(Array.clone(U32, family), bits, count, size)

def end_state(+n: Nat, +frames: +List<I.Frame>, state: V.State) ->
  {P.separate(n, frames, state) ==
    V.State{P.scan(frames, progress(state)), Cert.replay(n, P.project(frames), batch(state))} : V.State}:
  V.State{p, b} = state
  {==}

# Guarantees: a single-file replay cannot give a full verdict for any family or record stream.
# Why it matters: even the complete set of requested roots cannot promote a partial receipt.
law partial_cannot_certify:
  for ~input: I.BoardList
  for ~roots: I.BoardList
  for +n: Nat
  for +cols: Nat
  for +frames: +List<I.Frame>
  {V.accepted(V.close(cols, V.run(n, frames, V.single(input, roots)))) == False{} : Bool}
def partial_cannot_certify(input, roots, n, cols, frames):
  -state = V.single(input, roots)
  -final = {V.State{P.scan(frames, progress(state)), Cert.replay(n, P.project(frames), batch(state))} : V.State}
  same = Equal.trans(V.State, V.run(n, frames, state), P.separate(n, frames, state), final,
    P.stream_state(n, frames, V.single(input, roots)), end_state(n, frames, V.single(input, roots)))
  %Equal.sym(V.State, V.run(n, frames, state), final, same) : {V.accepted(V.close(cols, _)) == False{} : Bool}
  partial_finish(cols, P.scan(frames, progress(state)), scan(frames, progress(state), start(input, roots)),
    Cert.replay(n, P.project(frames), batch(V.single(input, roots))))
