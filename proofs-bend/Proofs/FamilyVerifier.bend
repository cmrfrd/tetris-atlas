import Base
import ../Tetris/BoardSet.bend as S
import ../Tetris/FamilyStream.bend as R
import ../Tetris/FamilyCertificate.bend as Cert
import ../Tetris/FamilyInput.bend as I
import ../Tetris/FamilyVerifier.bend as V
import ./CodecArrayUpdate.bend as U
import ./ReturnBranches.bend as Branches
import ./FamilyCertificate.bend as Verified
import ./FamilyPolicyCertificate.bend as Policy
import ./Equality.bend as Equality
import ./Arithmetic.bend as A

# 08. Online policies and entry

def project(frames: +List<I.Frame>) -> +List<Cert.Record>:
  match frames:
    case Nil{}: []
    case Con{+frame, tail}: Con{V.record(I.decode(frame), V.payload(frame)), project(tail)}

def scan(frames: +List<I.Frame>, progress: I.Progress) -> I.Progress:
  match frames:
    case Nil{}: progress
    case Con{frame, tail}: scan(tail, I.track(progress, I.decode(frame)))

def allow(mode: I.Mode, covered: Bool, ended: Bool) -> Bool:
  match mode:
    case I.Full{}: Bool.and(covered, ended)
    case I.Part{members}: False{}

def eligible(progress: I.Progress) -> Bool:
  match progress:
    case I.Tracking{mode, pending, left, size, total, count}:
      allow(mode, U32.is_zero(left), Bool.and(U32.is_ne(total, 0), U32.is_zero(count)))
    case _: False{}

def table(input: I.BoardList) -> Array<U32>:
  I.BoardList{bits, size} = input
  bits

def initial(input: I.BoardList) -> I.Progress:
  I.BoardList{bits, +size} = input
  I.Tracking{I.Full{}, bits, size, size, 0, 0}

def separate(n: Nat, +frames: +List<I.Frame>, state: V.State) -> V.State:
  V.State{progress, batch} = state
  V.State{scan(frames, progress), Cert.replay(n, project(frames), batch)}

# The affine arrays in a Step can be consumed only once. Carry the next
# state to the induction hypothesis along with its exact specification.
def Linked(-step: V.Step, -expected: V.State) -> Type:
  @-Post: (V.State -> Type) ->
  (@state: V.State -> {state == expected : V.State} -> Post(state)) ->
  Post(V.next(step))

def emitted(progress: I.Progress, previous: Maybe<&2,R.Stats>, count: U32, batch: Cert.Batch) ->
  Linked(V.emit(V.message(progress, previous, count), batch), V.State{progress, batch}):
  match progress previous:
    case I.Failed{why} Some{stats}: Post => resume => resume(V.State{I.Failed{why}, batch}, {==})
    case I.Failed{why} None{}: Post => resume => resume(V.State{I.Failed{why}, batch}, {==})
    case I.Tracking{mode, bits, left, size, total, n} Some{stats}:
      Post => resume => resume(V.State{I.Tracking{mode, bits, left, size, total, n}, batch}, {==})
    case I.Tracking{mode, bits, left, size, total, n} None{}:
      Post => resume => resume(V.State{I.Tracking{mode, bits, left, size, total, n}, batch}, {==})

def reported(progress: I.Progress, previous: Maybe<&2,R.Stats>, count: U32, batch: Cert.Batch) ->
  Linked(V.report(progress, previous, count, batch), V.State{progress, batch}):
  match batch:
    case Cert.Rejected{}: Post => resume => resume(V.State{progress, Cert.Rejected{}}, {==})
    case Cert.Collected{table, roots, stats}:
      emitted(progress, previous, count, Cert.Collected{table, roots, stats})

def submitted(+n: Nat, +tag: I.Header, +bytes: +List<U32>, progress: I.Progress, batch: Cert.Batch) ->
  Linked(V.submit(n, tag, bytes, progress, batch), V.State{progress, Cert.add(n, V.record(tag, bytes), batch)}):
  match tag batch:
    case I.Trailer{count} Cert.Collected{table, roots, +stats}:
      reported(progress, Some{stats}, count, Cert.Collected{table, roots, R.initial()})
    case I.Trailer{count} Cert.Rejected{}:
      reported(progress, None{}, 0, Cert.Rejected{})
    case I.Invalid{} prior: reported(progress, None{}, 0, Cert.add(n, Cert.EndFile{}, prior))
    case I.Moves{board, size} prior: reported(progress, None{}, 0, Cert.add(n, Cert.Record{board, bytes}, prior))

# Guarantees: streaming computes exactly the same state as the inventory scan and game replay separately.
# Why it matters: diagnostics and trailer resets cannot alter the family or manufacture accepted roots.
law stream_state:
  for +n: Nat
  for +frames: +List<I.Frame>
  for state: V.State
  {V.run(n, frames, state) == separate(n, frames, state) : V.State}
def stream_state(n, frames, state):
  match frames state:
    case Nil{} V.State{progress, batch}: {==}
    case Con{+frame, +tail} V.State{progress, batch}:
      +tag = I.decode(frame)
      +bytes = V.payload(frame)
      -expected = {V.State{I.track(progress, tag), Cert.add(n, V.record(tag, bytes), batch)} : V.State}
      submitted(n, tag, bytes, I.track(progress, tag), batch)(
        s => {V.run(n, tail, s) == separate(n, tail, expected) : V.State},
        s => eq => Equal.trans(V.State, V.run(n, tail, s), separate(n, tail, s), separate(n, tail, expected),
          stream_state(n, tail, s), Equal.cong(V.State, V.State, x => separate(n, tail, x), s, expected, eq)))

# Cloning supplies the destructive inventory and the immutable landing
# table. Both start as the exact input even for an unbalanced array.
def copied(bits: Array<U32>) ->
  {Array.clone(U32, bits) == (bits, bits) : Array<U32> & Array<U32>}:
  match bits:
    case ALeaf{x}: {==}
    case ANode{lo, hi}:
      %Equal.sym(Array<U32> & Array<U32>, Array.clone(U32, lo), (lo,lo), copied(lo)) : {Array.clone.node(U32, _, Array.clone(U32, hi)) ==
        (ANode{lo, hi}, ANode{lo, hi}) : Array<U32> & Array<U32>}
      %Equal.sym(Array<U32> & Array<U32>, Array.clone(U32, hi), (hi,hi), copied(hi)) : {Array.clone.node(U32, (lo,lo), _) ==
        (ANode{lo, hi}, ANode{lo, hi}) : Array<U32> & Array<U32>}
      {==}

def started(input: I.BoardList) ->
  {V.full(input) == V.begin(table(input), initial(input)) : V.State}:
  I.BoardList{bits, +size} = input
  Equal.cong(Array<U32> & Array<U32>, V.State, pair => V.start(pair, size),
    Array.clone(U32, bits), (bits, bits), copied(bits))

def flag(ok: Bool, size: U32, count: U32) ->
  {V.accepted(V.verdict(ok, size, count)) == ok : Bool}:
  match ok:
    case False{}: {==}
    case True{}: {==}

def never_full(batch: Cert.Batch) -> {V.accepted(V.partial(batch)) == False{} : Bool}:
  match batch:
    case Cert.Rejected{}: {==}
    case Cert.Collected{table, roots, stats}: {==}

def final_flag(+cols: Nat, mode: I.Mode, covered: Bool, ended: Bool, left: U32, size: U32,
  total: U32, batch: Cert.Batch) ->
  {V.accepted(V.ready(cols, mode, covered, ended, left, size, total, batch)) ==
    Bool.and(allow(mode, covered, ended), Cert.finish(cols, batch)) : Bool}:
  match mode covered ended:
    case I.Full{} False{} False{}: {==}
    case I.Full{} False{} True{}: {==}
    case I.Full{} True{} False{}: {==}
    case I.Full{} True{} True{}: flag(Cert.finish(cols, batch), size, total)
    case I.Part{members} False{} False{}: {==}
    case I.Part{members} False{} True{}: {==}
    case I.Part{members} True{} False{}: {==}
    case I.Part{members} True{} True{}: never_full(batch)

def finished(+cols: Nat, progress: I.Progress, batch: Cert.Batch) ->
  {V.accepted(V.complete(cols, progress, batch)) ==
    Bool.and(eligible(progress), Cert.finish(cols, batch)) : Bool}:
  match progress:
    case I.Failed{why}: {==}
    case I.Tracking{mode, bits, +left, size, +total, count}:
      final_flag(cols, mode, U32.is_zero(left), Bool.and(U32.is_ne(total, 0), U32.is_zero(count)),
        left, size, total, batch)

# Guarantees: full acceptance is exactly a complete inventory and a successful certificate test.
# Why it matters: a partial receipt, rejected frame or missing trailer cannot certify survival.
law exact_acceptance:
  for ~input: I.BoardList
  for +n: Nat
  for +cols: Nat
  for +frames: +List<I.Frame>
  {V.verify(n, cols, input, frames) ==
    Bool.and(eligible(scan(frames, initial(input))), Cert.test(n, cols, table(input), project(frames))) : Bool}
def exact_acceptance(input, n, cols, frames):
  -base = V.begin(table(input), initial(input))
  -run = V.run(n, frames, V.full(input))
  -checked = separate(n, frames, base)
  same = Equal.trans(V.State, run, separate(n, frames, V.full(input)), checked,
    stream_state(n, frames, V.full(input)),
    Equal.cong(V.State, V.State, s => separate(n, frames, s), V.full(input), base, started(input)))
  %Equal.sym(V.State, run, checked, same) :
    {V.accepted(V.close(cols, _)) == Bool.and(eligible(scan(frames, initial(input))),
      Cert.test(n, cols, table(input), project(frames))) : Bool}
  finished(cols, scan(frames, initial(input)),
    Cert.replay(n, project(frames), Cert.Collected{table(input), S.empty(), R.initial()}))

# Guarantees: a full verdict always supplies the evidence needed for the game theorem.
# Why it matters: no caller-supplied count or bitset invariant is required.
law full_acceptance:
  for ~input: I.BoardList
  for +n: Nat
  for +cols: Nat
  for +frames: +List<I.Frame>
  for ok: {V.verify(n, cols, input, frames) == True{} : Bool}
  {Cert.test(n, cols, table(input), project(frames)) == True{} : Bool}
def full_acceptance(input, n, cols, frames, ok):
  +tracked = eligible(scan(frames, initial(input)))
  +played = Cert.test(n, cols, table(input), project(frames))
  Equality.and_right(tracked, played, Equal.trans(Bool, Bool.and(tracked, played),
    V.verify(n, cols, input, frames), True{},
    Equal.sym(Bool, V.verify(n, cols, input, frames), Bool.and(tracked, played),
      exact_acceptance(~input, n, cols, frames)), ok))

def model(-bits: Array<U32>, view: U.Snapshot(U32, bits)) -> U.Tree<U32>:
  (tree, built) = view
  tree

def snapshot(input: I.BoardList) -> U.Tree<U32>:
  model(table(input), U.snapshot(U32, table(input)))

def built(-bits: Array<U32>, view: U.Snapshot(U32, bits)) ->
  {U.build(U32, model(bits, view)) == bits : Array<U32>}:
  (tree, same) = view
  same

# The snapshot is a proof-only name for any array. No tree conversion or
# second pass over the frames takes place in the native checker.
def replayed(~input: I.BoardList, +n: Nat, +cols: Nat, +frames: +List<I.Frame>,
  ok: {V.verify(n, cols, input, frames) == True{} : Bool}) ->
  {Cert.test(n, cols, U.build(U32, snapshot(input)), project(frames)) == True{} : Bool}:
  %Equal.sym(Array<U32>, U.build(U32, snapshot(input)), table(input),
    built(table(input), U.snapshot(U32, table(input)))) :
    {Cert.test(n, cols, _, project(frames)) == True{} : Bool}
  full_acceptance(~input, n, cols, frames, ok)

# Guarantees: any full verdict at the game dimensions proves survival from the actual empty start.
# Why it matters: no producer, file order, table shape or hash is a premise of the proof.
law verified_family_plays_forever:
  for ~input: I.BoardList
  for ~frames: +List<I.Frame>
  for +n: Nat
  for depth: {n == 7n : Nat}
  for +cols: Nat
  for width: {cols == 10n : Nat}
  for ok: {V.verify(n, cols, input, frames) == True{} : Bool}
  Branches.InfinitePlay()
def verified_family_plays_forever(input, frames, n, depth, cols, width, ok):
  Verified.mirrored_streams_play_forever(~snapshot(input), ~project(frames), n, depth, cols, width,
    replayed(~input, n, cols, frames, ok))

# Guarantees: every first-loss coefficient vanishes for one policy on visible turns.
# Why it matters: the policy may use a different winning move from the one recorded in a frame.
law verified_family_zero:
  for ~input: I.BoardList
  for ~frames: +List<I.Frame>
  for +n: Nat
  for depth: {n == 7n : Nat}
  for +cols: Nat
  for width: {cols == 10n : Nat}
  for ok: {V.verify(n, cols, input, frames) == True{} : Bool}
  for +offset: Nat
  Policy.Zero(~Cert.roots_of(project(frames), S.empty()), offset)
def verified_family_zero(input, frames, n, depth, cols, width, ok, offset):
  Policy.mirrored_streams_zero(~snapshot(input), ~project(frames), n, depth, cols, width,
    replayed(~input, n, cols, frames, ok), offset)

# A rejected text input never reaches the record verifier. Its fallback
# value is used only to name a closed template argument in the proof.
def decoded(input: Result<&2,&1,String,I.BoardList>) -> I.BoardList:
  match input:
    case Fail{why}: I.BoardList{ALeaf{0}, 0}
    case Done{family}: family

def parsed(+n: Nat, +cols: Nat, input: Result<&2,&1,String,I.BoardList>, +frames: +List<I.Frame>,
  ok: {V.prepared(n, cols, input, frames) == True{} : Bool}) ->
  {V.verify(n, cols, decoded(input), frames) == True{} : Bool}:
  match input:
    case Fail{why}: Empty.absurd({V.verify(n, cols, I.BoardList{ALeaf{0}, 0}, frames) == True{} : Bool}, A.false_true(ok))
    case Done{family}: ok

def family(seed: I.BoardList, lines: +List<String>) -> I.BoardList:
  decoded(I.load(lines, Done{seed}))

# Guarantees: the checker on family lines and strategy frames proves universal play from empty.
# Why it matters: even an untrusted input source cannot supply a missing game obligation.
law certificate_sound:
  for ~seed: I.BoardList
  for ~lines: +List<String>
  for ~frames: +List<I.Frame>
  for ok: {V.check(seed, lines, frames) == True{} : Bool}
  Branches.InfinitePlay()
def certificate_sound(seed, lines, frames, ok):
  verified_family_plays_forever(~family(seed, lines), ~frames, 7n, {==}, 10n, {==},
    parsed(7n, 10n, I.load(lines, Done{seed}), frames, ok))

# Guarantees: the same decision implies zero first losses at every offset for one visible-turn policy.
# Why it matters: the extracted rule has no access to a future draw or the producer.
law certificate_zero:
  for ~seed: I.BoardList
  for ~lines: +List<String>
  for ~frames: +List<I.Frame>
  for ok: {V.check(seed, lines, frames) == True{} : Bool}
  for +offset: Nat
  Policy.Zero(~Cert.roots_of(project(frames), S.empty()), offset)
def certificate_zero(seed, lines, frames, ok, offset):
  verified_family_zero(~family(seed, lines), ~frames, 7n, {==}, 10n, {==},
    parsed(7n, 10n, I.load(lines, Done{seed}), frames, ok), offset)
