# Pure streaming front end to FamilyCertificate. The file reader keeps State
# opaque. It can report a receipt, but only close can produce a full verdict.
import Base
import ./FamilyInput.bend as I
import ./FamilyCertificate.bend as Cert
import ./FamilyStream.bend as R
import ./BoardSet.bend as S

def bag_size() -> Nat:
  7n

def columns() -> Nat:
  10n

type State is Type:
  State{progress: I.Progress, evidence: Cert.Batch}

type Notice is Data:
  Stop{reason: String}
  More{}
  Receipt{size: U32, count: U32, stats: R.Stats}

type Step is Type:
  Step{state: State, notice: Notice}

type Verdict is Data:
  Error{reason: String}
  Partial{}
  Verified{size: U32, count: U32}

def begin(table: Array<U32>, progress: I.Progress) -> State:
  State{progress, Cert.Collected{table, S.empty(), R.initial()}}

def start(pair: Array<U32> & Array<U32>, +size: U32) -> State:
  (family, pending) = pair
  begin(family, I.Tracking{I.Full{}, pending, size, size, 0, 0})

def full(input: I.BoardList) -> State:
  I.BoardList{family, size} = input
  start(Array.clone(U32, family), size)

def fragment(pair: Array<U32> & Array<U32>, pending: Array<U32>, count: U32, size: U32) -> State:
  (table, members) = pair
  begin(table, I.Tracking{I.Part{members}, pending, count, size, 0, 0})

def single(input: I.BoardList, roots: I.BoardList) -> State:
  I.BoardList{family, size} = input
  I.BoardList{pending, count} = roots
  fragment(Array.clone(U32, family), pending, count, size)

# Invalid frames poison Progress permanently. Their projection has no moves
# and cannot add any root to the evidence.
def record(tag: I.Header, bytes: +List<U32>) -> Cert.Record:
  match tag:
    case I.Moves{board, n}: Cert.Record{board, bytes}
    case _: Cert.EndFile{}

def message(progress: I.Progress, previous: Maybe<&2,R.Stats>, count: U32) -> I.Progress & Notice:
  match progress previous:
    case I.Failed{+why} _: (I.Failed{why}, Stop{why})
    case I.Tracking{mode, bits, left, +size, total, n} Some{stats}:
      (I.Tracking{mode, bits, left, size, total, n}, Receipt{size, count, stats})
    case other None{}: (other, More{})

def emit(pair: I.Progress & Notice, batch: Cert.Batch) -> Step:
  (progress, notice) = pair
  Step{State{progress, batch}, notice}

def report(progress: I.Progress, previous: Maybe<&2,R.Stats>, count: U32, result: Cert.Batch) -> Step:
  match result:
    case Cert.Rejected{}: Step{State{progress, Cert.Rejected{}}, Stop{"invalid or incomplete strategy"}}
    case Cert.Collected{table, roots, stats}:
      emit(message(progress, previous, count), Cert.Collected{table, roots, stats})

def submit(depth: Nat, tag: I.Header, bytes: +List<U32>, progress: I.Progress, batch: Cert.Batch) -> Step:
  match tag batch:
    case I.Trailer{count} Cert.Collected{table, roots, +stats}:
      reset = Cert.add(depth, Cert.EndFile{}, Cert.Collected{table, roots, stats})
      report(progress, Some{stats}, count, reset)
    case kind prior: report(progress, None{}, 0, Cert.add(depth, record(kind, bytes), prior))

def payload(frame: I.Frame) -> +List<U32>:
  I.Frame{prefix, bytes} = frame
  bytes

def push(depth: Nat, +frame: I.Frame, state: State) -> Step:
  State{progress, batch} = state
  bytes = payload(frame)
  +tag = I.decode(frame)
  submit(depth, tag, bytes, I.track(progress, tag), batch)

def verdict(passed: Bool, size: U32, count: U32) -> Verdict:
  match passed:
    case False{}: Error{"uncovered landing"}
    case True{}: Verified{size, count}

def partial(batch: Cert.Batch) -> Verdict:
  match batch:
    case Cert.Rejected{}: Error{"invalid or incomplete strategy"}
    case Cert.Collected{table, roots, stats}: Partial{}

def ready(cols: Nat, mode: I.Mode, covered: Bool, ended: Bool, left: U32,
  size: U32, total: U32, batch: Cert.Batch) -> Verdict:
  match mode covered ended:
    case _ False{} _: Error{"uncovered boards=" ++ U32.show(left)}
    case _ _ False{}: Error{"missing end record"}
    case I.Part{members} True{} True{}: partial(batch)
    case I.Full{} True{} True{}: verdict(Cert.finish(cols, batch), size, total)

def complete(cols: Nat, progress: I.Progress, batch: Cert.Batch) -> Verdict:
  match progress:
    case I.Failed{why}: Error{why}
    case I.Tracking{mode, bits, +left, size, +total, count}:
      ready(cols, mode, U32.is_zero(left), Bool.and(U32.is_ne(total, 0), U32.is_zero(count)),
        left, size, total, batch)

def close(cols: Nat, state: State) -> Verdict:
  State{progress, batch} = state
  complete(cols, progress, batch)

def accepted(result: Verdict) -> Bool:
  match result:
    case Verified{size, count}: True{}
    case _: False{}

# Logical fold over the same start, push and close used by the native reader.
# The executable consumes one frame at a time, never a list of files in RAM.
def next(step: Step) -> State:
  Step{state, notice} = step
  state

def run(+depth: Nat, frames: +List<I.Frame>, state: State) -> State:
  match frames:
    case Nil{}: state
    case Con{frame, tail}: run(depth, tail, next(push(depth, frame, state)))

def verify(depth: Nat, cols: Nat, input: I.BoardList, frames: +List<I.Frame>) -> Bool:
  accepted(close(cols, run(depth, frames, full(input))))

def prepared(depth: Nat, cols: Nat, input: Result<&2,&1,String,I.BoardList>, frames: +List<I.Frame>) -> Bool:
  match input:
    case Fail{why}: False{}
    case Done{family}: verify(depth, cols, family, frames)

# The reader starts with I.empty(). Soundness holds for any initial bitset
# and count, so evaluation of a 2^24-word array is unnecessary in the proof.
# The mathematical fold and the file reader use the same row, push and close.
def check(seed: I.BoardList, lines: +List<String>, frames: +List<I.Frame>) -> Bool:
  prepared(bag_size(), columns(), I.load(lines, Done{seed}), frames)
