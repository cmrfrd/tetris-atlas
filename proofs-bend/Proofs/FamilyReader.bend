# A pure model of RunFamilyStream's full-mode loop. Its inputs are the lines
# and each file's complete contents. It assumes reads fill the requested
# length or stop at EOF. File handles and native execution stay outside BendTT.
import Base
import ../Tetris/FamilyStream.bend as R
import ../Tetris/FamilyInput.bend as I
import ../Tetris/FamilyVerifier.bend as V
import ../Tetris/FamilyCertificate.bend as Cert
import ../Tetris/BoardSet.bend as S
import ./FamilyVerifier.bend as P
import ./FamilyNotices.bend as N
import ./FamilyPolicyCertificate.bend as Policy
import ./ReturnBranches.bend as Branches

type Block is Data:
  Block{frame: I.Frame, unread: +List<U32>}

def request(+prefix: +List<U32>, +rest: +List<U32>) -> Block:
  +size = U32.to_nat(I.request(I.header(prefix)))
  Block{I.Frame{prefix, List.take(&2, U32, rest, size)}, List.drop(&2, U32, rest, size)}

def pull(+data: +List<U32>) -> Block:
  +size = U32.to_nat(I.header_size())
  request(List.take(&2, U32, data, size), List.drop(&2, U32, data, size))

def frame(block: Block) -> I.Frame:
  Block{f, unread} = block
  f

def leftover(block: Block) -> +List<U32>:
  Block{f, unread} = block
  unread

def suffix(tag: I.Header, more: Unit -> +List<I.Frame>, rest: +List<I.Frame>) -> +List<I.Frame>:
  match tag:
    case I.Trailer{count}: rest
    case _: more(Unit{})

# The specification follows the header, independently of replay. An empty
# header is invalid, so running out of reads can never certify a prefix.
def frames(fuel: Nat, data: +List<U32>, +rest: +List<I.Frame>) -> +List<I.Frame>:
  match fuel:
    case 0n: [I.Frame{[], []}]
    case 1n+next:
      +block = pull(data)
      +item = frame(block)
      Con{item, suffix(I.decode(item), u => frames(next, leftover(block), rest), rest)}

def decode(+budget: Nat, files: +List<+List<U32>>) -> +List<I.Frame>:
  match files:
    case Nil{}: []
    case Con{data, tail}: frames(budget, data, decode(budget, tail))

# The driver follows notices. More continues in this file, Receipt moves
# to the next file, and Stop rejects without decoding the unread suffix.
def resume(step: V.Step, more: V.State -> (V.State -> Bool) -> Bool, rest: V.State -> Bool) -> Bool:
  match step:
    case V.Step{state, V.Stop{why}}: False{}
    case V.Step{state, V.More{}}: more(state, rest)
    case V.Step{state, V.Receipt{size, count, stats}}: rest(state)

def records(+n: Nat, fuel: Nat, data: +List<U32>, state: V.State, rest: V.State -> Bool) -> Bool:
  match fuel:
    case 0n: False{}
    case 1n+next:
      +block = pull(data)
      # Keep the continuation explicit here and in one_file. BendTT does
      # not identify a function with its eta expansion in this reduction.
      resume(V.push(n, frame(block), state),
        s => after => records(n, next, leftover(block), s, x => after(x)), rest)

def run(+n: Nat, cols: Nat, +budget: Nat, files: +List<+List<U32>>, state: V.State) -> Bool:
  match files:
    case Nil{}: V.accepted(V.close(cols, state))
    case Con{data, tail}: records(n, budget, data, state, s => run(n, cols, budget, tail, s))

def loaded(input: Result<&2,&1,String,I.BoardList>, budget: Nat, files: +List<+List<U32>>) -> Bool:
  match input:
    case Fail{why}: False{}
    case Done{family}: run(V.bag_size(), V.columns(), budget, files, V.full(family))

def check(seed: I.BoardList, lines: +List<String>, budget: Nat, files: +List<+List<U32>>) -> Bool:
  loaded(I.load(lines, Done{seed}), budget, files)

# 08. Online policies and entry

# The outer induction passes a correct continuation for all later files.
# The inner induction proves correctness through this file's next trailer.
def Same(+n: Nat, +cols: Nat, +tail: +List<I.Frame>, -rest: V.State -> Bool) -> Type:
  @s: V.State -> {rest(s) == N.result(n, cols, tail, s) : Bool}

def SameFile(+n: Nat, +cols: Nat, +inside: +List<I.Frame>, +tail: +List<I.Frame>,
  -more: V.State -> (V.State -> Bool) -> Bool, -rest: V.State -> Bool) -> Type:
  Same(n, cols, tail, rest) -> @s: V.State -> {more(s, rest) == N.result(n, cols, inside, s) : Bool}

# With no trailer, the only successful notice asks for another record.
def keep(+n: Nat, +cols: Nat, +inside: +List<I.Frame>,
  -more: V.State -> (V.State -> Bool) -> Bool, -rest: V.State -> Bool,
  later: Same(n, cols, inside, s => more(s, rest)), progress: I.Progress, batch: Cert.Batch) ->
  {resume(V.report(progress, None{}, 0, batch), more, rest) ==
    N.result(n, cols, inside, V.next(V.report(progress, None{}, 0, batch))) : Bool}:
  match progress batch:
    case p Cert.Rejected{}: N.rejected(n, cols, inside, p)
    case I.Failed{+why} Cert.Collected{table, roots, stats}:
      Equal.sym(Bool, N.result(n, cols, inside, V.State{I.Failed{why}, Cert.Collected{table, roots, stats}}),
        False{}, N.failed(n, cols, inside, why, Cert.Collected{table, roots, stats}))
    case I.Tracking{mode, bits, left, size, total, count} Cert.Collected{table, roots, stats}:
      later(V.State{I.Tracking{mode, bits, left, size, total, count}, Cert.Collected{table, roots, stats}})

# After a trailer, any receipt keeps the accumulated roots for the next file.
def advance(+n: Nat, +cols: Nat, +tail: +List<I.Frame>,
  -more: V.State -> (V.State -> Bool) -> Bool, -rest: V.State -> Bool,
  later: Same(n, cols, tail, rest), count: U32, progress: I.Progress, batch: Cert.Batch) ->
  {resume(V.submit(n, I.Trailer{count}, [], progress, batch), more, rest) ==
    N.result(n, cols, tail, V.next(V.submit(n, I.Trailer{count}, [], progress, batch))) : Bool}:
  match progress batch:
    case p Cert.Rejected{}: N.rejected(n, cols, tail, p)
    case I.Failed{+why} Cert.Collected{table, roots, stats}:
      Equal.sym(Bool, N.result(n, cols, tail, V.State{I.Failed{why}, Cert.Collected{table, roots, R.initial()}}),
        False{}, N.failed(n, cols, tail, why, Cert.Collected{table, roots, R.initial()}))
    case I.Tracking{mode, bits, left, size, total, open} Cert.Collected{table, roots, stats}:
      later(V.State{I.Tracking{mode, bits, left, size, total, open}, Cert.Collected{table, roots, R.initial()}})

def route(+n: Nat, +cols: Nat, +inside: +List<I.Frame>, +tail: +List<I.Frame>,
  -more: V.State -> (V.State -> Bool) -> Bool, -rest: V.State -> Bool,
  same: SameFile(n, cols, inside, tail, more, rest), later: Same(n, cols, tail, rest),
  tag: I.Header, bytes: +List<U32>, progress: I.Progress, batch: Cert.Batch) ->
  {resume(V.submit(n, tag, bytes, progress, batch), more, rest) ==
    N.result(n, cols, suffix(tag, u => inside, tail), V.next(V.submit(n, tag, bytes, progress, batch))) : Bool}:
  match tag batch:
    case I.Trailer{count} Cert.Rejected{}: N.rejected(n, cols, tail, progress)
    case I.Trailer{count} Cert.Collected{table, roots, stats}:
      advance(n, cols, tail, more, rest, later, count, progress, Cert.Collected{table, roots, stats})
    case I.Invalid{} prior:
      keep(n, cols, inside, more, rest, same(later), progress, Cert.add(n, Cert.EndFile{}, prior))
    case I.Moves{board, size} prior:
      keep(n, cols, inside, more, rest, same(later), progress, Cert.add(n, Cert.Record{board, bytes}, prior))

def step(+n: Nat, +cols: Nat, +inside: +List<I.Frame>, +tail: +List<I.Frame>,
  -more: V.State -> (V.State -> Bool) -> Bool, -rest: V.State -> Bool,
  same: SameFile(n, cols, inside, tail, more, rest), later: Same(n, cols, tail, rest),
  +item: I.Frame, state: V.State) ->
  {resume(V.push(n, item, state), more, rest) ==
    N.result(n, cols, suffix(I.decode(item), u => inside, tail), V.next(V.push(n, item, state))) : Bool}:
  V.State{progress, batch} = state
  +tag = I.decode(item)
  route(n, cols, inside, tail, more, rest, same, later, tag, V.payload(item), I.track(progress, tag), batch)

def one_file(+n: Nat, +cols: Nat, +fuel: Nat, +data: +List<U32>, +tail: +List<I.Frame>,
  -rest: V.State -> Bool, later: Same(n, cols, tail, rest), state: V.State) ->
  {records(n, fuel, data, state, rest) == N.result(n, cols, frames(fuel, data, tail), state) : Bool}:
  match fuel:
    case 0n:
      +invalid = {I.Frame{[], []} : I.Frame}
      Equal.sym(Bool, N.result(n, cols, [invalid], state), False{},
        N.malformed_frame_rejected(n, cols, invalid, [], state, {==}))
    case 1n+next:
      +block = pull(data)
      +item = frame(block)
      +unread = leftover(block)
      +inside = frames(next, unread, tail)
      step(n, cols, inside, tail, s => after => records(n, next, unread, s, after), rest,
        ih => s => one_file(n, cols, next, unread, tail, rest, ih, s), later, item, state)

def all_files(+n: Nat, +cols: Nat, +budget: Nat, files: +List<+List<U32>>, state: V.State) ->
  {run(n, cols, budget, files, state) == N.result(n, cols, decode(budget, files), state) : Bool}:
  match files:
    case Nil{}: {==}
    case Con{+data, +tail}:
      one_file(n, cols, budget, data, decode(budget, tail),
        s => run(n, cols, budget, tail, s), s => all_files(n, cols, budget, tail, s), state)

def prepared(input: Result<&2,&1,String,I.BoardList>, +budget: Nat, +files: +List<+List<U32>>) ->
  {loaded(input, budget, files) ==
    V.prepared(V.bag_size(), V.columns(), input, decode(budget, files)) : Bool}:
  match input:
    case Fail{why}: {==}
    case Done{family}: all_files(V.bag_size(), V.columns(), budget, files, V.full(family))

# Guarantees: the reader and the full check on its decoded frames agree, including on rejected files.
# Why it matters: moving to a new file only at a receipt cannot change the decision.
law reader_equivalence:
  for ~seed: I.BoardList
  for +lines: +List<String>
  for +budget: Nat
  for +files: +List<+List<U32>>
  {check(seed, lines, budget, files) == V.check(seed, lines, decode(budget, files)) : Bool}
def reader_equivalence(seed, lines, budget, files):
  prepared(I.load(lines, Done{seed}), budget, files)

def accepted(~seed: I.BoardList, ~lines: +List<String>, ~files: +List<+List<U32>>, ~budget: Nat,
  ok: {check(seed, lines, budget, files) == True{} : Bool}) ->
  {V.check(seed, lines, decode(budget, files)) == True{} : Bool}:
  %reader_equivalence(~seed, lines, budget, files) : {_ == True{} : Bool}
  ok

# Guarantees: full acceptance from the family lines and the contents of the strategy files proves infinite play.
# Why it matters: no assumption about the number of files, their sizes or their ordering is needed.
law files_sound:
  for ~seed: I.BoardList
  for ~lines: +List<String>
  for ~files: +List<+List<U32>>
  for ~budget: Nat
  for ok: {check(seed, lines, budget, files) == True{} : Bool}
  Branches.InfinitePlay()
def files_sound(seed, lines, files, budget, ok):
  P.certificate_sound(~seed, ~lines, ~decode(budget, files), accepted(~seed, ~lines, ~files, ~budget, ok))

# Guarantees: the same acceptance proves that one visible-turn rule has no first loss at any offset.
# Why it matters: the rule uses the roots reconstructed from the file contents.
law files_zero:
  for ~seed: I.BoardList
  for ~lines: +List<String>
  for ~files: +List<+List<U32>>
  for ~budget: Nat
  for ok: {check(seed, lines, budget, files) == True{} : Bool}
  for +offset: Nat
  Policy.Zero(~Cert.roots_of(P.project(decode(budget, files)), S.empty()), offset)
def files_zero(seed, lines, files, budget, ok, offset):
  P.certificate_zero(~seed, ~lines, ~decode(budget, files), accepted(~seed, ~lines, ~files, ~budget, ok), offset)
