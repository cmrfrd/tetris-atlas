# Build a trie from the exact starting boards whose records passed replay.
# At end of input the same landing bitset is scanned against that trie.
import Base
import ./Game.bend as G
import ./BoardSet.bend as S
import ./FamilyCoverage.bend as Cover
import ./FamilyStream.bend as R
import ./FamilyCache.bend as C

type Record is Data:
  Record{board: G.Board, moves: +List<U32>}
  EndFile{}

type Batch is Type:
  Rejected{}
  Collected{table: Array<U32>, roots: S.BoardSet, stats: R.Stats}

def collect(roots: S.BoardSet, board: G.Board, walk: R.Walk) -> Batch:
  match walk:
    case R.Live{table, cache, Nil{}, stats}: Collected{table, S.insert(roots, board), stats}
    case _: Rejected{}

def add(depth: Nat, record: Record, batch: Batch) -> Batch:
  match record batch:
    case _ Rejected{}: Rejected{}
    case EndFile{} Collected{table,roots,stats}: Collected{table, roots, R.initial()}
    case Record{+board,moves} Collected{table,roots,stats}:
      collect(roots, board, R.walk(depth, G.State{board, 0},
        R.Live{table, Array.new(C.Cache, 11n, C.Cold{}), moves, stats}))

def replay(+depth: Nat, records: +List<Record>, batch: Batch) -> Batch:
  match records:
    case Nil{}: batch
    case Con{head,tail}: replay(depth, tail, add(depth, head, batch))

def finish(cols: Nat, batch: Batch) -> Bool:
  match batch:
    case Rejected{}: False{}
    case Collected{table,+roots,stats}:
      Bool.and(S.has(roots, G.empty()), Cover.covers_at(cols, table, roots))

def test(depth: Nat, cols: Nat, table: Array<U32>, records: +List<Record>) -> Bool:
  finish(cols, replay(depth, records, Collected{table, S.empty(), R.initial()}))

# The logical name of the trie. Native replay builds it in a single pass.
def roots_of(records: +List<Record>, roots: S.BoardSet) -> S.BoardSet:
  match records:
    case Nil{}: roots
    case Con{EndFile{}, tail}: roots_of(tail, roots)
    case Con{Record{board,moves},tail}: roots_of(tail, S.insert(roots, board))
