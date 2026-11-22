# Experimental producer IO: fixed conservative filter, exact SQL on every hit.
import Base
import ../Tetris/Game.bend as G
import ./SqliteTarget.bend as T
import ./MembershipBits.bend as B
import ./MembershipBitsIO.bend as L

type FilterMode is Type:
  Raw{}
  Filtered{bits: Array<U32>}

type Counts is Data:
  Counts{lookups: U32, domain_rejected: U32, filter_rejected: U32, sql_queries: U32}

type Target is Type:
  Target{sql: T.Target, filter: FilterMode, counts: Counts}

def count.lookup(counts: Counts) -> Counts:
  Counts{n, d, f, q} = counts
  Counts{U32.add(n, 1), d, f, q}

def count.domain(counts: Counts) -> Counts:
  Counts{n, d, f, q} = counts
  Counts{n, U32.add(d, 1), f, q}

def count.filter(counts: Counts) -> Counts:
  Counts{n, d, f, q} = counts
  Counts{n, d, U32.add(f, 1), q}

def count.sql(counts: Counts) -> Counts:
  Counts{n, d, f, q} = counts
  Counts{n, d, f, U32.add(q, 1)}

def open.mode(path: String) -> IO(FilterMode):
  match path:
    case "-": IO.pure(FilterMode, Raw{})
    case other:
      do IO<FilterMode>:
        bits : Array<U32> <- L.load(other)
        return Filtered{bits}

def open(path: String, filter_path: String) -> IO(Result<&1, &1, U32 & String, Target>):
  do IO<Result<&1, &1, U32 & String, Target>>:
    filter : FilterMode <- open.mode(filter_path)
    sql : T.Target <- IO.try(T.Target, T.open(path))
    return Done{Target{sql, filter, Counts{0, 0, 0, 0}}}

def probe.done(pair: Array<U32> & Bool) -> FilterMode & Bool:
  (bits, yes) = pair
  (Filtered{bits}, yes)

def probe(filter: FilterMode, words: List<&2, U32>) -> FilterMode & Bool:
  match filter:
    case Raw{}: (Raw{}, True{})
    case Filtered{bits}: probe.done(B.contains(bits, words))

def contains.sql(pair: T.Target & Result<&1, &1, U32 & String, Bool>, filter: FilterMode, counts: Counts) -> Target & Result<&1, &1, U32 & String, Bool>:
  (sql, answer) = pair
  (Target{sql, filter, count.sql(counts)}, answer)

def contains.probed(pair: FilterMode & Bool, sql: T.Target, state: G.State, counts: Counts) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  match pair:
    case (filter, False{}):
      IO.pure(Target & Result<&1, &1, U32 & String, Bool>, (Target{sql, filter, count.filter(counts)}, Done{False{}}))
    case (filter, True{}):
      do IO<Target & Result<&1, &1, U32 & String, Bool>>:
        result : T.Target & Result<&1, &1, U32 & String, Bool> <- T.contains(sql, state)
        return contains.sql(result, filter, counts)

def contains.key(key: Maybe<&2, List<&2, U32>>, target: Target, state: G.State) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  match key:
    case None{}:
      Target{sql, filter, counts} = target
      IO.pure(Target & Result<&1, &1, U32 & String, Bool>, (Target{sql, filter, count.domain(count.lookup(counts))}, Done{False{}}))
    case Some{words}:
      Target{sql, filter, counts} = target
      contains.probed(probe(filter, words), sql, state, count.lookup(counts))

def contains(target: Target, +state: G.State) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  contains.key(T.key(state), target, state)

def snapshot(target: Target) -> Target & Counts:
  Target{sql, filter, +counts} = target
  (Target{sql, filter, counts}, counts)

def close(target: Target) -> IO(Result<&1, &1, U32 & String, Unit>):
  Target{sql, filter, counts} = target
  T.close(sql)
