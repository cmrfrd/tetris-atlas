# Native runtime IO only. Never import this module into a proof closure.
# One read-only connection and one prepared exact-key lookup per target.
import Base
import ../Tetris/Game.bend as G
import ../vendor/bend-over-sqlite/sqlite.bend as S

type Target is Type:
  Target{db: S.Connection, statement: S.Statement}

# The ten-byte SQL key is valid only at exhausted-bag boundaries below row eight.
def key.when(ok: Bool, bytes: List<&2, U32>) -> Maybe<&2, List<&2, U32>>:
  match ok:
    case True{}: Some{bytes}
    case False{}: None{}

def key(state: G.State) -> Maybe<&2, List<&2, U32>>:
  G.State{G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j}, bag} = state
  key.when(U32.is_zero(bag) && U32.is_le(a, 255) && U32.is_le(b, 255) &&
    U32.is_le(c, 255) && U32.is_le(d, 255) && U32.is_le(e, 255) &&
    U32.is_le(f, 255) && U32.is_le(g, 255) && U32.is_le(h, 255) &&
    U32.is_le(i, 255) && U32.is_le(j, 255), [a, b, c, d, e, f, g, h, i, j])

def open.prepared(pair: S.Connection & Result<&1, &1, U32 & String, S.Statement>) -> IO(Result<&1, &1, U32 & String, Target>):
  match pair:
    case (db, Done{statement}):
      IO.pure(Result<&1, &1, U32 & String, Target>, Done{Target{db, statement}})
    case (db, Fail{error}):
      do IO<Result<&1, &1, U32 & String, Target>>:
        cleanup : Result<&1, &1, U32 & String, Unit> <- S.dispose(db)
        return S.cleanup.merge(Target, Fail{error}, cleanup)

def open.configured(pair: S.Connection & Result<&1, &1, U32 & String, Unit>) -> IO(Result<&1, &1, U32 & String, Target>):
  match pair:
    case (db, Done{u}):
      do IO<Result<&1, &1, U32 & String, Target>>:
        prepared : S.Connection & Result<&1, &1, U32 & String, S.Statement> <- S.prepare(db, "SELECT 1 FROM states WHERE key=?1")
        open.prepared(prepared)
    case (db, Fail{error}):
      do IO<Result<&1, &1, U32 & String, Target>>:
        cleanup : Result<&1, &1, U32 & String, Unit> <- S.dispose(db)
        return S.cleanup.merge(Target, Fail{error}, cleanup)

def open.created(result: Result<&1, &1, U32 & String, S.Connection>) -> IO(Result<&1, &1, U32 & String, Target>):
  match result:
    case Fail{error}:
      IO.pure(Result<&1, &1, U32 & String, Target>, Fail{error})
    case Done{db}:
      do IO<Result<&1, &1, U32 & String, Target>>:
        configured : S.Connection & Result<&1, &1, U32 & String, Unit> <- S.script(db,
          "PRAGMA cache_size=-8192; PRAGMA temp_store=FILE; PRAGMA mmap_size=0; PRAGMA query_only=ON;")
        open.configured(configured)

def open(path: String) -> IO(Result<&1, &1, U32 & String, Target>):
  do IO<Result<&1, &1, U32 & String, Target>>:
    opened : Result<&1, &1, U32 & String, S.Connection> <- S.open_readonly(path)
    open.created(opened)

def row(result: Result<&1, &1, U32 & String, Maybe<&2, S.Row>>) -> Result<&1, &1, U32 & String, Bool>:
  match result:
    case Fail{error}: Fail{error}
    case Done{None{}}: Done{False{}}
    case Done{Some{S.Row{[S.Integer{S.I64{1, 0}}]}}}: Done{True{}}
    case Done{Some{other}}: Fail{(1, "Unexpected exact-target lookup row")}

def contains.stepped(db: S.Connection, pair: S.Statement & Result<&1, &1, U32 & String, Maybe<&2, S.Row>>) -> Target & Result<&1, &1, U32 & String, Bool>:
  (statement, result) = pair
  (Target{db, statement}, row(result))

def contains.bound(db: S.Connection, pair: S.Statement & Result<&1, &1, U32 & String, Unit>) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  match pair:
    case (statement, Fail{error}):
      IO.pure(Target & Result<&1, &1, U32 & String, Bool>, (Target{db, statement}, Fail{error}))
    case (statement, Done{u}):
      do IO<Target & Result<&1, &1, U32 & String, Bool>>:
        stepped : S.Statement & Result<&1, &1, U32 & String, Maybe<&2, S.Row>> <- S.step(statement)
        return contains.stepped(db, stepped)

def contains.reset(db: S.Connection, bytes: List<&2, U32>, pair: S.Statement & Result<&1, &1, U32 & String, Unit>) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  match pair:
    case (statement, Fail{error}):
      IO.pure(Target & Result<&1, &1, U32 & String, Bool>, (Target{db, statement}, Fail{error}))
    case (statement, Done{u}):
      do IO<Target & Result<&1, &1, U32 & String, Bool>>:
        bound : S.Statement & Result<&1, &1, U32 & String, Unit> <- S.bind(statement, 1, S.Blob{bytes})
        contains.bound(db, bound)

def contains.key(bytes: Maybe<&2, List<&2, U32>>, target: Target) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  match bytes:
    case None{}:
      IO.pure(Target & Result<&1, &1, U32 & String, Bool>, (target, Done{False{}}))
    case Some{bytes}:
      Target{db, statement} = target
      do IO<Target & Result<&1, &1, U32 & String, Bool>>:
        reset : S.Statement & Result<&1, &1, U32 & String, Unit> <- S.reset(statement)
        contains.reset(db, bytes, reset)

def contains(target: Target, state: G.State) -> IO(Target & Result<&1, &1, U32 & String, Bool>):
  contains.key(key(state), target)

def close(target: Target) -> IO(Result<&1, &1, U32 & String, Unit>):
  Target{db, statement} = target
  do IO<Result<&1, &1, U32 & String, Unit>>:
    finalized : Result<&1, &1, U32 & String, Unit> <- S.finalize(statement)
    disposed : Result<&1, &1, U32 & String, Unit> <- S.dispose(db)
    return S.cleanup.merge(Unit, finalized, disposed)
