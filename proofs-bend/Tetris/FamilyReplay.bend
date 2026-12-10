# Independent replay of a closed bag-boundary family.
#
# Given a finite family F of boards, decide from the game alone:
#
#   closed: every b in F has wins(7, State{b, 0})
#   entry:  wins(7, Game.init())
#
# where wins(0, s) means s.remaining = 0 and s.board is in F, and
# wins(1+n, s) means: for every piece p with Game.draw(s, p) = Some{turn},
# some move m has Game.play(turn, m) = Played{next, lines} and wins(n, next).
#
# This file shares no code with the producer (FamilySearch, FamilyWalk): it
# has its own board set, memo, move order and search, and it uses only
# Game.draw, Policy.play_move and the 40-move catalog Predecessor.candidates.
# There is no height or hole cap here. The search only proposes a policy.
# The verdict comes from `orders`, which follows that policy through every
# one of the 7! = 5040 draw orders of the bag, calling Game.draw and
# Game.play at each step and checking membership at each exhausted bag.
# A board that the proposal misses is reported unconfirmed, not lost.

import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./Predecessor.bend as Pre

# ---------------------------------------------------------------- board set

type Tree is Data:
  Leaf{}
  Fork{left: Tree, board: G.Board, right: Tree}

def after_tie(first: Cmp, rest: Cmp) -> Cmp:
  match first:
    case LT{}: LT{}
    case GT{}: GT{}
    case EQ{}: rest

def board_order(x: G.Board, y: G.Board) -> Cmp:
  G.Board{a, b, c, d, e, f, g, h, i, j} = x
  G.Board{p, q, r, s, t, u, v, w, k, l} = y
  after_tie(U32.cmp(a, p), after_tie(U32.cmp(b, q), after_tie(U32.cmp(c, r), after_tie(U32.cmp(d, s),
    after_tie(U32.cmp(e, t), after_tie(U32.cmp(f, u), after_tie(U32.cmp(g, v), after_tie(U32.cmp(h, w),
      after_tie(U32.cmp(i, k), U32.cmp(j, l))))))))))

def descend(order: Cmp, lower: Unit -> Bool, upper: Unit -> Bool) -> Bool:
  match order:
    case LT{}: lower(Unit{})
    case GT{}: upper(Unit{})
    case EQ{}: True{}

def has(tree: Tree, +board: G.Board) -> Bool:
  match tree:
    case Leaf{}: False{}
    case Fork{left, +other, right}:
      descend(board_order(board, other), _ => has(left, board), _ => has(right, board))

def graft(order: Cmp, +left: Tree, +other: G.Board, +right: Tree, lower: Unit -> Tree, upper: Unit -> Tree) -> Tree:
  match order:
    case LT{}: Fork{lower(Unit{}), other, right}
    case GT{}: Fork{left, other, upper(Unit{})}
    case EQ{}: Fork{left, other, right}

def add(tree: Tree, +board: G.Board) -> Tree:
  match tree:
    case Leaf{}: Fork{Leaf{}, board, Leaf{}}
    case Fork{+left, +other, +right}:
      graft(board_order(board, other), left, other, right, _ => add(left, board), _ => add(right, board))

def size(tree: Tree) -> Nat:
  match tree:
    case Leaf{}: 0n
    case Fork{left, board, right}: 1n+Nat.add(size(left), size(right))

def boards(tree: Tree, acc: +List<G.Board>) -> +List<G.Board>:
  match tree:
    case Leaf{}: acc
    case Fork{left, board, right}: boards(left, Con{board, boards(right, acc)})

# wins(0, state): the bag is exhausted and the board is a member.
def landed(+family: Tree, state: G.State) -> Bool:
  G.State{+board, remaining} = state
  Bool.and(U32.is_zero(remaining), has(family, board))

# ---------------------------------------------------------------- options

# Each legal successor of a turn, with an ordering score that only steers
# the proposal: 64 per covered empty cell, twice the column heights, the
# surface steps and four times the highest column.
type Option is Data:
  Option{move: P.AtlasMove, state: G.State, score: Nat}

def covered(+bits: U32) -> Nat:
  Nat.sub(G.height(bits), U32.popcount(bits))

def step(+x: Nat, +y: Nat) -> Nat:
  Nat.add(Nat.sub(x, y), Nat.sub(y, x))

def heights_score(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +e: Nat, +f: Nat, +g: Nat, +h: Nat, +i: Nat, +j: Nat) -> Nat:
  +sum = Nat.add(Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(Nat.add(Nat.add(e, f), Nat.add(g, h)), Nat.add(i, j)))
  +top = Nat.max(Nat.max(Nat.max(Nat.max(a, b), Nat.max(c, d)), Nat.max(Nat.max(e, f), Nat.max(g, h))), Nat.max(i, j))
  +steps = Nat.add(Nat.add(Nat.add(step(a, b), step(b, c)), Nat.add(step(c, d), step(d, e))),
    Nat.add(Nat.add(step(e, f), step(f, g)), Nat.add(Nat.add(step(g, h), step(h, i)), step(i, j))))
  Nat.add(Nat.mul(2n, sum), Nat.add(steps, Nat.mul(4n, top)))

def score(board: G.Board) -> Nat:
  G.Board{+a, +b, +c, +d, +e, +f, +g, +h, +i, +j} = board
  +holes = Nat.add(Nat.add(Nat.add(covered(a), covered(b)), Nat.add(covered(c), covered(d))),
    Nat.add(Nat.add(Nat.add(covered(e), covered(f)), Nat.add(covered(g), covered(h))), Nat.add(covered(i), covered(j))))
  Nat.add(Nat.mul(64n, holes), heights_score(G.height(a), G.height(b), G.height(c), G.height(d), G.height(e),
    G.height(f), G.height(g), G.height(h), G.height(i), G.height(j)))

def equal_order(order: Cmp) -> Bool:
  match order:
    case EQ{}: True{}
    case LT{}: False{}
    case GT{}: False{}

def same_state(x: G.State, y: G.State) -> Bool:
  G.State{a, am} = x
  G.State{b, bm} = y
  Bool.and(equal_order(board_order(a, b)), U32.is_eq(am, bm))

type Slot3 is Data:
  Ahead{}
  Twin{}
  Behind{}

def slot_of(less: Bool, twin: Bool) -> Slot3:
  match less twin:
    case True{} _: Ahead{}
    case False{} True{}: Twin{}
    case False{} False{}: Behind{}

def compare_option(x: Option, y: Option) -> Slot3:
  Option{m1, s1, +c1} = x
  Option{m2, s2, +c2} = y
  slot_of(Nat.is_lt(c1, c2), Bool.and(Nat.is_eq(c1, c2), same_state(s1, s2)))

def put_option(spot: Slot3, +room: Nat, +option: Option, +head: Option, +tail: +List<Option>,
  later: Unit -> +List<Option>) -> +List<Option>:
  match spot:
    case Ahead{}: Con{option, List.take(&2, Option, Con{head, tail}, room)}
    case Twin{}: Con{head, tail}
    case Behind{}: Con{head, later(Unit{})}

def insert_option(room: Nat, +option: Option, list: +List<Option>) -> +List<Option>:
  match room list:
    case 0n _: []
    case 1n+more Nil{}: [option]
    case 1n+ +more Con{+head, +tail}:
      put_option(compare_option(option, head), more, option, head, tail, _ => insert_option(more, option, tail))

def offer(+room: Nat, +move: P.AtlasMove, outcome: G.Outcome, list: +List<Option>) -> +List<Option>:
  match outcome:
    case G.Played{+state, lines}:
      G.State{+board, remaining} = state
      insert_option(room, Option{move, state, score(board)}, list)
    case G.Invalid{}: list
    case G.TopOut{}: list

def gather(moves: +List<P.AtlasMove>, +room: Nat, +turn: G.Turn, list: +List<Option>) -> +List<Option>:
  match moves:
    case Nil{}: list
    case Con{+move, rest}: gather(rest, room, turn, offer(room, move, P.play_move(turn, move), list))

def room_of(last: Nat, beam: Nat) -> Nat:
  match last beam:
    case 0n _: 64n
    case _ 0n: 64n
    case _ 1n+more: 1n+more

# Every catalog move is played and one option is kept per exact successor
# state. Before the last piece of the bag (n > 0) at most `beam` best are
# kept (0 keeps all); on the last piece every option is kept.
def options(+beam: Nat, +n: Nat, +turn: G.Turn) -> +List<Option>:
  gather(Pre.candidates(), room_of(n, beam), turn, [])

# ---------------------------------------------------------------- memo

type Cell is Data:
  Open{}
  Known{board: G.Board, remaining: U32, left: U32, won: Bool}

type Ctx is Type:
  Ctx{memo: Array<Cell>, nodes: U32, orders: U32}

def djb(+h: U32, w: U32) -> U32:
  U32.xor(U32.add(U32.shln(h, 5n), h), w)

def cell_hash(board: G.Board, remaining: U32, left: U32) -> U32:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  +x = djb(djb(djb(djb(djb(djb(djb(djb(djb(djb(djb(djb(5381, a), b), c), d), e), f), g), h), i), j), remaining), left)
  +y = U32.mul(U32.xor(x, U32.shrn(x, 16n)), 2246822507)
  U32.xor(y, U32.shrn(y, 13n))

def same_cell(board: G.Board, remaining: U32, left: U32, +other: G.Board, +r: U32, +l: U32) -> Bool:
  Bool.and(same_state(G.State{board, remaining}, G.State{other, r}), U32.is_eq(left, l))

type Found is Data:
  Missing{}
  Hit{won: Bool}

def probe_hit(same: Bool, memo: Array<Cell>, won: Bool, next: Array<Cell> -> Array<Cell> & Found) -> Array<Cell> & Found:
  match same:
    case True{}: (memo, Hit{won})
    case False{}: next(memo)

def probe_cell(cell: Cell, memo: Array<Cell>, +board: G.Board, +remaining: U32, +left: U32,
  next: Array<Cell> -> Array<Cell> & Found) -> Array<Cell> & Found:
  match cell:
    case Open{}: (memo, Missing{})
    case Known{b, r, l, won}: probe_hit(same_cell(b, r, l, board, remaining, left), memo, won, next)

def probe_pair(pair: Array<Cell> & Cell, +board: G.Board, +remaining: U32, +left: U32,
  next: Array<Cell> -> Array<Cell> & Found) -> Array<Cell> & Found:
  (memo, cell) = pair
  probe_cell(cell, memo, board, remaining, left, next)

def probe(count: Nat, memo: Array<Cell>, +index: U32, +board: G.Board, +remaining: U32, +left: U32) -> Array<Cell> & Found:
  match count:
    case 0n: (memo, Missing{})
    case 1n+ +more:
      probe_pair(Array.get(Cell, memo, index), board, remaining, left,
        m => probe(more, m, (index + 1 : U32), board, remaining, left))

def recalled(nodes: U32, orders: U32, pair: Array<Cell> & Found) -> Ctx & Found:
  (memo, found) = pair
  (Ctx{memo, nodes, orders}, found)

def recall(ctx: Ctx, state: G.State, +left: U32) -> Ctx & Found:
  Ctx{memo, nodes, orders} = ctx
  G.State{+board, +remaining} = state
  recalled(nodes, orders, probe(64n, memo, cell_hash(board, remaining, left), board, remaining, left))

def write_here(here: Bool, memo: Array<Cell>, +index: U32, +cell: Cell, next: Array<Cell> -> Array<Cell>) -> Array<Cell>:
  match here:
    case True{}: Array.set(Cell, memo, index, cell)
    case False{}: next(memo)

def write_cell(old: Cell, memo: Array<Cell>, +index: U32, +cell: Cell, +board: G.Board, +remaining: U32, +left: U32,
  next: Array<Cell> -> Array<Cell>) -> Array<Cell>:
  match old:
    case Open{}: Array.set(Cell, memo, index, cell)
    case Known{b, r, l, w}: write_here(same_cell(b, r, l, board, remaining, left), memo, index, cell, next)

def write_pair(pair: Array<Cell> & Cell, +index: U32, +cell: Cell, +board: G.Board, +remaining: U32, +left: U32,
  next: Array<Cell> -> Array<Cell>) -> Array<Cell>:
  (memo, old) = pair
  write_cell(old, memo, index, cell, board, remaining, left, next)

# A full probe window drops the entry; a later miss only costs time.
def write(count: Nat, memo: Array<Cell>, +index: U32, +board: G.Board, +remaining: U32, +left: U32, +won: Bool) -> Array<Cell>:
  match count:
    case 0n: memo
    case 1n+ +more:
      write_pair(Array.get(Cell, memo, index), index, Known{board, remaining, left, won}, board, remaining, left,
        m => write(more, m, (index + 1 : U32), board, remaining, left, won))

def keep(ctx: Ctx, state: G.State, +left: U32, +won: Bool) -> Ctx:
  Ctx{memo, nodes, orders} = ctx
  G.State{+board, +remaining} = state
  Ctx{write(64n, memo, cell_hash(board, remaining, left), board, remaining, left, won), nodes, orders}

def counted(ctx: Ctx) -> Ctx:
  Ctx{memo, nodes, orders} = ctx
  Ctx{memo, (nodes + 1 : U32), orders}

def ordered(ctx: Ctx) -> Ctx:
  Ctx{memo, nodes, orders} = ctx
  Ctx{memo, nodes, (orders + 1 : U32)}

def spent(+budget: U32, ctx: Ctx) -> Ctx & Bool:
  Ctx{memo, +nodes, orders} = ctx
  (Ctx{memo, nodes, orders}, U32.is_le(budget, nodes))

# ---------------------------------------------------------------- proposal

type Goal is Data:
  Wins{left: Nat, state: G.State}
  Every{left: Nat, state: G.State, pieces: +List<G.Piece>}
  Exists{left: Nat, options: +List<Option>}

def nat_word(n: Nat) -> U32:
  U32.from_nat(n)

def either(ok: Bool, ctx: Ctx, yes: Ctx -> Ctx & Bool, no: Ctx -> Ctx & Bool) -> Ctx & Bool:
  match ok:
    case True{}: yes(ctx)
    case False{}: no(ctx)

def need(pair: Ctx & Bool, rest: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, ok) = pair
  match ok:
    case True{}: rest(ctx)
    case False{}: (ctx, False{})

def enough(pair: Ctx & Bool, rest: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, ok) = pair
  match ok:
    case True{}: (ctx, True{})
    case False{}: rest(ctx)

def remembered(state: G.State, +left: U32, pair: Ctx & Bool) -> Ctx & Bool:
  (ctx, +ok) = pair
  (keep(ctx, state, left, ok), ok)

def over(pair: Ctx & Bool, go: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, done) = pair
  match done:
    case True{}: (ctx, False{})
    case False{}: go(ctx)

def found(pair: Ctx & Found, +budget: U32, miss: Ctx -> Ctx & Bool) -> Ctx & Bool:
  (ctx, result) = pair
  match result:
    case Hit{won}: (ctx, won)
    case Missing{}: over(spent(budget, ctx), miss)

def drawn(turn: Maybe<&2, G.Turn>, ctx: Ctx, none: Ctx -> Ctx & Bool, some: Ctx -> G.Turn -> Ctx & Bool) -> Ctx & Bool:
  match turn:
    case None{}: none(ctx)
    case Some{t}: some(ctx, t)

# Proposal search with a memo on (board, remaining, left). Its answers are
# never trusted directly: `orders` below re-plays the policy they induce.
def decide(fuel: Nat, +family: Tree, +beam: Nat, +budget: U32, ctx: Ctx, goal: Goal) -> Ctx & Bool:
  match fuel goal:
    case 0n _: (ctx, False{})
    case 1n+more Wins{0n, state}: (ctx, landed(family, state))
    case 1n+ +more Wins{1n+ +n, +state}:
      +left = nat_word(1n+n)
      found(recall(ctx, state, left), budget,
        c => remembered(state, left, decide(more, family, beam, budget, counted(c), Every{n, state, G.pieces()})))
    case 1n+more Every{n, state, Nil{}}: (ctx, True{})
    case 1n+ +more Every{+n, +state, Con{+piece, +rest}}:
      drawn(G.draw(state, piece), ctx,
        c => decide(more, family, beam, budget, c, Every{n, state, rest}),
        c => turn => need(decide(more, family, beam, budget, c, Exists{n, options(beam, n, turn)}),
          c2 => decide(more, family, beam, budget, c2, Every{n, state, rest})))
    case 1n+more Exists{n, Nil{}}: (ctx, False{})
    case 1n+ +more Exists{+n, Con{Option{move, next, rank}, rest}}:
      enough(decide(more, family, beam, budget, ctx, Wins{n, next}),
        c => decide(more, family, beam, budget, c, Exists{n, rest}))

# ---------------------------------------------------------------- policy

# The policy at a turn: the first option, in proposal order, whose
# successor the memo records as won (or, on the last piece, is a member).
def winner_found(pair: Ctx & Found) -> Ctx & Bool:
  (ctx, result) = pair
  match result:
    case Hit{won}: (ctx, won)
    case Missing{}: (ctx, False{})

def winner(+family: Tree, +n: Nat, ctx: Ctx, state: G.State) -> Ctx & Bool:
  match n:
    case 0n: (ctx, landed(family, state))
    case 1n+ +k: winner_found(recall(ctx, state, nat_word(1n+k)))

def chosen(pair: Ctx & Bool, +move: P.AtlasMove, rest: Ctx -> Ctx & Maybe<&2, P.AtlasMove>) -> Ctx & Maybe<&2, P.AtlasMove>:
  (ctx, ok) = pair
  match ok:
    case True{}: (ctx, Some{move})
    case False{}: rest(ctx)

def choose(list: +List<Option>, +family: Tree, +n: Nat, ctx: Ctx) -> Ctx & Maybe<&2, P.AtlasMove>:
  match list:
    case Nil{}: (ctx, None{})
    case Con{Option{+move, state, rank}, rest}:
      chosen(winner(family, n, ctx, state), move, c => choose(rest, family, n, c))

# ---------------------------------------------------------------- orders

def follow(outcome: G.Outcome, ctx: Ctx, child: Ctx -> G.State -> Ctx & Bool) -> Ctx & Bool:
  match outcome:
    case G.Played{next, lines}: child(ctx, next)
    case G.Invalid{}: (ctx, False{})
    case G.TopOut{}: (ctx, False{})

def act(pair: Ctx & Maybe<&2, P.AtlasMove>, +turn: G.Turn, child: Ctx -> G.State -> Ctx & Bool) -> Ctx & Bool:
  (ctx, picked) = pair
  match picked:
    case None{}: (ctx, False{})
    case Some{move}: follow(P.play_move(turn, move), ctx, child)

def offered(turn: Maybe<&2, G.Turn>, ctx: Ctx, after: Ctx -> Ctx & Bool,
  some: Ctx -> G.Turn -> (Ctx -> Ctx & Bool) -> Ctx & Bool) -> Ctx & Bool:
  match turn:
    case None{}: after(ctx)
    case Some{t}: some(ctx, t, after)

def answer(+turn: G.Turn, +family: Tree, +beam: Nat, +n: Nat, ctx: Ctx,
  child: Ctx -> G.State -> Ctx & Bool, after: Ctx -> Ctx & Bool) -> Ctx & Bool:
  need(act(choose(options(beam, n, turn), family, n, ctx), turn, child), after)

# One revealed piece: an unavailable piece is skipped, an available one is
# answered by the policy and the game plays the answer.
def reveal(+family: Tree, +beam: Nat, +n: Nat, ctx: Ctx, +state: G.State, +piece: G.Piece,
  child: Ctx -> G.State -> Ctx & Bool, after: Ctx -> Ctx & Bool) -> Ctx & Bool:
  offered(G.draw(state, piece), ctx, after, c => turn => k => answer(turn, family, beam, n, c, child, k))

def finish(+family: Tree, ctx: Ctx, state: G.State) -> Ctx & Bool:
  (ordered(ctx), landed(family, state))

# Every draw order, literally: at each step each of the seven pieces is
# offered to Game.draw, so the leaves are exactly the legal orders of the bag.
def orders(left: Nat, +family: Tree, +beam: Nat, ctx: Ctx, +state: G.State) -> Ctx & Bool:
  match left:
    case 0n: finish(family, ctx, state)
    case 1n+ +n:
      reveal(family, beam, n, ctx, state, G.O{}, c => s => orders(n, family, beam, c, s),
        c1 => reveal(family, beam, n, c1, state, G.I{}, c => s => orders(n, family, beam, c, s),
          c2 => reveal(family, beam, n, c2, state, G.S{}, c => s => orders(n, family, beam, c, s),
            c3 => reveal(family, beam, n, c3, state, G.Z{}, c => s => orders(n, family, beam, c, s),
              c4 => reveal(family, beam, n, c4, state, G.T{}, c => s => orders(n, family, beam, c, s),
                c5 => reveal(family, beam, n, c5, state, G.L{}, c => s => orders(n, family, beam, c, s),
                  c6 => reveal(family, beam, n, c6, state, G.J{}, c => s => orders(n, family, beam, c, s),
                    c7 => (c7, True{}))))))))

# ---------------------------------------------------------------- verdicts

type Check is Data:
  Check{proposed: Bool, replayed: Bool, orders: U32, nodes: U32}

def fresh(+depth: Nat) -> Ctx:
  Ctx{Array.new(Cell, depth, Open{}), 0, 0}

def check_of(proposed: Bool, pair: Ctx & Bool) -> Check:
  (ctx, replayed) = pair
  Ctx{memo, nodes, orders} = ctx
  Check{proposed, replayed, orders, nodes}

def replay_if(proposed: Bool, +family: Tree, +beam: Nat, ctx: Ctx, +state: G.State) -> Check:
  match proposed:
    case True{}: check_of(True{}, orders(7n, family, beam, ctx, state))
    case False{}: check_of(False{}, (ctx, False{}))

def proposed(pair: Ctx & Bool, +family: Tree, +beam: Nat, +state: G.State) -> Check:
  (ctx, ok) = pair
  replay_if(ok, family, beam, ctx, state)

# wins(7, state), confirmed only when all 5040 orders end in the family.
def check(+family: Tree, +beam: Nat, +budget: U32, +state: G.State) -> Check:
  proposed(decide(1024n, family, beam, budget, fresh(17n), Wins{7n, state}), family, beam, state)

def confirmed(result: Check) -> Bool:
  Check{proposed, replayed, +orders, nodes} = result
  Bool.and(replayed, U32.is_eq(orders, 5040))

def boundary(board: G.Board) -> G.State:
  G.State{board, 0}

# Parallel over the boards of the family.
def check_all(+family: Tree, +beam: Nat, +budget: U32, list: +List<G.Board>) -> +List<Check>:
  match list:
    case Nil{}: []
    case Con{board, rest}:
      x xs = check(family, beam, budget, boundary(board)) check_all(family, beam, budget, rest)
      Con{x, xs}

def entry(+family: Tree, +beam: Nat, +budget: U32) -> Check:
  check(family, beam, budget, G.init())
