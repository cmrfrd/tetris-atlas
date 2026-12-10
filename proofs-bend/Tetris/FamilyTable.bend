# Print the strategy of a won bag search as (state, piece, move) lines.
#
# `F.solve` decides whether a boundary board wins its next bag against an
# acceptance test; its leaf walk keeps only the end boards. `strategy` runs
# the same search (one stage, or iterative widening) and then walks the won
# search once more, recording for every decision state (board, bag mask
# before the draw) and every piece still in the bag the move the search
# committed to, with the successor it reaches:
#
#   State{board, mask} ── piece, move ──> State{next, after}     after = mask - piece
#
# A root's lines are a complete strategy: every state they reach with a
# nonempty bag has a line for each of its pieces, and every line with
# after = 0 lands on an accepted board. scripts/gen-strategy-table.py turns
# the lines of one or more roots into the literal trie of
# Tetris/StrategyTable.bend; the Bend checker re-decides the result with
# `T.check`, so nothing here needs to be trusted.
#
# Among the won successors of a piece the walk prefers one already walked
# (the memo code 3), so paths share decision states and the table stays
# small; on the last piece it prefers an end board already reached.
#
# This file is a producer. Its knobs are search knobs; a root that is not
# won is UNKNOWN unless the knobs make the search exact (see FamilySearch).

import Base
import ./Game.bend as G
import ./Policy.bend as P
import ./FamilySearch.bend as F

type Line is Data:
  Line{board: G.Board, mask: U32, piece: G.Piece, move: P.AtlasMove, next: G.Board, after: U32}

type Acc is Type:
  Acc{ctx: F.Ctx, lines: +List<Line>}

def lose(acc: Acc) -> Acc:
  Acc{ctx, lines} = acc
  Acc{F.lose(ctx), lines}

def emit(acc: Acc, line: Line) -> Acc:
  Acc{ctx, lines} = acc
  Acc{ctx, Con{line, lines}}

def looked(lines: +List<Line>, pair: F.Ctx & U32) -> Acc & U32:
  (ctx, code) = pair
  (Acc{ctx, lines}, code)

def look(acc: Acc, +key: F.Pack, +mask: U32) -> Acc & U32:
  Acc{ctx, lines} = acc
  looked(lines, F.lookup(ctx, key, mask))

def walked_mark(acc: Acc, +key: F.Pack, +mask: U32) -> Acc:
  Acc{ctx, lines} = acc
  Acc{F.store(ctx, key, mask, 3), lines}

def leaf_mark(acc: Acc, +key: F.Pack) -> Acc:
  Acc{ctx, lines} = acc
  Acc{F.add_leaf(F.mark(ctx, key), key), lines}

# ---------------------------------------------------------------- choice

# The first candidate whose memo code at (board, after) satisfies `want`.
type Want is Data:
  WantWalked{}
  WantWon{}
  WantAny{}

def wanted(want: Want, +code: U32) -> Bool:
  match want:
    case WantWalked{}: U32.is_eq(code, 3)
    case WantWon{}: Bool.or(U32.is_eq(code, 1), U32.is_eq(code, 3))
    case WantAny{}: True{}

def found_if(hit: Bool, acc: Acc, +cand: F.Cand, next: Acc -> Acc & Maybe<&2, F.Cand>) -> Acc & Maybe<&2, F.Cand>:
  match hit:
    case True{}: (acc, Some{cand})
    case False{}: next(acc)

def found_code(pair: Acc & U32, +want: Want, +cand: F.Cand, next: Acc -> Acc & Maybe<&2, F.Cand>) -> Acc & Maybe<&2, F.Cand>:
  (acc, +code) = pair
  found_if(wanted(want, code), acc, cand, next)

def cand_key(cand: F.Cand) -> F.Pack:
  F.Cand{move, board, key, rank} = cand
  key

def first_with(list: +List<F.Cand>, acc: Acc, +after: U32, +want: Want) -> Acc & Maybe<&2, F.Cand>:
  match list:
    case Nil{}: (acc, None{})
    case Con{+cand, rest}:
      found_code(look(acc, cand_key(cand), after), want, cand, a => first_with(rest, a, after, want))

def or_then(pair: Acc & Maybe<&2, F.Cand>, next: Acc -> Acc & Maybe<&2, F.Cand>) -> Acc & Maybe<&2, F.Cand>:
  (acc, found) = pair
  match found:
    case Some{cand}: (acc, Some{cand})
    case None{}: next(acc)

# Before the last piece only a won successor may be taken; on the last
# piece every listed successor is accepted. A walked one is preferred.
def fallback(last: Bool) -> Want:
  match last:
    case True{}: WantAny{}
    case False{}: WantWon{}

def choose(+list: +List<F.Cand>, acc: Acc, +after: U32) -> Acc & Maybe<&2, F.Cand>:
  or_then(first_with(list, acc, after, WantWalked{}), a => first_with(list, a, after, fallback(U32.is_zero(after))))

# ---------------------------------------------------------------- walk

type Step is Data:
  TVisit{board: G.Board, mask: U32}
  TEach{board: G.Board, mask: U32, todo: U32}
  TPick{board: G.Board, mask: U32, todo: U32, after: U32, cands: +List<F.Cand>}

def visit_on(walked: Bool, won: Bool, acc: Acc, +key: F.Pack, +mask: U32, fresh: Acc -> Acc) -> Acc:
  match walked won:
    case True{} _: acc
    case False{} True{}: fresh(walked_mark(acc, key, mask))
    case False{} False{}: lose(acc)

def visit_code(pair: Acc & U32, +key: F.Pack, +mask: U32, fresh: Acc -> Acc) -> Acc:
  (acc, +code) = pair
  visit_on(U32.is_eq(code, 3), U32.is_eq(code, 1), acc, key, mask, fresh)

def leaf_on(seen: Bool, acc: Acc, +key: F.Pack) -> Acc:
  match seen:
    case True{}: acc
    case False{}: leaf_mark(acc, key)

def leaf_code(pair: Acc & U32, +key: F.Pack) -> Acc:
  (acc, +code) = pair
  leaf_on(U32.is_eq(code, 3), acc, key)

def visit_at(zero: Bool, acc: Acc, +key: F.Pack, +mask: U32, fresh: Acc -> Acc) -> Acc:
  match zero:
    case True{}: leaf_code(look(acc, key, 0), key)
    case False{}: visit_code(look(acc, key, mask), key, mask, fresh)

def each_at(idle: Bool, acc: Acc, go: Acc -> Acc) -> Acc:
  match idle:
    case True{}: acc
    case False{}: go(acc)

def take(found: Maybe<&2, F.Cand>, acc: Acc, +board: G.Board, +mask: U32, +piece: G.Piece, +after: U32,
  go: Acc -> G.Board -> Acc, skip: Acc -> Acc) -> Acc:
  match found:
    case None{}: skip(lose(acc))
    case Some{F.Cand{move, +next, key, rank}}: go(emit(acc, Line{board, mask, piece, move, next, after}), next)

def taken(pair: Acc & Maybe<&2, F.Cand>, +board: G.Board, +mask: U32, +piece: G.Piece, +after: U32,
  go: Acc -> G.Board -> Acc, skip: Acc -> Acc) -> Acc:
  (acc, found) = pair
  take(found, acc, board, mask, piece, after, go, skip)

def walk(fuel: Nat, +env: F.Env, acc: Acc, step: Step) -> Acc:
  match fuel step:
    case 0n _: lose(acc)
    case 1n+ +more TVisit{+board, +mask}:
      visit_at(U32.is_zero(mask), acc, F.pack(board), mask, a => walk(more, env, a, TEach{board, mask, mask}))
    case 1n+ +more TEach{+board, +mask, +todo}:
      +piece = F.next_piece(todo)
      +after = U32.and(mask, U32.not(G.piece_mask(piece)))
      each_at(U32.is_zero(todo), acc, a => walk(more, env, a, TPick{board, mask, todo, after, F.ranked(env, G.Turn{board, after, piece})}))
    case 1n+ +more TPick{+board, +mask, +todo, +after, +cands}:
      +piece = F.next_piece(todo)
      +done = U32.and(todo, U32.not(G.piece_mask(piece)))
      taken(choose(cands, acc, after), board, mask, piece, after,
        a => next => walk(more, env, walk(more, env, a, TVisit{next, after}), TEach{board, mask, done}),
        a => walk(more, env, a, TEach{board, mask, done}))

# ---------------------------------------------------------------- roots

# Won carries the strategy lines (in reverse walk order) and its end boards.
type Found is Data:
  Solved{lines: +List<Line>, leaves: +List<F.Pack>, nodes: U32, plays: U32}
  Unsolved{nodes: U32, plays: U32, out: Bool}

def finished_if(clean: Bool, lines: +List<Line>, leaves: +List<F.Pack>, nodes: U32, plays: U32) -> Found:
  match clean:
    case True{}: Solved{lines, leaves, nodes, plays}
    case False{}: Unsolved{nodes, plays, True{}}

def finished(+before: U32, acc: Acc) -> Found:
  Acc{ctx, lines} = acc
  F.Ctx{memo, nodes, plays, +lost, leaves} = ctx
  finished_if(U32.is_eq(lost, before), lines, leaves, nodes, plays)

def walk_root(+env: F.Env, +board: G.Board, pair: F.Ctx & U32) -> Found:
  (ctx, +before) = pair
  finished(before, walk(F.fuel(), env, Acc{ctx, []}, TVisit{board, F.kinds_of(env)}))

def unsolved(+budget: U32, +spent: U32, ctx: F.Ctx) -> Found:
  F.Ctx{memo, +nodes, plays, lost, leaves} = ctx
  Unsolved{(spent + nodes : U32), plays, U32.is_le(budget, nodes)}

def settle(+env: F.Env, +board: G.Board, pair: F.Ctx & Bool) -> Found:
  (ctx, ok) = pair
  match ok:
    case True{}: walk_root(env, board, F.lost_of(ctx))
    case False{}: unsolved(F.budget_of(env), 0, ctx)

def restarted(pair: F.Ctx & U32, next: F.Ctx -> U32 -> Found) -> Found:
  (ctx, nodes) = pair
  next(ctx, nodes)

def after_stage(pair: F.Ctx & Bool, +here: F.Env, +board: G.Board, +spent: U32, last: Bool,
  next: F.Ctx -> U32 -> Found) -> Found:
  (ctx, ok) = pair
  match ok last:
    case True{} _: walk_root(here, board, F.lost_of(F.add_nodes(ctx, spent)))
    case False{} True{}: unsolved(F.budget_of(here), spent, ctx)
    case False{} False{}: restarted(F.restart(ctx), next)

# The widening stages of F.stages, ending in the strategy walk.
def stages(count: Nat, +env: F.Env, +board: G.Board, +beam: Nat, +spent: U32, ctx: F.Ctx) -> Found:
  match count:
    case 0n: unsolved(F.budget_of(env), spent, ctx)
    case 1n+more:
      +here = F.with_beam(env, beam)
      after_stage(F.search(F.fuel(), here, ctx, F.Node{board, F.kinds_of(here)}), here, board, spent, Nat.is_eq(beam, F.top_of(env)),
        c => n => stages(more, env, board, F.next_beam(beam, F.top_of(env)), (spent + n : U32), c))

def strategy_own(widen: Bool, +env: F.Env, +board: G.Board) -> Found:
  match widen:
    case False{}: settle(env, board, F.search(F.fuel(), env, F.fresh(), F.Node{board, F.kinds_of(env)}))
    case True{}: stages(32n, env, board, 1n, 0, F.fresh_wide())

# Search one boundary board as F.solve does, and return its strategy.
def strategy(env: F.Env, +board: G.Board) -> Found:
  F.Env{knobs, mode, family} = env
  +own : F.Env = F.Env{knobs, mode, F.private(F.private_depth(), family)}
  strategy_own(F.widen_of(own), own, board)

# ---------------------------------------------------------------- text

def piece_text(piece: G.Piece) -> String:
  match piece:
    case G.O{}: "O"
    case G.I{}: "I"
    case G.S{}: "S"
    case G.Z{}: "Z"
    case G.T{}: "T"
    case G.L{}: "L"
    case G.J{}: "J"

def rotation_text(rotation: G.Rotation) -> String:
  match rotation:
    case G.R0{}: "0"
    case G.R90{}: "1"
    case G.R180{}: "2"
    case G.R270{}: "3"

def board_words(board: G.Board) -> String:
  G.Board{a, b, c, d, e, f, g, h, i, j} = board
  String.join([U32.show(a), U32.show(b), U32.show(c), U32.show(d), U32.show(e),
    U32.show(f), U32.show(g), U32.show(h), U32.show(i), U32.show(j)], " ")

# E <board> <mask> <piece> <rotation 0..3> <column> <next board> <after>
def line_text(line: Line) -> String:
  Line{board, mask, piece, P.AtlasMove{rotation, column}, next, after} = line
  "E " ++ board_words(board) ++ " " ++ U32.show(mask) ++ " " ++ piece_text(piece) ++ " " ++ rotation_text(rotation) ++
    " " ++ Nat.show(column) ++ " " ++ board_words(next) ++ " " ++ U32.show(after) ++ "\n"

def lines_text(lines: +List<Line>, acc: +List<String>) -> +List<String>:
  match lines:
    case Nil{}: acc
    case Con{line, rest}: lines_text(rest, Con{line_text(line), acc})

def leaf_text(key: F.Pack) -> String:
  "L " ++ board_words(F.unpack(key)) ++ "\n"

def leaves_text(leaves: +List<F.Pack>) -> +List<String>:
  match leaves:
    case Nil{}: []
    case Con{key, rest}: Con{leaf_text(key), leaves_text(rest)}

def count_lines(lines: +List<Line>) -> Nat:
  List.length(&2, Line, lines)

# R <board> <verdict> lines=N leaves=M nodes=K plays=P, then the strategy
# lines (in walk order) and the end boards of a won root.
def result_text(+board: G.Board, result: Found) -> +List<String>:
  match result:
    case Solved{+lines, +leaves, nodes, plays}:
      Con{"R " ++ board_words(board) ++ " won lines=" ++ Nat.show(count_lines(lines)) ++ " leaves=" ++
        Nat.show(List.length(&2, F.Pack, leaves)) ++ " nodes=" ++ U32.show(nodes) ++ " plays=" ++ U32.show(plays) ++ "\n",
        List.append(&2, String, lines_text(lines, []), leaves_text(leaves))}
    case Unsolved{nodes, plays, out}:
      ["R " ++ board_words(board) ++ " " ++ Bool.pick(String, out, "out_of_budget", "finished_lost") ++ " nodes=" ++
        U32.show(nodes) ++ " plays=" ++ U32.show(plays) ++ "\n"]

def is_won(result: Found) -> Bool:
  match result:
    case Solved{lines, leaves, nodes, plays}: True{}
    case Unsolved{nodes, plays, out}: False{}
