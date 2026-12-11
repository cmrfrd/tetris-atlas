import Base
import ../Tetris/Game.bend as G
import ../Tetris/Process.bend as T
import ../Tetris/Safety.bend as S
import ../Tetris/SafetySuffix.bend as F
import ./SafetySuffixLaws.bend as Laws
import ./Safety.bend as H
import ./SafetySimulation.bend as SLogic
import ./SafetySymmetry.bend as Rows
import ./Choice.bend as Choice
import ./ChoicePrefix.bend as PrefixFacts
import ./Bag.bend as Bag
import ./Policy.bend as Policy
import ./Equality.bend as E

def known(~D: Data, ~admit: D -> G.State -> Bool, pieces: +List<G.Piece>, bit: Bool, ctx: D) ->
  {F.evaluate(~D, ~admit, pieces, T.Known{bit}, ctx) == bit : Bool}:
  match pieces:
    case Nil{}: {==}
    case Con{piece, rest}: {==}

def row_live(~D: Data, ~admit: D -> G.State -> Bool, +depth: Nat, +ctx: D, draw: Maybe<&2, G.Turn>,
  row: Rows.HasRow(~D, ~admit, depth, ctx, draw)) ->
  {S.evaluate(~D, ~admit, depth, F.reply(draw), ctx) == True{} : Bool}:
  match draw:
    case None{}: H.known(~D, ~admit, depth, True{}, ctx)
    case Some{G.Turn{board, bag, piece}}: row

def both_live(~D: Data, ~admit: D -> G.State -> Bool, pieces: +List<G.Piece>, +ctx: D, +left: T.Choice, +right: T.Choice,
  a: {F.evaluate(~D, ~admit, pieces, left, ctx) == True{} : Bool},
  b: {F.evaluate(~D, ~admit, pieces, right, ctx) == True{} : Bool}) ->
  {F.evaluate(~D, ~admit, pieces, T.All{left, right}, ctx) == True{} : Bool}:
  match pieces:
    case Nil{}:
      +x = F.evaluate(~D, ~admit, [], left, ctx)
      +y = F.evaluate(~D, ~admit, [], right, ctx)
      H.both_from_and(x, y, Policy.and_intro(x, y, a, b))
    case Con{+piece, +rest}:
      +x = F.evaluate(~D, ~admit, Con{piece, rest}, left, ctx)
      +y = F.evaluate(~D, ~admit, Con{piece, rest}, right, ctx)
      H.both_from_and(x, y, Policy.and_intro(x, y, a, b))

def either_live(~D: Data, ~admit: D -> G.State -> Bool, pieces: +List<G.Piece>, +ctx: D, +left: T.Choice, +right: T.Choice,
  trial: {Bool.or(F.evaluate(~D, ~admit, pieces, left, ctx), F.evaluate(~D, ~admit, pieces, right, ctx)) == True{} : Bool}) ->
  {F.evaluate(~D, ~admit, pieces, T.Any{left, right}, ctx) == True{} : Bool}:
  match pieces:
    case Nil{}:
      H.either_from_or(F.evaluate(~D, ~admit, [], left, ctx), F.evaluate(~D, ~admit, [], right, ctx), trial)
    case Con{+piece, +rest}:
      H.either_from_or(F.evaluate(~D, ~admit, Con{piece, rest}, left, ctx), F.evaluate(~D, ~admit, Con{piece, rest}, right, ctx), trial)

def transport(~D: Data, ~admit: D -> G.State -> Bool, +pieces: +List<G.Piece>, +tree: T.Choice, +ctx: D,
  +live: {S.evaluate(~D, ~admit, F.length(pieces), tree, ctx) == True{} : Bool}) ->
  {F.evaluate(~D, ~admit, pieces, tree, ctx) == True{} : Bool}:
  match pieces tree:
    case +todo T.Known{+bit}:
      PrefixFacts.truth_from_equal(F.evaluate(~D, ~admit, todo, T.Known{bit}, ctx), bit, known(~D, ~admit, todo, bit, ctx),
        PrefixFacts.truth_to_equal(S.evaluate(~D, ~admit, F.length(todo), T.Known{bit}, ctx), bit,
          H.known(~D, ~admit, F.length(todo), bit, ctx), live))
    case Nil{} T.Follow{state}: live
    case Con{+piece, +rest} T.Follow{+state}:
      +n = F.length(rest)
      +start = admit(ctx, state)
      +online = S.evaluate(~D, ~admit, n, S.choices(G.pieces(), state), ctx)
      +drawn = G.draw(state, piece)
      +future = F.evaluate(~D, ~admit, rest, F.reply(drawn), ctx)
      +both = H.both_to_and(start, online, live)
      H.both_from_and(start, future, Policy.and_intro(start, future, E.and_left(start, online, both),
        transport(~D, ~admit, rest, F.reply(drawn), ctx,
          row_live(~D, ~admit, n, ctx, drawn,
            Rows.at_draw(~D, ~admit, n, ctx, state, piece, G.pieces(), Bag.piece_member(piece),
              E.and_right(start, online, both))))))
    case +todo T.All{+left, +right}:
      +n = F.length(todo)
      both_live(~D, ~admit, todo, ctx, left, right,
        transport(~D, ~admit, todo, left, ctx, SLogic.all_head(~D, ~admit, ctx, n, left, right, live)),
        transport(~D, ~admit, todo, right, ctx, SLogic.all_tail(~D, ~admit, ctx, n, left, right, live)))
    case +todo T.Any{+left, +right}:
      +n = F.length(todo)
      +a = S.evaluate(~D, ~admit, n, left, ctx)
      +b = S.evaluate(~D, ~admit, n, right, ctx)
      +c = F.evaluate(~D, ~admit, todo, left, ctx)
      +d = F.evaluate(~D, ~admit, todo, right, ctx)
      either_live(~D, ~admit, todo, ctx, left, right,
        PrefixFacts.or_preserves(a, b, c, d,
          yes => transport(~D, ~admit, todo, left, ctx, yes),
          yes => transport(~D, ~admit, todo, right, ctx, yes),
          H.either_to_or(a, b, H.eval_any_live(~D, ~admit, n, left, right, ctx, live))))

def Laws.safety_fixed_suffix_upper_bound(D, admit, pieces, ctx, state, impossible):
  Choice.false_later(F.possible(~D, ~admit, pieces, ctx, state), S.survives(~D, ~admit, F.length(pieces), ctx, state),
    impossible, live => transport(~D, ~admit, pieces, T.Follow{state}, ctx, live))

def Laws.safety_fixed_suffix_possible(D, admit, pieces, ctx, state, survives):
  transport(~D, ~admit, pieces, T.Follow{state}, ctx, survives)
