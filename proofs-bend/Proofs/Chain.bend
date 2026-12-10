import Base
import ../Tetris/Game.bend as G
import ../Tetris/Policy.bend as P
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/Chain.bend as Chain
import ../Tetris/MirrorLayers.bend as ML
import ./LayeredFamily.bend as Layered
import ./MirrorLayers.bend as Mirrored
import ./ChainLink0.bend as Link0
import ./ChainLink1.bend as Link1
import ./ReturnBranches.bend as Branches

# The chain of one-bag handoffs, assembled.
#
#   layer 0 ──link 0──> layer 1 ──────> later layers ──┐
#   {empty}   proven    two boards        open          │ every layer hands off
#      ^────────────────────────────────────────────────┘ into some layer
#
# Link 0 is proven in Proofs/ChainLink0.bend. This file widens its landing
# test to "some layer of the whole list" and feeds it to the layered law, so
# what remains open is the handoffs of layer 1 and of the layers after it.
# Every step works on abstract layers: with the forty candidates concrete, a
# conversion between two `F.closed` terms would run a whole bag search.

# `L.handoff` is `F.closed` over the layer's boards; read on an abstract layer.
def handoff_elim(~cands: G.Turn -> +List<P.AtlasMove>, ~into: G.Board -> Bool, from: Boards.BoardSet,
  held: {L.handoff(~cands, ~into, from) == True{} : Bool}) ->
  {F.closed(~cands, ~into, Boards.boards(from)) == True{} : Bool}:
  held

# The same handoff for an equal layer written differently.
def relabel(~cands: G.Turn -> +List<P.AtlasMove>, ~into: G.Board -> Bool, +a: Boards.BoardSet, +b: Boards.BoardSet,
  same: {a == b : Boards.BoardSet}, held: {L.handoff(~cands, ~into, a) == True{} : Bool}) ->
  {L.handoff(~cands, ~into, b) == True{} : Bool}:
  %same : {L.handoff(~cands, ~into, _) == True{} : Bool}
  held

# Guarantees: the empty board wins its first bag against every order and lands in some layer of any layer list whose first two layers are the empty board's layer and layer 1.
# Why it matters: link 0 in the form the layered law consumes, whatever layers follow.
law link0_widened:
  for ~later: +List<Boards.BoardSet>
  {L.handoff(~F.every_move,
    ~(board => L.any_has(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, board)),
    Boards.insert(Boards.empty(), G.empty())) == True{} : Bool}
def link0_widened(later):
  relabel(~F.every_move,
    ~(board => L.any_has(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, board)),
    Chain.layer0(), Boards.insert(Boards.empty(), G.empty()), {==},
    Link0.handoff_intro(~F.every_move,
      ~(board => L.any_has(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, board)),
      Chain.layer0(),
      Layered.closed_mono(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)),
        ~(board => L.any_has(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, board)),
        ~(+board => found => Layered.layer_has(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}},
          Chain.layer1(), Inr{Inl{{==}}}, board, found)),
        Boards.boards(Chain.layer0()),
        handoff_elim(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)), Chain.layer0(), Link0.link0()))))

# Guarantees: if layer 1 and every later layer hand off, in one bag against every order, into some layer of the list that starts with the empty board's layer and layer 1, then one strategy survives every finite legal draw sequence from the new game.
# Why it matters: with link 0 proven, the open theorem needs only the layers after layer 1 and their handoffs.
law chain_from_link0:
  for ~later: +List<Boards.BoardSet>
  for tail: {L.handoffs(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}},
    Con{Chain.layer1(), later}) == True{} : Bool}
  Branches.InfinitePlay()
def chain_from_link0(later, tail):
  Layered.layered_family_plays_forever(~F.every_move, ~Boards.empty(), ~Con{Chain.layer1(), later},
    Layered.handoffs_cons(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}},
      Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}, link0_widened(~later), tail))

# Guarantees: the empty board wins its first bag against every order and lands on a board that is in some layer, or whose mirror image is, for any layer list whose first two layers are the empty board's layer and layer 1.
# Why it matters: link 0 in the form the mirrored layered law consumes.
law link0_mirrored:
  for ~later: +List<Boards.BoardSet>
  {L.handoff(~F.every_move,
    ~(board => ML.either_side(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, board)),
    Boards.insert(Boards.empty(), G.empty())) == True{} : Bool}
def link0_mirrored(later):
  relabel(~F.every_move,
    ~(board => ML.either_side(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, board)),
    Chain.layer0(), Boards.insert(Boards.empty(), G.empty()), {==},
    Mirrored.handoff_widen(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}},
      ~Chain.layer1(), ~Inr{Inl{{==}}}, Chain.layer0(), Link0.link0()))

# Guarantees: if layer 1 and every later layer hand off, in one bag against every order, onto boards that are in some layer or whose mirror image is, then one strategy survives every finite legal draw sequence from the new game.
# Why it matters: with link 0 proven, the open theorem needs only the layers after layer 1, one board per mirror pair, and their handoffs.
law mirrored_chain_from_link0:
  for ~later: +List<Boards.BoardSet>
  for tail: {ML.handoffs(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}},
    Con{Chain.layer1(), later}) == True{} : Bool}
  Branches.InfinitePlay()
def mirrored_chain_from_link0(later, tail):
  Mirrored.mirrored_layers_play_forever(~Boards.empty(), ~Con{Chain.layer1(), later},
    Mirrored.handoffs_cons(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}},
      Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}, link0_mirrored(~later), tail))

# Guarantees: both boards of layer 1 win their next bag against every order and land on a board that is in some layer, or whose mirror image is, for any layer list that starts with the empty board's layer, layer 1 and layer 2.
# Why it matters: link 1 in the form the mirrored layered law consumes.
law link1_mirrored:
  for ~later: +List<Boards.BoardSet>
  {L.handoff(~F.every_move,
    ~(board => ML.either_side(Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), Con{Chain.layer2(), later}}}, board)),
    Chain.layer1()) == True{} : Bool}
def link1_mirrored(later):
  Mirrored.handoff_widen_side(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), Con{Chain.layer2(), later}}},
    ~Chain.layer2(), ~Inr{Inr{Inl{{==}}}}, Chain.layer1(), Link1.link1())

# Guarantees: if layer 2 and every later layer hand off, in one bag against every order, onto boards that are in some layer or whose mirror image is, then one strategy survives every finite legal draw sequence from the new game.
# Why it matters: with links 0 and 1 proven, the open theorem needs only the layers after layer 2 and their handoffs.
law mirrored_chain_from_link1:
  for ~later: +List<Boards.BoardSet>
  for tail: {ML.handoffs(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), Con{Chain.layer2(), later}}},
    Con{Chain.layer2(), later}) == True{} : Bool}
  Branches.InfinitePlay()
def mirrored_chain_from_link1(later, tail):
  Mirrored.mirrored_layers_play_forever(~Boards.empty(), ~Con{Chain.layer1(), Con{Chain.layer2(), later}},
    Mirrored.handoffs_cons(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), Con{Chain.layer2(), later}}},
      Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), Con{Chain.layer2(), later}},
      link0_mirrored(~Con{Chain.layer2(), later}),
      Mirrored.handoffs_cons(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), Con{Chain.layer2(), later}}},
        Chain.layer1(), Con{Chain.layer2(), later}, link1_mirrored(~later), tail)))
