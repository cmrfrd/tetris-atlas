import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as Boards
import ../Tetris/BoundaryFamily.bend as F
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/WidthCert.bend as W
import ../Tetris/Chain.bend as Chain
import ./ChainLink1Cert.bend as Link1
import ./WidthCert.bend as Width

# 08. Online policies and entry
#
# Link 1 of the chain again, now from a width certificate: the strategy of
# Proofs/ChainLink1Table.bend regrouped by bag mask (Proofs/ChainLink1Cert.bend,
# written by scripts/gen-width-cert.py from the same table.txt). The checker
# re-decides it with `W.check`, one play and one board comparison per stored
# move, and `width_handoff` concludes the handoff under F.every_move directly:
#
#   W.check(either side of layer 2, cert1) ─┐
#                                           ├─ width_handoff ─> L.handoff(every_move, side, layer 1)
#   W.roots(cert1, layer 1) ────────────────┘
#
# The only computed equations are the two certificate facts.

def cert1_checked() -> {W.check(~(board => ML.either_side([Chain.layer2()], board)), Link1.cert1()) == True{} : Bool}:
  {==}

def cert1_rooted() -> {W.roots(Link1.cert1(), Boards.boards(Chain.layer1())) == True{} : Bool}:
  {==}

# Guarantees: both boards of layer 1, each with a full bag ahead, win that bag against every order under every rotation at every column, and every end board is in layer 2 or is the mirror image of a board of layer 2.
# Why it matters: the statement of `link1` in Proofs/ChainLink1.bend, re-proven from a width certificate at a fraction of the table check's cost.
law link1_width:
  {L.handoff(~F.every_move, ~(board => ML.either_side([Chain.layer2()], board)), Chain.layer1()) == True{} : Bool}
def link1_width():
  Width.width_handoff(~(board => ML.either_side([Chain.layer2()], board)), Chain.layer1(), Link1.cert1(),
    cert1_checked(), cert1_rooted())
