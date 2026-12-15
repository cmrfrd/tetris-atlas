import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S
import ../Tetris/LayeredFamily.bend as L
import ../Tetris/Mirror.bend as M
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/FamilyCertificate.bend as Cert
import ./CodecArrayUpdate.bend as U
import ./FirstLossWords.bend as Words
import ./BoardSet.bend as Boards
import ./LayeredFamily.bend as Layered
import ./MirrorLayers.bend as Mirror
import ./FamilyCertificate.bend as Verified
import ./FamilyPolicy.bend as Policy

# 08. Online policies and entry
#
# Only the collection of starting boards survives into the policy.
# A win may be witnessed by different moves in different records.

def layers(root: S.BoardSet) -> +List<S.BoardSet>:
  [S.insert(root, G.empty())]

def initial(+root: S.BoardSet) -> {ML.either_side(layers(root), G.empty()) == True{} : Bool}:
  Layered.either_left(L.any_has(layers(root), G.empty()), unit => L.any_has(layers(root), M.board(G.empty())),
    Layered.either_left(S.has(S.insert(root, G.empty()), G.empty()), unit => L.any_has([], G.empty()),
      Boards.insert_has(root, G.empty())))

def Zero(~root: S.BoardSet, offset: Nat) -> Data:
  {Words.mass(~Unit, ~Policy.choose(~(b => ML.either_side(layers(root), b))), Unit{}, offset,
    G.pieces(), G.init()) == 0n : Nat}

def zero(~tree: U.Tree<U32>, ~root: S.BoardSet, +cols: Nat, width: {cols == 10n : Nat},
  results: Verified.Results(~tree, root, cols), +offset: Nat) -> Zero(~root, offset):
  handed = Verified.handoffs(~tree, ~root, cols, width, Verified.insert_empty(~tree, root, cols, results))
  Policy.mirrored_policy_zero(~layers(root), Mirror.mirrored_closure(~layers(root), handed), initial(root), offset)

# Guarantees: passing the seven-draw stream check forces every first-loss numerator of one fixed turn policy to zero.
# Why it matters: the policy uses the certified boundary set, with no bag history or record-specific choice at run time.
law mirrored_streams_zero:
  for ~tree: U.Tree<U32>
  for ~records: +List<Cert.Record>
  for +n: Nat
  for depth: {n == 7n : Nat}
  for +cols: Nat
  for width: {cols == 10n : Nat}
  for ok: {Cert.test(n, cols, U.build(U32, tree), records) == True{} : Bool}
  for +offset: Nat
  Zero(~Cert.roots_of(records, S.empty()), offset)
def mirrored_streams_zero(tree, records, n, depth, cols, width, ok, offset):
  zero(~tree, ~Cert.roots_of(records, S.empty()), cols, width,
    Verified.replay(~tree, n, depth, cols, records, ok), offset)
