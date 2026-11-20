# Exact output checks for the proved partition algorithm at empty, exhausted and partial endpoints.
import Base
import ../Tetris/Game.bend as G
import ../Rules/History.bend as H
import ../Rules/BagPartition.bend as P
import ../Proofs/BagPartition.bend as Proof

def count_bags(+bags: +List<+List<H.BagDraw>>) -> Nat:
  match bags:
    case Nil{}: 0n
    case Con{+head, +tail}: 1n+count_bags(tail)

def summary(+records: +List<H.BagDraw>, +end: U32, partition: P.BagPartition<records, end>) -> Nat & Nat:
  match partition:
    case P.BagPartition{+bags, +partial, cover, complete, remainder}:
      (count_bags(bags), H.length(partial))

law partition_empty:
  {summary([], 127, Proof.partition([], 127, {==})) == (0n, 0n) : Nat & Nat}
def partition_empty():
  {==}

law partition_exhausted:
  {summary([H.BagDraw{G.O{}, 126}, H.BagDraw{G.I{}, 124}, H.BagDraw{G.S{}, 120}, H.BagDraw{G.Z{}, 112}, H.BagDraw{G.T{}, 96}, H.BagDraw{G.L{}, 64}, H.BagDraw{G.J{}, 0}], 0, Proof.partition([H.BagDraw{G.O{}, 126}, H.BagDraw{G.I{}, 124}, H.BagDraw{G.S{}, 120}, H.BagDraw{G.Z{}, 112}, H.BagDraw{G.T{}, 96}, H.BagDraw{G.L{}, 64}, H.BagDraw{G.J{}, 0}], 0, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, {==}))))))))) == (1n, 0n) : Nat & Nat}
def partition_exhausted():
  {==}

law partition_partial:
  {summary([H.BagDraw{G.O{}, 126}, H.BagDraw{G.I{}, 124}, H.BagDraw{G.S{}, 120}, H.BagDraw{G.Z{}, 112}, H.BagDraw{G.T{}, 96}, H.BagDraw{G.L{}, 64}, H.BagDraw{G.J{}, 0}, H.BagDraw{G.J{}, 63}, H.BagDraw{G.O{}, 62}], 62, Proof.partition([H.BagDraw{G.O{}, 126}, H.BagDraw{G.I{}, 124}, H.BagDraw{G.S{}, 120}, H.BagDraw{G.Z{}, 112}, H.BagDraw{G.T{}, 96}, H.BagDraw{G.L{}, 64}, H.BagDraw{G.J{}, 0}, H.BagDraw{G.J{}, 63}, H.BagDraw{G.O{}, 62}], 62, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, ({==}, {==}))))))))))) == (1n, 2n) : Nat & Nat}
def partition_partial():
  {==}
