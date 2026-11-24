import Base
import ./ReturnCursor.bend as Cursor
import ./ReturnDag.bend as Dag

def length(rows: +List<Dag.DagNode>) -> Nat:
  match rows:
    case Nil{}: 0n
    case Con{row, older}: 1n+length(older)

# This specification sees the same immutable list as the checker, newest first.
def at(offset: Nat, rows: +List<Dag.DagNode>) -> Maybe<&2, Cursor.Cursor>:
  match offset rows:
    case _ Nil{}: None{}
    case 0n Con{row, older}: Some{Cursor.Cursor{row, older}}
    case 1n+p Con{row, older}: at(p, older)

# Fixed-width files put the oldest row in byte slot zero.
def byte_offset(zero_based_id: Nat) -> Nat:
  Nat.mul(104n, zero_based_id)
