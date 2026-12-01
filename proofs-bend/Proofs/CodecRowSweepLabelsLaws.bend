import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecResidual.bend as Residual
import ./CodecBinomial.bend as Choice
import ./CodecBinomialLaws.bend as Binomial
import ./BoardCodecLaws.bend as Rank

# 325. Labelled choices under an arbitrary started-column mask

def dropped(+n: Nat, mask: Word(n), row: Word(n)) -> Nat:
  match n mask row:
    case 0n WNil{} WNil{}: 0n
    case 1n+k WCon{True{},rest} WCon{False{},tail}: 1n+dropped(k,rest,tail)
    case 1n+k WCon{_,rest} WCon{_,tail}: dropped(k,rest,tail)

def opened(+n: Nat, mask: Word(n), row: Word(n)) -> Nat:
  match n mask row:
    case 0n WNil{} WNil{}: 0n
    case 1n+k WCon{False{},rest} WCon{True{},tail}: 1n+opened(k,rest,tail)
    case 1n+k WCon{_,rest} WCon{_,tail}: opened(k,rest,tail)

def fills(+n: Nat,+mask: Word(n),+drop: Nat,+open: Nat) -> Board.Table<n>:
  match n mask drop open:
    case 0n WNil{} old new: Board.leaf(Bool.and(Nat.is_eq(old,0n),Nat.is_eq(new,0n)))
    case 1n++k WCon{True{},+rest} 0n new:
      Board.fork(k,Residual.rejected(k),fills(k,rest,0n,new))
    case 1n++k WCon{True{},+rest} 1n++old +new:
      Board.fork(k,fills(k,rest,old,new),fills(k,rest,1n+old,new))
    case 1n++k WCon{False{},+rest} old 0n:
      Board.fork(k,fills(k,rest,old,0n),Residual.rejected(k))
    case 1n++k WCon{False{},+rest} +old 1n++new:
      Board.fork(k,fills(k,rest,old,1n+new),fills(k,rest,old,new))

# Guarantees: the labelled choice tree accepts exactly the rows with the requested dropped and opened populations.
# Why it matters: every concrete suffix bit keeps its column identity while the group quotas ignore position.
law codec_row_sweep_labelled_fills_exact:
  for +n: Nat
  for +mask: Word(n)
  for +row: Word(n)
  for +drop: Nat
  for +open: Nat
  {Board.accepted(n,fills(n,mask,drop,open),row) ==
    Bool.and(Nat.is_eq(drop,dropped(n,mask,row)),Nat.is_eq(open,opened(n,mask,row))) : Bool}

# Guarantees: the exact number of labelled rows is the product of the two independent subset counts at every started mask.
# Why it matters: arbitrary interleaving of started and unstarted columns has no effect on the group weight.
law codec_row_sweep_labelled_product:
  for +n: Nat
  for +mask: Word(n)
  for +drop: Nat
  for +open: Nat
  {Board.count(n,fills(n,mask,drop,open)) ==
    Nat.mul(Choice.choice_mass(Cells.count(n,mask),drop),Choice.choice_mass(Binomial.holes_in(n,mask),open)) : Nat}

# Guarantees: every mask of the same active and inactive sizes has the exact binomial group weight used by the sweep.
# Why it matters: the two subset counts work for all feasible population choices without sorting the actual columns.
law codec_row_sweep_labelled_weight:
  for +n: Nat
  for +mask: Word(n)
  for +drop: Nat
  for +kept: Nat
  for +open: Nat
  for +unopened: Nat
  for started: {Cells.count(n,mask) == Nat.add(drop,kept) : Nat}
  for unstarted: {Binomial.holes_in(n,mask) == Nat.add(open,unopened) : Nat}
  {Board.count(n,fills(n,mask,drop,open)) ==
    Nat.mul(Binomial.choices(drop,kept),Binomial.choices(open,unopened)) : Nat}

# Guarantees: the labelled choice tree has exact subtree counts and no ambiguity in its dense ranks.
# Why it matters: a group weight can serve as either a cardinality or a dense enumeration of concrete row words.
law codec_row_sweep_labelled_counted:
  for +n: Nat
  for +mask: Word(n)
  for +drop: Nat
  for +open: Nat
  Rank.Counted(n,fills(n,mask,drop,open))

# Guarantees: every concrete row is accepted at its physical dropped and opened counts.
# Why it matters: the groups cover the complete labelled row population.
law codec_row_sweep_labelled_own_group:
  for +n: Nat
  for +mask: Word(n)
  for +row: Word(n)
  {Board.accepted(n,fills(n,mask,dropped(n,mask,row),opened(n,mask,row)),row) == True{} : Bool}

# Guarantees: if a labelled row is accepted, its group quotas equal its unique physical counts.
# Why it matters: summing the groups cannot count the same row in two different groups.
law codec_row_sweep_labelled_unique_group:
  for +n: Nat
  for +mask: Word(n)
  for +row: Word(n)
  for +drop: Nat
  for +open: Nat
  for admitted: {Board.accepted(n,fills(n,mask,drop,open),row) == True{} : Bool}
  {drop == dropped(n,mask,row) : Nat} & {open == opened(n,mask,row) : Nat}
