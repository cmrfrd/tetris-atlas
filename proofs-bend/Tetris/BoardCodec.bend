# Reference codec for one fixed board rectangle. Words visit columns from
# left to right and cells from top to bottom, with zero before one.
import Base

type Fork<-remaining: Nat> is Data:
  Fork{zero: Table<remaining>, one: Table<remaining>}

def Decision(length: Nat) -> Data:
  match length:
    case 0n: Bool
    case 1n+remaining: Fork<remaining>

type Table<-length: Nat> is Data:
  Table{count: Nat, root: Decision(length)}

def count(-length: Nat, table: Table<length>) -> Nat:
  Table{total, root} = table
  total

def size(accepts: Bool) -> Nat:
  match accepts:
    case False{}: 0n
    case True{}: 1n

def leaf(+accepts: Bool) -> Table<0n>:
  Table{size(accepts), accepts}

def fork(-length: Nat, +zero: Table<length>, +one: Table<length>) -> Table<1n+length>:
  Table{Nat.add(count(length, zero), count(length, one)), Fork{zero, one}}

def accepted(length: Nat, table: Table<length>, board: Word(length)) -> Bool:
  match length table board:
    case 0n Table{total, bit} WNil{}: bit
    case 1n+n Table{total, Fork{zero, one}} WCon{False{}, tail}: accepted(n, zero, tail)
    case 1n+n Table{total, Fork{zero, one}} WCon{True{}, tail}: accepted(n, one, tail)

def leaf_rank(accepts: Bool) -> Maybe<&2, Nat>:
  match accepts:
    case False{}: None{}
    case True{}: Some{0n}

def offset(prefix: Nat, suffix: Maybe<&2, Nat>) -> Maybe<&2, Nat>:
  match suffix:
    case None{}: None{}
    case Some{id}: Some{Nat.add(prefix, id)}

def rank(length: Nat, table: Table<length>, board: Word(length)) -> Maybe<&2, Nat>:
  match length table board:
    case 0n Table{total, bit} WNil{}: leaf_rank(bit)
    case 1n+n Table{total, Fork{zero, one}} WCon{False{}, tail}: rank(n, zero, tail)
    case 1n+n Table{total, Fork{zero, one}} WCon{True{}, tail}: offset(count(n, zero), rank(n, one, tail))

def leaf_select(accepts: Bool, index: Nat) -> Maybe<&2, Word(0n)>:
  match accepts index:
    case True{} 0n: Some{WNil{}}
    case _ _: None{}

def prepend(-n: Nat, bit: Bool, board: Maybe<&2, Word(n)>) -> Maybe<&2, Word(1n+n)>:
  match board:
    case None{}: None{}
    case Some{tail}: Some{WCon{bit, tail}}

type Route is Data:
  GoZero{index: Nat}
  GoOne{index: Nat}

def route_if(left: Bool, zero_count: Nat, index: Nat) -> Route:
  match left:
    case True{}: GoZero{index}
    case False{}: GoOne{Nat.sub(index, zero_count)}

def route(+zero_count: Nat, +index: Nat) -> Route:
  route_if(Nat.is_lt(index, zero_count), zero_count, index)

def select_branch(-length: Nat, side: Route, zero: Nat -> Maybe<&2, Word(length)>,
  one: Nat -> Maybe<&2, Word(length)>) -> Maybe<&2, Word(1n+length)>:
  match side:
    case GoZero{index}: prepend(length, False{}, zero(index))
    case GoOne{index}: prepend(length, True{}, one(index))

def select(+length: Nat, table: Table<length>, index: Nat) -> Maybe<&2, Word(length)>:
  match length table:
    case 0n Table{total, bit}: leaf_select(bit, index)
    case 1n+n Table{total, Fork{+zero, one}}:
      select_branch(n, route(count(n, zero), index), i => select(n, zero, i), i => select(n, one, i))

# The prefix accumulator lists visited cells in reverse order.
def collect(length: Nat, prefix: +List<Bool>, word: Word(length)) -> +List<Bool>:
  match length word:
    case 0n WNil{}: prefix
    case 1n+n WCon{bit, tail}: collect(n, Con{bit, prefix}, tail)

def build(~D: Data, ~rule: D -> +List<Bool> -> Bool, +length: Nat, +context: D,
  +prefix: +List<Bool>) -> Table<length>:
  match length:
    case 0n: leaf(rule(context, prefix))
    case 1n+n:
      fork(n, build(~D, ~rule, n, context, Con{False{}, prefix}),
        build(~D, ~rule, n, context, Con{True{}, prefix}))
