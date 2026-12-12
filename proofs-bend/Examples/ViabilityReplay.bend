# 03. Reduced four-row hard-drop replay controls
import Base
import ../Tetris/Game.bend as G
import ../Tetris/ViabilityReplay.bend as R

# [7,7,8,8] has a gap under each right-hand cell. O reaches row five
# on the left. Row four clears, so the fifth row survives as row four.
# Guarantees: replay accepts temporary overflow rescued by a clear.
law replay_rescue:
  {R.move(34935,G.O{},G.R0{},0n,4) == 255 : U32}
def replay_rescue():
  {==}

def any(key: U32) -> Bool:
  True{}

def target(+wanted: U32,+key: U32) -> Bool:
  U32.is_eq(wanted,key)

# K consists of empty and X = [3,3,15,0]. Both return to K at
# refill, but O cannot stay in K immediately after leaving empty.
def k(+key: U32) -> Bool:
  Bool.or(U32.is_zero(key),U32.is_eq(key,3891))

def separation() -> Bool:
  Bool.and(R.recheck(~(x => k(x)),0,4),
  Bool.and(R.recheck(~(x => k(x)),3891,4),
  Bool.and(Bool.not(R.reply(~(x => k(x)),0,G.O{},4)),
  Bool.and(Bool.not(R.reply(~any,4080,G.O{},4)),
           Bool.not(R.reply(~(x => k(x)),816,G.I{},4))))))

# Guarantees: K closes at both refills and fails all three intermediate
# membership tests used in the two-class separation.
law replay_two_board_refill:
  {separation() == True{} : Bool}
def replay_two_board_refill():
  {==}

# The hand rule chooses the lower pair for O and the horizontal I.
def paired(+key: U32) -> Bool:
  Bool.and(R.valid(key,4),
    Bool.and(U32.is_eq(R.column(key,0n),R.column(key,4n)),U32.is_eq(R.column(key,8n),R.column(key,12n))))

def hand(+a: U32,+b: U32) -> Bool:
  +key = U32.or(U32.mul(17,a),U32.mul(4352,b))
  col = Bool.pick(Nat,Nat.is_le(G.height(a),G.height(b)),0n,2n)
  Bool.and(paired(R.move(key,G.O{},G.R0{},col,4)),
    Bool.and(U32.is_eq(R.move(key,G.I{},G.R0{},0n,4),key),R.recheck(~(x => paired(x)),key,4)))

def pair_count(n: Nat) -> U32:
  match n:
    case 0n: 0
    case 1n++i:
      +index = U32.from_nat(i)
      +a = R.column(index,0n)
      +b = R.column(index,4n)
      ok = List.all.if(u => hand(a,b),U32.is_zero(U32.and(a,b)))
      U32.add(Bool.to_u32(ok),pair_count(i))

def four() -> Bool:
  Bool.and(U32.is_eq(pair_count(256n),81),
  Bool.and(U32.is_eq(R.move(34935,G.O{},G.R0{},0n,4),255),
  Bool.and(U32.is_eq(R.move(255,G.O{},G.R0{},0n,4),R.lost()),
  Bool.and(U32.is_eq(R.move(255,G.O{},G.R0{},2n,4),51),
           U32.is_eq(R.move(4095,G.I{},G.R90{},3n,4),0)))))

# O at 0 and T R180 at 2, in either order, clear the floor and reach
# [1,1,0,1,0]. Eight placed cells cannot return to empty at width five.
def five() -> Bool:
  Bool.and(R.recheck_with(~U32,~target,4113,0,5),
  Bool.and(Bool.not(R.recheck_with(~U32,~target,0,0,5)),
  Bool.and(Bool.not(R.recheck(~any,61680,5)),
  Bool.and(U32.is_eq(R.move(0,G.T{},G.R0{},2n,5),143872),
  Bool.and(U32.is_eq(R.move(0,G.T{},G.R90{},3n,5),466944),
  Bool.and(U32.is_eq(R.move(0,G.T{},G.R180{},2n,5),78080),
           U32.is_eq(R.move(0,G.T{},G.R270{},3n,5),159744)))))))

# On [15,3,15,0], a vertical I on the right clears two rows and
# allows O to play. Revealing O first leaves no legal response.
# Conversely [11,15,8,0,0] can be built from empty in O,T order only.
def both_orders() -> Bool:
  Bool.and(R.order(~Unit,~(+c => +x => True{}),Unit{},3903,G.I{},G.O{},4),
  Bool.and(Bool.not(R.recheck(~any,3903,4)),
  Bool.and(R.order(~U32,~target,2299,0,G.O{},G.T{},5),
           Bool.not(R.recheck_with(~U32,~target,2299,0,5)))))

# Include odd occupancy but reject a full row, an out-of-range key,
# and a width outside the two reference games.
def domain() -> Bool:
  Bool.and(R.recheck(~any,1,4),
  Bool.and(Bool.not(R.recheck(~any,4369,4)),
  Bool.and(Bool.not(R.recheck(~any,65536,4)),
           Bool.not(R.recheck(~any,0,3)))))

def main() -> Bool:
  Bool.and(domain(),Bool.and(Bool.and(four(),five()),Bool.and(separation(),both_orders())))
