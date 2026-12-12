# 18. Tetris as a controlled process
import Base
import ../Tetris/Game.bend as G
import ../Tetris/ViabilityPartition.bend as P
import ../Tetris/ViabilityReplay.bend as R

# The first lower and upper rounds agree on the O/I game. The second
# asks whether both orders can reach a board that wins one more bag.
def one(+key: U32) -> Bool:
  R.recheck(~(x => True{}),key,4)

def is_target(+wanted: U32,+key: U32) -> Bool:
  U32.is_eq(wanted,key)

def reaches(key: U32,first: G.Piece,last: G.Piece,wanted: U32) -> Bool:
  R.order(~U32,~is_target,wanted,key,first,last,4)

def id(f: P.Feature,+key: U32) -> U32:
  P.feature(f,key,P.board(key))

# [8,8,2,0] and [8,12,2,0] differ only at row three of column one.
# The gap flag stays set because column zero still has a gap there.
# Guarantees: recording locations separates two members of the same
# skyline and buried-row class. Both boards can complete one bag.
law viability_mixed_class:
  {id(P.BuriedRows{7},648) == id(P.BuriedRows{7},712) : U32} &
  {U32.is_ne(id(P.Locations{4},648),id(P.Locations{4},712)) == True{} : Bool} &
  {one(648) == True{} : Bool} &
  {one(712) == True{} : Bool}
def viability_mixed_class():
  ({==},{==},{==},{==})

# Both orders from 648 can reach 17920. On 712 the O-first order
# can reach 519. These two targets can each survive a further bag.
# Guarantees: explicit second-bag witnesses for three of the four orders.
law viability_two_bags:
  {reaches(648,G.O{},G.I{},17920) == True{} : Bool} &
  {reaches(648,G.I{},G.O{},17920) == True{} : Bool} &
  {one(17920) == True{} : Bool} &
  {reaches(712,G.O{},G.I{},519) == True{} : Bool} &
  {one(519) == True{} : Bool}
def viability_two_bags():
  ({==},{==},{==},{==},{==})

# Guarantees: on 712 every successful I then O ends at 17984,
# and that exact target fails on the next bag. No order was sampled.
law viability_forced_loss:
  {reaches(712,G.I{},G.O{},17984) == True{} : Bool} &
  {R.order(~U32,~(+k => +x => U32.is_ne(k,x)),17984,712,G.I{},G.O{},4) == False{} : Bool} &
  {one(17984) == False{} : Bool}
def viability_forced_loss():
  ({==},{==},{==})
