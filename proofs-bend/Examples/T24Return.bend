# Literal finite first-bag witness; see ../REFERENCE.md#literal-witnesses for scope.
# The fixed T24 opening and one online suffix program are checked separately.
import Base
import ../Proofs/ReturnDag.bend as Q
import ../Tetris/Policy.bend as P
import ../Tetris/Game.bend as G
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D
import ../Tetris/History.bend as H

def start() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,0,0,0},111}

def leaves() -> +List<G.State>:
  [G.State{G.Board{0,0,0,0,3,7,7,7,15,7},0},
   G.State{G.Board{0,0,0,3,15,7,7,7,3,1},0},
   G.State{G.Board{0,0,1,0,1,1,1,3,1,1},0},
   G.State{G.Board{0,0,1,1,1,0,1,1,1,3},0},
   G.State{G.Board{0,0,1,1,1,1,1,1,1,1},0},
   G.State{G.Board{0,0,1,1,1,3,1,1,1,0},0},
   G.State{G.Board{0,0,1,1,3,7,3,3,15,7},0},
   G.State{G.Board{0,0,1,3,3,3,1,0,0,0},0},
   G.State{G.Board{0,0,3,7,7,3,3,7,3,1},0},
   G.State{G.Board{0,1,1,0,1,0,1,3,1,1},0},
   G.State{G.Board{0,3,0,0,1,3,3,0,1,0},0},
   G.State{G.Board{0,3,3,1,3,3,7,7,3,1},0},
   G.State{G.Board{0,3,7,1,3,7,3,3,3,1},0},
   G.State{G.Board{1,0,0,1,1,0,1,3,1,1},0},
   G.State{G.Board{1,1,0,0,1,1,1,1,1,1},0},
   G.State{G.Board{1,1,0,0,1,1,1,3,1,0},0},
   G.State{G.Board{1,1,0,0,1,3,1,1,1,0},0},
   G.State{G.Board{1,1,1,0,0,0,1,3,1,1},0},
   G.State{G.Board{1,1,3,3,3,7,3,7,3,0},0},
   G.State{G.Board{1,1,3,3,3,7,7,7,1,0},0},
   G.State{G.Board{1,3,3,7,7,7,3,1,1,0},0},
   G.State{G.Board{1,7,7,7,3,3,3,1,1,0},0},
   G.State{G.Board{3,0,1,3,3,0,1,0,0,0},0},
   G.State{G.Board{3,3,1,1,3,7,7,7,1,0},0},
   G.State{G.Board{3,3,1,1,7,7,3,7,1,0},0},
   G.State{G.Board{3,3,1,7,7,7,3,1,1,0},0},
   G.State{G.Board{3,3,3,1,7,7,7,1,1,0},0},
   G.State{G.Board{3,3,7,7,3,1,7,1,1,0},0},
   G.State{G.Board{3,7,7,3,3,1,1,7,1,0},0},
   G.State{G.Board{7,1,0,3,3,3,3,7,3,1},0},
   G.State{G.Board{7,1,3,3,0,1,3,7,3,3},0},
   G.State{G.Board{7,1,3,7,3,3,3,3,0,1},0},
   G.State{G.Board{7,1,3,7,7,3,3,1,1,0},0},
   G.State{G.Board{7,1,7,1,3,7,3,3,1,0},0},
   G.State{G.Board{7,1,7,7,3,1,3,3,1,0},0},
   G.State{G.Board{7,1,7,7,3,3,3,1,1,0},0},
   G.State{G.Board{7,3,3,1,0,1,3,7,3,3},0},
   G.State{G.Board{7,3,3,1,3,7,1,7,1,0},0},
   G.State{G.Board{7,3,3,1,3,7,7,1,1,0},0},
   G.State{G.Board{7,3,3,1,7,7,3,1,1,0},0},
   G.State{G.Board{7,3,3,7,3,1,3,3,0,1},0}]

def target() -> R.ReturnTarget:
  R.Atlas{leaves()}

def prefix() -> +List<H.PlayRecord>:
  [H.PlayRecord{G.T{},G.R180{},4n,start(),0n}]


# Guarantees: The actual T/R180/column-four opening reaches this exact state with zero lines.
# Why it matters: The suffix witness needs an actual initial move.
law t24_prefix_reaches:
  H.GameHistory(prefix(),G.init(),start())

def t24_prefix_reaches():
  ({==},{==})


def absent(+depth: Nat) -> Q.EdgeProof(target(),None{},depth):
  (R.ReturnEdge{P.AtlasMove{G.R0{},0n},G.init(),R.Finish{}},({==},{==}))

def leaf_state_1() -> G.State:
  G.State{G.Board{0,0,0,0,3,7,7,7,15,7},0}

def leaf_1() -> Q.TreeProof(target(),leaf_state_1(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_2() -> G.State:
  G.State{G.Board{0,0,0,3,15,7,7,7,3,1},0}

def leaf_2() -> Q.TreeProof(target(),leaf_state_2(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_3() -> G.State:
  G.State{G.Board{0,0,1,0,1,1,1,3,1,1},0}

def leaf_3() -> Q.TreeProof(target(),leaf_state_3(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_4() -> G.State:
  G.State{G.Board{0,0,1,1,1,0,1,1,1,3},0}

def leaf_4() -> Q.TreeProof(target(),leaf_state_4(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_5() -> G.State:
  G.State{G.Board{0,0,1,1,1,1,1,1,1,1},0}

def leaf_5() -> Q.TreeProof(target(),leaf_state_5(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_6() -> G.State:
  G.State{G.Board{0,0,1,1,1,3,1,1,1,0},0}

def leaf_6() -> Q.TreeProof(target(),leaf_state_6(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_7() -> G.State:
  G.State{G.Board{0,0,1,1,3,7,3,3,15,7},0}

def leaf_7() -> Q.TreeProof(target(),leaf_state_7(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_8() -> G.State:
  G.State{G.Board{0,0,1,3,3,3,1,0,0,0},0}

def leaf_8() -> Q.TreeProof(target(),leaf_state_8(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_9() -> G.State:
  G.State{G.Board{0,0,3,7,7,3,3,7,3,1},0}

def leaf_9() -> Q.TreeProof(target(),leaf_state_9(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_10() -> G.State:
  G.State{G.Board{0,1,1,0,1,0,1,3,1,1},0}

def leaf_10() -> Q.TreeProof(target(),leaf_state_10(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_11() -> G.State:
  G.State{G.Board{0,3,0,0,1,3,3,0,1,0},0}

def leaf_11() -> Q.TreeProof(target(),leaf_state_11(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_12() -> G.State:
  G.State{G.Board{0,3,3,1,3,3,7,7,3,1},0}

def leaf_12() -> Q.TreeProof(target(),leaf_state_12(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_13() -> G.State:
  G.State{G.Board{0,3,7,1,3,7,3,3,3,1},0}

def leaf_13() -> Q.TreeProof(target(),leaf_state_13(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_14() -> G.State:
  G.State{G.Board{1,0,0,1,1,0,1,3,1,1},0}

def leaf_14() -> Q.TreeProof(target(),leaf_state_14(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_15() -> G.State:
  G.State{G.Board{1,1,0,0,1,1,1,1,1,1},0}

def leaf_15() -> Q.TreeProof(target(),leaf_state_15(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_16() -> G.State:
  G.State{G.Board{1,1,0,0,1,1,1,3,1,0},0}

def leaf_16() -> Q.TreeProof(target(),leaf_state_16(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_17() -> G.State:
  G.State{G.Board{1,1,0,0,1,3,1,1,1,0},0}

def leaf_17() -> Q.TreeProof(target(),leaf_state_17(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_18() -> G.State:
  G.State{G.Board{1,1,1,0,0,0,1,3,1,1},0}

def leaf_18() -> Q.TreeProof(target(),leaf_state_18(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_19() -> G.State:
  G.State{G.Board{1,1,3,3,3,7,3,7,3,0},0}

def leaf_19() -> Q.TreeProof(target(),leaf_state_19(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_20() -> G.State:
  G.State{G.Board{1,1,3,3,3,7,7,7,1,0},0}

def leaf_20() -> Q.TreeProof(target(),leaf_state_20(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_21() -> G.State:
  G.State{G.Board{1,3,3,7,7,7,3,1,1,0},0}

def leaf_21() -> Q.TreeProof(target(),leaf_state_21(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_22() -> G.State:
  G.State{G.Board{1,7,7,7,3,3,3,1,1,0},0}

def leaf_22() -> Q.TreeProof(target(),leaf_state_22(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_23() -> G.State:
  G.State{G.Board{3,0,1,3,3,0,1,0,0,0},0}

def leaf_23() -> Q.TreeProof(target(),leaf_state_23(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_24() -> G.State:
  G.State{G.Board{3,3,1,1,3,7,7,7,1,0},0}

def leaf_24() -> Q.TreeProof(target(),leaf_state_24(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_25() -> G.State:
  G.State{G.Board{3,3,1,1,7,7,3,7,1,0},0}

def leaf_25() -> Q.TreeProof(target(),leaf_state_25(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_26() -> G.State:
  G.State{G.Board{3,3,1,7,7,7,3,1,1,0},0}

def leaf_26() -> Q.TreeProof(target(),leaf_state_26(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_27() -> G.State:
  G.State{G.Board{3,3,3,1,7,7,7,1,1,0},0}

def leaf_27() -> Q.TreeProof(target(),leaf_state_27(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_28() -> G.State:
  G.State{G.Board{3,3,7,7,3,1,7,1,1,0},0}

def leaf_28() -> Q.TreeProof(target(),leaf_state_28(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_29() -> G.State:
  G.State{G.Board{3,7,7,3,3,1,1,7,1,0},0}

def leaf_29() -> Q.TreeProof(target(),leaf_state_29(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_30() -> G.State:
  G.State{G.Board{7,1,0,3,3,3,3,7,3,1},0}

def leaf_30() -> Q.TreeProof(target(),leaf_state_30(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_31() -> G.State:
  G.State{G.Board{7,1,3,3,0,1,3,7,3,3},0}

def leaf_31() -> Q.TreeProof(target(),leaf_state_31(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_32() -> G.State:
  G.State{G.Board{7,1,3,7,3,3,3,3,0,1},0}

def leaf_32() -> Q.TreeProof(target(),leaf_state_32(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_33() -> G.State:
  G.State{G.Board{7,1,3,7,7,3,3,1,1,0},0}

def leaf_33() -> Q.TreeProof(target(),leaf_state_33(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_34() -> G.State:
  G.State{G.Board{7,1,7,1,3,7,3,3,1,0},0}

def leaf_34() -> Q.TreeProof(target(),leaf_state_34(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_35() -> G.State:
  G.State{G.Board{7,1,7,7,3,1,3,3,1,0},0}

def leaf_35() -> Q.TreeProof(target(),leaf_state_35(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_36() -> G.State:
  G.State{G.Board{7,1,7,7,3,3,3,1,1,0},0}

def leaf_36() -> Q.TreeProof(target(),leaf_state_36(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_37() -> G.State:
  G.State{G.Board{7,3,3,1,0,1,3,7,3,3},0}

def leaf_37() -> Q.TreeProof(target(),leaf_state_37(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_38() -> G.State:
  G.State{G.Board{7,3,3,1,3,7,1,7,1,0},0}

def leaf_38() -> Q.TreeProof(target(),leaf_state_38(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_39() -> G.State:
  G.State{G.Board{7,3,3,1,3,7,7,1,1,0},0}

def leaf_39() -> Q.TreeProof(target(),leaf_state_39(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_40() -> G.State:
  G.State{G.Board{7,3,3,1,7,7,3,1,1,0},0}

def leaf_40() -> Q.TreeProof(target(),leaf_state_40(),0n):
  (R.Finish{},({==},{==}))

def leaf_state_41() -> G.State:
  G.State{G.Board{7,3,3,7,3,1,3,3,0,1},0}

def leaf_41() -> Q.TreeProof(target(),leaf_state_41(),0n):
  (R.Finish{},({==},{==}))

def state_1() -> G.State:
  G.State{G.Board{0,0,1,1,3,7,3,1,1,7},64}

def state_2() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,7,31,15},32}

def state_3() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,3,3,15},96}

def state_4() -> G.State:
  G.State{G.Board{1,1,3,0,1,15,7,7,31,15},8}

def state_5() -> G.State:
  G.State{G.Board{1,1,3,0,1,15,7,3,3,15},72}

def state_6() -> G.State:
  G.State{G.Board{0,0,0,0,1,15,7,7,31,15},40}

def state_7() -> G.State:
  G.State{G.Board{0,0,0,0,1,15,7,3,3,15},104}

def state_8() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,0,3,15,7},4}

def state_9() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,0,1,1,7},68}

def state_10() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,7,31,15},36}

def state_11() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,3,3,15},100}

def state_12() -> G.State:
  G.State{G.Board{1,1,3,0,1,3,1,7,31,15},12}

def state_13() -> G.State:
  G.State{G.Board{1,1,3,0,1,3,1,3,3,15},76}

def state_14() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,7,31,15},44}

def state_15() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,3,3,15},108}

def state_16() -> G.State:
  G.State{G.Board{1,1,3,3,7,15,7,7,31,0},2}

def state_17() -> G.State:
  G.State{G.Board{1,1,3,3,7,15,7,3,3,0},66}

def state_18() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,7,31,0},34}

def state_19() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,3,3,0},98}

def state_20() -> G.State:
  G.State{G.Board{1,1,3,0,1,15,7,7,31,0},10}

def state_21() -> G.State:
  G.State{G.Board{1,1,3,0,1,15,7,3,3,0},74}

def state_22() -> G.State:
  G.State{G.Board{0,0,0,0,1,15,7,7,31,0},42}

def state_23() -> G.State:
  G.State{G.Board{0,0,0,0,1,15,7,3,3,0},106}

def state_24() -> G.State:
  G.State{G.Board{1,1,3,3,7,3,1,7,31,0},6}

def state_25() -> G.State:
  G.State{G.Board{1,1,3,3,7,3,1,3,3,0},70}

def state_26() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,7,31,0},38}

def state_27() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,3,3,0},102}

def state_28() -> G.State:
  G.State{G.Board{1,1,3,0,1,3,1,7,31,0},14}

def state_29() -> G.State:
  G.State{G.Board{1,1,3,0,1,3,1,3,3,0},78}

def state_30() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,7,31,0},46}

def state_31() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,3,3,0},110}

def state_32() -> G.State:
  G.State{G.Board{1,1,3,0,3,7,3,1,1,1},64}

def state_33() -> G.State:
  G.State{G.Board{0,0,0,7,7,7,3,1,1,1},32}

def state_34() -> G.State:
  G.State{G.Board{0,0,0,0,3,7,3,1,1,1},96}

def state_35() -> G.State:
  G.State{G.Board{7,3,3,1,0,1,3,1,1,1},64}

def state_36() -> G.State:
  G.State{G.Board{7,1,0,0,0,1,3,7,3,3},8}

def state_37() -> G.State:
  G.State{G.Board{7,1,0,0,0,1,3,1,1,1},72}

def state_38() -> G.State:
  G.State{G.Board{0,0,3,7,7,1,3,1,1,1},32}

def state_39() -> G.State:
  G.State{G.Board{7,1,0,1,7,1,3,1,1,1},8}

def state_40() -> G.State:
  G.State{G.Board{0,0,0,1,7,1,3,1,1,1},40}

def state_41() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,3,1,1,1},104}

def state_42() -> G.State:
  G.State{G.Board{3,3,7,15,15,15,1,0,3,3},4}

def state_43() -> G.State:
  G.State{G.Board{3,3,7,1,7,15,1,0,3,3},68}

def state_44() -> G.State:
  G.State{G.Board{1,1,1,15,15,15,1,0,3,3},36}

def state_45() -> G.State:
  G.State{G.Board{1,1,1,1,7,15,1,0,3,3},100}

def state_46() -> G.State:
  G.State{G.Board{1,7,15,3,7,15,7,0,3,3},64}

def state_47() -> G.State:
  G.State{G.Board{0,0,1,1,3,7,3,3,3,1},8}

def state_48() -> G.State:
  G.State{G.Board{1,1,3,3,7,15,7,0,3,3},72}

def state_49() -> G.State:
  G.State{G.Board{0,3,7,1,3,1,0,3,3,1},4}

def state_50() -> G.State:
  G.State{G.Board{1,7,15,3,7,3,1,0,3,3},68}

def state_51() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,0,3,3,1},12}

def state_52() -> G.State:
  G.State{G.Board{1,1,3,3,7,3,1,0,3,3},76}

def state_53() -> G.State:
  G.State{G.Board{15,3,7,15,15,3,1,0,3,3},4}

def state_54() -> G.State:
  G.State{G.Board{1,1,7,15,15,3,1,0,3,3},36}

def state_55() -> G.State:
  G.State{G.Board{15,3,1,3,15,3,1,0,3,3},12}

def state_56() -> G.State:
  G.State{G.Board{1,1,1,3,15,3,1,0,3,3},44}

def state_57() -> G.State:
  G.State{G.Board{1,1,1,1,1,3,1,0,3,3},108}

def state_58() -> G.State:
  G.State{G.Board{1,1,3,3,3,3,3,1,1,0},64}

def state_59() -> G.State:
  G.State{G.Board{1,1,1,7,7,15,15,15,3,2},32}

def state_60() -> G.State:
  G.State{G.Board{1,1,1,7,7,7,7,3,3,2},96}

def state_61() -> G.State:
  G.State{G.Board{15,3,1,7,7,7,7,3,3,2},64}

def state_62() -> G.State:
  G.State{G.Board{15,3,15,15,7,3,1,1,3,2},8}

def state_63() -> G.State:
  G.State{G.Board{15,3,1,7,7,3,1,1,3,2},72}

def state_64() -> G.State:
  G.State{G.Board{1,1,15,15,7,7,7,3,3,2},32}

def state_65() -> G.State:
  G.State{G.Board{1,1,15,15,7,3,1,1,3,2},40}

def state_66() -> G.State:
  G.State{G.Board{1,1,1,7,7,3,1,1,3,2},104}

def state_67() -> G.State:
  G.State{G.Board{1,1,15,15,7,7,7,3,3,2},64}

def state_68() -> G.State:
  G.State{G.Board{1,1,3,3,7,15,15,15,3,2},1}

def state_69() -> G.State:
  G.State{G.Board{1,1,3,3,7,7,7,3,3,2},65}

def state_70() -> G.State:
  G.State{G.Board{1,1,1,1,1,15,15,15,3,2},33}

def state_71() -> G.State:
  G.State{G.Board{1,1,1,1,1,7,7,3,3,2},97}

def state_72() -> G.State:
  G.State{G.Board{3,15,15,15,7,3,1,1,3,2},8}

def state_73() -> G.State:
  G.State{G.Board{1,1,15,15,7,3,1,1,3,2},72}

def state_74() -> G.State:
  G.State{G.Board{3,3,1,1,3,1,1,7,1,0},8}

def state_75() -> G.State:
  G.State{G.Board{1,1,3,3,15,15,7,15,3,2},1}

def state_76() -> G.State:
  G.State{G.Board{1,1,3,3,7,3,3,15,3,2},9}

def state_77() -> G.State:
  G.State{G.Board{1,1,3,3,7,3,1,1,3,2},73}

def state_78() -> G.State:
  G.State{G.Board{1,1,15,15,7,3,7,7,3,2},32}

def state_79() -> G.State:
  G.State{G.Board{7,1,3,1,1,1,3,3,1,0},8}

def state_80() -> G.State:
  G.State{G.Board{1,1,7,3,3,3,7,7,3,2},40}

def state_81() -> G.State:
  G.State{G.Board{1,1,7,15,15,7,7,3,3,2},32}

def state_82() -> G.State:
  G.State{G.Board{1,1,7,3,15,15,15,3,3,2},1}

def state_83() -> G.State:
  G.State{G.Board{1,1,7,3,3,7,7,3,3,2},33}

def state_84() -> G.State:
  G.State{G.Board{3,3,3,1,1,1,7,1,1,0},8}

def state_85() -> G.State:
  G.State{G.Board{1,1,15,15,7,3,15,3,3,2},1}

def state_86() -> G.State:
  G.State{G.Board{1,1,7,3,3,3,15,3,3,2},9}

def state_87() -> G.State:
  G.State{G.Board{1,1,7,3,3,3,1,1,3,2},41}

def state_88() -> G.State:
  G.State{G.Board{1,1,1,1,1,3,1,1,3,2},105}

def state_89() -> G.State:
  G.State{G.Board{0,0,1,1,3,7,7,1,3,1},64}

def state_90() -> G.State:
  G.State{G.Board{1,7,0,0,0,7,7,1,3,1},32}

def state_91() -> G.State:
  G.State{G.Board{0,0,0,0,0,7,7,1,3,1},96}

def state_92() -> G.State:
  G.State{G.Board{3,15,3,3,7,15,15,3,1,0},4}

def state_93() -> G.State:
  G.State{G.Board{1,1,3,3,7,15,15,3,1,0},68}

def state_94() -> G.State:
  G.State{G.Board{3,15,1,1,1,15,15,3,1,0},36}

def state_95() -> G.State:
  G.State{G.Board{1,1,1,1,1,15,15,3,1,0},100}

def state_96() -> G.State:
  G.State{G.Board{0,0,0,3,3,3,3,7,3,1},64}

def state_97() -> G.State:
  G.State{G.Board{0,0,3,1,1,3,3,7,3,1},1}

def state_98() -> G.State:
  G.State{G.Board{0,0,0,0,0,3,3,7,3,1},65}

def state_99() -> G.State:
  G.State{G.Board{0,0,0,3,3,7,3,3,3,1},32}

def state_100() -> G.State:
  G.State{G.Board{0,0,1,1,3,7,3,3,3,1},1}

def state_101() -> G.State:
  G.State{G.Board{0,0,0,0,0,7,3,3,3,1},33}

def state_102() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,1,1,3,1},97}

def state_103() -> G.State:
  G.State{G.Board{1,1,1,7,31,15,15,15,1,0},4}

def state_104() -> G.State:
  G.State{G.Board{1,1,1,7,7,7,7,15,1,0},68}

def state_105() -> G.State:
  G.State{G.Board{1,1,7,15,15,7,7,15,1,0},4}

def state_106() -> G.State:
  G.State{G.Board{1,1,7,3,3,7,7,15,1,0},5}

def state_107() -> G.State:
  G.State{G.Board{1,1,1,1,1,7,7,15,1,0},69}

def state_108() -> G.State:
  G.State{G.Board{3,3,7,7,7,15,7,7,1,0},4}

def state_109() -> G.State:
  G.State{G.Board{1,1,1,7,7,15,7,7,1,0},36}

def state_110() -> G.State:
  G.State{G.Board{7,7,3,3,7,15,7,7,1,0},4}

def state_111() -> G.State:
  G.State{G.Board{1,1,3,3,7,15,7,7,1,0},5}

def state_112() -> G.State:
  G.State{G.Board{1,1,1,1,1,15,7,7,1,0},37}

def state_113() -> G.State:
  G.State{G.Board{1,1,1,1,1,3,3,3,1,0},101}

def state_114() -> G.State:
  G.State{G.Board{0,0,0,0,3,7,0,3,15,7},64}

def state_115() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,7,7,15,7},8}

def state_116() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,3,15,7},72}

def state_117() -> G.State:
  G.State{G.Board{0,0,0,0,3,7,7,7,3,1},4}

def state_118() -> G.State:
  G.State{G.Board{0,0,0,0,3,7,0,3,3,1},68}

def state_119() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,7,7,3,1},12}

def state_120() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,3,3,1},76}

def state_121() -> G.State:
  G.State{G.Board{0,0,0,3,3,1,3,7,3,3},64}

def state_122() -> G.State:
  G.State{G.Board{3,1,1,3,3,1,0,1,3,3},8}

def state_123() -> G.State:
  G.State{G.Board{0,0,0,3,3,1,0,1,3,3},72}

def state_124() -> G.State:
  G.State{G.Board{0,0,3,1,1,1,3,7,3,3},1}

def state_125() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,3,7,3,3},65}

def state_126() -> G.State:
  G.State{G.Board{3,3,3,1,1,1,0,1,3,3},8}

def state_127() -> G.State:
  G.State{G.Board{0,0,3,1,1,1,0,1,3,3},9}

def state_128() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,1,3,3},73}

def state_129() -> G.State:
  G.State{G.Board{0,0,0,3,15,7,7,1,0,1},4}

def state_130() -> G.State:
  G.State{G.Board{0,0,0,3,3,3,3,1,0,1},68}

def state_131() -> G.State:
  G.State{G.Board{0,0,3,7,7,3,3,1,0,1},4}

def state_132() -> G.State:
  G.State{G.Board{0,0,3,1,1,3,3,1,0,1},5}

def state_133() -> G.State:
  G.State{G.Board{0,0,0,0,0,3,3,1,0,1},69}

def state_134() -> G.State:
  G.State{G.Board{0,0,0,3,15,7,3,1,1,1},8}

def state_135() -> G.State:
  G.State{G.Board{0,0,0,3,3,1,7,7,3,1},4}

def state_136() -> G.State:
  G.State{G.Board{0,0,0,3,3,1,3,1,1,1},12}

def state_137() -> G.State:
  G.State{G.Board{0,3,3,1,3,3,3,1,1,1},8}

def state_138() -> G.State:
  G.State{G.Board{0,0,0,1,3,3,7,7,3,1},1}

def state_139() -> G.State:
  G.State{G.Board{0,0,0,1,3,3,3,1,1,1},9}

def state_140() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,7,7,3,1},5}

def state_141() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,3,1,1,1},13}

def state_142() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,0,0,1},77}

def state_143() -> G.State:
  G.State{G.Board{0,0,0,1,3,3,3,7,3,3},32}

def state_144() -> G.State:
  G.State{G.Board{1,1,3,1,3,3,0,1,3,3},8}

def state_145() -> G.State:
  G.State{G.Board{0,0,0,1,3,3,0,1,3,3},40}

def state_146() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,3,7,3,3},4}

def state_147() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,3,7,3,3},36}

def state_148() -> G.State:
  G.State{G.Board{1,3,3,1,3,1,0,1,3,3},8}

def state_149() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,0,1,3,3},12}

def state_150() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,1,3,3},44}

def state_151() -> G.State:
  G.State{G.Board{1,1,3,3,3,7,3,1,0,0},8}

def state_152() -> G.State:
  G.State{G.Board{0,0,0,3,3,7,3,1,0,0},40}

def state_153() -> G.State:
  G.State{G.Board{3,3,1,1,3,7,3,1,0,0},8}

def state_154() -> G.State:
  G.State{G.Board{0,0,1,1,3,7,3,1,0,0},9}

def state_155() -> G.State:
  G.State{G.Board{0,0,0,0,0,7,3,1,0,0},41}

def state_156() -> G.State:
  G.State{G.Board{1,1,3,3,3,1,0,3,3,1},4}

def state_157() -> G.State:
  G.State{G.Board{0,0,0,3,3,1,0,3,3,1},36}

def state_158() -> G.State:
  G.State{G.Board{3,3,1,1,3,1,0,3,3,1},4}

def state_159() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,0,3,3,1},5}

def state_160() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,3,3,1},37}

def state_161() -> G.State:
  G.State{G.Board{0,0,1,1,3,1,0,1,0,0},13}

def state_162() -> G.State:
  G.State{G.Board{0,0,0,0,0,1,0,1,0,0},45}

def state_163() -> G.State:
  G.State{G.Board{1,1,1,1,1,3,1,0,0,0},109}

def state_164() -> G.State:
  G.State{G.Board{15,0,3,3,7,15,15,3,3,2},64}

def state_165() -> G.State:
  G.State{G.Board{15,7,7,3,7,15,1,1,3,2},32}

def state_166() -> G.State:
  G.State{G.Board{15,0,3,3,7,15,1,1,3,2},96}

def state_167() -> G.State:
  G.State{G.Board{15,7,7,3,1,3,15,3,3,2},8}

def state_168() -> G.State:
  G.State{G.Board{15,0,3,3,1,3,15,3,3,2},72}

def state_169() -> G.State:
  G.State{G.Board{15,7,7,3,1,3,1,1,3,2},40}

def state_170() -> G.State:
  G.State{G.Board{15,0,3,3,1,3,1,1,3,2},104}

def state_171() -> G.State:
  G.State{G.Board{0,7,7,3,7,15,15,3,3,2},2}

def state_172() -> G.State:
  G.State{G.Board{0,0,3,3,7,15,15,3,3,2},66}

def state_173() -> G.State:
  G.State{G.Board{0,7,7,3,7,15,1,1,3,2},34}

def state_174() -> G.State:
  G.State{G.Board{0,0,3,3,7,15,1,1,3,2},98}

def state_175() -> G.State:
  G.State{G.Board{0,7,7,3,1,3,15,3,3,2},10}

def state_176() -> G.State:
  G.State{G.Board{0,0,3,3,1,3,15,3,3,2},74}

def state_177() -> G.State:
  G.State{G.Board{0,7,7,3,1,3,1,1,3,2},42}

def state_178() -> G.State:
  G.State{G.Board{0,0,3,3,1,3,1,1,3,2},106}

def state_179() -> G.State:
  G.State{G.Board{3,7,7,15,1,7,7,3,3,2},64}

def state_180() -> G.State:
  G.State{G.Board{3,3,0,15,15,15,7,3,3,2},32}

def state_181() -> G.State:
  G.State{G.Board{3,3,0,15,1,7,7,3,3,2},96}

def state_182() -> G.State:
  G.State{G.Board{3,3,2,2,3,3,3,1,1,0},64}

def state_183() -> G.State:
  G.State{G.Board{1,1,0,0,3,3,3,3,3,3},2}

def state_184() -> G.State:
  G.State{G.Board{1,1,0,0,3,3,3,1,1,0},66}

def state_185() -> G.State:
  G.State{G.Board{3,7,7,0,15,15,7,3,3,2},2}

def state_186() -> G.State:
  G.State{G.Board{3,3,0,0,15,15,7,3,3,2},34}

def state_187() -> G.State:
  G.State{G.Board{3,3,0,0,1,7,7,3,3,2},98}

def state_188() -> G.State:
  G.State{G.Board{7,7,3,15,1,7,7,3,3,2},64}

def state_189() -> G.State:
  G.State{G.Board{1,1,3,15,15,15,7,3,3,2},1}

def state_190() -> G.State:
  G.State{G.Board{1,1,3,15,1,7,7,3,3,2},65}

def state_191() -> G.State:
  G.State{G.Board{1,0,0,7,7,7,3,1,1,0},1}

def state_192() -> G.State:
  G.State{G.Board{0,0,0,15,15,15,7,3,3,2},33}

def state_193() -> G.State:
  G.State{G.Board{0,0,0,15,1,7,7,3,3,2},97}

def state_194() -> G.State:
  G.State{G.Board{15,7,7,3,1,7,7,3,3,2},64}

def state_195() -> G.State:
  G.State{G.Board{0,7,7,3,15,15,7,3,3,2},2}

def state_196() -> G.State:
  G.State{G.Board{0,7,7,3,1,7,7,3,3,2},66}

def state_197() -> G.State:
  G.State{G.Board{15,1,1,3,15,15,7,3,3,2},1}

def state_198() -> G.State:
  G.State{G.Board{15,1,1,3,1,7,7,3,3,2},65}

def state_199() -> G.State:
  G.State{G.Board{0,1,1,3,15,15,7,3,3,2},3}

def state_200() -> G.State:
  G.State{G.Board{0,1,1,3,1,7,7,3,3,2},67}

def state_201() -> G.State:
  G.State{G.Board{0,0,0,0,15,15,7,3,3,2},35}

def state_202() -> G.State:
  G.State{G.Board{0,0,0,0,1,7,7,3,3,2},99}

def state_203() -> G.State:
  G.State{G.Board{15,1,1,3,7,15,7,7,3,2},64}

def state_204() -> G.State:
  G.State{G.Board{15,3,15,3,1,3,7,7,3,2},8}

def state_205() -> G.State:
  G.State{G.Board{15,1,1,3,1,3,7,7,3,2},72}

def state_206() -> G.State:
  G.State{G.Board{0,3,15,3,7,15,7,7,3,2},2}

def state_207() -> G.State:
  G.State{G.Board{0,1,1,3,7,15,7,7,3,2},66}

def state_208() -> G.State:
  G.State{G.Board{0,3,15,3,1,3,7,7,3,2},10}

def state_209() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,7,7,3,2},74}

def state_210() -> G.State:
  G.State{G.Board{15,7,7,3,1,3,3,15,3,2},8}

def state_211() -> G.State:
  G.State{G.Board{15,1,1,3,7,15,3,15,3,2},1}

def state_212() -> G.State:
  G.State{G.Board{15,1,1,3,1,3,3,15,3,2},9}

def state_213() -> G.State:
  G.State{G.Board{15,1,1,3,1,3,1,1,3,2},73}

def state_214() -> G.State:
  G.State{G.Board{0,7,7,3,7,15,3,15,3,2},2}

def state_215() -> G.State:
  G.State{G.Board{0,7,7,3,1,3,3,15,3,2},10}

def state_216() -> G.State:
  G.State{G.Board{0,1,1,3,7,15,3,15,3,2},3}

def state_217() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,3,15,3,2},11}

def state_218() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,1,1,3,2},75}

def state_219() -> G.State:
  G.State{G.Board{15,3,1,1,7,15,7,7,3,2},32}

def state_220() -> G.State:
  G.State{G.Board{15,3,1,1,1,3,7,7,3,2},40}

def state_221() -> G.State:
  G.State{G.Board{0,3,1,1,7,15,7,7,3,2},34}

def state_222() -> G.State:
  G.State{G.Board{0,3,1,1,1,3,7,7,3,2},42}

def state_223() -> G.State:
  G.State{G.Board{15,3,7,7,1,7,7,3,3,2},32}

def state_224() -> G.State:
  G.State{G.Board{7,1,1,1,3,3,3,1,1,0},1}

def state_225() -> G.State:
  G.State{G.Board{15,3,1,1,1,7,7,3,3,2},33}

def state_226() -> G.State:
  G.State{G.Board{15,3,3,3,7,3,1,1,3,2},9}

def state_227() -> G.State:
  G.State{G.Board{15,3,1,1,1,3,1,1,3,2},41}

def state_228() -> G.State:
  G.State{G.Board{0,3,7,15,15,7,7,3,3,2},2}

def state_229() -> G.State:
  G.State{G.Board{0,3,7,7,1,7,7,3,3,2},34}

def state_230() -> G.State:
  G.State{G.Board{0,3,15,15,7,7,7,3,3,2},2}

def state_231() -> G.State:
  G.State{G.Board{0,3,3,3,7,7,7,3,3,2},3}

def state_232() -> G.State:
  G.State{G.Board{0,3,1,1,1,7,7,3,3,2},35}

def state_233() -> G.State:
  G.State{G.Board{0,3,15,15,7,3,1,1,3,2},10}

def state_234() -> G.State:
  G.State{G.Board{0,3,3,3,7,3,1,1,3,2},11}

def state_235() -> G.State:
  G.State{G.Board{0,3,1,1,1,3,1,1,3,2},43}

def state_236() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,1,3,2},107}

def state_237() -> G.State:
  G.State{G.Board{3,3,0,3,7,15,7,15,7,1},64}

def state_238() -> G.State:
  G.State{G.Board{3,3,7,7,7,15,7,15,0,0},32}

def state_239() -> G.State:
  G.State{G.Board{3,3,0,3,7,15,7,15,0,0},96}

def state_240() -> G.State:
  G.State{G.Board{1,1,3,3,3,1,0,7,3,0},4}

def state_241() -> G.State:
  G.State{G.Board{3,3,0,3,7,3,1,15,7,1},68}

def state_242() -> G.State:
  G.State{G.Board{3,3,7,7,7,3,1,15,0,0},36}

def state_243() -> G.State:
  G.State{G.Board{3,3,0,3,7,3,1,15,0,0},100}

def state_244() -> G.State:
  G.State{G.Board{0,0,7,7,7,15,7,15,7,1},1}

def state_245() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,15,7,1},65}

def state_246() -> G.State:
  G.State{G.Board{0,0,7,7,7,15,7,15,0,0},33}

def state_247() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,15,0,0},97}

def state_248() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,1,15,7,1},5}

def state_249() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,15,7,1},69}

def state_250() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,1,15,0,0},37}

def state_251() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,15,0,0},101}

def state_252() -> G.State:
  G.State{G.Board{3,3,7,7,7,15,7,0,7,1},2}

def state_253() -> G.State:
  G.State{G.Board{3,3,0,3,7,15,7,0,7,1},66}

def state_254() -> G.State:
  G.State{G.Board{0,0,7,7,7,15,7,0,7,1},3}

def state_255() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,0,7,1},67}

def state_256() -> G.State:
  G.State{G.Board{3,3,7,7,7,15,7,0,0,0},34}

def state_257() -> G.State:
  G.State{G.Board{0,0,7,7,7,15,7,0,0,0},35}

def state_258() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,0,0,0},99}

def state_259() -> G.State:
  G.State{G.Board{3,3,7,7,7,3,1,0,7,1},6}

def state_260() -> G.State:
  G.State{G.Board{3,3,0,3,7,3,1,0,7,1},70}

def state_261() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,1,0,7,1},7}

def state_262() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,0,7,1},71}

def state_263() -> G.State:
  G.State{G.Board{3,7,7,3,3,1,1,0,0,0},32}

def state_264() -> G.State:
  G.State{G.Board{1,1,3,3,3,1,1,7,1,0},4}

def state_265() -> G.State:
  G.State{G.Board{1,1,3,3,3,1,1,0,0,0},36}

def state_266() -> G.State:
  G.State{G.Board{3,3,7,7,7,3,7,3,0,15},32}

def state_267() -> G.State:
  G.State{G.Board{3,3,7,7,7,3,7,7,7,0},2}

def state_268() -> G.State:
  G.State{G.Board{3,3,7,7,7,3,7,3,0,0},34}

def state_269() -> G.State:
  G.State{G.Board{3,3,7,7,7,3,1,0,0,0},38}

def state_270() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,7,7,7,15},1}

def state_271() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,7,3,0,15},33}

def state_272() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,7,7,7,0},3}

def state_273() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,7,3,0,0},35}

def state_274() -> G.State:
  G.State{G.Board{0,0,7,7,7,3,1,0,0,0},39}

def state_275() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,0,0,0},103}

def state_276() -> G.State:
  G.State{G.Board{0,0,0,0,7,15,15,15,31,15},2}

def state_277() -> G.State:
  G.State{G.Board{0,0,0,0,7,15,1,7,31,15},66}

def state_278() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,15,15,31,15},10}

def state_279() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,7,31,15},74}

def state_280() -> G.State:
  G.State{G.Board{0,0,0,0,7,15,15,15,7,3},6}

def state_281() -> G.State:
  G.State{G.Board{0,0,0,0,7,15,1,7,7,3},70}

def state_282() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,15,15,7,3},14}

def state_283() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,7,7,3},78}

def state_284() -> G.State:
  G.State{G.Board{15,0,3,3,1,3,7,15,7,7},64}

def state_285() -> G.State:
  G.State{G.Board{7,3,3,1,0,1,0,1,3,3},8}

def state_286() -> G.State:
  G.State{G.Board{15,0,3,3,1,3,1,3,7,7},72}

def state_287() -> G.State:
  G.State{G.Board{0,7,7,3,1,3,7,15,7,7},2}

def state_288() -> G.State:
  G.State{G.Board{0,0,3,3,1,3,7,15,7,7},66}

def state_289() -> G.State:
  G.State{G.Board{0,7,7,3,1,3,1,3,7,7},10}

def state_290() -> G.State:
  G.State{G.Board{0,0,3,3,1,3,1,3,7,7},74}

def state_291() -> G.State:
  G.State{G.Board{0,3,7,7,1,3,7,15,7,7},2}

def state_292() -> G.State:
  G.State{G.Board{7,1,0,0,0,1,3,7,3,3},1}

def state_293() -> G.State:
  G.State{G.Board{0,3,1,1,1,3,7,15,7,7},3}

def state_294() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,7,15,7,7},67}

def state_295() -> G.State:
  G.State{G.Board{7,1,3,3,0,1,0,1,3,3},8}

def state_296() -> G.State:
  G.State{G.Board{0,3,7,7,1,3,1,3,7,7},10}

def state_297() -> G.State:
  G.State{G.Board{7,1,0,0,0,1,0,1,3,3},9}

def state_298() -> G.State:
  G.State{G.Board{0,3,1,1,1,3,1,3,7,7},11}

def state_299() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,3,7,7},75}

def state_300() -> G.State:
  G.State{G.Board{0,0,15,3,7,15,7,7,7,3},64}

def state_301() -> G.State:
  G.State{G.Board{0,0,15,3,7,3,1,7,7,3},68}

def state_302() -> G.State:
  G.State{G.Board{1,7,0,3,7,15,7,7,7,3},2}

def state_303() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,7,7,3},66}

def state_304() -> G.State:
  G.State{G.Board{1,7,0,3,7,3,1,7,7,3},6}

def state_305() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,7,7,3},70}

def state_306() -> G.State:
  G.State{G.Board{0,3,7,1,3,7,3,0,0,1},1}

def state_307() -> G.State:
  G.State{G.Board{0,0,15,3,7,15,7,1,1,3},65}

def state_308() -> G.State:
  G.State{G.Board{0,3,7,1,3,1,0,0,0,1},5}

def state_309() -> G.State:
  G.State{G.Board{0,0,15,3,7,3,1,1,1,3},69}

def state_310() -> G.State:
  G.State{G.Board{1,7,0,3,7,15,7,1,1,3},3}

def state_311() -> G.State:
  G.State{G.Board{0,0,0,3,7,15,7,1,1,3},67}

def state_312() -> G.State:
  G.State{G.Board{1,7,0,3,7,3,1,1,1,3},7}

def state_313() -> G.State:
  G.State{G.Board{0,0,0,3,7,3,1,1,1,3},71}

def state_314() -> G.State:
  G.State{G.Board{7,1,0,1,3,3,3,3,0,1},8}

def state_315() -> G.State:
  G.State{G.Board{7,3,3,1,0,1,3,3,0,1},4}

def state_316() -> G.State:
  G.State{G.Board{7,1,0,0,0,1,3,3,0,1},12}

def state_317() -> G.State:
  G.State{G.Board{0,3,7,15,7,7,7,7,1,3},2}

def state_318() -> G.State:
  G.State{G.Board{0,3,1,3,7,7,7,7,1,3},10}

def state_319() -> G.State:
  G.State{G.Board{0,7,7,15,7,3,7,7,1,3},2}

def state_320() -> G.State:
  G.State{G.Board{0,7,7,3,1,3,7,7,1,3},6}

def state_321() -> G.State:
  G.State{G.Board{0,3,1,1,1,3,7,7,1,3},14}

def state_322() -> G.State:
  G.State{G.Board{7,1,0,3,3,3,3,1,0,1},4}

def state_323() -> G.State:
  G.State{G.Board{7,1,0,0,0,3,3,7,3,1},1}

def state_324() -> G.State:
  G.State{G.Board{7,1,0,0,0,3,3,1,0,1},5}

def state_325() -> G.State:
  G.State{G.Board{7,1,0,0,0,1,0,0,0,1},13}

def state_326() -> G.State:
  G.State{G.Board{0,3,1,7,7,7,7,15,7,3},2}

def state_327() -> G.State:
  G.State{G.Board{0,3,1,7,7,7,7,3,1,3},6}

def state_328() -> G.State:
  G.State{G.Board{0,3,1,1,1,7,7,15,7,3},3}

def state_329() -> G.State:
  G.State{G.Board{0,3,1,1,1,7,7,3,1,3},7}

def state_330() -> G.State:
  G.State{G.Board{0,3,1,1,1,3,1,1,1,3},15}

def state_331() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,1,1,3},79}

def state_332() -> G.State:
  G.State{G.Board{7,1,3,3,0,1,3,1,1,1},32}

def state_333() -> G.State:
  G.State{G.Board{15,0,1,15,15,3,7,3,3,3},8}

def state_334() -> G.State:
  G.State{G.Board{15,0,1,7,1,3,7,3,3,3},40}

def state_335() -> G.State:
  G.State{G.Board{15,3,7,7,1,3,1,0,3,3},36}

def state_336() -> G.State:
  G.State{G.Board{15,0,1,15,15,3,1,0,3,3},12}

def state_337() -> G.State:
  G.State{G.Board{15,0,1,7,1,3,1,0,3,3},44}

def state_338() -> G.State:
  G.State{G.Board{0,3,7,15,15,3,7,3,3,3},2}

def state_339() -> G.State:
  G.State{G.Board{0,3,7,7,1,3,7,3,3,3},34}

def state_340() -> G.State:
  G.State{G.Board{0,0,1,15,15,3,7,3,3,3},10}

def state_341() -> G.State:
  G.State{G.Board{0,0,1,7,1,3,7,3,3,3},42}

def state_342() -> G.State:
  G.State{G.Board{0,3,7,15,15,3,1,0,3,3},6}

def state_343() -> G.State:
  G.State{G.Board{0,3,7,7,1,3,1,0,3,3},38}

def state_344() -> G.State:
  G.State{G.Board{0,0,1,15,15,3,1,0,3,3},14}

def state_345() -> G.State:
  G.State{G.Board{0,0,1,7,1,3,1,0,3,3},46}

def state_346() -> G.State:
  G.State{G.Board{15,3,7,15,15,3,7,3,0,0},1}

def state_347() -> G.State:
  G.State{G.Board{15,3,7,7,1,3,7,3,0,0},33}

def state_348() -> G.State:
  G.State{G.Board{15,0,1,15,15,3,7,3,0,0},9}

def state_349() -> G.State:
  G.State{G.Board{15,0,1,7,1,3,7,3,0,0},41}

def state_350() -> G.State:
  G.State{G.Board{15,3,7,15,15,3,1,0,0,0},5}

def state_351() -> G.State:
  G.State{G.Board{15,3,7,7,1,3,1,0,0,0},37}

def state_352() -> G.State:
  G.State{G.Board{15,0,1,15,15,3,1,0,0,0},13}

def state_353() -> G.State:
  G.State{G.Board{15,0,1,7,1,3,1,0,0,0},45}

def state_354() -> G.State:
  G.State{G.Board{0,3,7,15,15,3,7,3,0,0},3}

def state_355() -> G.State:
  G.State{G.Board{0,3,7,7,1,3,7,3,0,0},35}

def state_356() -> G.State:
  G.State{G.Board{0,0,1,15,15,3,7,3,0,0},11}

def state_357() -> G.State:
  G.State{G.Board{0,0,1,7,1,3,7,3,0,0},43}

def state_358() -> G.State:
  G.State{G.Board{0,3,7,15,15,3,1,0,0,0},7}

def state_359() -> G.State:
  G.State{G.Board{0,3,7,7,1,3,1,0,0,0},39}

def state_360() -> G.State:
  G.State{G.Board{0,0,1,15,15,3,1,0,0,0},15}

def state_361() -> G.State:
  G.State{G.Board{0,0,1,7,1,3,1,0,0,0},47}

def state_362() -> G.State:
  G.State{G.Board{0,0,0,0,1,3,1,0,0,0},111}

def program_1() -> Q.TreeProof(target(),state_1(),1n):
  Q.assemble_tree(state_1(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,1,1,7},0,G.J{}},17n,target(),0n,(leaf_state_7(),(0n,({==},leaf_7())))))

def program_2() -> Q.TreeProof(target(),state_2(),1n):
  Q.assemble_tree(state_2(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,31,15},0,G.L{}},0n,target(),0n,(leaf_state_7(),(1n,({==},leaf_7())))),
    absent(0n))

def program_3() -> Q.TreeProof(target(),state_3(),2n):
  Q.assemble_tree(state_3(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,15},64,G.L{}},0n,target(),1n,(state_1(),(1n,({==},program_1())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,15},32,G.J{}},17n,target(),1n,(state_2(),(0n,({==},program_2())))))

def program_4() -> Q.TreeProof(target(),state_4(),1n):
  Q.assemble_tree(state_4(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,7,31,15},0,G.Z{}},13n,target(),0n,(leaf_state_7(),(1n,({==},leaf_7())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_5() -> Q.TreeProof(target(),state_5(),2n):
  Q.assemble_tree(state_5(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,15},64,G.Z{}},13n,target(),1n,(state_1(),(1n,({==},program_1())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,15},8,G.J{}},17n,target(),1n,(state_4(),(0n,({==},program_4())))))

def program_6() -> Q.TreeProof(target(),state_6(),2n):
  Q.assemble_tree(state_6(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,15},32,G.Z{}},13n,target(),1n,(state_2(),(0n,({==},program_2())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,15},8,G.L{}},0n,target(),1n,(state_4(),(0n,({==},program_4())))),
    absent(1n))

def program_7() -> Q.TreeProof(target(),state_7(),3n):
  Q.assemble_tree(state_7(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,15},96,G.Z{}},13n,target(),2n,(state_3(),(0n,({==},program_3())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,15},72,G.L{}},0n,target(),2n,(state_5(),(0n,({==},program_5())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,15},40,G.J{}},17n,target(),2n,(state_6(),(0n,({==},program_6())))))

def program_8() -> Q.TreeProof(target(),state_8(),1n):
  Q.assemble_tree(state_8(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,15,7},0,G.S{}},15n,target(),0n,(leaf_state_7(),(0n,({==},leaf_7())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_9() -> Q.TreeProof(target(),state_9(),2n):
  Q.assemble_tree(state_9(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,1,7},64,G.S{}},15n,target(),1n,(state_1(),(0n,({==},program_1())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,1,7},4,G.J{}},17n,target(),1n,(state_8(),(0n,({==},program_8())))))

def program_10() -> Q.TreeProof(target(),state_10(),2n):
  Q.assemble_tree(state_10(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,15},32,G.S{}},15n,target(),1n,(state_2(),(0n,({==},program_2())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,15},4,G.L{}},0n,target(),1n,(state_8(),(1n,({==},program_8())))),
    absent(1n))

def program_11() -> Q.TreeProof(target(),state_11(),3n):
  Q.assemble_tree(state_11(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,15},96,G.S{}},15n,target(),2n,(state_3(),(0n,({==},program_3())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,15},68,G.L{}},0n,target(),2n,(state_9(),(1n,({==},program_9())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,15},36,G.J{}},17n,target(),2n,(state_10(),(0n,({==},program_10())))))

def program_12() -> Q.TreeProof(target(),state_12(),2n):
  Q.assemble_tree(state_12(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,15},8,G.S{}},15n,target(),1n,(state_4(),(0n,({==},program_4())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,15},4,G.Z{}},13n,target(),1n,(state_8(),(1n,({==},program_8())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_13() -> Q.TreeProof(target(),state_13(),3n):
  Q.assemble_tree(state_13(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,15},72,G.S{}},15n,target(),2n,(state_5(),(0n,({==},program_5())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,15},68,G.Z{}},13n,target(),2n,(state_9(),(1n,({==},program_9())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,15},12,G.J{}},17n,target(),2n,(state_12(),(0n,({==},program_12())))))

def program_14() -> Q.TreeProof(target(),state_14(),3n):
  Q.assemble_tree(state_14(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},40,G.S{}},15n,target(),2n,(state_6(),(0n,({==},program_6())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},36,G.Z{}},13n,target(),2n,(state_10(),(0n,({==},program_10())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},12,G.L{}},0n,target(),2n,(state_12(),(0n,({==},program_12())))),
    absent(2n))

def program_15() -> Q.TreeProof(target(),state_15(),4n):
  Q.assemble_tree(state_15(),target(),3n,{==},
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},104,G.S{}},15n,target(),3n,(state_7(),(0n,({==},program_7())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},100,G.Z{}},13n,target(),3n,(state_11(),(0n,({==},program_11())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},76,G.L{}},0n,target(),3n,(state_13(),(0n,({==},program_13())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},44,G.J{}},17n,target(),3n,(state_14(),(0n,({==},program_14())))))

def program_16() -> Q.TreeProof(target(),state_16(),1n):
  Q.assemble_tree(state_16(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,7,31,0},0,G.I{}},19n,target(),0n,(leaf_state_7(),(1n,({==},leaf_7())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_17() -> Q.TreeProof(target(),state_17(),2n):
  Q.assemble_tree(state_17(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,3,3,0},64,G.I{}},19n,target(),1n,(state_1(),(1n,({==},program_1())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,3,3,0},2,G.J{}},17n,target(),1n,(state_16(),(0n,({==},program_16())))))

def program_18() -> Q.TreeProof(target(),state_18(),2n):
  Q.assemble_tree(state_18(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,31,0},32,G.I{}},19n,target(),1n,(state_2(),(0n,({==},program_2())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,31,0},2,G.L{}},0n,target(),1n,(state_16(),(0n,({==},program_16())))),
    absent(1n))

def program_19() -> Q.TreeProof(target(),state_19(),3n):
  Q.assemble_tree(state_19(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,0},96,G.I{}},19n,target(),2n,(state_3(),(0n,({==},program_3())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,0},66,G.L{}},0n,target(),2n,(state_17(),(0n,({==},program_17())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,0},34,G.J{}},17n,target(),2n,(state_18(),(0n,({==},program_18())))))

def program_20() -> Q.TreeProof(target(),state_20(),2n):
  Q.assemble_tree(state_20(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,7,31,0},8,G.I{}},19n,target(),1n,(state_4(),(0n,({==},program_4())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,7,31,0},2,G.Z{}},13n,target(),1n,(state_16(),(0n,({==},program_16())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_21() -> Q.TreeProof(target(),state_21(),3n):
  Q.assemble_tree(state_21(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,0},72,G.I{}},19n,target(),2n,(state_5(),(0n,({==},program_5())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,0},66,G.Z{}},13n,target(),2n,(state_17(),(0n,({==},program_17())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,0},10,G.J{}},17n,target(),2n,(state_20(),(0n,({==},program_20())))))

def program_22() -> Q.TreeProof(target(),state_22(),3n):
  Q.assemble_tree(state_22(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,0},40,G.I{}},19n,target(),2n,(state_6(),(0n,({==},program_6())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,0},34,G.Z{}},13n,target(),2n,(state_18(),(0n,({==},program_18())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,0},10,G.L{}},0n,target(),2n,(state_20(),(0n,({==},program_20())))),
    absent(2n))

def program_23() -> Q.TreeProof(target(),state_23(),4n):
  Q.assemble_tree(state_23(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},104,G.I{}},19n,target(),3n,(state_7(),(0n,({==},program_7())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},98,G.Z{}},13n,target(),3n,(state_19(),(0n,({==},program_19())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},74,G.L{}},0n,target(),3n,(state_21(),(0n,({==},program_21())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},42,G.J{}},17n,target(),3n,(state_22(),(0n,({==},program_22())))))

def program_24() -> Q.TreeProof(target(),state_24(),2n):
  Q.assemble_tree(state_24(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,7,31,0},4,G.I{}},19n,target(),1n,(state_8(),(1n,({==},program_8())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,7,31,0},2,G.S{}},15n,target(),1n,(state_16(),(0n,({==},program_16())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_25() -> Q.TreeProof(target(),state_25(),3n):
  Q.assemble_tree(state_25(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,3,3,0},68,G.I{}},19n,target(),2n,(state_9(),(1n,({==},program_9())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,3,3,0},66,G.S{}},15n,target(),2n,(state_17(),(0n,({==},program_17())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,3,3,0},6,G.J{}},17n,target(),2n,(state_24(),(0n,({==},program_24())))))

def program_26() -> Q.TreeProof(target(),state_26(),3n):
  Q.assemble_tree(state_26(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,0},36,G.I{}},19n,target(),2n,(state_10(),(0n,({==},program_10())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,0},34,G.S{}},15n,target(),2n,(state_18(),(0n,({==},program_18())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,0},6,G.L{}},0n,target(),2n,(state_24(),(0n,({==},program_24())))),
    absent(2n))

def program_27() -> Q.TreeProof(target(),state_27(),4n):
  Q.assemble_tree(state_27(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},100,G.I{}},19n,target(),3n,(state_11(),(0n,({==},program_11())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},98,G.S{}},15n,target(),3n,(state_19(),(0n,({==},program_19())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},70,G.L{}},0n,target(),3n,(state_25(),(0n,({==},program_25())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},38,G.J{}},17n,target(),3n,(state_26(),(0n,({==},program_26())))))

def program_28() -> Q.TreeProof(target(),state_28(),3n):
  Q.assemble_tree(state_28(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,0},12,G.I{}},19n,target(),2n,(state_12(),(0n,({==},program_12())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,0},10,G.S{}},15n,target(),2n,(state_20(),(0n,({==},program_20())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,0},6,G.Z{}},13n,target(),2n,(state_24(),(0n,({==},program_24())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_29() -> Q.TreeProof(target(),state_29(),4n):
  Q.assemble_tree(state_29(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},76,G.I{}},19n,target(),3n,(state_13(),(0n,({==},program_13())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},74,G.S{}},15n,target(),3n,(state_21(),(0n,({==},program_21())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},70,G.Z{}},13n,target(),3n,(state_25(),(0n,({==},program_25())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},14,G.J{}},17n,target(),3n,(state_28(),(0n,({==},program_28())))))

def program_30() -> Q.TreeProof(target(),state_30(),4n):
  Q.assemble_tree(state_30(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},44,G.I{}},19n,target(),3n,(state_14(),(0n,({==},program_14())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},42,G.S{}},15n,target(),3n,(state_22(),(0n,({==},program_22())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},38,G.Z{}},13n,target(),3n,(state_26(),(0n,({==},program_26())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},14,G.L{}},0n,target(),3n,(state_28(),(0n,({==},program_28())))),
    absent(3n))

def program_31() -> Q.TreeProof(target(),state_31(),5n):
  Q.assemble_tree(state_31(),target(),4n,{==},
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},108,G.I{}},19n,target(),4n,(state_15(),(0n,({==},program_15())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},106,G.S{}},15n,target(),4n,(state_23(),(0n,({==},program_23())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},102,G.Z{}},13n,target(),4n,(state_27(),(0n,({==},program_27())))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},78,G.L{}},0n,target(),4n,(state_29(),(0n,({==},program_29())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},46,G.J{}},17n,target(),4n,(state_30(),(0n,({==},program_30())))))

# Check this root response as soon as its child is available.
def opening_o() -> Q.EdgeProof(target(),Some{G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},110,G.O{}}},5n):
  Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},110,G.O{}},7n,target(),5n,(state_31(),(0n,({==},program_31()))))

def program_32() -> Q.TreeProof(target(),state_32(),1n):
  Q.assemble_tree(state_32(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,3,7,3,1,1,1},0,G.J{}},33n,target(),0n,(leaf_state_8(),(1n,({==},leaf_8())))))

def program_33() -> Q.TreeProof(target(),state_33(),1n):
  Q.assemble_tree(state_33(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,7,7,7,3,1,1,1},0,G.L{}},0n,target(),0n,(leaf_state_8(),(1n,({==},leaf_8())))),
    absent(0n))

def program_34() -> Q.TreeProof(target(),state_34(),2n):
  Q.assemble_tree(state_34(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,3,1,1,1},64,G.L{}},0n,target(),1n,(state_32(),(0n,({==},program_32())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,3,1,1,1},32,G.J{}},33n,target(),1n,(state_33(),(0n,({==},program_33())))))

def program_35() -> Q.TreeProof(target(),state_35(),1n):
  Q.assemble_tree(state_35(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,3,3,1,0,1,3,1,1,1},0,G.J{}},7n,target(),0n,(leaf_state_37(),(0n,({==},leaf_37())))))

def program_36() -> Q.TreeProof(target(),state_36(),1n):
  Q.assemble_tree(state_36(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,7,3,3},0,G.Z{}},1n,target(),0n,(leaf_state_37(),(0n,({==},leaf_37())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_37() -> Q.TreeProof(target(),state_37(),2n):
  Q.assemble_tree(state_37(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,1,1,1},64,G.Z{}},1n,target(),1n,(state_35(),(0n,({==},program_35())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,1,1,1},8,G.J{}},7n,target(),1n,(state_36(),(0n,({==},program_36())))))

def program_38() -> Q.TreeProof(target(),state_38(),1n):
  Q.assemble_tree(state_38(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,7,7,1,3,1,1,1},0,G.L{}},10n,target(),0n,(leaf_state_23(),(1n,({==},leaf_23())))),
    absent(0n))

def program_39() -> Q.TreeProof(target(),state_39(),1n):
  Q.assemble_tree(state_39(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,1,7,1,3,1,1,1},0,G.Z{}},12n,target(),0n,(leaf_state_23(),(1n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_40() -> Q.TreeProof(target(),state_40(),2n):
  Q.assemble_tree(state_40(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,7,1,3,1,1,1},32,G.Z{}},12n,target(),1n,(state_38(),(0n,({==},program_38())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,7,1,3,1,1,1},8,G.L{}},10n,target(),1n,(state_39(),(0n,({==},program_39())))),
    absent(1n))

def program_41() -> Q.TreeProof(target(),state_41(),3n):
  Q.assemble_tree(state_41(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},96,G.Z{}},14n,target(),2n,(state_34(),(0n,({==},program_34())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},72,G.L{}},10n,target(),2n,(state_37(),(0n,({==},program_37())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},40,G.J{}},13n,target(),2n,(state_40(),(0n,({==},program_40())))))

def program_42() -> Q.TreeProof(target(),state_42(),1n):
  Q.assemble_tree(state_42(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,15,15,15,1,0,3,3},0,G.S{}},16n,target(),0n,(leaf_state_8(),(2n,({==},leaf_8())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_43() -> Q.TreeProof(target(),state_43(),2n):
  Q.assemble_tree(state_43(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,1,7,15,1,0,3,3},64,G.S{}},16n,target(),1n,(state_32(),(1n,({==},program_32())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,1,7,15,1,0,3,3},4,G.J{}},33n,target(),1n,(state_42(),(0n,({==},program_42())))))

def program_44() -> Q.TreeProof(target(),state_44(),2n):
  Q.assemble_tree(state_44(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,15,15,15,1,0,3,3},32,G.S{}},16n,target(),1n,(state_33(),(1n,({==},program_33())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,15,15,15,1,0,3,3},4,G.L{}},0n,target(),1n,(state_42(),(0n,({==},program_42())))),
    absent(1n))

def program_45() -> Q.TreeProof(target(),state_45(),3n):
  Q.assemble_tree(state_45(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,7,15,1,0,3,3},96,G.S{}},16n,target(),2n,(state_34(),(1n,({==},program_34())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,7,15,1,0,3,3},68,G.L{}},0n,target(),2n,(state_43(),(0n,({==},program_43())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,7,15,1,0,3,3},36,G.J{}},33n,target(),2n,(state_44(),(0n,({==},program_44())))))

def program_46() -> Q.TreeProof(target(),state_46(),1n):
  Q.assemble_tree(state_46(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,7,15,3,7,15,7,0,3,3},0,G.J{}},37n,target(),0n,(leaf_state_13(),(1n,({==},leaf_13())))))

def program_47() -> Q.TreeProof(target(),state_47(),1n):
  Q.assemble_tree(state_47(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,3,3,1},0,G.Z{}},11n,target(),0n,(leaf_state_13(),(0n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_48() -> Q.TreeProof(target(),state_48(),2n):
  Q.assemble_tree(state_48(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,0,3,3},64,G.Z{}},11n,target(),1n,(state_46(),(0n,({==},program_46())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,0,3,3},8,G.J{}},37n,target(),1n,(state_47(),(1n,({==},program_47())))))

def program_49() -> Q.TreeProof(target(),state_49(),1n):
  Q.assemble_tree(state_49(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,1,0,3,3,1},0,G.S{}},15n,target(),0n,(leaf_state_13(),(0n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_50() -> Q.TreeProof(target(),state_50(),2n):
  Q.assemble_tree(state_50(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,7,15,3,7,3,1,0,3,3},64,G.S{}},15n,target(),1n,(state_46(),(0n,({==},program_46())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,7,15,3,7,3,1,0,3,3},4,G.J{}},37n,target(),1n,(state_49(),(1n,({==},program_49())))))

def program_51() -> Q.TreeProof(target(),state_51(),2n):
  Q.assemble_tree(state_51(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},8,G.S{}},15n,target(),1n,(state_47(),(0n,({==},program_47())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},4,G.Z{}},11n,target(),1n,(state_49(),(0n,({==},program_49())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_52() -> Q.TreeProof(target(),state_52(),3n):
  Q.assemble_tree(state_52(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,0,3,3},72,G.S{}},15n,target(),2n,(state_48(),(0n,({==},program_48())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,0,3,3},68,G.Z{}},11n,target(),2n,(state_50(),(0n,({==},program_50())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,0,3,3},12,G.J{}},37n,target(),2n,(state_51(),(1n,({==},program_51())))))

def program_53() -> Q.TreeProof(target(),state_53(),1n):
  Q.assemble_tree(state_53(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,1,0,3,3},0,G.S{}},16n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_54() -> Q.TreeProof(target(),state_54(),2n):
  Q.assemble_tree(state_54(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,3,1,0,3,3},32,G.S{}},16n,target(),1n,(state_38(),(1n,({==},program_38())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,3,1,0,3,3},4,G.L{}},10n,target(),1n,(state_53(),(0n,({==},program_53())))),
    absent(1n))

def program_55() -> Q.TreeProof(target(),state_55(),2n):
  Q.assemble_tree(state_55(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,3,15,3,1,0,3,3},8,G.S{}},16n,target(),1n,(state_39(),(1n,({==},program_39())))),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,3,15,3,1,0,3,3},4,G.Z{}},12n,target(),1n,(state_53(),(0n,({==},program_53())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_56() -> Q.TreeProof(target(),state_56(),3n):
  Q.assemble_tree(state_56(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,3,15,3,1,0,3,3},40,G.S{}},16n,target(),2n,(state_40(),(1n,({==},program_40())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,3,15,3,1,0,3,3},36,G.Z{}},12n,target(),2n,(state_54(),(0n,({==},program_54())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,3,15,3,1,0,3,3},12,G.L{}},10n,target(),2n,(state_55(),(0n,({==},program_55())))),
    absent(2n))

def program_57() -> Q.TreeProof(target(),state_57(),4n):
  Q.assemble_tree(state_57(),target(),3n,{==},
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},104,G.S{}},16n,target(),3n,(state_41(),(1n,({==},program_41())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},100,G.Z{}},14n,target(),3n,(state_45(),(0n,({==},program_45())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},76,G.L{}},2n,target(),3n,(state_52(),(0n,({==},program_52())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},44,G.J{}},13n,target(),3n,(state_56(),(0n,({==},program_56())))))

def program_58() -> Q.TreeProof(target(),state_58(),1n):
  Q.assemble_tree(state_58(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,3,3,1,1,0},0,G.J{}},27n,target(),0n,(leaf_state_5(),(1n,({==},leaf_5())))))

def program_59() -> Q.TreeProof(target(),state_59(),1n):
  Q.assemble_tree(state_59(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,15,15,15,3,2},0,G.L{}},0n,target(),0n,(leaf_state_20(),(1n,({==},leaf_20())))),
    absent(0n))

def program_60() -> Q.TreeProof(target(),state_60(),2n):
  Q.assemble_tree(state_60(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,3,3,2},64,G.L{}},0n,target(),1n,(state_58(),(1n,({==},program_58())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,3,3,2},32,G.J{}},25n,target(),1n,(state_59(),(0n,({==},program_59())))))

def program_61() -> Q.TreeProof(target(),state_61(),1n):
  Q.assemble_tree(state_61(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,7,7,7,7,3,3,2},0,G.J{}},32n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))))

def program_62() -> Q.TreeProof(target(),state_62(),1n):
  Q.assemble_tree(state_62(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,15,15,7,3,1,1,3,2},0,G.Z{}},5n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_63() -> Q.TreeProof(target(),state_63(),2n):
  Q.assemble_tree(state_63(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,7,7,3,1,1,3,2},64,G.Z{}},5n,target(),1n,(state_61(),(0n,({==},program_61())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,7,7,3,1,1,3,2},8,G.J{}},32n,target(),1n,(state_62(),(0n,({==},program_62())))))

def program_64() -> Q.TreeProof(target(),state_64(),1n):
  Q.assemble_tree(state_64(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,7,7,3,3,2},0,G.L{}},10n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))),
    absent(0n))

def program_65() -> Q.TreeProof(target(),state_65(),2n):
  Q.assemble_tree(state_65(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},32,G.Z{}},5n,target(),1n,(state_64(),(0n,({==},program_64())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},8,G.L{}},10n,target(),1n,(state_62(),(0n,({==},program_62())))),
    absent(1n))

def program_66() -> Q.TreeProof(target(),state_66(),3n):
  Q.assemble_tree(state_66(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,3,1,1,3,2},96,G.Z{}},5n,target(),2n,(state_60(),(0n,({==},program_60())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,3,1,1,3,2},72,G.L{}},10n,target(),2n,(state_63(),(0n,({==},program_63())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,3,1,1,3,2},40,G.J{}},32n,target(),2n,(state_65(),(0n,({==},program_65())))))

def program_67() -> Q.TreeProof(target(),state_67(),1n):
  Q.assemble_tree(state_67(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,7,7,3,3,2},0,G.J{}},10n,target(),0n,(leaf_state_22(),(1n,({==},leaf_22())))))

def program_68() -> Q.TreeProof(target(),state_68(),1n):
  Q.assemble_tree(state_68(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,15,15,3,2},0,G.O{}},0n,target(),0n,(leaf_state_24(),(1n,({==},leaf_24())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_69() -> Q.TreeProof(target(),state_69(),2n):
  Q.assemble_tree(state_69(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,7,7,3,3,2},64,G.O{}},2n,target(),1n,(state_67(),(0n,({==},program_67())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,7,7,3,3,2},1,G.J{}},25n,target(),1n,(state_68(),(0n,({==},program_68())))))

def program_70() -> Q.TreeProof(target(),state_70(),2n):
  Q.assemble_tree(state_70(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,15,3,2},32,G.O{}},3n,target(),1n,(state_59(),(0n,({==},program_59())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,15,3,2},1,G.L{}},2n,target(),1n,(state_68(),(0n,({==},program_68())))),
    absent(1n))

def program_71() -> Q.TreeProof(target(),state_71(),3n):
  Q.assemble_tree(state_71(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,3,3,2},96,G.O{}},3n,target(),2n,(state_60(),(0n,({==},program_60())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,3,3,2},65,G.L{}},2n,target(),2n,(state_69(),(0n,({==},program_69())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,3,3,2},33,G.J{}},25n,target(),2n,(state_70(),(0n,({==},program_70())))))

def program_72() -> Q.TreeProof(target(),state_72(),1n):
  Q.assemble_tree(state_72(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,15,15,15,7,3,1,1,3,2},0,G.Z{}},5n,target(),0n,(leaf_state_22(),(1n,({==},leaf_22())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_73() -> Q.TreeProof(target(),state_73(),2n):
  Q.assemble_tree(state_73(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},64,G.Z{}},5n,target(),1n,(state_67(),(0n,({==},program_67())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},8,G.J{}},10n,target(),1n,(state_72(),(0n,({==},program_72())))))

def program_74() -> Q.TreeProof(target(),state_74(),1n):
  Q.assemble_tree(state_74(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,1,1,3,1,1,7,1,0},0,G.Z{}},4n,target(),0n,(leaf_state_25(),(0n,({==},leaf_25())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_75() -> Q.TreeProof(target(),state_75(),1n):
  Q.assemble_tree(state_75(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,15,15,7,15,3,2},0,G.O{}},0n,target(),0n,(leaf_state_25(),(1n,({==},leaf_25())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_76() -> Q.TreeProof(target(),state_76(),2n):
  Q.assemble_tree(state_76(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,3,15,3,2},8,G.O{}},0n,target(),1n,(state_74(),(1n,({==},program_74())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,3,15,3,2},1,G.Z{}},4n,target(),1n,(state_75(),(0n,({==},program_75())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_77() -> Q.TreeProof(target(),state_77(),3n):
  Q.assemble_tree(state_77(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,1,3,2},72,G.O{}},2n,target(),2n,(state_73(),(0n,({==},program_73())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,1,3,2},65,G.Z{}},5n,target(),2n,(state_69(),(0n,({==},program_69())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,1,3,2},9,G.J{}},16n,target(),2n,(state_76(),(0n,({==},program_76())))))

def program_78() -> Q.TreeProof(target(),state_78(),1n):
  Q.assemble_tree(state_78(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,7,7,3,2},0,G.L{}},10n,target(),0n,(leaf_state_35(),(1n,({==},leaf_35())))),
    absent(0n))

def program_79() -> Q.TreeProof(target(),state_79(),1n):
  Q.assemble_tree(state_79(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,3,1,1,1,3,3,1,0},0,G.Z{}},2n,target(),0n,(leaf_state_35(),(0n,({==},leaf_35())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_80() -> Q.TreeProof(target(),state_80(),2n):
  Q.assemble_tree(state_80(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,7,7,3,2},32,G.Z{}},2n,target(),1n,(state_78(),(0n,({==},program_78())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,7,7,3,2},8,G.L{}},10n,target(),1n,(state_79(),(1n,({==},program_79())))),
    absent(1n))

def program_81() -> Q.TreeProof(target(),state_81(),1n):
  Q.assemble_tree(state_81(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,7,7,3,3,2},0,G.L{}},10n,target(),0n,(leaf_state_33(),(1n,({==},leaf_33())))),
    absent(0n))

def program_82() -> Q.TreeProof(target(),state_82(),1n):
  Q.assemble_tree(state_82(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,15,15,15,3,3,2},0,G.O{}},0n,target(),0n,(leaf_state_27(),(1n,({==},leaf_27())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_83() -> Q.TreeProof(target(),state_83(),2n):
  Q.assemble_tree(state_83(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,3,3,2},32,G.O{}},3n,target(),1n,(state_81(),(0n,({==},program_81())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,3,3,2},1,G.L{}},24n,target(),1n,(state_82(),(0n,({==},program_82())))),
    absent(1n))

def program_84() -> Q.TreeProof(target(),state_84(),1n):
  Q.assemble_tree(state_84(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,3,1,1,1,7,1,1,0},0,G.Z{}},2n,target(),0n,(leaf_state_28(),(0n,({==},leaf_28())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_85() -> Q.TreeProof(target(),state_85(),1n):
  Q.assemble_tree(state_85(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,15,3,3,2},0,G.O{}},0n,target(),0n,(leaf_state_28(),(1n,({==},leaf_28())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_86() -> Q.TreeProof(target(),state_86(),2n):
  Q.assemble_tree(state_86(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,15,3,3,2},8,G.O{}},0n,target(),1n,(state_84(),(1n,({==},program_84())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,15,3,3,2},1,G.Z{}},2n,target(),1n,(state_85(),(0n,({==},program_85())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_87() -> Q.TreeProof(target(),state_87(),3n):
  Q.assemble_tree(state_87(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,1,1,3,2},40,G.O{}},6n,target(),2n,(state_80(),(0n,({==},program_80())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,1,1,3,2},33,G.Z{}},5n,target(),2n,(state_83(),(0n,({==},program_83())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,1,1,3,2},9,G.L{}},16n,target(),2n,(state_86(),(0n,({==},program_86())))),
    absent(2n))

def program_88() -> Q.TreeProof(target(),state_88(),4n):
  Q.assemble_tree(state_88(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},104,G.O{}},3n,target(),3n,(state_66(),(0n,({==},program_66())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},97,G.Z{}},5n,target(),3n,(state_71(),(0n,({==},program_71())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},73,G.L{}},2n,target(),3n,(state_77(),(0n,({==},program_77())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},41,G.J{}},2n,target(),3n,(state_87(),(0n,({==},program_87())))))

def program_89() -> Q.TreeProof(target(),state_89(),1n):
  Q.assemble_tree(state_89(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,7,1,3,1},0,G.J{}},10n,target(),0n,(leaf_state_11(),(1n,({==},leaf_11())))))

def program_90() -> Q.TreeProof(target(),state_90(),1n):
  Q.assemble_tree(state_90(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,0,0,7,7,1,3,1},0,G.L{}},2n,target(),0n,(leaf_state_11(),(1n,({==},leaf_11())))),
    absent(0n))

def program_91() -> Q.TreeProof(target(),state_91(),2n):
  Q.assemble_tree(state_91(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,7,1,3,1},64,G.L{}},2n,target(),1n,(state_89(),(0n,({==},program_89())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,7,1,3,1},32,G.J{}},10n,target(),1n,(state_90(),(0n,({==},program_90())))))

def program_92() -> Q.TreeProof(target(),state_92(),1n):
  Q.assemble_tree(state_92(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,15,3,3,7,15,15,3,1,0},0,G.S{}},18n,target(),0n,(leaf_state_11(),(2n,({==},leaf_11())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_93() -> Q.TreeProof(target(),state_93(),2n):
  Q.assemble_tree(state_93(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,15,3,1,0},64,G.S{}},18n,target(),1n,(state_89(),(1n,({==},program_89())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,15,3,1,0},4,G.J{}},10n,target(),1n,(state_92(),(0n,({==},program_92())))))

def program_94() -> Q.TreeProof(target(),state_94(),2n):
  Q.assemble_tree(state_94(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,15,1,1,1,15,15,3,1,0},32,G.S{}},18n,target(),1n,(state_90(),(1n,({==},program_90())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,15,1,1,1,15,15,3,1,0},4,G.L{}},2n,target(),1n,(state_92(),(0n,({==},program_92())))),
    absent(1n))

def program_95() -> Q.TreeProof(target(),state_95(),3n):
  Q.assemble_tree(state_95(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,3,1,0},96,G.S{}},18n,target(),2n,(state_91(),(1n,({==},program_91())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,3,1,0},68,G.L{}},2n,target(),2n,(state_93(),(0n,({==},program_93())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,3,1,0},36,G.J{}},10n,target(),2n,(state_94(),(0n,({==},program_94())))))

def program_96() -> Q.TreeProof(target(),state_96(),1n):
  Q.assemble_tree(state_96(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,3,3,7,3,1},0,G.J{}},4n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))))

def program_97() -> Q.TreeProof(target(),state_97(),1n):
  Q.assemble_tree(state_97(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,3,3,7,3,1},0,G.O{}},3n,target(),0n,(leaf_state_9(),(0n,({==},leaf_9())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_98() -> Q.TreeProof(target(),state_98(),2n):
  Q.assemble_tree(state_98(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,7,3,1},64,G.O{}},3n,target(),1n,(state_96(),(0n,({==},program_96())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,7,3,1},1,G.J{}},2n,target(),1n,(state_97(),(0n,({==},program_97())))))

def program_99() -> Q.TreeProof(target(),state_99(),1n):
  Q.assemble_tree(state_99(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,7,3,3,3,1},0,G.L{}},0n,target(),0n,(leaf_state_6(),(1n,({==},leaf_6())))),
    absent(0n))

def program_100() -> Q.TreeProof(target(),state_100(),1n):
  Q.assemble_tree(state_100(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,3,3,1},0,G.O{}},0n,target(),0n,(leaf_state_17(),(1n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_101() -> Q.TreeProof(target(),state_101(),2n):
  Q.assemble_tree(state_101(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,3,3,1},32,G.O{}},3n,target(),1n,(state_99(),(0n,({==},program_99())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,3,3,1},1,G.L{}},2n,target(),1n,(state_100(),(0n,({==},program_100())))),
    absent(1n))

def program_102() -> Q.TreeProof(target(),state_102(),3n):
  Q.assemble_tree(state_102(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,1,1,3,1},96,G.O{}},5n,target(),2n,(state_91(),(0n,({==},program_91())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,1,1,3,1},65,G.L{}},5n,target(),2n,(state_98(),(0n,({==},program_98())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,1,1,3,1},33,G.J{}},5n,target(),2n,(state_101(),(0n,({==},program_101())))))

def program_103() -> Q.TreeProof(target(),state_103(),1n):
  Q.assemble_tree(state_103(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,31,15,15,15,1,0},0,G.S{}},18n,target(),0n,(leaf_state_2(),(1n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_104() -> Q.TreeProof(target(),state_104(),2n):
  Q.assemble_tree(state_104(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,15,1,0},64,G.S{}},18n,target(),1n,(state_96(),(1n,({==},program_96())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,15,1,0},4,G.J{}},4n,target(),1n,(state_103(),(0n,({==},program_103())))))

def program_105() -> Q.TreeProof(target(),state_105(),1n):
  Q.assemble_tree(state_105(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,7,7,15,1,0},0,G.S{}},18n,target(),0n,(leaf_state_9(),(1n,({==},leaf_9())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_106() -> Q.TreeProof(target(),state_106(),2n):
  Q.assemble_tree(state_106(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,15,1,0},4,G.O{}},3n,target(),1n,(state_105(),(0n,({==},program_105())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,15,1,0},1,G.S{}},18n,target(),1n,(state_97(),(1n,({==},program_97())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_107() -> Q.TreeProof(target(),state_107(),3n):
  Q.assemble_tree(state_107(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,15,1,0},68,G.O{}},3n,target(),2n,(state_104(),(0n,({==},program_104())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,15,1,0},65,G.S{}},18n,target(),2n,(state_98(),(1n,({==},program_98())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,15,1,0},5,G.J{}},2n,target(),2n,(state_106(),(0n,({==},program_106())))))

def program_108() -> Q.TreeProof(target(),state_108(),1n):
  Q.assemble_tree(state_108(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,7,1,0},0,G.S{}},18n,target(),0n,(leaf_state_6(),(2n,({==},leaf_6())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_109() -> Q.TreeProof(target(),state_109(),2n):
  Q.assemble_tree(state_109(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,15,7,7,1,0},32,G.S{}},18n,target(),1n,(state_99(),(1n,({==},program_99())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,15,7,7,1,0},4,G.L{}},0n,target(),1n,(state_108(),(0n,({==},program_108())))),
    absent(1n))

def program_110() -> Q.TreeProof(target(),state_110(),1n):
  Q.assemble_tree(state_110(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,7,3,3,7,15,7,7,1,0},0,G.S{}},18n,target(),0n,(leaf_state_17(),(2n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_111() -> Q.TreeProof(target(),state_111(),2n):
  Q.assemble_tree(state_111(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,7,1,0},4,G.O{}},0n,target(),1n,(state_110(),(0n,({==},program_110())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,7,1,0},1,G.S{}},18n,target(),1n,(state_100(),(1n,({==},program_100())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_112() -> Q.TreeProof(target(),state_112(),3n):
  Q.assemble_tree(state_112(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,7,7,1,0},36,G.O{}},3n,target(),2n,(state_109(),(0n,({==},program_109())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,7,7,1,0},33,G.S{}},18n,target(),2n,(state_101(),(1n,({==},program_101())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,7,7,1,0},5,G.L{}},2n,target(),2n,(state_111(),(0n,({==},program_111())))),
    absent(2n))

def program_113() -> Q.TreeProof(target(),state_113(),4n):
  Q.assemble_tree(state_113(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},100,G.O{}},5n,target(),3n,(state_95(),(0n,({==},program_95())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},97,G.S{}},18n,target(),3n,(state_102(),(1n,({==},program_102())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},69,G.L{}},5n,target(),3n,(state_107(),(0n,({==},program_107())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},37,G.J{}},5n,target(),3n,(state_112(),(0n,({==},program_112())))))

def program_114() -> Q.TreeProof(target(),state_114(),1n):
  Q.assemble_tree(state_114(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,0,3,15,7},0,G.J{}},36n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))))

def program_115() -> Q.TreeProof(target(),state_115(),1n):
  Q.assemble_tree(state_115(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,15,7},0,G.Z{}},14n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_116() -> Q.TreeProof(target(),state_116(),2n):
  Q.assemble_tree(state_116(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,15,7},64,G.Z{}},14n,target(),1n,(state_114(),(0n,({==},program_114())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,15,7},8,G.J{}},36n,target(),1n,(state_115(),(0n,({==},program_115())))))

def program_117() -> Q.TreeProof(target(),state_117(),1n):
  Q.assemble_tree(state_117(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,7,7,3,1},0,G.S{}},18n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_118() -> Q.TreeProof(target(),state_118(),2n):
  Q.assemble_tree(state_118(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,0,3,3,1},64,G.S{}},18n,target(),1n,(state_114(),(0n,({==},program_114())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,0,3,3,1},4,G.J{}},36n,target(),1n,(state_117(),(0n,({==},program_117())))))

def program_119() -> Q.TreeProof(target(),state_119(),2n):
  Q.assemble_tree(state_119(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},8,G.S{}},18n,target(),1n,(state_115(),(0n,({==},program_115())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},4,G.Z{}},14n,target(),1n,(state_117(),(0n,({==},program_117())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_120() -> Q.TreeProof(target(),state_120(),3n):
  Q.assemble_tree(state_120(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},72,G.S{}},18n,target(),2n,(state_116(),(0n,({==},program_116())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},68,G.Z{}},14n,target(),2n,(state_118(),(0n,({==},program_118())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},12,G.J{}},36n,target(),2n,(state_119(),(0n,({==},program_119())))))

def program_121() -> Q.TreeProof(target(),state_121(),1n):
  Q.assemble_tree(state_121(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,3,7,3,3},0,G.J{}},0n,target(),0n,(leaf_state_14(),(1n,({==},leaf_14())))))

def program_122() -> Q.TreeProof(target(),state_122(),1n):
  Q.assemble_tree(state_122(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,1,1,3,3,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_14(),(1n,({==},leaf_14())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_123() -> Q.TreeProof(target(),state_123(),2n):
  Q.assemble_tree(state_123(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,1,3,3},64,G.Z{}},16n,target(),1n,(state_121(),(0n,({==},program_121())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,1,3,3},8,G.J{}},0n,target(),1n,(state_122(),(0n,({==},program_122())))))

def program_124() -> Q.TreeProof(target(),state_124(),1n):
  Q.assemble_tree(state_124(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,1,3,7,3,3},0,G.O{}},0n,target(),0n,(leaf_state_18(),(1n,({==},leaf_18())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_125() -> Q.TreeProof(target(),state_125(),2n):
  Q.assemble_tree(state_125(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},64,G.O{}},3n,target(),1n,(state_121(),(0n,({==},program_121())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},1,G.J{}},2n,target(),1n,(state_124(),(0n,({==},program_124())))))

def program_126() -> Q.TreeProof(target(),state_126(),1n):
  Q.assemble_tree(state_126(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,3,1,1,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_18(),(1n,({==},leaf_18())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_127() -> Q.TreeProof(target(),state_127(),2n):
  Q.assemble_tree(state_127(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,1,0,1,3,3},8,G.O{}},0n,target(),1n,(state_126(),(0n,({==},program_126())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,1,0,1,3,3},1,G.Z{}},16n,target(),1n,(state_124(),(0n,({==},program_124())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_128() -> Q.TreeProof(target(),state_128(),3n):
  Q.assemble_tree(state_128(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},72,G.O{}},3n,target(),2n,(state_123(),(0n,({==},program_123())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},65,G.Z{}},16n,target(),2n,(state_125(),(0n,({==},program_125())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},9,G.J{}},2n,target(),2n,(state_127(),(0n,({==},program_127())))))

def program_129() -> Q.TreeProof(target(),state_129(),1n):
  Q.assemble_tree(state_129(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,15,7,7,1,0,1},0,G.S{}},17n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_130() -> Q.TreeProof(target(),state_130(),2n):
  Q.assemble_tree(state_130(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,3,3,1,0,1},64,G.S{}},17n,target(),1n,(state_96(),(0n,({==},program_96())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,3,3,1,0,1},4,G.J{}},4n,target(),1n,(state_129(),(0n,({==},program_129())))))

def program_131() -> Q.TreeProof(target(),state_131(),1n):
  Q.assemble_tree(state_131(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,7,7,3,3,1,0,1},0,G.S{}},17n,target(),0n,(leaf_state_9(),(0n,({==},leaf_9())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_132() -> Q.TreeProof(target(),state_132(),2n):
  Q.assemble_tree(state_132(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,3,3,1,0,1},4,G.O{}},3n,target(),1n,(state_131(),(0n,({==},program_131())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,3,3,1,0,1},1,G.S{}},17n,target(),1n,(state_97(),(0n,({==},program_97())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_133() -> Q.TreeProof(target(),state_133(),3n):
  Q.assemble_tree(state_133(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,1,0,1},68,G.O{}},3n,target(),2n,(state_130(),(0n,({==},program_130())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,1,0,1},65,G.S{}},17n,target(),2n,(state_98(),(0n,({==},program_98())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,1,0,1},5,G.J{}},2n,target(),2n,(state_132(),(0n,({==},program_132())))))

def program_134() -> Q.TreeProof(target(),state_134(),1n):
  Q.assemble_tree(state_134(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,15,7,3,1,1,1},0,G.Z{}},6n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_135() -> Q.TreeProof(target(),state_135(),1n):
  Q.assemble_tree(state_135(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,7,7,3,1},0,G.S{}},14n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_136() -> Q.TreeProof(target(),state_136(),2n):
  Q.assemble_tree(state_136(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,3,1,1,1},8,G.S{}},14n,target(),1n,(state_134(),(0n,({==},program_134())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,3,1,1,1},4,G.Z{}},6n,target(),1n,(state_135(),(0n,({==},program_135())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_137() -> Q.TreeProof(target(),state_137(),1n):
  Q.assemble_tree(state_137(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,1,3,3,3,1,1,1},0,G.Z{}},6n,target(),0n,(leaf_state_12(),(0n,({==},leaf_12())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_138() -> Q.TreeProof(target(),state_138(),1n):
  Q.assemble_tree(state_138(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,7,7,3,1},0,G.O{}},1n,target(),0n,(leaf_state_12(),(0n,({==},leaf_12())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_139() -> Q.TreeProof(target(),state_139(),2n):
  Q.assemble_tree(state_139(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,3,1,1,1},8,G.O{}},1n,target(),1n,(state_137(),(0n,({==},program_137())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,3,1,1,1},1,G.Z{}},6n,target(),1n,(state_138(),(0n,({==},program_138())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_140() -> Q.TreeProof(target(),state_140(),2n):
  Q.assemble_tree(state_140(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},4,G.O{}},3n,target(),1n,(state_135(),(0n,({==},program_135())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},1,G.S{}},3n,target(),1n,(state_138(),(0n,({==},program_138())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_141() -> Q.TreeProof(target(),state_141(),3n):
  Q.assemble_tree(state_141(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},12,G.O{}},3n,target(),2n,(state_136(),(0n,({==},program_136())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},9,G.S{}},3n,target(),2n,(state_139(),(0n,({==},program_139())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},5,G.Z{}},6n,target(),2n,(state_140(),(0n,({==},program_140())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_142() -> Q.TreeProof(target(),state_142(),4n):
  Q.assemble_tree(state_142(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},76,G.O{}},7n,target(),3n,(state_120(),(0n,({==},program_120())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},73,G.S{}},7n,target(),3n,(state_128(),(0n,({==},program_128())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},69,G.Z{}},5n,target(),3n,(state_133(),(0n,({==},program_133())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},13,G.J{}},6n,target(),3n,(state_141(),(0n,({==},program_141())))))

def program_143() -> Q.TreeProof(target(),state_143(),1n):
  Q.assemble_tree(state_143(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,3,7,3,3},0,G.L{}},0n,target(),0n,(leaf_state_3(),(1n,({==},leaf_3())))),
    absent(0n))

def program_144() -> Q.TreeProof(target(),state_144(),1n):
  Q.assemble_tree(state_144(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,1,3,3,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_3(),(1n,({==},leaf_3())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_145() -> Q.TreeProof(target(),state_145(),2n):
  Q.assemble_tree(state_145(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,0,1,3,3},32,G.Z{}},16n,target(),1n,(state_143(),(0n,({==},program_143())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,0,1,3,3},8,G.L{}},0n,target(),1n,(state_144(),(0n,({==},program_144())))),
    absent(1n))

def program_146() -> Q.TreeProof(target(),state_146(),1n):
  Q.assemble_tree(state_146(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,3,7,3,3},0,G.S{}},0n,target(),0n,(leaf_state_10(),(1n,({==},leaf_10())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_147() -> Q.TreeProof(target(),state_147(),2n):
  Q.assemble_tree(state_147(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},32,G.S{}},3n,target(),1n,(state_143(),(0n,({==},program_143())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},4,G.L{}},2n,target(),1n,(state_146(),(0n,({==},program_146())))),
    absent(1n))

def program_148() -> Q.TreeProof(target(),state_148(),1n):
  Q.assemble_tree(state_148(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,3,3,1,3,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_10(),(1n,({==},leaf_10())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_149() -> Q.TreeProof(target(),state_149(),2n):
  Q.assemble_tree(state_149(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,3,3},8,G.S{}},0n,target(),1n,(state_148(),(0n,({==},program_148())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,3,3},4,G.Z{}},16n,target(),1n,(state_146(),(0n,({==},program_146())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_150() -> Q.TreeProof(target(),state_150(),3n):
  Q.assemble_tree(state_150(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},40,G.S{}},3n,target(),2n,(state_145(),(0n,({==},program_145())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},36,G.Z{}},16n,target(),2n,(state_147(),(0n,({==},program_147())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},12,G.L{}},2n,target(),2n,(state_149(),(0n,({==},program_149())))),
    absent(2n))

def program_151() -> Q.TreeProof(target(),state_151(),1n):
  Q.assemble_tree(state_151(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,7,3,1,0,0},0,G.Z{}},7n,target(),0n,(leaf_state_6(),(1n,({==},leaf_6())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_152() -> Q.TreeProof(target(),state_152(),2n):
  Q.assemble_tree(state_152(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,7,3,1,0,0},32,G.Z{}},7n,target(),1n,(state_99(),(0n,({==},program_99())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,7,3,1,0,0},8,G.L{}},0n,target(),1n,(state_151(),(0n,({==},program_151())))),
    absent(1n))

def program_153() -> Q.TreeProof(target(),state_153(),1n):
  Q.assemble_tree(state_153(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,1,1,3,7,3,1,0,0},0,G.Z{}},7n,target(),0n,(leaf_state_17(),(1n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_154() -> Q.TreeProof(target(),state_154(),2n):
  Q.assemble_tree(state_154(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,1,0,0},8,G.O{}},0n,target(),1n,(state_153(),(0n,({==},program_153())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,1,0,0},1,G.Z{}},7n,target(),1n,(state_100(),(0n,({==},program_100())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_155() -> Q.TreeProof(target(),state_155(),3n):
  Q.assemble_tree(state_155(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,1,0,0},40,G.O{}},3n,target(),2n,(state_152(),(0n,({==},program_152())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,1,0,0},33,G.Z{}},7n,target(),2n,(state_101(),(0n,({==},program_101())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,1,0,0},9,G.L{}},2n,target(),2n,(state_154(),(0n,({==},program_154())))),
    absent(2n))

def program_156() -> Q.TreeProof(target(),state_156(),1n):
  Q.assemble_tree(state_156(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,0,3,3,1},0,G.S{}},15n,target(),0n,(leaf_state_6(),(1n,({==},leaf_6())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_157() -> Q.TreeProof(target(),state_157(),2n):
  Q.assemble_tree(state_157(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,3,3,1},32,G.S{}},15n,target(),1n,(state_99(),(0n,({==},program_99())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,3,3,1},4,G.L{}},0n,target(),1n,(state_156(),(0n,({==},program_156())))),
    absent(1n))

def program_158() -> Q.TreeProof(target(),state_158(),1n):
  Q.assemble_tree(state_158(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,1,1,3,1,0,3,3,1},0,G.S{}},15n,target(),0n,(leaf_state_17(),(1n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_159() -> Q.TreeProof(target(),state_159(),2n):
  Q.assemble_tree(state_159(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},4,G.O{}},0n,target(),1n,(state_158(),(0n,({==},program_158())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},1,G.S{}},15n,target(),1n,(state_100(),(0n,({==},program_100())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_160() -> Q.TreeProof(target(),state_160(),3n):
  Q.assemble_tree(state_160(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},36,G.O{}},3n,target(),2n,(state_157(),(0n,({==},program_157())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},33,G.S{}},15n,target(),2n,(state_101(),(0n,({==},program_101())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},5,G.L{}},2n,target(),2n,(state_159(),(0n,({==},program_159())))),
    absent(2n))

def program_161() -> Q.TreeProof(target(),state_161(),3n):
  Q.assemble_tree(state_161(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,0,0},12,G.O{}},8n,target(),2n,(state_149(),(0n,({==},program_149())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,0,0},9,G.S{}},15n,target(),2n,(state_154(),(0n,({==},program_154())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,0,0},5,G.Z{}},7n,target(),2n,(state_159(),(0n,({==},program_159())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_162() -> Q.TreeProof(target(),state_162(),4n):
  Q.assemble_tree(state_162(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},44,G.O{}},8n,target(),3n,(state_150(),(0n,({==},program_150())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},41,G.S{}},15n,target(),3n,(state_155(),(0n,({==},program_155())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},37,G.Z{}},7n,target(),3n,(state_160(),(0n,({==},program_160())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},13,G.L{}},2n,target(),3n,(state_161(),(0n,({==},program_161())))),
    absent(3n))

def program_163() -> Q.TreeProof(target(),state_163(),5n):
  Q.assemble_tree(state_163(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},108,G.O{}},8n,target(),4n,(state_57(),(0n,({==},program_57())))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},105,G.S{}},7n,target(),4n,(state_88(),(0n,({==},program_88())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},101,G.Z{}},6n,target(),4n,(state_113(),(0n,({==},program_113())))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},77,G.L{}},7n,target(),4n,(state_142(),(1n,({==},program_142())))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},45,G.J{}},7n,target(),4n,(state_162(),(1n,({==},program_162())))))

def program_164() -> Q.TreeProof(target(),state_164(),1n):
  Q.assemble_tree(state_164(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,7,15,15,3,3,2},0,G.J{}},31n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))))

def program_165() -> Q.TreeProof(target(),state_165(),1n):
  Q.assemble_tree(state_165(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,7,15,1,1,3,2},0,G.L{}},16n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))),
    absent(0n))

def program_166() -> Q.TreeProof(target(),state_166(),2n):
  Q.assemble_tree(state_166(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,7,15,1,1,3,2},64,G.L{}},16n,target(),1n,(state_164(),(0n,({==},program_164())))),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,7,15,1,1,3,2},32,G.J{}},31n,target(),1n,(state_165(),(0n,({==},program_165())))))

def program_167() -> Q.TreeProof(target(),state_167(),1n):
  Q.assemble_tree(state_167(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,15,3,3,2},0,G.Z{}},14n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_168() -> Q.TreeProof(target(),state_168(),2n):
  Q.assemble_tree(state_168(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,15,3,3,2},64,G.Z{}},14n,target(),1n,(state_164(),(0n,({==},program_164())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,15,3,3,2},8,G.J{}},31n,target(),1n,(state_167(),(0n,({==},program_167())))))

def program_169() -> Q.TreeProof(target(),state_169(),2n):
  Q.assemble_tree(state_169(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,1,1,3,2},32,G.Z{}},14n,target(),1n,(state_165(),(0n,({==},program_165())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,1,1,3,2},8,G.L{}},16n,target(),1n,(state_167(),(0n,({==},program_167())))),
    absent(1n))

def program_170() -> Q.TreeProof(target(),state_170(),3n):
  Q.assemble_tree(state_170(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,1,3,2},96,G.Z{}},14n,target(),2n,(state_166(),(0n,({==},program_166())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,1,3,2},72,G.L{}},16n,target(),2n,(state_168(),(0n,({==},program_168())))),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,1,3,2},40,G.J{}},31n,target(),2n,(state_169(),(0n,({==},program_169())))))

def program_171() -> Q.TreeProof(target(),state_171(),1n):
  Q.assemble_tree(state_171(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,15,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_172() -> Q.TreeProof(target(),state_172(),2n):
  Q.assemble_tree(state_172(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,15,3,3,2},64,G.I{}},10n,target(),1n,(state_164(),(0n,({==},program_164())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,15,3,3,2},2,G.J{}},31n,target(),1n,(state_171(),(0n,({==},program_171())))))

def program_173() -> Q.TreeProof(target(),state_173(),2n):
  Q.assemble_tree(state_173(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,1,1,3,2},32,G.I{}},10n,target(),1n,(state_165(),(0n,({==},program_165())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,1,1,3,2},2,G.L{}},16n,target(),1n,(state_171(),(0n,({==},program_171())))),
    absent(1n))

def program_174() -> Q.TreeProof(target(),state_174(),3n):
  Q.assemble_tree(state_174(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,1,1,3,2},96,G.I{}},10n,target(),2n,(state_166(),(0n,({==},program_166())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,1,1,3,2},66,G.L{}},16n,target(),2n,(state_172(),(0n,({==},program_172())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,1,1,3,2},34,G.J{}},31n,target(),2n,(state_173(),(0n,({==},program_173())))))

def program_175() -> Q.TreeProof(target(),state_175(),2n):
  Q.assemble_tree(state_175(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,15,3,3,2},8,G.I{}},10n,target(),1n,(state_167(),(0n,({==},program_167())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,15,3,3,2},2,G.Z{}},14n,target(),1n,(state_171(),(0n,({==},program_171())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_176() -> Q.TreeProof(target(),state_176(),3n):
  Q.assemble_tree(state_176(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,15,3,3,2},72,G.I{}},10n,target(),2n,(state_168(),(0n,({==},program_168())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,15,3,3,2},66,G.Z{}},14n,target(),2n,(state_172(),(0n,({==},program_172())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,15,3,3,2},10,G.J{}},31n,target(),2n,(state_175(),(0n,({==},program_175())))))

def program_177() -> Q.TreeProof(target(),state_177(),3n):
  Q.assemble_tree(state_177(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,1,3,2},40,G.I{}},10n,target(),2n,(state_169(),(0n,({==},program_169())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,1,3,2},34,G.Z{}},14n,target(),2n,(state_173(),(0n,({==},program_173())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,1,3,2},10,G.L{}},16n,target(),2n,(state_175(),(0n,({==},program_175())))),
    absent(2n))

def program_178() -> Q.TreeProof(target(),state_178(),4n):
  Q.assemble_tree(state_178(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},104,G.I{}},10n,target(),3n,(state_170(),(0n,({==},program_170())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},98,G.Z{}},14n,target(),3n,(state_174(),(0n,({==},program_174())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},74,G.L{}},16n,target(),3n,(state_176(),(0n,({==},program_176())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},42,G.J{}},31n,target(),3n,(state_177(),(0n,({==},program_177())))))

def program_179() -> Q.TreeProof(target(),state_179(),1n):
  Q.assemble_tree(state_179(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,7,7,15,1,7,7,3,3,2},0,G.J{}},34n,target(),0n,(leaf_state_21(),(1n,({==},leaf_21())))))

def program_180() -> Q.TreeProof(target(),state_180(),1n):
  Q.assemble_tree(state_180(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,15,15,15,7,3,3,2},0,G.L{}},31n,target(),0n,(leaf_state_21(),(1n,({==},leaf_21())))),
    absent(0n))

def program_181() -> Q.TreeProof(target(),state_181(),2n):
  Q.assemble_tree(state_181(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,15,1,7,7,3,3,2},64,G.L{}},31n,target(),1n,(state_179(),(0n,({==},program_179())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,15,1,7,7,3,3,2},32,G.J{}},34n,target(),1n,(state_180(),(0n,({==},program_180())))))

def program_182() -> Q.TreeProof(target(),state_182(),1n):
  Q.assemble_tree(state_182(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,2,2,3,3,3,1,1,0},0,G.J{}},7n,target(),0n,(leaf_state_16(),(1n,({==},leaf_16())))))

def program_183() -> Q.TreeProof(target(),state_183(),1n):
  Q.assemble_tree(state_183(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,0,0,3,3,3,3,3,3},0,G.I{}},0n,target(),0n,(leaf_state_15(),(1n,({==},leaf_15())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_184() -> Q.TreeProof(target(),state_184(),2n):
  Q.assemble_tree(state_184(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,0,0,3,3,3,1,1,0},64,G.I{}},0n,target(),1n,(state_182(),(0n,({==},program_182())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,0,0,3,3,3,1,1,0},2,G.J{}},27n,target(),1n,(state_183(),(0n,({==},program_183())))))

def program_185() -> Q.TreeProof(target(),state_185(),1n):
  Q.assemble_tree(state_185(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,7,7,0,15,15,7,3,3,2},0,G.I{}},13n,target(),0n,(leaf_state_21(),(1n,({==},leaf_21())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_186() -> Q.TreeProof(target(),state_186(),2n):
  Q.assemble_tree(state_186(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,15,15,7,3,3,2},32,G.I{}},13n,target(),1n,(state_180(),(0n,({==},program_180())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,15,15,7,3,3,2},2,G.L{}},31n,target(),1n,(state_185(),(0n,({==},program_185())))),
    absent(1n))

def program_187() -> Q.TreeProof(target(),state_187(),3n):
  Q.assemble_tree(state_187(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,1,7,7,3,3,2},96,G.I{}},13n,target(),2n,(state_181(),(0n,({==},program_181())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,1,7,7,3,3,2},66,G.L{}},2n,target(),2n,(state_184(),(1n,({==},program_184())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,1,7,7,3,3,2},34,G.J{}},34n,target(),2n,(state_186(),(0n,({==},program_186())))))

def program_188() -> Q.TreeProof(target(),state_188(),1n):
  Q.assemble_tree(state_188(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,7,3,15,1,7,7,3,3,2},0,G.J{}},34n,target(),0n,(leaf_state_26(),(1n,({==},leaf_26())))))

def program_189() -> Q.TreeProof(target(),state_189(),1n):
  Q.assemble_tree(state_189(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,15,15,15,7,3,3,2},0,G.O{}},0n,target(),0n,(leaf_state_26(),(1n,({==},leaf_26())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_190() -> Q.TreeProof(target(),state_190(),2n):
  Q.assemble_tree(state_190(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,15,1,7,7,3,3,2},64,G.O{}},0n,target(),1n,(state_188(),(0n,({==},program_188())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,15,1,7,7,3,3,2},1,G.J{}},34n,target(),1n,(state_189(),(0n,({==},program_189())))))

def program_191() -> Q.TreeProof(target(),state_191(),1n):
  Q.assemble_tree(state_191(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,0,7,7,7,3,1,1,0},0,G.O{}},1n,target(),0n,(leaf_state_21(),(0n,({==},leaf_21())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_192() -> Q.TreeProof(target(),state_192(),2n):
  Q.assemble_tree(state_192(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,15,15,7,3,3,2},32,G.O{}},0n,target(),1n,(state_180(),(0n,({==},program_180())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,15,15,7,3,3,2},1,G.L{}},20n,target(),1n,(state_191(),(1n,({==},program_191())))),
    absent(1n))

def program_193() -> Q.TreeProof(target(),state_193(),3n):
  Q.assemble_tree(state_193(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,1,7,7,3,3,2},96,G.O{}},0n,target(),2n,(state_181(),(0n,({==},program_181())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,1,7,7,3,3,2},65,G.L{}},0n,target(),2n,(state_190(),(0n,({==},program_190())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,1,7,7,3,3,2},33,G.J{}},34n,target(),2n,(state_192(),(0n,({==},program_192())))))

def program_194() -> Q.TreeProof(target(),state_194(),1n):
  Q.assemble_tree(state_194(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,7,7,3,3,2},0,G.J{}},34n,target(),0n,(leaf_state_40(),(1n,({==},leaf_40())))))

def program_195() -> Q.TreeProof(target(),state_195(),1n):
  Q.assemble_tree(state_195(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,15,15,7,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_40(),(1n,({==},leaf_40())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_196() -> Q.TreeProof(target(),state_196(),2n):
  Q.assemble_tree(state_196(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,7,7,3,3,2},64,G.I{}},10n,target(),1n,(state_194(),(0n,({==},program_194())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,7,7,3,3,2},2,G.J{}},34n,target(),1n,(state_195(),(0n,({==},program_195())))))

def program_197() -> Q.TreeProof(target(),state_197(),1n):
  Q.assemble_tree(state_197(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,15,15,7,3,3,2},0,G.O{}},1n,target(),0n,(leaf_state_40(),(1n,({==},leaf_40())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_198() -> Q.TreeProof(target(),state_198(),2n):
  Q.assemble_tree(state_198(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,7,7,3,3,2},64,G.O{}},1n,target(),1n,(state_194(),(0n,({==},program_194())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,7,7,3,3,2},1,G.J{}},34n,target(),1n,(state_197(),(0n,({==},program_197())))))

def program_199() -> Q.TreeProof(target(),state_199(),2n):
  Q.assemble_tree(state_199(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,15,15,7,3,3,2},2,G.O{}},1n,target(),1n,(state_195(),(0n,({==},program_195())))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,15,15,7,3,3,2},1,G.I{}},10n,target(),1n,(state_197(),(0n,({==},program_197())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_200() -> Q.TreeProof(target(),state_200(),3n):
  Q.assemble_tree(state_200(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,7,7,3,3,2},66,G.O{}},1n,target(),2n,(state_196(),(0n,({==},program_196())))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,7,7,3,3,2},65,G.I{}},10n,target(),2n,(state_198(),(0n,({==},program_198())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,7,7,3,3,2},3,G.J{}},34n,target(),2n,(state_199(),(0n,({==},program_199())))))

def program_201() -> Q.TreeProof(target(),state_201(),3n):
  Q.assemble_tree(state_201(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,15,15,7,3,3,2},34,G.O{}},0n,target(),2n,(state_186(),(0n,({==},program_186())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,15,15,7,3,3,2},33,G.I{}},13n,target(),2n,(state_192(),(0n,({==},program_192())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,15,15,7,3,3,2},3,G.L{}},1n,target(),2n,(state_199(),(0n,({==},program_199())))),
    absent(2n))

def program_202() -> Q.TreeProof(target(),state_202(),4n):
  Q.assemble_tree(state_202(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},98,G.O{}},0n,target(),3n,(state_187(),(0n,({==},program_187())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},97,G.I{}},13n,target(),3n,(state_193(),(0n,({==},program_193())))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},67,G.L{}},1n,target(),3n,(state_200(),(0n,({==},program_200())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},35,G.J{}},34n,target(),3n,(state_201(),(0n,({==},program_201())))))

def program_203() -> Q.TreeProof(target(),state_203(),1n):
  Q.assemble_tree(state_203(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,7,15,7,7,3,2},0,G.J{}},11n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))))

def program_204() -> Q.TreeProof(target(),state_204(),1n):
  Q.assemble_tree(state_204(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,15,3,1,3,7,7,3,2},0,G.Z{}},14n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_205() -> Q.TreeProof(target(),state_205(),2n):
  Q.assemble_tree(state_205(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,7,7,3,2},64,G.Z{}},14n,target(),1n,(state_203(),(0n,({==},program_203())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,7,7,3,2},8,G.J{}},11n,target(),1n,(state_204(),(0n,({==},program_204())))))

def program_206() -> Q.TreeProof(target(),state_206(),1n):
  Q.assemble_tree(state_206(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,3,7,15,7,7,3,2},0,G.I{}},10n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_207() -> Q.TreeProof(target(),state_207(),2n):
  Q.assemble_tree(state_207(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,7,7,3,2},64,G.I{}},10n,target(),1n,(state_203(),(0n,({==},program_203())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,7,7,3,2},2,G.J{}},11n,target(),1n,(state_206(),(0n,({==},program_206())))))

def program_208() -> Q.TreeProof(target(),state_208(),2n):
  Q.assemble_tree(state_208(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,3,1,3,7,7,3,2},8,G.I{}},10n,target(),1n,(state_204(),(0n,({==},program_204())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,3,1,3,7,7,3,2},2,G.Z{}},14n,target(),1n,(state_206(),(0n,({==},program_206())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_209() -> Q.TreeProof(target(),state_209(),3n):
  Q.assemble_tree(state_209(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,7,7,3,2},72,G.I{}},10n,target(),2n,(state_205(),(0n,({==},program_205())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,7,7,3,2},66,G.Z{}},14n,target(),2n,(state_207(),(0n,({==},program_207())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,7,7,3,2},10,G.J{}},11n,target(),2n,(state_208(),(0n,({==},program_208())))))

def program_210() -> Q.TreeProof(target(),state_210(),1n):
  Q.assemble_tree(state_210(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,3,15,3,2},0,G.Z{}},14n,target(),0n,(leaf_state_38(),(1n,({==},leaf_38())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_211() -> Q.TreeProof(target(),state_211(),1n):
  Q.assemble_tree(state_211(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,7,15,3,15,3,2},0,G.O{}},1n,target(),0n,(leaf_state_38(),(1n,({==},leaf_38())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_212() -> Q.TreeProof(target(),state_212(),2n):
  Q.assemble_tree(state_212(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,3,15,3,2},8,G.O{}},1n,target(),1n,(state_210(),(0n,({==},program_210())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,3,15,3,2},1,G.Z{}},14n,target(),1n,(state_211(),(0n,({==},program_211())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_213() -> Q.TreeProof(target(),state_213(),3n):
  Q.assemble_tree(state_213(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,1,1,3,2},72,G.O{}},6n,target(),2n,(state_205(),(0n,({==},program_205())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,1,1,3,2},65,G.Z{}},5n,target(),2n,(state_198(),(0n,({==},program_198())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,1,1,3,2},9,G.J{}},16n,target(),2n,(state_212(),(0n,({==},program_212())))))

def program_214() -> Q.TreeProof(target(),state_214(),1n):
  Q.assemble_tree(state_214(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,3,15,3,2},0,G.I{}},10n,target(),0n,(leaf_state_38(),(1n,({==},leaf_38())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_215() -> Q.TreeProof(target(),state_215(),2n):
  Q.assemble_tree(state_215(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,3,15,3,2},8,G.I{}},10n,target(),1n,(state_210(),(0n,({==},program_210())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,3,15,3,2},2,G.Z{}},14n,target(),1n,(state_214(),(0n,({==},program_214())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_216() -> Q.TreeProof(target(),state_216(),2n):
  Q.assemble_tree(state_216(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,3,15,3,2},2,G.O{}},1n,target(),1n,(state_214(),(0n,({==},program_214())))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,3,15,3,2},1,G.I{}},10n,target(),1n,(state_211(),(0n,({==},program_211())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_217() -> Q.TreeProof(target(),state_217(),3n):
  Q.assemble_tree(state_217(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,3,2},10,G.O{}},1n,target(),2n,(state_215(),(0n,({==},program_215())))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,3,2},9,G.I{}},10n,target(),2n,(state_212(),(0n,({==},program_212())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,3,2},3,G.Z{}},14n,target(),2n,(state_216(),(0n,({==},program_216())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_218() -> Q.TreeProof(target(),state_218(),4n):
  Q.assemble_tree(state_218(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},74,G.O{}},6n,target(),3n,(state_209(),(0n,({==},program_209())))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},73,G.I{}},10n,target(),3n,(state_213(),(0n,({==},program_213())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},67,G.Z{}},5n,target(),3n,(state_200(),(0n,({==},program_200())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},11,G.J{}},16n,target(),3n,(state_217(),(0n,({==},program_217())))))

def program_219() -> Q.TreeProof(target(),state_219(),1n):
  Q.assemble_tree(state_219(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,7,15,7,7,3,2},0,G.L{}},12n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))),
    absent(0n))

def program_220() -> Q.TreeProof(target(),state_220(),2n):
  Q.assemble_tree(state_220(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,7,7,3,2},32,G.Z{}},14n,target(),1n,(state_219(),(0n,({==},program_219())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,7,7,3,2},8,G.L{}},12n,target(),1n,(state_204(),(0n,({==},program_204())))),
    absent(1n))

def program_221() -> Q.TreeProof(target(),state_221(),2n):
  Q.assemble_tree(state_221(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,7,15,7,7,3,2},32,G.I{}},10n,target(),1n,(state_219(),(0n,({==},program_219())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,7,15,7,7,3,2},2,G.L{}},12n,target(),1n,(state_206(),(0n,({==},program_206())))),
    absent(1n))

def program_222() -> Q.TreeProof(target(),state_222(),3n):
  Q.assemble_tree(state_222(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,3,2},40,G.I{}},10n,target(),2n,(state_220(),(0n,({==},program_220())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,3,2},34,G.Z{}},14n,target(),2n,(state_221(),(0n,({==},program_221())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,3,2},10,G.L{}},12n,target(),2n,(state_208(),(0n,({==},program_208())))),
    absent(2n))

def program_223() -> Q.TreeProof(target(),state_223(),1n):
  Q.assemble_tree(state_223(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,7,7,3,3,2},0,G.L{}},33n,target(),0n,(leaf_state_33(),(1n,({==},leaf_33())))),
    absent(0n))

def program_224() -> Q.TreeProof(target(),state_224(),1n):
  Q.assemble_tree(state_224(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,1,1,3,3,3,1,1,0},0,G.O{}},2n,target(),0n,(leaf_state_36(),(0n,({==},leaf_36())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_225() -> Q.TreeProof(target(),state_225(),2n):
  Q.assemble_tree(state_225(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,7,7,3,3,2},32,G.O{}},2n,target(),1n,(state_223(),(0n,({==},program_223())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,7,7,3,3,2},1,G.L{}},2n,target(),1n,(state_224(),(1n,({==},program_224())))),
    absent(1n))

def program_226() -> Q.TreeProof(target(),state_226(),2n):
  Q.assemble_tree(state_226(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,3,3,7,3,1,1,3,2},8,G.O{}},2n,target(),1n,(state_62(),(0n,({==},program_62())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,3,3,7,3,1,1,3,2},1,G.Z{}},5n,target(),1n,(state_224(),(1n,({==},program_224())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_227() -> Q.TreeProof(target(),state_227(),3n):
  Q.assemble_tree(state_227(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,1,1,3,2},40,G.O{}},6n,target(),2n,(state_220(),(0n,({==},program_220())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,1,1,3,2},33,G.Z{}},5n,target(),2n,(state_225(),(0n,({==},program_225())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,1,1,3,2},9,G.L{}},2n,target(),2n,(state_226(),(0n,({==},program_226())))),
    absent(2n))

def program_228() -> Q.TreeProof(target(),state_228(),1n):
  Q.assemble_tree(state_228(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,7,7,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_33(),(1n,({==},leaf_33())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_229() -> Q.TreeProof(target(),state_229(),2n):
  Q.assemble_tree(state_229(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,7,7,3,3,2},32,G.I{}},10n,target(),1n,(state_223(),(0n,({==},program_223())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,7,7,3,3,2},2,G.L{}},33n,target(),1n,(state_228(),(0n,({==},program_228())))),
    absent(1n))

def program_230() -> Q.TreeProof(target(),state_230(),1n):
  Q.assemble_tree(state_230(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,15,7,7,7,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_231() -> Q.TreeProof(target(),state_231(),2n):
  Q.assemble_tree(state_231(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,7,7,3,3,2},2,G.O{}},2n,target(),1n,(state_230(),(0n,({==},program_230())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,7,7,3,3,2},1,G.I{}},10n,target(),1n,(state_224(),(1n,({==},program_224())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_232() -> Q.TreeProof(target(),state_232(),3n):
  Q.assemble_tree(state_232(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,3,2},34,G.O{}},2n,target(),2n,(state_229(),(0n,({==},program_229())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,3,2},33,G.I{}},10n,target(),2n,(state_225(),(0n,({==},program_225())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,3,2},3,G.L{}},2n,target(),2n,(state_231(),(0n,({==},program_231())))),
    absent(2n))

def program_233() -> Q.TreeProof(target(),state_233(),2n):
  Q.assemble_tree(state_233(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,15,7,3,1,1,3,2},8,G.I{}},10n,target(),1n,(state_62(),(0n,({==},program_62())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,15,7,3,1,1,3,2},2,G.Z{}},5n,target(),1n,(state_230(),(0n,({==},program_230())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_234() -> Q.TreeProof(target(),state_234(),3n):
  Q.assemble_tree(state_234(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,3,1,1,3,2},10,G.O{}},2n,target(),2n,(state_233(),(0n,({==},program_233())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,3,1,1,3,2},9,G.I{}},10n,target(),2n,(state_226(),(0n,({==},program_226())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,3,1,1,3,2},3,G.Z{}},5n,target(),2n,(state_231(),(0n,({==},program_231())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_235() -> Q.TreeProof(target(),state_235(),4n):
  Q.assemble_tree(state_235(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},42,G.O{}},6n,target(),3n,(state_222(),(0n,({==},program_222())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},41,G.I{}},10n,target(),3n,(state_227(),(0n,({==},program_227())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},35,G.Z{}},5n,target(),3n,(state_232(),(0n,({==},program_232())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},11,G.L{}},2n,target(),3n,(state_234(),(0n,({==},program_234())))),
    absent(3n))

def program_236() -> Q.TreeProof(target(),state_236(),5n):
  Q.assemble_tree(state_236(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},106,G.O{}},2n,target(),4n,(state_178(),(0n,({==},program_178())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},105,G.I{}},0n,target(),4n,(state_88(),(0n,({==},program_88())))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},99,G.Z{}},5n,target(),4n,(state_202(),(0n,({==},program_202())))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},75,G.L{}},1n,target(),4n,(state_218(),(0n,({==},program_218())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},43,G.J{}},1n,target(),4n,(state_235(),(0n,({==},program_235())))))

def program_237() -> Q.TreeProof(target(),state_237(),1n):
  Q.assemble_tree(state_237(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,15,7,1},0,G.J{}},32n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))))

def program_238() -> Q.TreeProof(target(),state_238(),1n):
  Q.assemble_tree(state_238(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,15,0,0},0,G.L{}},18n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))),
    absent(0n))

def program_239() -> Q.TreeProof(target(),state_239(),2n):
  Q.assemble_tree(state_239(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,15,0,0},64,G.L{}},18n,target(),1n,(state_237(),(0n,({==},program_237())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,15,0,0},32,G.J{}},32n,target(),1n,(state_238(),(0n,({==},program_238())))))

def program_240() -> Q.TreeProof(target(),state_240(),1n):
  Q.assemble_tree(state_240(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,0,7,3,0},0,G.S{}},15n,target(),0n,(leaf_state_19(),(0n,({==},leaf_19())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_241() -> Q.TreeProof(target(),state_241(),2n):
  Q.assemble_tree(state_241(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,7,1},64,G.S{}},15n,target(),1n,(state_237(),(0n,({==},program_237())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,7,1},4,G.J{}},32n,target(),1n,(state_240(),(1n,({==},program_240())))))

def program_242() -> Q.TreeProof(target(),state_242(),2n):
  Q.assemble_tree(state_242(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,15,0,0},32,G.S{}},15n,target(),1n,(state_238(),(0n,({==},program_238())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,15,0,0},4,G.L{}},18n,target(),1n,(state_240(),(1n,({==},program_240())))),
    absent(1n))

def program_243() -> Q.TreeProof(target(),state_243(),3n):
  Q.assemble_tree(state_243(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,0,0},96,G.S{}},15n,target(),2n,(state_239(),(0n,({==},program_239())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,0,0},68,G.L{}},18n,target(),2n,(state_241(),(0n,({==},program_241())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,0,0},36,G.J{}},32n,target(),2n,(state_242(),(0n,({==},program_242())))))

def program_244() -> Q.TreeProof(target(),state_244(),1n):
  Q.assemble_tree(state_244(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,15,7,1},0,G.O{}},0n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_245() -> Q.TreeProof(target(),state_245(),2n):
  Q.assemble_tree(state_245(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,7,1},64,G.O{}},0n,target(),1n,(state_237(),(0n,({==},program_237())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,7,1},1,G.J{}},32n,target(),1n,(state_244(),(0n,({==},program_244())))))

def program_246() -> Q.TreeProof(target(),state_246(),2n):
  Q.assemble_tree(state_246(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,15,0,0},32,G.O{}},0n,target(),1n,(state_238(),(0n,({==},program_238())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,15,0,0},1,G.L{}},18n,target(),1n,(state_244(),(0n,({==},program_244())))),
    absent(1n))

def program_247() -> Q.TreeProof(target(),state_247(),3n):
  Q.assemble_tree(state_247(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,0,0},96,G.O{}},0n,target(),2n,(state_239(),(0n,({==},program_239())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,0,0},65,G.L{}},18n,target(),2n,(state_245(),(0n,({==},program_245())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,0,0},33,G.J{}},32n,target(),2n,(state_246(),(0n,({==},program_246())))))

def program_248() -> Q.TreeProof(target(),state_248(),2n):
  Q.assemble_tree(state_248(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,7,1},4,G.O{}},0n,target(),1n,(state_240(),(1n,({==},program_240())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,7,1},1,G.S{}},15n,target(),1n,(state_244(),(0n,({==},program_244())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_249() -> Q.TreeProof(target(),state_249(),3n):
  Q.assemble_tree(state_249(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,7,1},68,G.O{}},0n,target(),2n,(state_241(),(0n,({==},program_241())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,7,1},65,G.S{}},15n,target(),2n,(state_245(),(0n,({==},program_245())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,7,1},5,G.J{}},32n,target(),2n,(state_248(),(0n,({==},program_248())))))

def program_250() -> Q.TreeProof(target(),state_250(),3n):
  Q.assemble_tree(state_250(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,0,0},36,G.O{}},0n,target(),2n,(state_242(),(0n,({==},program_242())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,0,0},33,G.S{}},15n,target(),2n,(state_246(),(0n,({==},program_246())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,0,0},5,G.L{}},18n,target(),2n,(state_248(),(0n,({==},program_248())))),
    absent(2n))

def program_251() -> Q.TreeProof(target(),state_251(),4n):
  Q.assemble_tree(state_251(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},100,G.O{}},0n,target(),3n,(state_243(),(0n,({==},program_243())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},97,G.S{}},15n,target(),3n,(state_247(),(0n,({==},program_247())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},69,G.L{}},18n,target(),3n,(state_249(),(0n,({==},program_249())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},37,G.J{}},32n,target(),3n,(state_250(),(0n,({==},program_250())))))

def program_252() -> Q.TreeProof(target(),state_252(),1n):
  Q.assemble_tree(state_252(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,0,7,1},0,G.I{}},17n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_253() -> Q.TreeProof(target(),state_253(),2n):
  Q.assemble_tree(state_253(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,0,7,1},64,G.I{}},17n,target(),1n,(state_237(),(0n,({==},program_237())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,0,7,1},2,G.J{}},32n,target(),1n,(state_252(),(0n,({==},program_252())))))

def program_254() -> Q.TreeProof(target(),state_254(),2n):
  Q.assemble_tree(state_254(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,7,1},2,G.O{}},0n,target(),1n,(state_252(),(0n,({==},program_252())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,7,1},1,G.I{}},17n,target(),1n,(state_244(),(0n,({==},program_244())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_255() -> Q.TreeProof(target(),state_255(),3n):
  Q.assemble_tree(state_255(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,7,1},66,G.O{}},0n,target(),2n,(state_253(),(0n,({==},program_253())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,7,1},65,G.I{}},17n,target(),2n,(state_245(),(0n,({==},program_245())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,7,1},3,G.J{}},32n,target(),2n,(state_254(),(0n,({==},program_254())))))

def program_256() -> Q.TreeProof(target(),state_256(),2n):
  Q.assemble_tree(state_256(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,0,0,0},32,G.I{}},17n,target(),1n,(state_238(),(0n,({==},program_238())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,0,0,0},2,G.L{}},18n,target(),1n,(state_252(),(0n,({==},program_252())))),
    absent(1n))

def program_257() -> Q.TreeProof(target(),state_257(),3n):
  Q.assemble_tree(state_257(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,0,0},34,G.O{}},0n,target(),2n,(state_256(),(0n,({==},program_256())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,0,0},33,G.I{}},17n,target(),2n,(state_246(),(0n,({==},program_246())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,0,0},3,G.L{}},18n,target(),2n,(state_254(),(0n,({==},program_254())))),
    absent(2n))

def program_258() -> Q.TreeProof(target(),state_258(),4n):
  Q.assemble_tree(state_258(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},98,G.O{}},7n,target(),3n,(state_19(),(0n,({==},program_19())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},97,G.I{}},17n,target(),3n,(state_247(),(0n,({==},program_247())))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},67,G.L{}},18n,target(),3n,(state_255(),(0n,({==},program_255())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},35,G.J{}},32n,target(),3n,(state_257(),(0n,({==},program_257())))))

def program_259() -> Q.TreeProof(target(),state_259(),2n):
  Q.assemble_tree(state_259(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,7,1},4,G.I{}},17n,target(),1n,(state_240(),(1n,({==},program_240())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,7,1},2,G.S{}},15n,target(),1n,(state_252(),(0n,({==},program_252())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_260() -> Q.TreeProof(target(),state_260(),3n):
  Q.assemble_tree(state_260(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,0,7,1},68,G.I{}},17n,target(),2n,(state_241(),(0n,({==},program_241())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,0,7,1},66,G.S{}},15n,target(),2n,(state_253(),(0n,({==},program_253())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,0,7,1},6,G.J{}},32n,target(),2n,(state_259(),(0n,({==},program_259())))))

def program_261() -> Q.TreeProof(target(),state_261(),3n):
  Q.assemble_tree(state_261(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,7,1},6,G.O{}},0n,target(),2n,(state_259(),(0n,({==},program_259())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,7,1},5,G.I{}},17n,target(),2n,(state_248(),(0n,({==},program_248())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,7,1},3,G.S{}},15n,target(),2n,(state_254(),(0n,({==},program_254())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_262() -> Q.TreeProof(target(),state_262(),4n):
  Q.assemble_tree(state_262(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},70,G.O{}},0n,target(),3n,(state_260(),(0n,({==},program_260())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},69,G.I{}},17n,target(),3n,(state_249(),(0n,({==},program_249())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},67,G.S{}},15n,target(),3n,(state_255(),(0n,({==},program_255())))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},7,G.J{}},32n,target(),3n,(state_261(),(0n,({==},program_261())))))

def program_263() -> Q.TreeProof(target(),state_263(),1n):
  Q.assemble_tree(state_263(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,7,7,3,3,1,1,0,0,0},0,G.L{}},17n,target(),0n,(leaf_state_29(),(0n,({==},leaf_29())))),
    absent(0n))

def program_264() -> Q.TreeProof(target(),state_264(),1n):
  Q.assemble_tree(state_264(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,1,7,1,0},0,G.S{}},0n,target(),0n,(leaf_state_29(),(0n,({==},leaf_29())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_265() -> Q.TreeProof(target(),state_265(),2n):
  Q.assemble_tree(state_265(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,1,0,0,0},32,G.S{}},0n,target(),1n,(state_263(),(0n,({==},program_263())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,1,0,0,0},4,G.L{}},17n,target(),1n,(state_264(),(0n,({==},program_264())))),
    absent(1n))

def program_266() -> Q.TreeProof(target(),state_266(),1n):
  Q.assemble_tree(state_266(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,3,0,15},0,G.L{}},37n,target(),0n,(leaf_state_4(),(2n,({==},leaf_4())))),
    absent(0n))

def program_267() -> Q.TreeProof(target(),state_267(),1n):
  Q.assemble_tree(state_267(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,7,7,0},0,G.I{}},19n,target(),0n,(leaf_state_4(),(2n,({==},leaf_4())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_268() -> Q.TreeProof(target(),state_268(),2n):
  Q.assemble_tree(state_268(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,3,0,0},32,G.I{}},19n,target(),1n,(state_266(),(0n,({==},program_266())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,3,0,0},2,G.L{}},37n,target(),1n,(state_267(),(0n,({==},program_267())))),
    absent(1n))

def program_269() -> Q.TreeProof(target(),state_269(),3n):
  Q.assemble_tree(state_269(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,0,0},36,G.I{}},6n,target(),2n,(state_265(),(1n,({==},program_265())))),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,0,0},34,G.S{}},16n,target(),2n,(state_268(),(0n,({==},program_268())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,0,0},6,G.L{}},18n,target(),2n,(state_259(),(0n,({==},program_259())))),
    absent(2n))

def program_270() -> Q.TreeProof(target(),state_270(),1n):
  Q.assemble_tree(state_270(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,7,7,15},0,G.O{}},0n,target(),0n,(leaf_state_4(),(2n,({==},leaf_4())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_271() -> Q.TreeProof(target(),state_271(),2n):
  Q.assemble_tree(state_271(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,15},32,G.O{}},0n,target(),1n,(state_266(),(0n,({==},program_266())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,15},1,G.L{}},37n,target(),1n,(state_270(),(0n,({==},program_270())))),
    absent(1n))

def program_272() -> Q.TreeProof(target(),state_272(),2n):
  Q.assemble_tree(state_272(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,7,7,0},2,G.O{}},0n,target(),1n,(state_267(),(0n,({==},program_267())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,7,7,0},1,G.I{}},19n,target(),1n,(state_270(),(0n,({==},program_270())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_273() -> Q.TreeProof(target(),state_273(),3n):
  Q.assemble_tree(state_273(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,0},34,G.O{}},0n,target(),2n,(state_268(),(0n,({==},program_268())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,0},33,G.I{}},19n,target(),2n,(state_271(),(0n,({==},program_271())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,0},3,G.L{}},37n,target(),2n,(state_272(),(0n,({==},program_272())))),
    absent(2n))

def program_274() -> Q.TreeProof(target(),state_274(),4n):
  Q.assemble_tree(state_274(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},38,G.O{}},0n,target(),3n,(state_269(),(0n,({==},program_269())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},37,G.I{}},17n,target(),3n,(state_250(),(0n,({==},program_250())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},35,G.S{}},16n,target(),3n,(state_273(),(0n,({==},program_273())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},7,G.L{}},18n,target(),3n,(state_261(),(0n,({==},program_261())))),
    absent(3n))

def program_275() -> Q.TreeProof(target(),state_275(),5n):
  Q.assemble_tree(state_275(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},102,G.O{}},7n,target(),4n,(state_27(),(0n,({==},program_27())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},101,G.I{}},17n,target(),4n,(state_251(),(0n,({==},program_251())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},99,G.S{}},15n,target(),4n,(state_258(),(0n,({==},program_258())))),
    absent(4n),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},71,G.L{}},18n,target(),4n,(state_262(),(0n,({==},program_262())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},39,G.J{}},32n,target(),4n,(state_274(),(0n,({==},program_274())))))

def program_276() -> Q.TreeProof(target(),state_276(),1n):
  Q.assemble_tree(state_276(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,15,15,31,15},0,G.I{}},0n,target(),0n,(leaf_state_1(),(1n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_277() -> Q.TreeProof(target(),state_277(),2n):
  Q.assemble_tree(state_277(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,31,15},64,G.I{}},0n,target(),1n,(state_114(),(1n,({==},program_114())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,31,15},2,G.J{}},36n,target(),1n,(state_276(),(0n,({==},program_276())))))

def program_278() -> Q.TreeProof(target(),state_278(),2n):
  Q.assemble_tree(state_278(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,31,15},8,G.I{}},0n,target(),1n,(state_115(),(1n,({==},program_115())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,31,15},2,G.Z{}},14n,target(),1n,(state_276(),(0n,({==},program_276())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_279() -> Q.TreeProof(target(),state_279(),3n):
  Q.assemble_tree(state_279(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},72,G.I{}},0n,target(),2n,(state_116(),(1n,({==},program_116())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},66,G.Z{}},14n,target(),2n,(state_277(),(0n,({==},program_277())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},10,G.J{}},36n,target(),2n,(state_278(),(0n,({==},program_278())))))

def program_280() -> Q.TreeProof(target(),state_280(),2n):
  Q.assemble_tree(state_280(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,15,15,7,3},4,G.I{}},0n,target(),1n,(state_117(),(1n,({==},program_117())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,15,15,7,3},2,G.S{}},18n,target(),1n,(state_276(),(0n,({==},program_276())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_281() -> Q.TreeProof(target(),state_281(),3n):
  Q.assemble_tree(state_281(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,7,3},68,G.I{}},0n,target(),2n,(state_118(),(1n,({==},program_118())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,7,3},66,G.S{}},18n,target(),2n,(state_277(),(0n,({==},program_277())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,7,3},6,G.J{}},36n,target(),2n,(state_280(),(0n,({==},program_280())))))

def program_282() -> Q.TreeProof(target(),state_282(),3n):
  Q.assemble_tree(state_282(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,7,3},12,G.I{}},0n,target(),2n,(state_119(),(1n,({==},program_119())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,7,3},10,G.S{}},18n,target(),2n,(state_278(),(0n,({==},program_278())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,7,3},6,G.Z{}},14n,target(),2n,(state_280(),(0n,({==},program_280())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_283() -> Q.TreeProof(target(),state_283(),4n):
  Q.assemble_tree(state_283(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},76,G.I{}},0n,target(),3n,(state_120(),(1n,({==},program_120())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},74,G.S{}},18n,target(),3n,(state_279(),(0n,({==},program_279())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},70,G.Z{}},14n,target(),3n,(state_281(),(0n,({==},program_281())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},14,G.J{}},36n,target(),3n,(state_282(),(0n,({==},program_282())))))

def program_284() -> Q.TreeProof(target(),state_284(),1n):
  Q.assemble_tree(state_284(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,7,15,7,7},0,G.J{}},31n,target(),0n,(leaf_state_37(),(1n,({==},leaf_37())))))

def program_285() -> Q.TreeProof(target(),state_285(),1n):
  Q.assemble_tree(state_285(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,3,3,1,0,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_37(),(0n,({==},leaf_37())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_286() -> Q.TreeProof(target(),state_286(),2n):
  Q.assemble_tree(state_286(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,3,7,7},64,G.Z{}},16n,target(),1n,(state_284(),(0n,({==},program_284())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,3,7,7},8,G.J{}},31n,target(),1n,(state_285(),(1n,({==},program_285())))))

def program_287() -> Q.TreeProof(target(),state_287(),1n):
  Q.assemble_tree(state_287(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,7,15,7,7},0,G.I{}},10n,target(),0n,(leaf_state_37(),(1n,({==},leaf_37())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_288() -> Q.TreeProof(target(),state_288(),2n):
  Q.assemble_tree(state_288(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,7,15,7,7},64,G.I{}},10n,target(),1n,(state_284(),(0n,({==},program_284())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,7,15,7,7},2,G.J{}},31n,target(),1n,(state_287(),(0n,({==},program_287())))))

def program_289() -> Q.TreeProof(target(),state_289(),2n):
  Q.assemble_tree(state_289(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,3,7,7},8,G.I{}},10n,target(),1n,(state_285(),(1n,({==},program_285())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,3,7,7},2,G.Z{}},16n,target(),1n,(state_287(),(0n,({==},program_287())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_290() -> Q.TreeProof(target(),state_290(),3n):
  Q.assemble_tree(state_290(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,3,7,7},72,G.I{}},10n,target(),2n,(state_286(),(0n,({==},program_286())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,3,7,7},66,G.Z{}},16n,target(),2n,(state_288(),(0n,({==},program_288())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,3,7,7},10,G.J{}},31n,target(),2n,(state_289(),(0n,({==},program_289())))))

def program_291() -> Q.TreeProof(target(),state_291(),1n):
  Q.assemble_tree(state_291(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,15,7,7},0,G.I{}},10n,target(),0n,(leaf_state_31(),(1n,({==},leaf_31())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_292() -> Q.TreeProof(target(),state_292(),1n):
  Q.assemble_tree(state_292(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,7,3,3},0,G.O{}},2n,target(),0n,(leaf_state_31(),(0n,({==},leaf_31())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_293() -> Q.TreeProof(target(),state_293(),2n):
  Q.assemble_tree(state_293(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,15,7,7},2,G.O{}},2n,target(),1n,(state_291(),(0n,({==},program_291())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,15,7,7},1,G.I{}},10n,target(),1n,(state_292(),(1n,({==},program_292())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_294() -> Q.TreeProof(target(),state_294(),3n):
  Q.assemble_tree(state_294(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,7,15,7,7},66,G.O{}},2n,target(),2n,(state_288(),(0n,({==},program_288())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,7,15,7,7},65,G.I{}},0n,target(),2n,(state_125(),(1n,({==},program_125())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,7,15,7,7},3,G.J{}},1n,target(),2n,(state_293(),(0n,({==},program_293())))))

def program_295() -> Q.TreeProof(target(),state_295(),1n):
  Q.assemble_tree(state_295(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,3,3,0,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_31(),(0n,({==},leaf_31())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_296() -> Q.TreeProof(target(),state_296(),2n):
  Q.assemble_tree(state_296(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,3,7,7},8,G.I{}},10n,target(),1n,(state_295(),(1n,({==},program_295())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,3,7,7},2,G.Z{}},16n,target(),1n,(state_291(),(0n,({==},program_291())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_297() -> Q.TreeProof(target(),state_297(),2n):
  Q.assemble_tree(state_297(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,1,3,3},8,G.O{}},2n,target(),1n,(state_295(),(0n,({==},program_295())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,1,3,3},1,G.Z{}},16n,target(),1n,(state_292(),(0n,({==},program_292())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_298() -> Q.TreeProof(target(),state_298(),3n):
  Q.assemble_tree(state_298(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,3,7,7},10,G.O{}},2n,target(),2n,(state_296(),(0n,({==},program_296())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,3,7,7},9,G.I{}},10n,target(),2n,(state_297(),(1n,({==},program_297())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,3,7,7},3,G.Z{}},16n,target(),2n,(state_293(),(0n,({==},program_293())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_299() -> Q.TreeProof(target(),state_299(),4n):
  Q.assemble_tree(state_299(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},74,G.O{}},2n,target(),3n,(state_290(),(0n,({==},program_290())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},73,G.I{}},0n,target(),3n,(state_128(),(1n,({==},program_128())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},67,G.Z{}},16n,target(),3n,(state_294(),(0n,({==},program_294())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},11,G.J{}},1n,target(),3n,(state_298(),(0n,({==},program_298())))))

def program_300() -> Q.TreeProof(target(),state_300(),1n):
  Q.assemble_tree(state_300(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,15,7,7,7,3},0,G.J{}},10n,target(),0n,(leaf_state_13(),(1n,({==},leaf_13())))))

def program_301() -> Q.TreeProof(target(),state_301(),2n):
  Q.assemble_tree(state_301(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,7,7,3},64,G.S{}},15n,target(),1n,(state_300(),(0n,({==},program_300())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,7,7,3},4,G.J{}},10n,target(),1n,(state_49(),(1n,({==},program_49())))))

def program_302() -> Q.TreeProof(target(),state_302(),1n):
  Q.assemble_tree(state_302(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,15,7,7,7,3},0,G.I{}},12n,target(),0n,(leaf_state_13(),(1n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_303() -> Q.TreeProof(target(),state_303(),2n):
  Q.assemble_tree(state_303(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,7,3},64,G.I{}},12n,target(),1n,(state_300(),(0n,({==},program_300())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,7,3},2,G.J{}},10n,target(),1n,(state_302(),(0n,({==},program_302())))))

def program_304() -> Q.TreeProof(target(),state_304(),2n):
  Q.assemble_tree(state_304(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,7,7,3},4,G.I{}},12n,target(),1n,(state_49(),(1n,({==},program_49())))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,7,7,3},2,G.S{}},15n,target(),1n,(state_302(),(0n,({==},program_302())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_305() -> Q.TreeProof(target(),state_305(),3n):
  Q.assemble_tree(state_305(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,7,3},68,G.I{}},12n,target(),2n,(state_301(),(0n,({==},program_301())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,7,3},66,G.S{}},15n,target(),2n,(state_303(),(0n,({==},program_303())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,7,3},6,G.J{}},10n,target(),2n,(state_304(),(0n,({==},program_304())))))

def program_306() -> Q.TreeProof(target(),state_306(),1n):
  Q.assemble_tree(state_306(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,7,3,0,0,1},0,G.O{}},7n,target(),0n,(leaf_state_13(),(0n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_307() -> Q.TreeProof(target(),state_307(),2n):
  Q.assemble_tree(state_307(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,15,7,1,1,3},64,G.O{}},7n,target(),1n,(state_300(),(0n,({==},program_300())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,15,7,1,1,3},1,G.J{}},10n,target(),1n,(state_306(),(1n,({==},program_306())))))

def program_308() -> Q.TreeProof(target(),state_308(),2n):
  Q.assemble_tree(state_308(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,1,0,0,0,1},4,G.O{}},7n,target(),1n,(state_49(),(0n,({==},program_49())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,1,0,0,0,1},1,G.S{}},15n,target(),1n,(state_306(),(0n,({==},program_306())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_309() -> Q.TreeProof(target(),state_309(),3n):
  Q.assemble_tree(state_309(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,1,1,3},68,G.O{}},7n,target(),2n,(state_301(),(0n,({==},program_301())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,1,1,3},65,G.S{}},15n,target(),2n,(state_307(),(0n,({==},program_307())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,1,1,3},5,G.J{}},10n,target(),2n,(state_308(),(1n,({==},program_308())))))

def program_310() -> Q.TreeProof(target(),state_310(),2n):
  Q.assemble_tree(state_310(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,15,7,1,1,3},2,G.O{}},7n,target(),1n,(state_302(),(0n,({==},program_302())))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,15,7,1,1,3},1,G.I{}},12n,target(),1n,(state_306(),(1n,({==},program_306())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_311() -> Q.TreeProof(target(),state_311(),3n):
  Q.assemble_tree(state_311(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,1,1,3},66,G.O{}},7n,target(),2n,(state_303(),(0n,({==},program_303())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,1,1,3},65,G.I{}},12n,target(),2n,(state_307(),(0n,({==},program_307())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,1,1,3},3,G.J{}},10n,target(),2n,(state_310(),(0n,({==},program_310())))))

def program_312() -> Q.TreeProof(target(),state_312(),3n):
  Q.assemble_tree(state_312(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,1,1,3},6,G.O{}},7n,target(),2n,(state_304(),(0n,({==},program_304())))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,1,1,3},5,G.I{}},12n,target(),2n,(state_308(),(1n,({==},program_308())))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,1,1,3},3,G.S{}},15n,target(),2n,(state_310(),(0n,({==},program_310())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_313() -> Q.TreeProof(target(),state_313(),4n):
  Q.assemble_tree(state_313(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},70,G.O{}},7n,target(),3n,(state_305(),(0n,({==},program_305())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},69,G.I{}},12n,target(),3n,(state_309(),(0n,({==},program_309())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},67,G.S{}},15n,target(),3n,(state_311(),(0n,({==},program_311())))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},7,G.J{}},10n,target(),3n,(state_312(),(0n,({==},program_312())))))

def program_314() -> Q.TreeProof(target(),state_314(),1n):
  Q.assemble_tree(state_314(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,1,3,3,3,3,0,1},0,G.Z{}},12n,target(),0n,(leaf_state_32(),(0n,({==},leaf_32())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_315() -> Q.TreeProof(target(),state_315(),1n):
  Q.assemble_tree(state_315(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,3,3,1,0,1,3,3,0,1},0,G.S{}},13n,target(),0n,(leaf_state_41(),(0n,({==},leaf_41())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_316() -> Q.TreeProof(target(),state_316(),2n):
  Q.assemble_tree(state_316(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,3,0,1},8,G.S{}},3n,target(),1n,(state_314(),(0n,({==},program_314())))),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,3,0,1},4,G.Z{}},1n,target(),1n,(state_315(),(0n,({==},program_315())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_317() -> Q.TreeProof(target(),state_317(),1n):
  Q.assemble_tree(state_317(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,7,7,7,7,1,3},0,G.I{}},10n,target(),0n,(leaf_state_32(),(1n,({==},leaf_32())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_318() -> Q.TreeProof(target(),state_318(),2n):
  Q.assemble_tree(state_318(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,3,7,7,7,7,1,3},8,G.I{}},10n,target(),1n,(state_314(),(1n,({==},program_314())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,3,7,7,7,7,1,3},2,G.Z{}},12n,target(),1n,(state_317(),(0n,({==},program_317())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_319() -> Q.TreeProof(target(),state_319(),1n):
  Q.assemble_tree(state_319(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,15,7,3,7,7,1,3},0,G.I{}},10n,target(),0n,(leaf_state_41(),(1n,({==},leaf_41())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_320() -> Q.TreeProof(target(),state_320(),2n):
  Q.assemble_tree(state_320(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,7,7,1,3},4,G.I{}},10n,target(),1n,(state_315(),(1n,({==},program_315())))),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,7,7,1,3},2,G.S{}},13n,target(),1n,(state_319(),(0n,({==},program_319())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_321() -> Q.TreeProof(target(),state_321(),3n):
  Q.assemble_tree(state_321(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,1,3},12,G.I{}},10n,target(),2n,(state_316(),(1n,({==},program_316())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,1,3},10,G.S{}},3n,target(),2n,(state_318(),(0n,({==},program_318())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,1,3},6,G.Z{}},1n,target(),2n,(state_320(),(0n,({==},program_320())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_322() -> Q.TreeProof(target(),state_322(),1n):
  Q.assemble_tree(state_322(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,3,3,3,3,1,0,1},0,G.S{}},17n,target(),0n,(leaf_state_30(),(0n,({==},leaf_30())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_323() -> Q.TreeProof(target(),state_323(),1n):
  Q.assemble_tree(state_323(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,3,3,7,3,1},0,G.O{}},3n,target(),0n,(leaf_state_30(),(0n,({==},leaf_30())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_324() -> Q.TreeProof(target(),state_324(),2n):
  Q.assemble_tree(state_324(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,3,3,1,0,1},4,G.O{}},3n,target(),1n,(state_322(),(0n,({==},program_322())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,3,3,1,0,1},1,G.S{}},17n,target(),1n,(state_323(),(0n,({==},program_323())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_325() -> Q.TreeProof(target(),state_325(),3n):
  Q.assemble_tree(state_325(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,0,0,1},12,G.O{}},6n,target(),2n,(state_316(),(0n,({==},program_316())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,0,0,1},9,G.S{}},7n,target(),2n,(state_297(),(0n,({==},program_297())))),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,0,0,1},5,G.Z{}},5n,target(),2n,(state_324(),(0n,({==},program_324())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_326() -> Q.TreeProof(target(),state_326(),1n):
  Q.assemble_tree(state_326(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,7,7,7,7,15,7,3},0,G.I{}},10n,target(),0n,(leaf_state_30(),(1n,({==},leaf_30())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_327() -> Q.TreeProof(target(),state_327(),2n):
  Q.assemble_tree(state_327(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,7,7,7,7,3,1,3},4,G.I{}},10n,target(),1n,(state_322(),(1n,({==},program_322())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,7,7,7,7,3,1,3},2,G.S{}},17n,target(),1n,(state_326(),(0n,({==},program_326())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_328() -> Q.TreeProof(target(),state_328(),2n):
  Q.assemble_tree(state_328(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,15,7,3},2,G.O{}},3n,target(),1n,(state_326(),(0n,({==},program_326())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,15,7,3},1,G.I{}},10n,target(),1n,(state_323(),(1n,({==},program_323())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_329() -> Q.TreeProof(target(),state_329(),3n):
  Q.assemble_tree(state_329(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,1,3},6,G.O{}},3n,target(),2n,(state_327(),(0n,({==},program_327())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,1,3},5,G.I{}},10n,target(),2n,(state_324(),(1n,({==},program_324())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,1,3},3,G.S{}},17n,target(),2n,(state_328(),(0n,({==},program_328())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_330() -> Q.TreeProof(target(),state_330(),4n):
  Q.assemble_tree(state_330(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},14,G.O{}},6n,target(),3n,(state_321(),(0n,({==},program_321())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},13,G.I{}},10n,target(),3n,(state_325(),(1n,({==},program_325())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},11,G.S{}},7n,target(),3n,(state_298(),(0n,({==},program_298())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},7,G.Z{}},5n,target(),3n,(state_329(),(0n,({==},program_329())))),
    absent(3n),
    absent(3n),
    absent(3n))

def program_331() -> Q.TreeProof(target(),state_331(),5n):
  Q.assemble_tree(state_331(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},78,G.O{}},7n,target(),4n,(state_283(),(0n,({==},program_283())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},77,G.I{}},0n,target(),4n,(state_142(),(1n,({==},program_142())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},75,G.S{}},7n,target(),4n,(state_299(),(0n,({==},program_299())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},71,G.Z{}},13n,target(),4n,(state_313(),(0n,({==},program_313())))),
    absent(4n),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},15,G.J{}},1n,target(),4n,(state_330(),(0n,({==},program_330())))))

def program_332() -> Q.TreeProof(target(),state_332(),1n):
  Q.assemble_tree(state_332(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,3,3,0,1,3,1,1,1},0,G.L{}},33n,target(),0n,(leaf_state_23(),(1n,({==},leaf_23())))),
    absent(0n))

def program_333() -> Q.TreeProof(target(),state_333(),1n):
  Q.assemble_tree(state_333(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,7,3,3,3},0,G.Z{}},11n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_334() -> Q.TreeProof(target(),state_334(),2n):
  Q.assemble_tree(state_334(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,3,3},32,G.Z{}},11n,target(),1n,(state_332(),(1n,({==},program_332())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,3,3},8,G.L{}},33n,target(),1n,(state_333(),(0n,({==},program_333())))),
    absent(1n))

def program_335() -> Q.TreeProof(target(),state_335(),2n):
  Q.assemble_tree(state_335(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,3,3},32,G.S{}},16n,target(),1n,(state_332(),(1n,({==},program_332())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,3,3},4,G.L{}},33n,target(),1n,(state_53(),(0n,({==},program_53())))),
    absent(1n))

def program_336() -> Q.TreeProof(target(),state_336(),2n):
  Q.assemble_tree(state_336(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,3,3},8,G.S{}},16n,target(),1n,(state_333(),(0n,({==},program_333())))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,3,3},4,G.Z{}},11n,target(),1n,(state_53(),(0n,({==},program_53())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_337() -> Q.TreeProof(target(),state_337(),3n):
  Q.assemble_tree(state_337(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,3,3},40,G.S{}},16n,target(),2n,(state_334(),(0n,({==},program_334())))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,3,3},36,G.Z{}},11n,target(),2n,(state_335(),(0n,({==},program_335())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,3,3},12,G.L{}},33n,target(),2n,(state_336(),(0n,({==},program_336())))),
    absent(2n))

def program_338() -> Q.TreeProof(target(),state_338(),1n):
  Q.assemble_tree(state_338(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,7,3,3,3},0,G.I{}},10n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_339() -> Q.TreeProof(target(),state_339(),2n):
  Q.assemble_tree(state_339(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,3,3},32,G.I{}},10n,target(),1n,(state_332(),(1n,({==},program_332())))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,3,3},2,G.L{}},33n,target(),1n,(state_338(),(0n,({==},program_338())))),
    absent(1n))

def program_340() -> Q.TreeProof(target(),state_340(),2n):
  Q.assemble_tree(state_340(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,3,3},8,G.I{}},10n,target(),1n,(state_333(),(0n,({==},program_333())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,3,3},2,G.Z{}},11n,target(),1n,(state_338(),(0n,({==},program_338())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_341() -> Q.TreeProof(target(),state_341(),3n):
  Q.assemble_tree(state_341(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,3,3},40,G.I{}},10n,target(),2n,(state_334(),(0n,({==},program_334())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,3,3},34,G.Z{}},11n,target(),2n,(state_339(),(0n,({==},program_339())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,3,3},10,G.L{}},33n,target(),2n,(state_340(),(0n,({==},program_340())))),
    absent(2n))

def program_342() -> Q.TreeProof(target(),state_342(),2n):
  Q.assemble_tree(state_342(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,3,3},4,G.I{}},10n,target(),1n,(state_53(),(0n,({==},program_53())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,3,3},2,G.S{}},16n,target(),1n,(state_338(),(0n,({==},program_338())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_343() -> Q.TreeProof(target(),state_343(),3n):
  Q.assemble_tree(state_343(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,3,3},36,G.I{}},10n,target(),2n,(state_335(),(0n,({==},program_335())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,3,3},34,G.S{}},16n,target(),2n,(state_339(),(0n,({==},program_339())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,3,3},6,G.L{}},33n,target(),2n,(state_342(),(0n,({==},program_342())))),
    absent(2n))

def program_344() -> Q.TreeProof(target(),state_344(),3n):
  Q.assemble_tree(state_344(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,3,3},12,G.I{}},10n,target(),2n,(state_336(),(0n,({==},program_336())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,3,3},10,G.S{}},16n,target(),2n,(state_340(),(0n,({==},program_340())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,3,3},6,G.Z{}},11n,target(),2n,(state_342(),(0n,({==},program_342())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_345() -> Q.TreeProof(target(),state_345(),4n):
  Q.assemble_tree(state_345(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},44,G.I{}},10n,target(),3n,(state_337(),(0n,({==},program_337())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},42,G.S{}},16n,target(),3n,(state_341(),(0n,({==},program_341())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},38,G.Z{}},11n,target(),3n,(state_343(),(0n,({==},program_343())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},14,G.L{}},33n,target(),3n,(state_344(),(0n,({==},program_344())))),
    absent(3n))

def program_346() -> Q.TreeProof(target(),state_346(),1n):
  Q.assemble_tree(state_346(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,7,3,0,0},0,G.O{}},8n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_347() -> Q.TreeProof(target(),state_347(),2n):
  Q.assemble_tree(state_347(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,7,3,0,0},32,G.O{}},8n,target(),1n,(state_332(),(1n,({==},program_332())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,7,3,0,0},1,G.L{}},33n,target(),1n,(state_346(),(0n,({==},program_346())))),
    absent(1n))

def program_348() -> Q.TreeProof(target(),state_348(),2n):
  Q.assemble_tree(state_348(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,7,3,0,0},8,G.O{}},8n,target(),1n,(state_333(),(0n,({==},program_333())))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,7,3,0,0},1,G.Z{}},11n,target(),1n,(state_346(),(0n,({==},program_346())))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_349() -> Q.TreeProof(target(),state_349(),3n):
  Q.assemble_tree(state_349(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,0,0},40,G.O{}},8n,target(),2n,(state_334(),(0n,({==},program_334())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,0,0},33,G.Z{}},11n,target(),2n,(state_347(),(0n,({==},program_347())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,0,0},9,G.L{}},33n,target(),2n,(state_348(),(0n,({==},program_348())))),
    absent(2n))

def program_350() -> Q.TreeProof(target(),state_350(),2n):
  Q.assemble_tree(state_350(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,1,0,0,0},4,G.O{}},8n,target(),1n,(state_53(),(0n,({==},program_53())))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,1,0,0,0},1,G.S{}},16n,target(),1n,(state_346(),(0n,({==},program_346())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_351() -> Q.TreeProof(target(),state_351(),3n):
  Q.assemble_tree(state_351(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,0,0},36,G.O{}},8n,target(),2n,(state_335(),(0n,({==},program_335())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,0,0},33,G.S{}},16n,target(),2n,(state_347(),(0n,({==},program_347())))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,0,0},5,G.L{}},33n,target(),2n,(state_350(),(0n,({==},program_350())))),
    absent(2n))

def program_352() -> Q.TreeProof(target(),state_352(),3n):
  Q.assemble_tree(state_352(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,0,0},12,G.O{}},8n,target(),2n,(state_336(),(0n,({==},program_336())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,0,0},9,G.S{}},16n,target(),2n,(state_348(),(0n,({==},program_348())))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,0,0},5,G.Z{}},11n,target(),2n,(state_350(),(0n,({==},program_350())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_353() -> Q.TreeProof(target(),state_353(),4n):
  Q.assemble_tree(state_353(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},44,G.O{}},8n,target(),3n,(state_337(),(0n,({==},program_337())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},41,G.S{}},16n,target(),3n,(state_349(),(0n,({==},program_349())))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},37,G.Z{}},11n,target(),3n,(state_351(),(0n,({==},program_351())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},13,G.L{}},33n,target(),3n,(state_352(),(0n,({==},program_352())))),
    absent(3n))

def program_354() -> Q.TreeProof(target(),state_354(),2n):
  Q.assemble_tree(state_354(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,7,3,0,0},2,G.O{}},8n,target(),1n,(state_338(),(0n,({==},program_338())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,7,3,0,0},1,G.I{}},10n,target(),1n,(state_346(),(0n,({==},program_346())))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_355() -> Q.TreeProof(target(),state_355(),3n):
  Q.assemble_tree(state_355(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,0,0},34,G.O{}},8n,target(),2n,(state_339(),(0n,({==},program_339())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,0,0},33,G.I{}},10n,target(),2n,(state_347(),(0n,({==},program_347())))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,0,0},3,G.L{}},33n,target(),2n,(state_354(),(0n,({==},program_354())))),
    absent(2n))

def program_356() -> Q.TreeProof(target(),state_356(),3n):
  Q.assemble_tree(state_356(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,0,0},10,G.O{}},8n,target(),2n,(state_340(),(0n,({==},program_340())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,0,0},9,G.I{}},10n,target(),2n,(state_348(),(0n,({==},program_348())))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,0,0},3,G.Z{}},11n,target(),2n,(state_354(),(0n,({==},program_354())))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_357() -> Q.TreeProof(target(),state_357(),4n):
  Q.assemble_tree(state_357(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},42,G.O{}},8n,target(),3n,(state_341(),(0n,({==},program_341())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},41,G.I{}},10n,target(),3n,(state_349(),(0n,({==},program_349())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},35,G.Z{}},11n,target(),3n,(state_355(),(0n,({==},program_355())))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},11,G.L{}},33n,target(),3n,(state_356(),(0n,({==},program_356())))),
    absent(3n))

def program_358() -> Q.TreeProof(target(),state_358(),3n):
  Q.assemble_tree(state_358(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,0,0},6,G.O{}},8n,target(),2n,(state_342(),(0n,({==},program_342())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,0,0},5,G.I{}},10n,target(),2n,(state_350(),(0n,({==},program_350())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,0,0},3,G.S{}},16n,target(),2n,(state_354(),(0n,({==},program_354())))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_359() -> Q.TreeProof(target(),state_359(),4n):
  Q.assemble_tree(state_359(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},38,G.O{}},8n,target(),3n,(state_343(),(0n,({==},program_343())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},37,G.I{}},10n,target(),3n,(state_351(),(0n,({==},program_351())))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},35,G.S{}},16n,target(),3n,(state_355(),(0n,({==},program_355())))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},7,G.L{}},33n,target(),3n,(state_358(),(0n,({==},program_358())))),
    absent(3n))

def program_360() -> Q.TreeProof(target(),state_360(),4n):
  Q.assemble_tree(state_360(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},14,G.O{}},8n,target(),3n,(state_344(),(0n,({==},program_344())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},13,G.I{}},10n,target(),3n,(state_352(),(0n,({==},program_352())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},11,G.S{}},16n,target(),3n,(state_356(),(0n,({==},program_356())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},7,G.Z{}},11n,target(),3n,(state_358(),(0n,({==},program_358())))),
    absent(3n),
    absent(3n),
    absent(3n))

def program_361() -> Q.TreeProof(target(),state_361(),5n):
  Q.assemble_tree(state_361(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},46,G.O{}},8n,target(),4n,(state_345(),(0n,({==},program_345())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},45,G.I{}},10n,target(),4n,(state_353(),(0n,({==},program_353())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},43,G.S{}},16n,target(),4n,(state_357(),(0n,({==},program_357())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},39,G.Z{}},11n,target(),4n,(state_359(),(0n,({==},program_359())))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},15,G.L{}},33n,target(),4n,(state_360(),(0n,({==},program_360())))),
    absent(4n))

def program_362() -> D.Program(target(),state_362(),6n):
  Q.assemble(state_362(),target(),5n,{==},
    opening_o(),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},109,G.I{}},0n,target(),5n,(state_163(),(0n,({==},program_163())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},107,G.S{}},7n,target(),5n,(state_236(),(0n,({==},program_236())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},103,G.Z{}},13n,target(),5n,(state_275(),(0n,({==},program_275())))),
    absent(5n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},79,G.L{}},7n,target(),5n,(state_331(),(0n,({==},program_331())))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},47,G.J{}},12n,target(),5n,(state_361(),(0n,({==},program_361())))))

# Guarantees: One nonempty finite checked online return tree from this state has depth at most six and ends in one of the 41 explicit exhausted states.
# Why it matters: The prefix and witness cover every residual first-bag order after T24, while other initial draws and safe closure remain separate.
law t24_suffix_program:
  D.Program(target(),start(),6n)

def t24_suffix_program():
  program_362()
