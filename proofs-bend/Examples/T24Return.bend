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

def program_1() -> D.Program(target(),state_1(),1n):
  Q.assemble(state_1(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,1,1,7},0,G.J{}},17n,target(),0n,(leaf_state_7(),(0n,({==},leaf_7())))))

def program_2() -> D.Program(target(),state_2(),1n):
  Q.assemble(state_2(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,31,15},0,G.L{}},0n,target(),0n,(leaf_state_7(),(1n,({==},leaf_7())))),
    absent(0n))

def program_3() -> D.Program(target(),state_3(),2n):
  Q.assemble(state_3(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,15},64,G.L{}},0n,target(),1n,(state_1(),(1n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,15},32,G.J{}},17n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))))

def program_4() -> D.Program(target(),state_4(),1n):
  Q.assemble(state_4(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,7,31,15},0,G.Z{}},13n,target(),0n,(leaf_state_7(),(1n,({==},leaf_7())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_5() -> D.Program(target(),state_5(),2n):
  Q.assemble(state_5(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,15},64,G.Z{}},13n,target(),1n,(state_1(),(1n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,15},8,G.J{}},17n,target(),1n,(state_4(),(0n,({==},Q.forget(target(),state_4(),1n,program_4()))))))

def program_6() -> D.Program(target(),state_6(),2n):
  Q.assemble(state_6(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,15},32,G.Z{}},13n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,15},8,G.L{}},0n,target(),1n,(state_4(),(0n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    absent(1n))

def program_7() -> D.Program(target(),state_7(),3n):
  Q.assemble(state_7(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,15},96,G.Z{}},13n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,15},72,G.L{}},0n,target(),2n,(state_5(),(0n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,15},40,G.J{}},17n,target(),2n,(state_6(),(0n,({==},Q.forget(target(),state_6(),2n,program_6()))))))

def program_8() -> D.Program(target(),state_8(),1n):
  Q.assemble(state_8(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,15,7},0,G.S{}},15n,target(),0n,(leaf_state_7(),(0n,({==},leaf_7())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_9() -> D.Program(target(),state_9(),2n):
  Q.assemble(state_9(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,1,7},64,G.S{}},15n,target(),1n,(state_1(),(0n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,1,7},4,G.J{}},17n,target(),1n,(state_8(),(0n,({==},Q.forget(target(),state_8(),1n,program_8()))))))

def program_10() -> D.Program(target(),state_10(),2n):
  Q.assemble(state_10(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,15},32,G.S{}},15n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,15},4,G.L{}},0n,target(),1n,(state_8(),(1n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    absent(1n))

def program_11() -> D.Program(target(),state_11(),3n):
  Q.assemble(state_11(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,15},96,G.S{}},15n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,15},68,G.L{}},0n,target(),2n,(state_9(),(1n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,15},36,G.J{}},17n,target(),2n,(state_10(),(0n,({==},Q.forget(target(),state_10(),2n,program_10()))))))

def program_12() -> D.Program(target(),state_12(),2n):
  Q.assemble(state_12(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,15},8,G.S{}},15n,target(),1n,(state_4(),(0n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,15},4,G.Z{}},13n,target(),1n,(state_8(),(1n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_13() -> D.Program(target(),state_13(),3n):
  Q.assemble(state_13(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,15},72,G.S{}},15n,target(),2n,(state_5(),(0n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,15},68,G.Z{}},13n,target(),2n,(state_9(),(1n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,15},12,G.J{}},17n,target(),2n,(state_12(),(0n,({==},Q.forget(target(),state_12(),2n,program_12()))))))

def program_14() -> D.Program(target(),state_14(),3n):
  Q.assemble(state_14(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},40,G.S{}},15n,target(),2n,(state_6(),(0n,({==},Q.forget(target(),state_6(),2n,program_6()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},36,G.Z{}},13n,target(),2n,(state_10(),(0n,({==},Q.forget(target(),state_10(),2n,program_10()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},12,G.L{}},0n,target(),2n,(state_12(),(0n,({==},Q.forget(target(),state_12(),2n,program_12()))))),
    absent(2n))

def program_15() -> D.Program(target(),state_15(),4n):
  Q.assemble(state_15(),target(),3n,{==},
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},104,G.S{}},15n,target(),3n,(state_7(),(0n,({==},Q.forget(target(),state_7(),3n,program_7()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},100,G.Z{}},13n,target(),3n,(state_11(),(0n,({==},Q.forget(target(),state_11(),3n,program_11()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},76,G.L{}},0n,target(),3n,(state_13(),(0n,({==},Q.forget(target(),state_13(),3n,program_13()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,15},44,G.J{}},17n,target(),3n,(state_14(),(0n,({==},Q.forget(target(),state_14(),3n,program_14()))))))

def program_16() -> D.Program(target(),state_16(),1n):
  Q.assemble(state_16(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,7,31,0},0,G.I{}},19n,target(),0n,(leaf_state_7(),(1n,({==},leaf_7())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_17() -> D.Program(target(),state_17(),2n):
  Q.assemble(state_17(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,3,3,0},64,G.I{}},19n,target(),1n,(state_1(),(1n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,3,3,0},2,G.J{}},17n,target(),1n,(state_16(),(0n,({==},Q.forget(target(),state_16(),1n,program_16()))))))

def program_18() -> D.Program(target(),state_18(),2n):
  Q.assemble(state_18(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,31,0},32,G.I{}},19n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,31,0},2,G.L{}},0n,target(),1n,(state_16(),(0n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n))

def program_19() -> D.Program(target(),state_19(),3n):
  Q.assemble(state_19(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,0},96,G.I{}},19n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,0},66,G.L{}},0n,target(),2n,(state_17(),(0n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,3,3,0},34,G.J{}},17n,target(),2n,(state_18(),(0n,({==},Q.forget(target(),state_18(),2n,program_18()))))))

def program_20() -> D.Program(target(),state_20(),2n):
  Q.assemble(state_20(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,7,31,0},8,G.I{}},19n,target(),1n,(state_4(),(0n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,7,31,0},2,G.Z{}},13n,target(),1n,(state_16(),(0n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_21() -> D.Program(target(),state_21(),3n):
  Q.assemble(state_21(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,0},72,G.I{}},19n,target(),2n,(state_5(),(0n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,0},66,G.Z{}},13n,target(),2n,(state_17(),(0n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,15,7,3,3,0},10,G.J{}},17n,target(),2n,(state_20(),(0n,({==},Q.forget(target(),state_20(),2n,program_20()))))))

def program_22() -> D.Program(target(),state_22(),3n):
  Q.assemble(state_22(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,0},40,G.I{}},19n,target(),2n,(state_6(),(0n,({==},Q.forget(target(),state_6(),2n,program_6()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,0},34,G.Z{}},13n,target(),2n,(state_18(),(0n,({==},Q.forget(target(),state_18(),2n,program_18()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,7,31,0},10,G.L{}},0n,target(),2n,(state_20(),(0n,({==},Q.forget(target(),state_20(),2n,program_20()))))),
    absent(2n))

def program_23() -> D.Program(target(),state_23(),4n):
  Q.assemble(state_23(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},104,G.I{}},19n,target(),3n,(state_7(),(0n,({==},Q.forget(target(),state_7(),3n,program_7()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},98,G.Z{}},13n,target(),3n,(state_19(),(0n,({==},Q.forget(target(),state_19(),3n,program_19()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},74,G.L{}},0n,target(),3n,(state_21(),(0n,({==},Q.forget(target(),state_21(),3n,program_21()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,15,7,3,3,0},42,G.J{}},17n,target(),3n,(state_22(),(0n,({==},Q.forget(target(),state_22(),3n,program_22()))))))

def program_24() -> D.Program(target(),state_24(),2n):
  Q.assemble(state_24(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,7,31,0},4,G.I{}},19n,target(),1n,(state_8(),(1n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,7,31,0},2,G.S{}},15n,target(),1n,(state_16(),(0n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_25() -> D.Program(target(),state_25(),3n):
  Q.assemble(state_25(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,3,3,0},68,G.I{}},19n,target(),2n,(state_9(),(1n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,3,3,0},66,G.S{}},15n,target(),2n,(state_17(),(0n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,3,3,0},6,G.J{}},17n,target(),2n,(state_24(),(0n,({==},Q.forget(target(),state_24(),2n,program_24()))))))

def program_26() -> D.Program(target(),state_26(),3n):
  Q.assemble(state_26(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,0},36,G.I{}},19n,target(),2n,(state_10(),(0n,({==},Q.forget(target(),state_10(),2n,program_10()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,0},34,G.S{}},15n,target(),2n,(state_18(),(0n,({==},Q.forget(target(),state_18(),2n,program_18()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,31,0},6,G.L{}},0n,target(),2n,(state_24(),(0n,({==},Q.forget(target(),state_24(),2n,program_24()))))),
    absent(2n))

def program_27() -> D.Program(target(),state_27(),4n):
  Q.assemble(state_27(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},100,G.I{}},19n,target(),3n,(state_11(),(0n,({==},Q.forget(target(),state_11(),3n,program_11()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},98,G.S{}},15n,target(),3n,(state_19(),(0n,({==},Q.forget(target(),state_19(),3n,program_19()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},70,G.L{}},0n,target(),3n,(state_25(),(0n,({==},Q.forget(target(),state_25(),3n,program_25()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,3,3,0},38,G.J{}},17n,target(),3n,(state_26(),(0n,({==},Q.forget(target(),state_26(),3n,program_26()))))))

def program_28() -> D.Program(target(),state_28(),3n):
  Q.assemble(state_28(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,0},12,G.I{}},19n,target(),2n,(state_12(),(0n,({==},Q.forget(target(),state_12(),2n,program_12()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,0},10,G.S{}},15n,target(),2n,(state_20(),(0n,({==},Q.forget(target(),state_20(),2n,program_20()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,7,31,0},6,G.Z{}},13n,target(),2n,(state_24(),(0n,({==},Q.forget(target(),state_24(),2n,program_24()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_29() -> D.Program(target(),state_29(),4n):
  Q.assemble(state_29(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},76,G.I{}},19n,target(),3n,(state_13(),(0n,({==},Q.forget(target(),state_13(),3n,program_13()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},74,G.S{}},15n,target(),3n,(state_21(),(0n,({==},Q.forget(target(),state_21(),3n,program_21()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},70,G.Z{}},13n,target(),3n,(state_25(),(0n,({==},Q.forget(target(),state_25(),3n,program_25()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,1,3,1,3,3,0},14,G.J{}},17n,target(),3n,(state_28(),(0n,({==},Q.forget(target(),state_28(),3n,program_28()))))))

def program_30() -> D.Program(target(),state_30(),4n):
  Q.assemble(state_30(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},44,G.I{}},19n,target(),3n,(state_14(),(0n,({==},Q.forget(target(),state_14(),3n,program_14()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},42,G.S{}},15n,target(),3n,(state_22(),(0n,({==},Q.forget(target(),state_22(),3n,program_22()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},38,G.Z{}},13n,target(),3n,(state_26(),(0n,({==},Q.forget(target(),state_26(),3n,program_26()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,0},14,G.L{}},0n,target(),3n,(state_28(),(0n,({==},Q.forget(target(),state_28(),3n,program_28()))))),
    absent(3n))

def program_31() -> D.Program(target(),state_31(),5n):
  Q.assemble(state_31(),target(),4n,{==},
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},108,G.I{}},19n,target(),4n,(state_15(),(0n,({==},Q.forget(target(),state_15(),4n,program_15()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},106,G.S{}},15n,target(),4n,(state_23(),(0n,({==},Q.forget(target(),state_23(),4n,program_23()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},102,G.Z{}},13n,target(),4n,(state_27(),(0n,({==},Q.forget(target(),state_27(),4n,program_27()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},78,G.L{}},0n,target(),4n,(state_29(),(0n,({==},Q.forget(target(),state_29(),4n,program_29()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,3,0},46,G.J{}},17n,target(),4n,(state_30(),(0n,({==},Q.forget(target(),state_30(),4n,program_30()))))))

def program_32() -> D.Program(target(),state_32(),1n):
  Q.assemble(state_32(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,0,3,7,3,1,1,1},0,G.J{}},33n,target(),0n,(leaf_state_8(),(1n,({==},leaf_8())))))

def program_33() -> D.Program(target(),state_33(),1n):
  Q.assemble(state_33(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,7,7,7,3,1,1,1},0,G.L{}},0n,target(),0n,(leaf_state_8(),(1n,({==},leaf_8())))),
    absent(0n))

def program_34() -> D.Program(target(),state_34(),2n):
  Q.assemble(state_34(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,3,1,1,1},64,G.L{}},0n,target(),1n,(state_32(),(0n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,3,1,1,1},32,G.J{}},33n,target(),1n,(state_33(),(0n,({==},Q.forget(target(),state_33(),1n,program_33()))))))

def program_35() -> D.Program(target(),state_35(),1n):
  Q.assemble(state_35(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,3,3,1,0,1,3,1,1,1},0,G.J{}},7n,target(),0n,(leaf_state_37(),(0n,({==},leaf_37())))))

def program_36() -> D.Program(target(),state_36(),1n):
  Q.assemble(state_36(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,7,3,3},0,G.Z{}},1n,target(),0n,(leaf_state_37(),(0n,({==},leaf_37())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_37() -> D.Program(target(),state_37(),2n):
  Q.assemble(state_37(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,1,1,1},64,G.Z{}},1n,target(),1n,(state_35(),(0n,({==},Q.forget(target(),state_35(),1n,program_35()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,1,1,1},8,G.J{}},7n,target(),1n,(state_36(),(0n,({==},Q.forget(target(),state_36(),1n,program_36()))))))

def program_38() -> D.Program(target(),state_38(),1n):
  Q.assemble(state_38(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,7,7,1,3,1,1,1},0,G.L{}},10n,target(),0n,(leaf_state_23(),(1n,({==},leaf_23())))),
    absent(0n))

def program_39() -> D.Program(target(),state_39(),1n):
  Q.assemble(state_39(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,1,7,1,3,1,1,1},0,G.Z{}},12n,target(),0n,(leaf_state_23(),(1n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_40() -> D.Program(target(),state_40(),2n):
  Q.assemble(state_40(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,7,1,3,1,1,1},32,G.Z{}},12n,target(),1n,(state_38(),(0n,({==},Q.forget(target(),state_38(),1n,program_38()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,7,1,3,1,1,1},8,G.L{}},10n,target(),1n,(state_39(),(0n,({==},Q.forget(target(),state_39(),1n,program_39()))))),
    absent(1n))

def program_41() -> D.Program(target(),state_41(),3n):
  Q.assemble(state_41(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},96,G.Z{}},14n,target(),2n,(state_34(),(0n,({==},Q.forget(target(),state_34(),2n,program_34()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},72,G.L{}},10n,target(),2n,(state_37(),(0n,({==},Q.forget(target(),state_37(),2n,program_37()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},40,G.J{}},13n,target(),2n,(state_40(),(0n,({==},Q.forget(target(),state_40(),2n,program_40()))))))

def program_42() -> D.Program(target(),state_42(),1n):
  Q.assemble(state_42(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,15,15,15,1,0,3,3},0,G.S{}},16n,target(),0n,(leaf_state_8(),(2n,({==},leaf_8())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_43() -> D.Program(target(),state_43(),2n):
  Q.assemble(state_43(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,1,7,15,1,0,3,3},64,G.S{}},16n,target(),1n,(state_32(),(1n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,1,7,15,1,0,3,3},4,G.J{}},33n,target(),1n,(state_42(),(0n,({==},Q.forget(target(),state_42(),1n,program_42()))))))

def program_44() -> D.Program(target(),state_44(),2n):
  Q.assemble(state_44(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,15,15,15,1,0,3,3},32,G.S{}},16n,target(),1n,(state_33(),(1n,({==},Q.forget(target(),state_33(),1n,program_33()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,15,15,15,1,0,3,3},4,G.L{}},0n,target(),1n,(state_42(),(0n,({==},Q.forget(target(),state_42(),1n,program_42()))))),
    absent(1n))

def program_45() -> D.Program(target(),state_45(),3n):
  Q.assemble(state_45(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,7,15,1,0,3,3},96,G.S{}},16n,target(),2n,(state_34(),(1n,({==},Q.forget(target(),state_34(),2n,program_34()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,7,15,1,0,3,3},68,G.L{}},0n,target(),2n,(state_43(),(0n,({==},Q.forget(target(),state_43(),2n,program_43()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,7,15,1,0,3,3},36,G.J{}},33n,target(),2n,(state_44(),(0n,({==},Q.forget(target(),state_44(),2n,program_44()))))))

def program_46() -> D.Program(target(),state_46(),1n):
  Q.assemble(state_46(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,7,15,3,7,15,7,0,3,3},0,G.J{}},37n,target(),0n,(leaf_state_13(),(1n,({==},leaf_13())))))

def program_47() -> D.Program(target(),state_47(),1n):
  Q.assemble(state_47(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,3,3,1},0,G.Z{}},11n,target(),0n,(leaf_state_13(),(0n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_48() -> D.Program(target(),state_48(),2n):
  Q.assemble(state_48(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,0,3,3},64,G.Z{}},11n,target(),1n,(state_46(),(0n,({==},Q.forget(target(),state_46(),1n,program_46()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,0,3,3},8,G.J{}},37n,target(),1n,(state_47(),(1n,({==},Q.forget(target(),state_47(),1n,program_47()))))))

def program_49() -> D.Program(target(),state_49(),1n):
  Q.assemble(state_49(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,1,0,3,3,1},0,G.S{}},15n,target(),0n,(leaf_state_13(),(0n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_50() -> D.Program(target(),state_50(),2n):
  Q.assemble(state_50(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,7,15,3,7,3,1,0,3,3},64,G.S{}},15n,target(),1n,(state_46(),(0n,({==},Q.forget(target(),state_46(),1n,program_46()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,7,15,3,7,3,1,0,3,3},4,G.J{}},37n,target(),1n,(state_49(),(1n,({==},Q.forget(target(),state_49(),1n,program_49()))))))

def program_51() -> D.Program(target(),state_51(),2n):
  Q.assemble(state_51(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},8,G.S{}},15n,target(),1n,(state_47(),(0n,({==},Q.forget(target(),state_47(),1n,program_47()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},4,G.Z{}},11n,target(),1n,(state_49(),(0n,({==},Q.forget(target(),state_49(),1n,program_49()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_52() -> D.Program(target(),state_52(),3n):
  Q.assemble(state_52(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,0,3,3},72,G.S{}},15n,target(),2n,(state_48(),(0n,({==},Q.forget(target(),state_48(),2n,program_48()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,0,3,3},68,G.Z{}},11n,target(),2n,(state_50(),(0n,({==},Q.forget(target(),state_50(),2n,program_50()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,0,3,3},12,G.J{}},37n,target(),2n,(state_51(),(1n,({==},Q.forget(target(),state_51(),2n,program_51()))))))

def program_53() -> D.Program(target(),state_53(),1n):
  Q.assemble(state_53(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,1,0,3,3},0,G.S{}},16n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_54() -> D.Program(target(),state_54(),2n):
  Q.assemble(state_54(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,3,1,0,3,3},32,G.S{}},16n,target(),1n,(state_38(),(1n,({==},Q.forget(target(),state_38(),1n,program_38()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,3,1,0,3,3},4,G.L{}},10n,target(),1n,(state_53(),(0n,({==},Q.forget(target(),state_53(),1n,program_53()))))),
    absent(1n))

def program_55() -> D.Program(target(),state_55(),2n):
  Q.assemble(state_55(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,3,15,3,1,0,3,3},8,G.S{}},16n,target(),1n,(state_39(),(1n,({==},Q.forget(target(),state_39(),1n,program_39()))))),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,3,15,3,1,0,3,3},4,G.Z{}},12n,target(),1n,(state_53(),(0n,({==},Q.forget(target(),state_53(),1n,program_53()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_56() -> D.Program(target(),state_56(),3n):
  Q.assemble(state_56(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,3,15,3,1,0,3,3},40,G.S{}},16n,target(),2n,(state_40(),(1n,({==},Q.forget(target(),state_40(),2n,program_40()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,3,15,3,1,0,3,3},36,G.Z{}},12n,target(),2n,(state_54(),(0n,({==},Q.forget(target(),state_54(),2n,program_54()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,3,15,3,1,0,3,3},12,G.L{}},10n,target(),2n,(state_55(),(0n,({==},Q.forget(target(),state_55(),2n,program_55()))))),
    absent(2n))

def program_57() -> D.Program(target(),state_57(),4n):
  Q.assemble(state_57(),target(),3n,{==},
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},104,G.S{}},16n,target(),3n,(state_41(),(1n,({==},Q.forget(target(),state_41(),3n,program_41()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},100,G.Z{}},14n,target(),3n,(state_45(),(0n,({==},Q.forget(target(),state_45(),3n,program_45()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},76,G.L{}},2n,target(),3n,(state_52(),(0n,({==},Q.forget(target(),state_52(),3n,program_52()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,3,3},44,G.J{}},13n,target(),3n,(state_56(),(0n,({==},Q.forget(target(),state_56(),3n,program_56()))))))

def program_58() -> D.Program(target(),state_58(),1n):
  Q.assemble(state_58(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,3,3,1,1,0},0,G.J{}},27n,target(),0n,(leaf_state_5(),(1n,({==},leaf_5())))))

def program_59() -> D.Program(target(),state_59(),1n):
  Q.assemble(state_59(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,15,15,15,3,2},0,G.L{}},0n,target(),0n,(leaf_state_20(),(1n,({==},leaf_20())))),
    absent(0n))

def program_60() -> D.Program(target(),state_60(),2n):
  Q.assemble(state_60(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,3,3,2},64,G.L{}},0n,target(),1n,(state_58(),(1n,({==},Q.forget(target(),state_58(),1n,program_58()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,3,3,2},32,G.J{}},25n,target(),1n,(state_59(),(0n,({==},Q.forget(target(),state_59(),1n,program_59()))))))

def program_61() -> D.Program(target(),state_61(),1n):
  Q.assemble(state_61(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,7,7,7,7,3,3,2},0,G.J{}},32n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))))

def program_62() -> D.Program(target(),state_62(),1n):
  Q.assemble(state_62(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,15,15,7,3,1,1,3,2},0,G.Z{}},5n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_63() -> D.Program(target(),state_63(),2n):
  Q.assemble(state_63(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,7,7,3,1,1,3,2},64,G.Z{}},5n,target(),1n,(state_61(),(0n,({==},Q.forget(target(),state_61(),1n,program_61()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,7,7,3,1,1,3,2},8,G.J{}},32n,target(),1n,(state_62(),(0n,({==},Q.forget(target(),state_62(),1n,program_62()))))))

def program_64() -> D.Program(target(),state_64(),1n):
  Q.assemble(state_64(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,7,7,3,3,2},0,G.L{}},10n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))),
    absent(0n))

def program_65() -> D.Program(target(),state_65(),2n):
  Q.assemble(state_65(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},32,G.Z{}},5n,target(),1n,(state_64(),(0n,({==},Q.forget(target(),state_64(),1n,program_64()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},8,G.L{}},10n,target(),1n,(state_62(),(0n,({==},Q.forget(target(),state_62(),1n,program_62()))))),
    absent(1n))

def program_66() -> D.Program(target(),state_66(),3n):
  Q.assemble(state_66(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,3,1,1,3,2},96,G.Z{}},5n,target(),2n,(state_60(),(0n,({==},Q.forget(target(),state_60(),2n,program_60()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,3,1,1,3,2},72,G.L{}},10n,target(),2n,(state_63(),(0n,({==},Q.forget(target(),state_63(),2n,program_63()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,3,1,1,3,2},40,G.J{}},32n,target(),2n,(state_65(),(0n,({==},Q.forget(target(),state_65(),2n,program_65()))))))

def program_67() -> D.Program(target(),state_67(),1n):
  Q.assemble(state_67(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,7,7,3,3,2},0,G.J{}},10n,target(),0n,(leaf_state_22(),(1n,({==},leaf_22())))))

def program_68() -> D.Program(target(),state_68(),1n):
  Q.assemble(state_68(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,15,15,3,2},0,G.O{}},0n,target(),0n,(leaf_state_24(),(1n,({==},leaf_24())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_69() -> D.Program(target(),state_69(),2n):
  Q.assemble(state_69(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,7,7,3,3,2},64,G.O{}},2n,target(),1n,(state_67(),(0n,({==},Q.forget(target(),state_67(),1n,program_67()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,7,7,3,3,2},1,G.J{}},25n,target(),1n,(state_68(),(0n,({==},Q.forget(target(),state_68(),1n,program_68()))))))

def program_70() -> D.Program(target(),state_70(),2n):
  Q.assemble(state_70(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,15,3,2},32,G.O{}},3n,target(),1n,(state_59(),(0n,({==},Q.forget(target(),state_59(),1n,program_59()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,15,3,2},1,G.L{}},2n,target(),1n,(state_68(),(0n,({==},Q.forget(target(),state_68(),1n,program_68()))))),
    absent(1n))

def program_71() -> D.Program(target(),state_71(),3n):
  Q.assemble(state_71(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,3,3,2},96,G.O{}},3n,target(),2n,(state_60(),(0n,({==},Q.forget(target(),state_60(),2n,program_60()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,3,3,2},65,G.L{}},2n,target(),2n,(state_69(),(0n,({==},Q.forget(target(),state_69(),2n,program_69()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,3,3,2},33,G.J{}},25n,target(),2n,(state_70(),(0n,({==},Q.forget(target(),state_70(),2n,program_70()))))))

def program_72() -> D.Program(target(),state_72(),1n):
  Q.assemble(state_72(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,15,15,15,7,3,1,1,3,2},0,G.Z{}},5n,target(),0n,(leaf_state_22(),(1n,({==},leaf_22())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_73() -> D.Program(target(),state_73(),2n):
  Q.assemble(state_73(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},64,G.Z{}},5n,target(),1n,(state_67(),(0n,({==},Q.forget(target(),state_67(),1n,program_67()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,1,1,3,2},8,G.J{}},10n,target(),1n,(state_72(),(0n,({==},Q.forget(target(),state_72(),1n,program_72()))))))

def program_74() -> D.Program(target(),state_74(),1n):
  Q.assemble(state_74(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,1,1,3,1,1,7,1,0},0,G.Z{}},4n,target(),0n,(leaf_state_25(),(0n,({==},leaf_25())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_75() -> D.Program(target(),state_75(),1n):
  Q.assemble(state_75(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,15,15,7,15,3,2},0,G.O{}},0n,target(),0n,(leaf_state_25(),(1n,({==},leaf_25())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_76() -> D.Program(target(),state_76(),2n):
  Q.assemble(state_76(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,3,15,3,2},8,G.O{}},0n,target(),1n,(state_74(),(1n,({==},Q.forget(target(),state_74(),1n,program_74()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,3,15,3,2},1,G.Z{}},4n,target(),1n,(state_75(),(0n,({==},Q.forget(target(),state_75(),1n,program_75()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_77() -> D.Program(target(),state_77(),3n):
  Q.assemble(state_77(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,1,3,2},72,G.O{}},2n,target(),2n,(state_73(),(0n,({==},Q.forget(target(),state_73(),2n,program_73()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,1,3,2},65,G.Z{}},5n,target(),2n,(state_69(),(0n,({==},Q.forget(target(),state_69(),2n,program_69()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,3,1,1,3,2},9,G.J{}},16n,target(),2n,(state_76(),(0n,({==},Q.forget(target(),state_76(),2n,program_76()))))))

def program_78() -> D.Program(target(),state_78(),1n):
  Q.assemble(state_78(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,7,7,3,2},0,G.L{}},10n,target(),0n,(leaf_state_35(),(1n,({==},leaf_35())))),
    absent(0n))

def program_79() -> D.Program(target(),state_79(),1n):
  Q.assemble(state_79(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,3,1,1,1,3,3,1,0},0,G.Z{}},2n,target(),0n,(leaf_state_35(),(0n,({==},leaf_35())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_80() -> D.Program(target(),state_80(),2n):
  Q.assemble(state_80(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,7,7,3,2},32,G.Z{}},2n,target(),1n,(state_78(),(0n,({==},Q.forget(target(),state_78(),1n,program_78()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,7,7,3,2},8,G.L{}},10n,target(),1n,(state_79(),(1n,({==},Q.forget(target(),state_79(),1n,program_79()))))),
    absent(1n))

def program_81() -> D.Program(target(),state_81(),1n):
  Q.assemble(state_81(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,7,7,3,3,2},0,G.L{}},10n,target(),0n,(leaf_state_33(),(1n,({==},leaf_33())))),
    absent(0n))

def program_82() -> D.Program(target(),state_82(),1n):
  Q.assemble(state_82(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,15,15,15,3,3,2},0,G.O{}},0n,target(),0n,(leaf_state_27(),(1n,({==},leaf_27())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_83() -> D.Program(target(),state_83(),2n):
  Q.assemble(state_83(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,3,3,2},32,G.O{}},3n,target(),1n,(state_81(),(0n,({==},Q.forget(target(),state_81(),1n,program_81()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,3,3,2},1,G.L{}},24n,target(),1n,(state_82(),(0n,({==},Q.forget(target(),state_82(),1n,program_82()))))),
    absent(1n))

def program_84() -> D.Program(target(),state_84(),1n):
  Q.assemble(state_84(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,3,1,1,1,7,1,1,0},0,G.Z{}},2n,target(),0n,(leaf_state_28(),(0n,({==},leaf_28())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_85() -> D.Program(target(),state_85(),1n):
  Q.assemble(state_85(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,15,15,7,3,15,3,3,2},0,G.O{}},0n,target(),0n,(leaf_state_28(),(1n,({==},leaf_28())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_86() -> D.Program(target(),state_86(),2n):
  Q.assemble(state_86(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,15,3,3,2},8,G.O{}},0n,target(),1n,(state_84(),(1n,({==},Q.forget(target(),state_84(),1n,program_84()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,15,3,3,2},1,G.Z{}},2n,target(),1n,(state_85(),(0n,({==},Q.forget(target(),state_85(),1n,program_85()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_87() -> D.Program(target(),state_87(),3n):
  Q.assemble(state_87(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,1,1,3,2},40,G.O{}},6n,target(),2n,(state_80(),(0n,({==},Q.forget(target(),state_80(),2n,program_80()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,1,1,3,2},33,G.Z{}},5n,target(),2n,(state_83(),(0n,({==},Q.forget(target(),state_83(),2n,program_83()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,3,1,1,3,2},9,G.L{}},16n,target(),2n,(state_86(),(0n,({==},Q.forget(target(),state_86(),2n,program_86()))))),
    absent(2n))

def program_88() -> D.Program(target(),state_88(),4n):
  Q.assemble(state_88(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},104,G.O{}},3n,target(),3n,(state_66(),(0n,({==},Q.forget(target(),state_66(),3n,program_66()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},97,G.Z{}},5n,target(),3n,(state_71(),(0n,({==},Q.forget(target(),state_71(),3n,program_71()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},73,G.L{}},2n,target(),3n,(state_77(),(0n,({==},Q.forget(target(),state_77(),3n,program_77()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,1,3,2},41,G.J{}},2n,target(),3n,(state_87(),(0n,({==},Q.forget(target(),state_87(),3n,program_87()))))))

def program_89() -> D.Program(target(),state_89(),1n):
  Q.assemble(state_89(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,7,1,3,1},0,G.J{}},10n,target(),0n,(leaf_state_11(),(1n,({==},leaf_11())))))

def program_90() -> D.Program(target(),state_90(),1n):
  Q.assemble(state_90(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,0,0,7,7,1,3,1},0,G.L{}},2n,target(),0n,(leaf_state_11(),(1n,({==},leaf_11())))),
    absent(0n))

def program_91() -> D.Program(target(),state_91(),2n):
  Q.assemble(state_91(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,7,1,3,1},64,G.L{}},2n,target(),1n,(state_89(),(0n,({==},Q.forget(target(),state_89(),1n,program_89()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,7,1,3,1},32,G.J{}},10n,target(),1n,(state_90(),(0n,({==},Q.forget(target(),state_90(),1n,program_90()))))))

def program_92() -> D.Program(target(),state_92(),1n):
  Q.assemble(state_92(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,15,3,3,7,15,15,3,1,0},0,G.S{}},18n,target(),0n,(leaf_state_11(),(2n,({==},leaf_11())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_93() -> D.Program(target(),state_93(),2n):
  Q.assemble(state_93(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,15,3,1,0},64,G.S{}},18n,target(),1n,(state_89(),(1n,({==},Q.forget(target(),state_89(),1n,program_89()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,15,3,1,0},4,G.J{}},10n,target(),1n,(state_92(),(0n,({==},Q.forget(target(),state_92(),1n,program_92()))))))

def program_94() -> D.Program(target(),state_94(),2n):
  Q.assemble(state_94(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,15,1,1,1,15,15,3,1,0},32,G.S{}},18n,target(),1n,(state_90(),(1n,({==},Q.forget(target(),state_90(),1n,program_90()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,15,1,1,1,15,15,3,1,0},4,G.L{}},2n,target(),1n,(state_92(),(0n,({==},Q.forget(target(),state_92(),1n,program_92()))))),
    absent(1n))

def program_95() -> D.Program(target(),state_95(),3n):
  Q.assemble(state_95(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,3,1,0},96,G.S{}},18n,target(),2n,(state_91(),(1n,({==},Q.forget(target(),state_91(),2n,program_91()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,3,1,0},68,G.L{}},2n,target(),2n,(state_93(),(0n,({==},Q.forget(target(),state_93(),2n,program_93()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,15,3,1,0},36,G.J{}},10n,target(),2n,(state_94(),(0n,({==},Q.forget(target(),state_94(),2n,program_94()))))))

def program_96() -> D.Program(target(),state_96(),1n):
  Q.assemble(state_96(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,3,3,7,3,1},0,G.J{}},4n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))))

def program_97() -> D.Program(target(),state_97(),1n):
  Q.assemble(state_97(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,3,3,7,3,1},0,G.O{}},3n,target(),0n,(leaf_state_9(),(0n,({==},leaf_9())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_98() -> D.Program(target(),state_98(),2n):
  Q.assemble(state_98(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,7,3,1},64,G.O{}},3n,target(),1n,(state_96(),(0n,({==},Q.forget(target(),state_96(),1n,program_96()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,7,3,1},1,G.J{}},2n,target(),1n,(state_97(),(0n,({==},Q.forget(target(),state_97(),1n,program_97()))))))

def program_99() -> D.Program(target(),state_99(),1n):
  Q.assemble(state_99(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,7,3,3,3,1},0,G.L{}},0n,target(),0n,(leaf_state_6(),(1n,({==},leaf_6())))),
    absent(0n))

def program_100() -> D.Program(target(),state_100(),1n):
  Q.assemble(state_100(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,3,3,1},0,G.O{}},0n,target(),0n,(leaf_state_17(),(1n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_101() -> D.Program(target(),state_101(),2n):
  Q.assemble(state_101(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,3,3,1},32,G.O{}},3n,target(),1n,(state_99(),(0n,({==},Q.forget(target(),state_99(),1n,program_99()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,3,3,1},1,G.L{}},2n,target(),1n,(state_100(),(0n,({==},Q.forget(target(),state_100(),1n,program_100()))))),
    absent(1n))

def program_102() -> D.Program(target(),state_102(),3n):
  Q.assemble(state_102(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,1,1,3,1},96,G.O{}},5n,target(),2n,(state_91(),(0n,({==},Q.forget(target(),state_91(),2n,program_91()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,1,1,3,1},65,G.L{}},5n,target(),2n,(state_98(),(0n,({==},Q.forget(target(),state_98(),2n,program_98()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,1,1,3,1},33,G.J{}},5n,target(),2n,(state_101(),(0n,({==},Q.forget(target(),state_101(),2n,program_101()))))))

def program_103() -> D.Program(target(),state_103(),1n):
  Q.assemble(state_103(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,31,15,15,15,1,0},0,G.S{}},18n,target(),0n,(leaf_state_2(),(1n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_104() -> D.Program(target(),state_104(),2n):
  Q.assemble(state_104(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,15,1,0},64,G.S{}},18n,target(),1n,(state_96(),(1n,({==},Q.forget(target(),state_96(),1n,program_96()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,7,7,15,1,0},4,G.J{}},4n,target(),1n,(state_103(),(0n,({==},Q.forget(target(),state_103(),1n,program_103()))))))

def program_105() -> D.Program(target(),state_105(),1n):
  Q.assemble(state_105(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,15,15,7,7,15,1,0},0,G.S{}},18n,target(),0n,(leaf_state_9(),(1n,({==},leaf_9())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_106() -> D.Program(target(),state_106(),2n):
  Q.assemble(state_106(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,15,1,0},4,G.O{}},3n,target(),1n,(state_105(),(0n,({==},Q.forget(target(),state_105(),1n,program_105()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,7,3,3,7,7,15,1,0},1,G.S{}},18n,target(),1n,(state_97(),(1n,({==},Q.forget(target(),state_97(),1n,program_97()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_107() -> D.Program(target(),state_107(),3n):
  Q.assemble(state_107(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,15,1,0},68,G.O{}},3n,target(),2n,(state_104(),(0n,({==},Q.forget(target(),state_104(),2n,program_104()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,15,1,0},65,G.S{}},18n,target(),2n,(state_98(),(1n,({==},Q.forget(target(),state_98(),2n,program_98()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,7,7,15,1,0},5,G.J{}},2n,target(),2n,(state_106(),(0n,({==},Q.forget(target(),state_106(),2n,program_106()))))))

def program_108() -> D.Program(target(),state_108(),1n):
  Q.assemble(state_108(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,7,1,0},0,G.S{}},18n,target(),0n,(leaf_state_6(),(2n,({==},leaf_6())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_109() -> D.Program(target(),state_109(),2n):
  Q.assemble(state_109(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,15,7,7,1,0},32,G.S{}},18n,target(),1n,(state_99(),(1n,({==},Q.forget(target(),state_99(),1n,program_99()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,7,7,15,7,7,1,0},4,G.L{}},0n,target(),1n,(state_108(),(0n,({==},Q.forget(target(),state_108(),1n,program_108()))))),
    absent(1n))

def program_110() -> D.Program(target(),state_110(),1n):
  Q.assemble(state_110(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,7,3,3,7,15,7,7,1,0},0,G.S{}},18n,target(),0n,(leaf_state_17(),(2n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_111() -> D.Program(target(),state_111(),2n):
  Q.assemble(state_111(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,7,1,0},4,G.O{}},0n,target(),1n,(state_110(),(0n,({==},Q.forget(target(),state_110(),1n,program_110()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,7,15,7,7,1,0},1,G.S{}},18n,target(),1n,(state_100(),(1n,({==},Q.forget(target(),state_100(),1n,program_100()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_112() -> D.Program(target(),state_112(),3n):
  Q.assemble(state_112(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,7,7,1,0},36,G.O{}},3n,target(),2n,(state_109(),(0n,({==},Q.forget(target(),state_109(),2n,program_109()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,7,7,1,0},33,G.S{}},18n,target(),2n,(state_101(),(1n,({==},Q.forget(target(),state_101(),2n,program_101()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,15,7,7,1,0},5,G.L{}},2n,target(),2n,(state_111(),(0n,({==},Q.forget(target(),state_111(),2n,program_111()))))),
    absent(2n))

def program_113() -> D.Program(target(),state_113(),4n):
  Q.assemble(state_113(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},100,G.O{}},5n,target(),3n,(state_95(),(0n,({==},Q.forget(target(),state_95(),3n,program_95()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},97,G.S{}},18n,target(),3n,(state_102(),(1n,({==},Q.forget(target(),state_102(),3n,program_102()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},69,G.L{}},5n,target(),3n,(state_107(),(0n,({==},Q.forget(target(),state_107(),3n,program_107()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,3,3,1,0},37,G.J{}},5n,target(),3n,(state_112(),(0n,({==},Q.forget(target(),state_112(),3n,program_112()))))))

def program_114() -> D.Program(target(),state_114(),1n):
  Q.assemble(state_114(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,0,3,15,7},0,G.J{}},36n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))))

def program_115() -> D.Program(target(),state_115(),1n):
  Q.assemble(state_115(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,15,7},0,G.Z{}},14n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_116() -> D.Program(target(),state_116(),2n):
  Q.assemble(state_116(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,15,7},64,G.Z{}},14n,target(),1n,(state_114(),(0n,({==},Q.forget(target(),state_114(),1n,program_114()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,15,7},8,G.J{}},36n,target(),1n,(state_115(),(0n,({==},Q.forget(target(),state_115(),1n,program_115()))))))

def program_117() -> D.Program(target(),state_117(),1n):
  Q.assemble(state_117(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,7,7,3,1},0,G.S{}},18n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_118() -> D.Program(target(),state_118(),2n):
  Q.assemble(state_118(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,0,3,3,1},64,G.S{}},18n,target(),1n,(state_114(),(0n,({==},Q.forget(target(),state_114(),1n,program_114()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,3,7,0,3,3,1},4,G.J{}},36n,target(),1n,(state_117(),(0n,({==},Q.forget(target(),state_117(),1n,program_117()))))))

def program_119() -> D.Program(target(),state_119(),2n):
  Q.assemble(state_119(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},8,G.S{}},18n,target(),1n,(state_115(),(0n,({==},Q.forget(target(),state_115(),1n,program_115()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},4,G.Z{}},14n,target(),1n,(state_117(),(0n,({==},Q.forget(target(),state_117(),1n,program_117()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_120() -> D.Program(target(),state_120(),3n):
  Q.assemble(state_120(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},72,G.S{}},18n,target(),2n,(state_116(),(0n,({==},Q.forget(target(),state_116(),2n,program_116()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},68,G.Z{}},14n,target(),2n,(state_118(),(0n,({==},Q.forget(target(),state_118(),2n,program_118()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},12,G.J{}},36n,target(),2n,(state_119(),(0n,({==},Q.forget(target(),state_119(),2n,program_119()))))))

def program_121() -> D.Program(target(),state_121(),1n):
  Q.assemble(state_121(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,3,7,3,3},0,G.J{}},0n,target(),0n,(leaf_state_14(),(1n,({==},leaf_14())))))

def program_122() -> D.Program(target(),state_122(),1n):
  Q.assemble(state_122(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,1,1,3,3,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_14(),(1n,({==},leaf_14())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_123() -> D.Program(target(),state_123(),2n):
  Q.assemble(state_123(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,1,3,3},64,G.Z{}},16n,target(),1n,(state_121(),(0n,({==},Q.forget(target(),state_121(),1n,program_121()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,1,3,3},8,G.J{}},0n,target(),1n,(state_122(),(0n,({==},Q.forget(target(),state_122(),1n,program_122()))))))

def program_124() -> D.Program(target(),state_124(),1n):
  Q.assemble(state_124(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,1,3,7,3,3},0,G.O{}},0n,target(),0n,(leaf_state_18(),(1n,({==},leaf_18())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_125() -> D.Program(target(),state_125(),2n):
  Q.assemble(state_125(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},64,G.O{}},3n,target(),1n,(state_121(),(0n,({==},Q.forget(target(),state_121(),1n,program_121()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},1,G.J{}},2n,target(),1n,(state_124(),(0n,({==},Q.forget(target(),state_124(),1n,program_124()))))))

def program_126() -> D.Program(target(),state_126(),1n):
  Q.assemble(state_126(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,3,1,1,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_18(),(1n,({==},leaf_18())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_127() -> D.Program(target(),state_127(),2n):
  Q.assemble(state_127(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,1,0,1,3,3},8,G.O{}},0n,target(),1n,(state_126(),(0n,({==},Q.forget(target(),state_126(),1n,program_126()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,1,0,1,3,3},1,G.Z{}},16n,target(),1n,(state_124(),(0n,({==},Q.forget(target(),state_124(),1n,program_124()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_128() -> D.Program(target(),state_128(),3n):
  Q.assemble(state_128(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},72,G.O{}},3n,target(),2n,(state_123(),(0n,({==},Q.forget(target(),state_123(),2n,program_123()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},65,G.Z{}},16n,target(),2n,(state_125(),(0n,({==},Q.forget(target(),state_125(),2n,program_125()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},9,G.J{}},2n,target(),2n,(state_127(),(0n,({==},Q.forget(target(),state_127(),2n,program_127()))))))

def program_129() -> D.Program(target(),state_129(),1n):
  Q.assemble(state_129(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,15,7,7,1,0,1},0,G.S{}},17n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_130() -> D.Program(target(),state_130(),2n):
  Q.assemble(state_130(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,3,3,1,0,1},64,G.S{}},17n,target(),1n,(state_96(),(0n,({==},Q.forget(target(),state_96(),1n,program_96()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,3,3,1,0,1},4,G.J{}},4n,target(),1n,(state_129(),(0n,({==},Q.forget(target(),state_129(),1n,program_129()))))))

def program_131() -> D.Program(target(),state_131(),1n):
  Q.assemble(state_131(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,7,7,3,3,1,0,1},0,G.S{}},17n,target(),0n,(leaf_state_9(),(0n,({==},leaf_9())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_132() -> D.Program(target(),state_132(),2n):
  Q.assemble(state_132(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,3,3,1,0,1},4,G.O{}},3n,target(),1n,(state_131(),(0n,({==},Q.forget(target(),state_131(),1n,program_131()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,1,1,3,3,1,0,1},1,G.S{}},17n,target(),1n,(state_97(),(0n,({==},Q.forget(target(),state_97(),1n,program_97()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_133() -> D.Program(target(),state_133(),3n):
  Q.assemble(state_133(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,1,0,1},68,G.O{}},3n,target(),2n,(state_130(),(0n,({==},Q.forget(target(),state_130(),2n,program_130()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,1,0,1},65,G.S{}},17n,target(),2n,(state_98(),(0n,({==},Q.forget(target(),state_98(),2n,program_98()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,3,3,1,0,1},5,G.J{}},2n,target(),2n,(state_132(),(0n,({==},Q.forget(target(),state_132(),2n,program_132()))))))

def program_134() -> D.Program(target(),state_134(),1n):
  Q.assemble(state_134(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,15,7,3,1,1,1},0,G.Z{}},6n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_135() -> D.Program(target(),state_135(),1n):
  Q.assemble(state_135(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,7,7,3,1},0,G.S{}},14n,target(),0n,(leaf_state_2(),(0n,({==},leaf_2())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_136() -> D.Program(target(),state_136(),2n):
  Q.assemble(state_136(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,3,1,1,1},8,G.S{}},14n,target(),1n,(state_134(),(0n,({==},Q.forget(target(),state_134(),1n,program_134()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,3,1,1,1},4,G.Z{}},6n,target(),1n,(state_135(),(0n,({==},Q.forget(target(),state_135(),1n,program_135()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_137() -> D.Program(target(),state_137(),1n):
  Q.assemble(state_137(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,1,3,3,3,1,1,1},0,G.Z{}},6n,target(),0n,(leaf_state_12(),(0n,({==},leaf_12())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_138() -> D.Program(target(),state_138(),1n):
  Q.assemble(state_138(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,7,7,3,1},0,G.O{}},1n,target(),0n,(leaf_state_12(),(0n,({==},leaf_12())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_139() -> D.Program(target(),state_139(),2n):
  Q.assemble(state_139(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,3,1,1,1},8,G.O{}},1n,target(),1n,(state_137(),(0n,({==},Q.forget(target(),state_137(),1n,program_137()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,3,1,1,1},1,G.Z{}},6n,target(),1n,(state_138(),(0n,({==},Q.forget(target(),state_138(),1n,program_138()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_140() -> D.Program(target(),state_140(),2n):
  Q.assemble(state_140(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},4,G.O{}},3n,target(),1n,(state_135(),(0n,({==},Q.forget(target(),state_135(),1n,program_135()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,7,7,3,1},1,G.S{}},3n,target(),1n,(state_138(),(0n,({==},Q.forget(target(),state_138(),1n,program_138()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_141() -> D.Program(target(),state_141(),3n):
  Q.assemble(state_141(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},12,G.O{}},3n,target(),2n,(state_136(),(0n,({==},Q.forget(target(),state_136(),2n,program_136()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},9,G.S{}},3n,target(),2n,(state_139(),(0n,({==},Q.forget(target(),state_139(),2n,program_139()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,1,1,1},5,G.Z{}},6n,target(),2n,(state_140(),(0n,({==},Q.forget(target(),state_140(),2n,program_140()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_142() -> D.Program(target(),state_142(),4n):
  Q.assemble(state_142(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},76,G.O{}},7n,target(),3n,(state_120(),(0n,({==},Q.forget(target(),state_120(),3n,program_120()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},73,G.S{}},7n,target(),3n,(state_128(),(0n,({==},Q.forget(target(),state_128(),3n,program_128()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},69,G.Z{}},5n,target(),3n,(state_133(),(0n,({==},Q.forget(target(),state_133(),3n,program_133()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,0,0,1},13,G.J{}},6n,target(),3n,(state_141(),(0n,({==},Q.forget(target(),state_141(),3n,program_141()))))))

def program_143() -> D.Program(target(),state_143(),1n):
  Q.assemble(state_143(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,3,7,3,3},0,G.L{}},0n,target(),0n,(leaf_state_3(),(1n,({==},leaf_3())))),
    absent(0n))

def program_144() -> D.Program(target(),state_144(),1n):
  Q.assemble(state_144(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,1,3,3,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_3(),(1n,({==},leaf_3())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_145() -> D.Program(target(),state_145(),2n):
  Q.assemble(state_145(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,0,1,3,3},32,G.Z{}},16n,target(),1n,(state_143(),(0n,({==},Q.forget(target(),state_143(),1n,program_143()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,1,3,3,0,1,3,3},8,G.L{}},0n,target(),1n,(state_144(),(0n,({==},Q.forget(target(),state_144(),1n,program_144()))))),
    absent(1n))

def program_146() -> D.Program(target(),state_146(),1n):
  Q.assemble(state_146(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,3,7,3,3},0,G.S{}},0n,target(),0n,(leaf_state_10(),(1n,({==},leaf_10())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_147() -> D.Program(target(),state_147(),2n):
  Q.assemble(state_147(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},32,G.S{}},3n,target(),1n,(state_143(),(0n,({==},Q.forget(target(),state_143(),1n,program_143()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,3,7,3,3},4,G.L{}},2n,target(),1n,(state_146(),(0n,({==},Q.forget(target(),state_146(),1n,program_146()))))),
    absent(1n))

def program_148() -> D.Program(target(),state_148(),1n):
  Q.assemble(state_148(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,3,3,1,3,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_10(),(1n,({==},leaf_10())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_149() -> D.Program(target(),state_149(),2n):
  Q.assemble(state_149(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,3,3},8,G.S{}},0n,target(),1n,(state_148(),(0n,({==},Q.forget(target(),state_148(),1n,program_148()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,3,3},4,G.Z{}},16n,target(),1n,(state_146(),(0n,({==},Q.forget(target(),state_146(),1n,program_146()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_150() -> D.Program(target(),state_150(),3n):
  Q.assemble(state_150(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},40,G.S{}},3n,target(),2n,(state_145(),(0n,({==},Q.forget(target(),state_145(),2n,program_145()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},36,G.Z{}},16n,target(),2n,(state_147(),(0n,({==},Q.forget(target(),state_147(),2n,program_147()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,3,3},12,G.L{}},2n,target(),2n,(state_149(),(0n,({==},Q.forget(target(),state_149(),2n,program_149()))))),
    absent(2n))

def program_151() -> D.Program(target(),state_151(),1n):
  Q.assemble(state_151(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,7,3,1,0,0},0,G.Z{}},7n,target(),0n,(leaf_state_6(),(1n,({==},leaf_6())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_152() -> D.Program(target(),state_152(),2n):
  Q.assemble(state_152(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,7,3,1,0,0},32,G.Z{}},7n,target(),1n,(state_99(),(0n,({==},Q.forget(target(),state_99(),1n,program_99()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,7,3,1,0,0},8,G.L{}},0n,target(),1n,(state_151(),(0n,({==},Q.forget(target(),state_151(),1n,program_151()))))),
    absent(1n))

def program_153() -> D.Program(target(),state_153(),1n):
  Q.assemble(state_153(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,1,1,3,7,3,1,0,0},0,G.Z{}},7n,target(),0n,(leaf_state_17(),(1n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_154() -> D.Program(target(),state_154(),2n):
  Q.assemble(state_154(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,1,0,0},8,G.O{}},0n,target(),1n,(state_153(),(0n,({==},Q.forget(target(),state_153(),1n,program_153()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,7,3,1,0,0},1,G.Z{}},7n,target(),1n,(state_100(),(0n,({==},Q.forget(target(),state_100(),1n,program_100()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_155() -> D.Program(target(),state_155(),3n):
  Q.assemble(state_155(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,1,0,0},40,G.O{}},3n,target(),2n,(state_152(),(0n,({==},Q.forget(target(),state_152(),2n,program_152()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,1,0,0},33,G.Z{}},7n,target(),2n,(state_101(),(0n,({==},Q.forget(target(),state_101(),2n,program_101()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,7,3,1,0,0},9,G.L{}},2n,target(),2n,(state_154(),(0n,({==},Q.forget(target(),state_154(),2n,program_154()))))),
    absent(2n))

def program_156() -> D.Program(target(),state_156(),1n):
  Q.assemble(state_156(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,0,3,3,1},0,G.S{}},15n,target(),0n,(leaf_state_6(),(1n,({==},leaf_6())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_157() -> D.Program(target(),state_157(),2n):
  Q.assemble(state_157(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,3,3,1},32,G.S{}},15n,target(),1n,(state_99(),(0n,({==},Q.forget(target(),state_99(),1n,program_99()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,3,1,0,3,3,1},4,G.L{}},0n,target(),1n,(state_156(),(0n,({==},Q.forget(target(),state_156(),1n,program_156()))))),
    absent(1n))

def program_158() -> D.Program(target(),state_158(),1n):
  Q.assemble(state_158(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,1,1,3,1,0,3,3,1},0,G.S{}},15n,target(),0n,(leaf_state_17(),(1n,({==},leaf_17())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_159() -> D.Program(target(),state_159(),2n):
  Q.assemble(state_159(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},4,G.O{}},0n,target(),1n,(state_158(),(0n,({==},Q.forget(target(),state_158(),1n,program_158()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,3,3,1},1,G.S{}},15n,target(),1n,(state_100(),(0n,({==},Q.forget(target(),state_100(),1n,program_100()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_160() -> D.Program(target(),state_160(),3n):
  Q.assemble(state_160(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},36,G.O{}},3n,target(),2n,(state_157(),(0n,({==},Q.forget(target(),state_157(),2n,program_157()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},33,G.S{}},15n,target(),2n,(state_101(),(0n,({==},Q.forget(target(),state_101(),2n,program_101()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,3,3,1},5,G.L{}},2n,target(),2n,(state_159(),(0n,({==},Q.forget(target(),state_159(),2n,program_159()))))),
    absent(2n))

def program_161() -> D.Program(target(),state_161(),3n):
  Q.assemble(state_161(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,0,0},12,G.O{}},8n,target(),2n,(state_149(),(0n,({==},Q.forget(target(),state_149(),2n,program_149()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,0,0},9,G.S{}},15n,target(),2n,(state_154(),(0n,({==},Q.forget(target(),state_154(),2n,program_154()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,1,3,1,0,1,0,0},5,G.Z{}},7n,target(),2n,(state_159(),(0n,({==},Q.forget(target(),state_159(),2n,program_159()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_162() -> D.Program(target(),state_162(),4n):
  Q.assemble(state_162(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},44,G.O{}},8n,target(),3n,(state_150(),(0n,({==},Q.forget(target(),state_150(),3n,program_150()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},41,G.S{}},15n,target(),3n,(state_155(),(0n,({==},Q.forget(target(),state_155(),3n,program_155()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},37,G.Z{}},7n,target(),3n,(state_160(),(0n,({==},Q.forget(target(),state_160(),3n,program_160()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,0,1,0,1,0,0},13,G.L{}},2n,target(),3n,(state_161(),(0n,({==},Q.forget(target(),state_161(),3n,program_161()))))),
    absent(3n))

def program_163() -> D.Program(target(),state_163(),5n):
  Q.assemble(state_163(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},108,G.O{}},8n,target(),4n,(state_57(),(0n,({==},Q.forget(target(),state_57(),4n,program_57()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},105,G.S{}},7n,target(),4n,(state_88(),(0n,({==},Q.forget(target(),state_88(),4n,program_88()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},101,G.Z{}},6n,target(),4n,(state_113(),(0n,({==},Q.forget(target(),state_113(),4n,program_113()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},77,G.L{}},7n,target(),4n,(state_142(),(1n,({==},Q.forget(target(),state_142(),4n,program_142()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,1,3,1,0,0,0},45,G.J{}},7n,target(),4n,(state_162(),(1n,({==},Q.forget(target(),state_162(),4n,program_162()))))))

def program_164() -> D.Program(target(),state_164(),1n):
  Q.assemble(state_164(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,7,15,15,3,3,2},0,G.J{}},31n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))))

def program_165() -> D.Program(target(),state_165(),1n):
  Q.assemble(state_165(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,7,15,1,1,3,2},0,G.L{}},16n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))),
    absent(0n))

def program_166() -> D.Program(target(),state_166(),2n):
  Q.assemble(state_166(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,7,15,1,1,3,2},64,G.L{}},16n,target(),1n,(state_164(),(0n,({==},Q.forget(target(),state_164(),1n,program_164()))))),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,7,15,1,1,3,2},32,G.J{}},31n,target(),1n,(state_165(),(0n,({==},Q.forget(target(),state_165(),1n,program_165()))))))

def program_167() -> D.Program(target(),state_167(),1n):
  Q.assemble(state_167(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,15,3,3,2},0,G.Z{}},14n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_168() -> D.Program(target(),state_168(),2n):
  Q.assemble(state_168(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,15,3,3,2},64,G.Z{}},14n,target(),1n,(state_164(),(0n,({==},Q.forget(target(),state_164(),1n,program_164()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,15,3,3,2},8,G.J{}},31n,target(),1n,(state_167(),(0n,({==},Q.forget(target(),state_167(),1n,program_167()))))))

def program_169() -> D.Program(target(),state_169(),2n):
  Q.assemble(state_169(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,1,1,3,2},32,G.Z{}},14n,target(),1n,(state_165(),(0n,({==},Q.forget(target(),state_165(),1n,program_165()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,1,1,3,2},8,G.L{}},16n,target(),1n,(state_167(),(0n,({==},Q.forget(target(),state_167(),1n,program_167()))))),
    absent(1n))

def program_170() -> D.Program(target(),state_170(),3n):
  Q.assemble(state_170(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,1,3,2},96,G.Z{}},14n,target(),2n,(state_166(),(0n,({==},Q.forget(target(),state_166(),2n,program_166()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,1,3,2},72,G.L{}},16n,target(),2n,(state_168(),(0n,({==},Q.forget(target(),state_168(),2n,program_168()))))),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,1,3,2},40,G.J{}},31n,target(),2n,(state_169(),(0n,({==},Q.forget(target(),state_169(),2n,program_169()))))))

def program_171() -> D.Program(target(),state_171(),1n):
  Q.assemble(state_171(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,15,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_39(),(1n,({==},leaf_39())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_172() -> D.Program(target(),state_172(),2n):
  Q.assemble(state_172(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,15,3,3,2},64,G.I{}},10n,target(),1n,(state_164(),(0n,({==},Q.forget(target(),state_164(),1n,program_164()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,15,3,3,2},2,G.J{}},31n,target(),1n,(state_171(),(0n,({==},Q.forget(target(),state_171(),1n,program_171()))))))

def program_173() -> D.Program(target(),state_173(),2n):
  Q.assemble(state_173(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,1,1,3,2},32,G.I{}},10n,target(),1n,(state_165(),(0n,({==},Q.forget(target(),state_165(),1n,program_165()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,1,1,3,2},2,G.L{}},16n,target(),1n,(state_171(),(0n,({==},Q.forget(target(),state_171(),1n,program_171()))))),
    absent(1n))

def program_174() -> D.Program(target(),state_174(),3n):
  Q.assemble(state_174(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,1,1,3,2},96,G.I{}},10n,target(),2n,(state_166(),(0n,({==},Q.forget(target(),state_166(),2n,program_166()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,1,1,3,2},66,G.L{}},16n,target(),2n,(state_172(),(0n,({==},Q.forget(target(),state_172(),2n,program_172()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,7,15,1,1,3,2},34,G.J{}},31n,target(),2n,(state_173(),(0n,({==},Q.forget(target(),state_173(),2n,program_173()))))))

def program_175() -> D.Program(target(),state_175(),2n):
  Q.assemble(state_175(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,15,3,3,2},8,G.I{}},10n,target(),1n,(state_167(),(0n,({==},Q.forget(target(),state_167(),1n,program_167()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,15,3,3,2},2,G.Z{}},14n,target(),1n,(state_171(),(0n,({==},Q.forget(target(),state_171(),1n,program_171()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_176() -> D.Program(target(),state_176(),3n):
  Q.assemble(state_176(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,15,3,3,2},72,G.I{}},10n,target(),2n,(state_168(),(0n,({==},Q.forget(target(),state_168(),2n,program_168()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,15,3,3,2},66,G.Z{}},14n,target(),2n,(state_172(),(0n,({==},Q.forget(target(),state_172(),2n,program_172()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,15,3,3,2},10,G.J{}},31n,target(),2n,(state_175(),(0n,({==},Q.forget(target(),state_175(),2n,program_175()))))))

def program_177() -> D.Program(target(),state_177(),3n):
  Q.assemble(state_177(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,1,3,2},40,G.I{}},10n,target(),2n,(state_169(),(0n,({==},Q.forget(target(),state_169(),2n,program_169()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,1,3,2},34,G.Z{}},14n,target(),2n,(state_173(),(0n,({==},Q.forget(target(),state_173(),2n,program_173()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,1,3,2},10,G.L{}},16n,target(),2n,(state_175(),(0n,({==},Q.forget(target(),state_175(),2n,program_175()))))),
    absent(2n))

def program_178() -> D.Program(target(),state_178(),4n):
  Q.assemble(state_178(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},104,G.I{}},10n,target(),3n,(state_170(),(0n,({==},Q.forget(target(),state_170(),3n,program_170()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},98,G.Z{}},14n,target(),3n,(state_174(),(0n,({==},Q.forget(target(),state_174(),3n,program_174()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},74,G.L{}},16n,target(),3n,(state_176(),(0n,({==},Q.forget(target(),state_176(),3n,program_176()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,1,3,2},42,G.J{}},31n,target(),3n,(state_177(),(0n,({==},Q.forget(target(),state_177(),3n,program_177()))))))

def program_179() -> D.Program(target(),state_179(),1n):
  Q.assemble(state_179(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,7,7,15,1,7,7,3,3,2},0,G.J{}},34n,target(),0n,(leaf_state_21(),(1n,({==},leaf_21())))))

def program_180() -> D.Program(target(),state_180(),1n):
  Q.assemble(state_180(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,15,15,15,7,3,3,2},0,G.L{}},31n,target(),0n,(leaf_state_21(),(1n,({==},leaf_21())))),
    absent(0n))

def program_181() -> D.Program(target(),state_181(),2n):
  Q.assemble(state_181(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,15,1,7,7,3,3,2},64,G.L{}},31n,target(),1n,(state_179(),(0n,({==},Q.forget(target(),state_179(),1n,program_179()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,15,1,7,7,3,3,2},32,G.J{}},34n,target(),1n,(state_180(),(0n,({==},Q.forget(target(),state_180(),1n,program_180()))))))

def program_182() -> D.Program(target(),state_182(),1n):
  Q.assemble(state_182(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,2,2,3,3,3,1,1,0},0,G.J{}},7n,target(),0n,(leaf_state_16(),(1n,({==},leaf_16())))))

def program_183() -> D.Program(target(),state_183(),1n):
  Q.assemble(state_183(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,0,0,3,3,3,3,3,3},0,G.I{}},0n,target(),0n,(leaf_state_15(),(1n,({==},leaf_15())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_184() -> D.Program(target(),state_184(),2n):
  Q.assemble(state_184(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,0,0,3,3,3,1,1,0},64,G.I{}},0n,target(),1n,(state_182(),(0n,({==},Q.forget(target(),state_182(),1n,program_182()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,0,0,3,3,3,1,1,0},2,G.J{}},27n,target(),1n,(state_183(),(0n,({==},Q.forget(target(),state_183(),1n,program_183()))))))

def program_185() -> D.Program(target(),state_185(),1n):
  Q.assemble(state_185(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,7,7,0,15,15,7,3,3,2},0,G.I{}},13n,target(),0n,(leaf_state_21(),(1n,({==},leaf_21())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_186() -> D.Program(target(),state_186(),2n):
  Q.assemble(state_186(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,15,15,7,3,3,2},32,G.I{}},13n,target(),1n,(state_180(),(0n,({==},Q.forget(target(),state_180(),1n,program_180()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,15,15,7,3,3,2},2,G.L{}},31n,target(),1n,(state_185(),(0n,({==},Q.forget(target(),state_185(),1n,program_185()))))),
    absent(1n))

def program_187() -> D.Program(target(),state_187(),3n):
  Q.assemble(state_187(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,1,7,7,3,3,2},96,G.I{}},13n,target(),2n,(state_181(),(0n,({==},Q.forget(target(),state_181(),2n,program_181()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,1,7,7,3,3,2},66,G.L{}},2n,target(),2n,(state_184(),(1n,({==},Q.forget(target(),state_184(),2n,program_184()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,0,1,7,7,3,3,2},34,G.J{}},34n,target(),2n,(state_186(),(0n,({==},Q.forget(target(),state_186(),2n,program_186()))))))

def program_188() -> D.Program(target(),state_188(),1n):
  Q.assemble(state_188(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,7,3,15,1,7,7,3,3,2},0,G.J{}},34n,target(),0n,(leaf_state_26(),(1n,({==},leaf_26())))))

def program_189() -> D.Program(target(),state_189(),1n):
  Q.assemble(state_189(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,15,15,15,7,3,3,2},0,G.O{}},0n,target(),0n,(leaf_state_26(),(1n,({==},leaf_26())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_190() -> D.Program(target(),state_190(),2n):
  Q.assemble(state_190(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,3,15,1,7,7,3,3,2},64,G.O{}},0n,target(),1n,(state_188(),(0n,({==},Q.forget(target(),state_188(),1n,program_188()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,15,1,7,7,3,3,2},1,G.J{}},34n,target(),1n,(state_189(),(0n,({==},Q.forget(target(),state_189(),1n,program_189()))))))

def program_191() -> D.Program(target(),state_191(),1n):
  Q.assemble(state_191(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,0,7,7,7,3,1,1,0},0,G.O{}},1n,target(),0n,(leaf_state_21(),(0n,({==},leaf_21())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_192() -> D.Program(target(),state_192(),2n):
  Q.assemble(state_192(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,15,15,7,3,3,2},32,G.O{}},0n,target(),1n,(state_180(),(0n,({==},Q.forget(target(),state_180(),1n,program_180()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,15,15,7,3,3,2},1,G.L{}},20n,target(),1n,(state_191(),(1n,({==},Q.forget(target(),state_191(),1n,program_191()))))),
    absent(1n))

def program_193() -> D.Program(target(),state_193(),3n):
  Q.assemble(state_193(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,1,7,7,3,3,2},96,G.O{}},0n,target(),2n,(state_181(),(0n,({==},Q.forget(target(),state_181(),2n,program_181()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,1,7,7,3,3,2},65,G.L{}},0n,target(),2n,(state_190(),(0n,({==},Q.forget(target(),state_190(),2n,program_190()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,15,1,7,7,3,3,2},33,G.J{}},34n,target(),2n,(state_192(),(0n,({==},Q.forget(target(),state_192(),2n,program_192()))))))

def program_194() -> D.Program(target(),state_194(),1n):
  Q.assemble(state_194(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,7,7,3,3,2},0,G.J{}},34n,target(),0n,(leaf_state_40(),(1n,({==},leaf_40())))))

def program_195() -> D.Program(target(),state_195(),1n):
  Q.assemble(state_195(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,15,15,7,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_40(),(1n,({==},leaf_40())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_196() -> D.Program(target(),state_196(),2n):
  Q.assemble(state_196(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,7,7,3,3,2},64,G.I{}},10n,target(),1n,(state_194(),(0n,({==},Q.forget(target(),state_194(),1n,program_194()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,7,7,3,3,2},2,G.J{}},34n,target(),1n,(state_195(),(0n,({==},Q.forget(target(),state_195(),1n,program_195()))))))

def program_197() -> D.Program(target(),state_197(),1n):
  Q.assemble(state_197(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,15,15,7,3,3,2},0,G.O{}},1n,target(),0n,(leaf_state_40(),(1n,({==},leaf_40())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_198() -> D.Program(target(),state_198(),2n):
  Q.assemble(state_198(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,7,7,3,3,2},64,G.O{}},1n,target(),1n,(state_194(),(0n,({==},Q.forget(target(),state_194(),1n,program_194()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,7,7,3,3,2},1,G.J{}},34n,target(),1n,(state_197(),(0n,({==},Q.forget(target(),state_197(),1n,program_197()))))))

def program_199() -> D.Program(target(),state_199(),2n):
  Q.assemble(state_199(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,15,15,7,3,3,2},2,G.O{}},1n,target(),1n,(state_195(),(0n,({==},Q.forget(target(),state_195(),1n,program_195()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,15,15,7,3,3,2},1,G.I{}},10n,target(),1n,(state_197(),(0n,({==},Q.forget(target(),state_197(),1n,program_197()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_200() -> D.Program(target(),state_200(),3n):
  Q.assemble(state_200(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,7,7,3,3,2},66,G.O{}},1n,target(),2n,(state_196(),(0n,({==},Q.forget(target(),state_196(),2n,program_196()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,7,7,3,3,2},65,G.I{}},10n,target(),2n,(state_198(),(0n,({==},Q.forget(target(),state_198(),2n,program_198()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,7,7,3,3,2},3,G.J{}},34n,target(),2n,(state_199(),(0n,({==},Q.forget(target(),state_199(),2n,program_199()))))))

def program_201() -> D.Program(target(),state_201(),3n):
  Q.assemble(state_201(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,15,15,7,3,3,2},34,G.O{}},0n,target(),2n,(state_186(),(0n,({==},Q.forget(target(),state_186(),2n,program_186()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,15,15,7,3,3,2},33,G.I{}},13n,target(),2n,(state_192(),(0n,({==},Q.forget(target(),state_192(),2n,program_192()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,15,15,7,3,3,2},3,G.L{}},1n,target(),2n,(state_199(),(0n,({==},Q.forget(target(),state_199(),2n,program_199()))))),
    absent(2n))

def program_202() -> D.Program(target(),state_202(),4n):
  Q.assemble(state_202(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},98,G.O{}},0n,target(),3n,(state_187(),(0n,({==},Q.forget(target(),state_187(),3n,program_187()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},97,G.I{}},13n,target(),3n,(state_193(),(0n,({==},Q.forget(target(),state_193(),3n,program_193()))))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},67,G.L{}},1n,target(),3n,(state_200(),(0n,({==},Q.forget(target(),state_200(),3n,program_200()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,7,7,3,3,2},35,G.J{}},34n,target(),3n,(state_201(),(0n,({==},Q.forget(target(),state_201(),3n,program_201()))))))

def program_203() -> D.Program(target(),state_203(),1n):
  Q.assemble(state_203(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,7,15,7,7,3,2},0,G.J{}},11n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))))

def program_204() -> D.Program(target(),state_204(),1n):
  Q.assemble(state_204(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,15,3,1,3,7,7,3,2},0,G.Z{}},14n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_205() -> D.Program(target(),state_205(),2n):
  Q.assemble(state_205(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,7,7,3,2},64,G.Z{}},14n,target(),1n,(state_203(),(0n,({==},Q.forget(target(),state_203(),1n,program_203()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,7,7,3,2},8,G.J{}},11n,target(),1n,(state_204(),(0n,({==},Q.forget(target(),state_204(),1n,program_204()))))))

def program_206() -> D.Program(target(),state_206(),1n):
  Q.assemble(state_206(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,3,7,15,7,7,3,2},0,G.I{}},10n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_207() -> D.Program(target(),state_207(),2n):
  Q.assemble(state_207(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,7,7,3,2},64,G.I{}},10n,target(),1n,(state_203(),(0n,({==},Q.forget(target(),state_203(),1n,program_203()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,7,7,3,2},2,G.J{}},11n,target(),1n,(state_206(),(0n,({==},Q.forget(target(),state_206(),1n,program_206()))))))

def program_208() -> D.Program(target(),state_208(),2n):
  Q.assemble(state_208(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,3,1,3,7,7,3,2},8,G.I{}},10n,target(),1n,(state_204(),(0n,({==},Q.forget(target(),state_204(),1n,program_204()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,3,1,3,7,7,3,2},2,G.Z{}},14n,target(),1n,(state_206(),(0n,({==},Q.forget(target(),state_206(),1n,program_206()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_209() -> D.Program(target(),state_209(),3n):
  Q.assemble(state_209(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,7,7,3,2},72,G.I{}},10n,target(),2n,(state_205(),(0n,({==},Q.forget(target(),state_205(),2n,program_205()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,7,7,3,2},66,G.Z{}},14n,target(),2n,(state_207(),(0n,({==},Q.forget(target(),state_207(),2n,program_207()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,7,7,3,2},10,G.J{}},11n,target(),2n,(state_208(),(0n,({==},Q.forget(target(),state_208(),2n,program_208()))))))

def program_210() -> D.Program(target(),state_210(),1n):
  Q.assemble(state_210(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,7,7,3,1,3,3,15,3,2},0,G.Z{}},14n,target(),0n,(leaf_state_38(),(1n,({==},leaf_38())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_211() -> D.Program(target(),state_211(),1n):
  Q.assemble(state_211(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,7,15,3,15,3,2},0,G.O{}},1n,target(),0n,(leaf_state_38(),(1n,({==},leaf_38())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_212() -> D.Program(target(),state_212(),2n):
  Q.assemble(state_212(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,3,15,3,2},8,G.O{}},1n,target(),1n,(state_210(),(0n,({==},Q.forget(target(),state_210(),1n,program_210()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,3,15,3,2},1,G.Z{}},14n,target(),1n,(state_211(),(0n,({==},Q.forget(target(),state_211(),1n,program_211()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_213() -> D.Program(target(),state_213(),3n):
  Q.assemble(state_213(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,1,1,3,2},72,G.O{}},6n,target(),2n,(state_205(),(0n,({==},Q.forget(target(),state_205(),2n,program_205()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,1,1,3,2},65,G.Z{}},5n,target(),2n,(state_198(),(0n,({==},Q.forget(target(),state_198(),2n,program_198()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,1,1,3,1,3,1,1,3,2},9,G.J{}},16n,target(),2n,(state_212(),(0n,({==},Q.forget(target(),state_212(),2n,program_212()))))))

def program_214() -> D.Program(target(),state_214(),1n):
  Q.assemble(state_214(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,7,15,3,15,3,2},0,G.I{}},10n,target(),0n,(leaf_state_38(),(1n,({==},leaf_38())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_215() -> D.Program(target(),state_215(),2n):
  Q.assemble(state_215(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,3,15,3,2},8,G.I{}},10n,target(),1n,(state_210(),(0n,({==},Q.forget(target(),state_210(),1n,program_210()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,3,15,3,2},2,G.Z{}},14n,target(),1n,(state_214(),(0n,({==},Q.forget(target(),state_214(),1n,program_214()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_216() -> D.Program(target(),state_216(),2n):
  Q.assemble(state_216(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,3,15,3,2},2,G.O{}},1n,target(),1n,(state_214(),(0n,({==},Q.forget(target(),state_214(),1n,program_214()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,7,15,3,15,3,2},1,G.I{}},10n,target(),1n,(state_211(),(0n,({==},Q.forget(target(),state_211(),1n,program_211()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_217() -> D.Program(target(),state_217(),3n):
  Q.assemble(state_217(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,3,2},10,G.O{}},1n,target(),2n,(state_215(),(0n,({==},Q.forget(target(),state_215(),2n,program_215()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,3,2},9,G.I{}},10n,target(),2n,(state_212(),(0n,({==},Q.forget(target(),state_212(),2n,program_212()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,3,2},3,G.Z{}},14n,target(),2n,(state_216(),(0n,({==},Q.forget(target(),state_216(),2n,program_216()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_218() -> D.Program(target(),state_218(),4n):
  Q.assemble(state_218(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},74,G.O{}},6n,target(),3n,(state_209(),(0n,({==},Q.forget(target(),state_209(),3n,program_209()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},73,G.I{}},10n,target(),3n,(state_213(),(0n,({==},Q.forget(target(),state_213(),3n,program_213()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},67,G.Z{}},5n,target(),3n,(state_200(),(0n,({==},Q.forget(target(),state_200(),3n,program_200()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,1,1,3,2},11,G.J{}},16n,target(),3n,(state_217(),(0n,({==},Q.forget(target(),state_217(),3n,program_217()))))))

def program_219() -> D.Program(target(),state_219(),1n):
  Q.assemble(state_219(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,7,15,7,7,3,2},0,G.L{}},12n,target(),0n,(leaf_state_34(),(1n,({==},leaf_34())))),
    absent(0n))

def program_220() -> D.Program(target(),state_220(),2n):
  Q.assemble(state_220(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,7,7,3,2},32,G.Z{}},14n,target(),1n,(state_219(),(0n,({==},Q.forget(target(),state_219(),1n,program_219()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,7,7,3,2},8,G.L{}},12n,target(),1n,(state_204(),(0n,({==},Q.forget(target(),state_204(),1n,program_204()))))),
    absent(1n))

def program_221() -> D.Program(target(),state_221(),2n):
  Q.assemble(state_221(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,7,15,7,7,3,2},32,G.I{}},10n,target(),1n,(state_219(),(0n,({==},Q.forget(target(),state_219(),1n,program_219()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,7,15,7,7,3,2},2,G.L{}},12n,target(),1n,(state_206(),(0n,({==},Q.forget(target(),state_206(),1n,program_206()))))),
    absent(1n))

def program_222() -> D.Program(target(),state_222(),3n):
  Q.assemble(state_222(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,3,2},40,G.I{}},10n,target(),2n,(state_220(),(0n,({==},Q.forget(target(),state_220(),2n,program_220()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,3,2},34,G.Z{}},14n,target(),2n,(state_221(),(0n,({==},Q.forget(target(),state_221(),2n,program_221()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,3,2},10,G.L{}},12n,target(),2n,(state_208(),(0n,({==},Q.forget(target(),state_208(),2n,program_208()))))),
    absent(2n))

def program_223() -> D.Program(target(),state_223(),1n):
  Q.assemble(state_223(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,7,7,3,3,2},0,G.L{}},33n,target(),0n,(leaf_state_33(),(1n,({==},leaf_33())))),
    absent(0n))

def program_224() -> D.Program(target(),state_224(),1n):
  Q.assemble(state_224(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,1,1,3,3,3,1,1,0},0,G.O{}},2n,target(),0n,(leaf_state_36(),(0n,({==},leaf_36())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_225() -> D.Program(target(),state_225(),2n):
  Q.assemble(state_225(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,7,7,3,3,2},32,G.O{}},2n,target(),1n,(state_223(),(0n,({==},Q.forget(target(),state_223(),1n,program_223()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,7,7,3,3,2},1,G.L{}},2n,target(),1n,(state_224(),(1n,({==},Q.forget(target(),state_224(),1n,program_224()))))),
    absent(1n))

def program_226() -> D.Program(target(),state_226(),2n):
  Q.assemble(state_226(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,3,3,7,3,1,1,3,2},8,G.O{}},2n,target(),1n,(state_62(),(0n,({==},Q.forget(target(),state_62(),1n,program_62()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,3,3,7,3,1,1,3,2},1,G.Z{}},5n,target(),1n,(state_224(),(1n,({==},Q.forget(target(),state_224(),1n,program_224()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_227() -> D.Program(target(),state_227(),3n):
  Q.assemble(state_227(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,1,1,3,2},40,G.O{}},6n,target(),2n,(state_220(),(0n,({==},Q.forget(target(),state_220(),2n,program_220()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,1,1,3,2},33,G.Z{}},5n,target(),2n,(state_225(),(0n,({==},Q.forget(target(),state_225(),2n,program_225()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,1,1,1,3,1,1,3,2},9,G.L{}},2n,target(),2n,(state_226(),(0n,({==},Q.forget(target(),state_226(),2n,program_226()))))),
    absent(2n))

def program_228() -> D.Program(target(),state_228(),1n):
  Q.assemble(state_228(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,7,7,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_33(),(1n,({==},leaf_33())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_229() -> D.Program(target(),state_229(),2n):
  Q.assemble(state_229(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,7,7,3,3,2},32,G.I{}},10n,target(),1n,(state_223(),(0n,({==},Q.forget(target(),state_223(),1n,program_223()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,7,7,3,3,2},2,G.L{}},33n,target(),1n,(state_228(),(0n,({==},Q.forget(target(),state_228(),1n,program_228()))))),
    absent(1n))

def program_230() -> D.Program(target(),state_230(),1n):
  Q.assemble(state_230(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,15,7,7,7,3,3,2},0,G.I{}},10n,target(),0n,(leaf_state_36(),(1n,({==},leaf_36())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_231() -> D.Program(target(),state_231(),2n):
  Q.assemble(state_231(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,7,7,3,3,2},2,G.O{}},2n,target(),1n,(state_230(),(0n,({==},Q.forget(target(),state_230(),1n,program_230()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,7,7,3,3,2},1,G.I{}},10n,target(),1n,(state_224(),(1n,({==},Q.forget(target(),state_224(),1n,program_224()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_232() -> D.Program(target(),state_232(),3n):
  Q.assemble(state_232(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,3,2},34,G.O{}},2n,target(),2n,(state_229(),(0n,({==},Q.forget(target(),state_229(),2n,program_229()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,3,2},33,G.I{}},10n,target(),2n,(state_225(),(0n,({==},Q.forget(target(),state_225(),2n,program_225()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,3,2},3,G.L{}},2n,target(),2n,(state_231(),(0n,({==},Q.forget(target(),state_231(),2n,program_231()))))),
    absent(2n))

def program_233() -> D.Program(target(),state_233(),2n):
  Q.assemble(state_233(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,15,7,3,1,1,3,2},8,G.I{}},10n,target(),1n,(state_62(),(0n,({==},Q.forget(target(),state_62(),1n,program_62()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,15,15,7,3,1,1,3,2},2,G.Z{}},5n,target(),1n,(state_230(),(0n,({==},Q.forget(target(),state_230(),1n,program_230()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_234() -> D.Program(target(),state_234(),3n):
  Q.assemble(state_234(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,3,1,1,3,2},10,G.O{}},2n,target(),2n,(state_233(),(0n,({==},Q.forget(target(),state_233(),2n,program_233()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,3,1,1,3,2},9,G.I{}},10n,target(),2n,(state_226(),(0n,({==},Q.forget(target(),state_226(),2n,program_226()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,3,3,7,3,1,1,3,2},3,G.Z{}},5n,target(),2n,(state_231(),(0n,({==},Q.forget(target(),state_231(),2n,program_231()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_235() -> D.Program(target(),state_235(),4n):
  Q.assemble(state_235(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},42,G.O{}},6n,target(),3n,(state_222(),(0n,({==},Q.forget(target(),state_222(),3n,program_222()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},41,G.I{}},10n,target(),3n,(state_227(),(0n,({==},Q.forget(target(),state_227(),3n,program_227()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},35,G.Z{}},5n,target(),3n,(state_232(),(0n,({==},Q.forget(target(),state_232(),3n,program_232()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,3,2},11,G.L{}},2n,target(),3n,(state_234(),(0n,({==},Q.forget(target(),state_234(),3n,program_234()))))),
    absent(3n))

def program_236() -> D.Program(target(),state_236(),5n):
  Q.assemble(state_236(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},106,G.O{}},2n,target(),4n,(state_178(),(0n,({==},Q.forget(target(),state_178(),4n,program_178()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},105,G.I{}},0n,target(),4n,(state_88(),(0n,({==},Q.forget(target(),state_88(),4n,program_88()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},99,G.Z{}},5n,target(),4n,(state_202(),(0n,({==},Q.forget(target(),state_202(),4n,program_202()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},75,G.L{}},1n,target(),4n,(state_218(),(0n,({==},Q.forget(target(),state_218(),4n,program_218()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,3,2},43,G.J{}},1n,target(),4n,(state_235(),(0n,({==},Q.forget(target(),state_235(),4n,program_235()))))))

def program_237() -> D.Program(target(),state_237(),1n):
  Q.assemble(state_237(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,15,7,1},0,G.J{}},32n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))))

def program_238() -> D.Program(target(),state_238(),1n):
  Q.assemble(state_238(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,15,0,0},0,G.L{}},18n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))),
    absent(0n))

def program_239() -> D.Program(target(),state_239(),2n):
  Q.assemble(state_239(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,15,0,0},64,G.L{}},18n,target(),1n,(state_237(),(0n,({==},Q.forget(target(),state_237(),1n,program_237()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,15,0,0},32,G.J{}},32n,target(),1n,(state_238(),(0n,({==},Q.forget(target(),state_238(),1n,program_238()))))))

def program_240() -> D.Program(target(),state_240(),1n):
  Q.assemble(state_240(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,0,7,3,0},0,G.S{}},15n,target(),0n,(leaf_state_19(),(0n,({==},leaf_19())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_241() -> D.Program(target(),state_241(),2n):
  Q.assemble(state_241(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,7,1},64,G.S{}},15n,target(),1n,(state_237(),(0n,({==},Q.forget(target(),state_237(),1n,program_237()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,7,1},4,G.J{}},32n,target(),1n,(state_240(),(1n,({==},Q.forget(target(),state_240(),1n,program_240()))))))

def program_242() -> D.Program(target(),state_242(),2n):
  Q.assemble(state_242(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,15,0,0},32,G.S{}},15n,target(),1n,(state_238(),(0n,({==},Q.forget(target(),state_238(),1n,program_238()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,15,0,0},4,G.L{}},18n,target(),1n,(state_240(),(1n,({==},Q.forget(target(),state_240(),1n,program_240()))))),
    absent(1n))

def program_243() -> D.Program(target(),state_243(),3n):
  Q.assemble(state_243(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,0,0},96,G.S{}},15n,target(),2n,(state_239(),(0n,({==},Q.forget(target(),state_239(),2n,program_239()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,0,0},68,G.L{}},18n,target(),2n,(state_241(),(0n,({==},Q.forget(target(),state_241(),2n,program_241()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,15,0,0},36,G.J{}},32n,target(),2n,(state_242(),(0n,({==},Q.forget(target(),state_242(),2n,program_242()))))))

def program_244() -> D.Program(target(),state_244(),1n):
  Q.assemble(state_244(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,15,7,1},0,G.O{}},0n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_245() -> D.Program(target(),state_245(),2n):
  Q.assemble(state_245(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,7,1},64,G.O{}},0n,target(),1n,(state_237(),(0n,({==},Q.forget(target(),state_237(),1n,program_237()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,7,1},1,G.J{}},32n,target(),1n,(state_244(),(0n,({==},Q.forget(target(),state_244(),1n,program_244()))))))

def program_246() -> D.Program(target(),state_246(),2n):
  Q.assemble(state_246(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,15,0,0},32,G.O{}},0n,target(),1n,(state_238(),(0n,({==},Q.forget(target(),state_238(),1n,program_238()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,15,0,0},1,G.L{}},18n,target(),1n,(state_244(),(0n,({==},Q.forget(target(),state_244(),1n,program_244()))))),
    absent(1n))

def program_247() -> D.Program(target(),state_247(),3n):
  Q.assemble(state_247(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,0,0},96,G.O{}},0n,target(),2n,(state_239(),(0n,({==},Q.forget(target(),state_239(),2n,program_239()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,0,0},65,G.L{}},18n,target(),2n,(state_245(),(0n,({==},Q.forget(target(),state_245(),2n,program_245()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,15,0,0},33,G.J{}},32n,target(),2n,(state_246(),(0n,({==},Q.forget(target(),state_246(),2n,program_246()))))))

def program_248() -> D.Program(target(),state_248(),2n):
  Q.assemble(state_248(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,7,1},4,G.O{}},0n,target(),1n,(state_240(),(1n,({==},Q.forget(target(),state_240(),1n,program_240()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,7,1},1,G.S{}},15n,target(),1n,(state_244(),(0n,({==},Q.forget(target(),state_244(),1n,program_244()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_249() -> D.Program(target(),state_249(),3n):
  Q.assemble(state_249(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,7,1},68,G.O{}},0n,target(),2n,(state_241(),(0n,({==},Q.forget(target(),state_241(),2n,program_241()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,7,1},65,G.S{}},15n,target(),2n,(state_245(),(0n,({==},Q.forget(target(),state_245(),2n,program_245()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,7,1},5,G.J{}},32n,target(),2n,(state_248(),(0n,({==},Q.forget(target(),state_248(),2n,program_248()))))))

def program_250() -> D.Program(target(),state_250(),3n):
  Q.assemble(state_250(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,0,0},36,G.O{}},0n,target(),2n,(state_242(),(0n,({==},Q.forget(target(),state_242(),2n,program_242()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,0,0},33,G.S{}},15n,target(),2n,(state_246(),(0n,({==},Q.forget(target(),state_246(),2n,program_246()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,15,0,0},5,G.L{}},18n,target(),2n,(state_248(),(0n,({==},Q.forget(target(),state_248(),2n,program_248()))))),
    absent(2n))

def program_251() -> D.Program(target(),state_251(),4n):
  Q.assemble(state_251(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},100,G.O{}},0n,target(),3n,(state_243(),(0n,({==},Q.forget(target(),state_243(),3n,program_243()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},97,G.S{}},15n,target(),3n,(state_247(),(0n,({==},Q.forget(target(),state_247(),3n,program_247()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},69,G.L{}},18n,target(),3n,(state_249(),(0n,({==},Q.forget(target(),state_249(),3n,program_249()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,15,0,0},37,G.J{}},32n,target(),3n,(state_250(),(0n,({==},Q.forget(target(),state_250(),3n,program_250()))))))

def program_252() -> D.Program(target(),state_252(),1n):
  Q.assemble(state_252(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,0,7,1},0,G.I{}},17n,target(),0n,(leaf_state_19(),(1n,({==},leaf_19())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_253() -> D.Program(target(),state_253(),2n):
  Q.assemble(state_253(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,0,7,1},64,G.I{}},17n,target(),1n,(state_237(),(0n,({==},Q.forget(target(),state_237(),1n,program_237()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,15,7,0,7,1},2,G.J{}},32n,target(),1n,(state_252(),(0n,({==},Q.forget(target(),state_252(),1n,program_252()))))))

def program_254() -> D.Program(target(),state_254(),2n):
  Q.assemble(state_254(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,7,1},2,G.O{}},0n,target(),1n,(state_252(),(0n,({==},Q.forget(target(),state_252(),1n,program_252()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,7,1},1,G.I{}},17n,target(),1n,(state_244(),(0n,({==},Q.forget(target(),state_244(),1n,program_244()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_255() -> D.Program(target(),state_255(),3n):
  Q.assemble(state_255(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,7,1},66,G.O{}},0n,target(),2n,(state_253(),(0n,({==},Q.forget(target(),state_253(),2n,program_253()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,7,1},65,G.I{}},17n,target(),2n,(state_245(),(0n,({==},Q.forget(target(),state_245(),2n,program_245()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,7,1},3,G.J{}},32n,target(),2n,(state_254(),(0n,({==},Q.forget(target(),state_254(),2n,program_254()))))))

def program_256() -> D.Program(target(),state_256(),2n):
  Q.assemble(state_256(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,0,0,0},32,G.I{}},17n,target(),1n,(state_238(),(0n,({==},Q.forget(target(),state_238(),1n,program_238()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,15,7,0,0,0},2,G.L{}},18n,target(),1n,(state_252(),(0n,({==},Q.forget(target(),state_252(),1n,program_252()))))),
    absent(1n))

def program_257() -> D.Program(target(),state_257(),3n):
  Q.assemble(state_257(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,0,0},34,G.O{}},0n,target(),2n,(state_256(),(0n,({==},Q.forget(target(),state_256(),2n,program_256()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,0,0},33,G.I{}},17n,target(),2n,(state_246(),(0n,({==},Q.forget(target(),state_246(),2n,program_246()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,15,7,0,0,0},3,G.L{}},18n,target(),2n,(state_254(),(0n,({==},Q.forget(target(),state_254(),2n,program_254()))))),
    absent(2n))

def program_258() -> D.Program(target(),state_258(),4n):
  Q.assemble(state_258(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},98,G.O{}},7n,target(),3n,(state_19(),(0n,({==},Q.forget(target(),state_19(),3n,program_19()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},97,G.I{}},17n,target(),3n,(state_247(),(0n,({==},Q.forget(target(),state_247(),3n,program_247()))))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},67,G.L{}},18n,target(),3n,(state_255(),(0n,({==},Q.forget(target(),state_255(),3n,program_255()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,0,0,0},35,G.J{}},32n,target(),3n,(state_257(),(0n,({==},Q.forget(target(),state_257(),3n,program_257()))))))

def program_259() -> D.Program(target(),state_259(),2n):
  Q.assemble(state_259(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,7,1},4,G.I{}},17n,target(),1n,(state_240(),(1n,({==},Q.forget(target(),state_240(),1n,program_240()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,7,1},2,G.S{}},15n,target(),1n,(state_252(),(0n,({==},Q.forget(target(),state_252(),1n,program_252()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_260() -> D.Program(target(),state_260(),3n):
  Q.assemble(state_260(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,0,7,1},68,G.I{}},17n,target(),2n,(state_241(),(0n,({==},Q.forget(target(),state_241(),2n,program_241()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,0,7,1},66,G.S{}},15n,target(),2n,(state_253(),(0n,({==},Q.forget(target(),state_253(),2n,program_253()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,0,3,7,3,1,0,7,1},6,G.J{}},32n,target(),2n,(state_259(),(0n,({==},Q.forget(target(),state_259(),2n,program_259()))))))

def program_261() -> D.Program(target(),state_261(),3n):
  Q.assemble(state_261(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,7,1},6,G.O{}},0n,target(),2n,(state_259(),(0n,({==},Q.forget(target(),state_259(),2n,program_259()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,7,1},5,G.I{}},17n,target(),2n,(state_248(),(0n,({==},Q.forget(target(),state_248(),2n,program_248()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,7,1},3,G.S{}},15n,target(),2n,(state_254(),(0n,({==},Q.forget(target(),state_254(),2n,program_254()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_262() -> D.Program(target(),state_262(),4n):
  Q.assemble(state_262(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},70,G.O{}},0n,target(),3n,(state_260(),(0n,({==},Q.forget(target(),state_260(),3n,program_260()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},69,G.I{}},17n,target(),3n,(state_249(),(0n,({==},Q.forget(target(),state_249(),3n,program_249()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},67,G.S{}},15n,target(),3n,(state_255(),(0n,({==},Q.forget(target(),state_255(),3n,program_255()))))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,7,1},7,G.J{}},32n,target(),3n,(state_261(),(0n,({==},Q.forget(target(),state_261(),3n,program_261()))))))

def program_263() -> D.Program(target(),state_263(),1n):
  Q.assemble(state_263(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,7,7,3,3,1,1,0,0,0},0,G.L{}},17n,target(),0n,(leaf_state_29(),(0n,({==},leaf_29())))),
    absent(0n))

def program_264() -> D.Program(target(),state_264(),1n):
  Q.assemble(state_264(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,1,7,1,0},0,G.S{}},0n,target(),0n,(leaf_state_29(),(0n,({==},leaf_29())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_265() -> D.Program(target(),state_265(),2n):
  Q.assemble(state_265(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,1,0,0,0},32,G.S{}},0n,target(),1n,(state_263(),(0n,({==},Q.forget(target(),state_263(),1n,program_263()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,3,3,3,1,1,0,0,0},4,G.L{}},17n,target(),1n,(state_264(),(0n,({==},Q.forget(target(),state_264(),1n,program_264()))))),
    absent(1n))

def program_266() -> D.Program(target(),state_266(),1n):
  Q.assemble(state_266(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,3,0,15},0,G.L{}},37n,target(),0n,(leaf_state_4(),(2n,({==},leaf_4())))),
    absent(0n))

def program_267() -> D.Program(target(),state_267(),1n):
  Q.assemble(state_267(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,7,7,0},0,G.I{}},19n,target(),0n,(leaf_state_4(),(2n,({==},leaf_4())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_268() -> D.Program(target(),state_268(),2n):
  Q.assemble(state_268(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,3,0,0},32,G.I{}},19n,target(),1n,(state_266(),(0n,({==},Q.forget(target(),state_266(),1n,program_266()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,7,3,0,0},2,G.L{}},37n,target(),1n,(state_267(),(0n,({==},Q.forget(target(),state_267(),1n,program_267()))))),
    absent(1n))

def program_269() -> D.Program(target(),state_269(),3n):
  Q.assemble(state_269(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,0,0},36,G.I{}},6n,target(),2n,(state_265(),(1n,({==},Q.forget(target(),state_265(),2n,program_265()))))),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,0,0},34,G.S{}},16n,target(),2n,(state_268(),(0n,({==},Q.forget(target(),state_268(),2n,program_268()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{3,3,7,7,7,3,1,0,0,0},6,G.L{}},18n,target(),2n,(state_259(),(0n,({==},Q.forget(target(),state_259(),2n,program_259()))))),
    absent(2n))

def program_270() -> D.Program(target(),state_270(),1n):
  Q.assemble(state_270(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,7,7,15},0,G.O{}},0n,target(),0n,(leaf_state_4(),(2n,({==},leaf_4())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_271() -> D.Program(target(),state_271(),2n):
  Q.assemble(state_271(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,15},32,G.O{}},0n,target(),1n,(state_266(),(0n,({==},Q.forget(target(),state_266(),1n,program_266()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,15},1,G.L{}},37n,target(),1n,(state_270(),(0n,({==},Q.forget(target(),state_270(),1n,program_270()))))),
    absent(1n))

def program_272() -> D.Program(target(),state_272(),2n):
  Q.assemble(state_272(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,7,7,0},2,G.O{}},0n,target(),1n,(state_267(),(0n,({==},Q.forget(target(),state_267(),1n,program_267()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,7,7,0},1,G.I{}},19n,target(),1n,(state_270(),(0n,({==},Q.forget(target(),state_270(),1n,program_270()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_273() -> D.Program(target(),state_273(),3n):
  Q.assemble(state_273(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,0},34,G.O{}},0n,target(),2n,(state_268(),(0n,({==},Q.forget(target(),state_268(),2n,program_268()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,0},33,G.I{}},19n,target(),2n,(state_271(),(0n,({==},Q.forget(target(),state_271(),2n,program_271()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,7,3,0,0},3,G.L{}},37n,target(),2n,(state_272(),(0n,({==},Q.forget(target(),state_272(),2n,program_272()))))),
    absent(2n))

def program_274() -> D.Program(target(),state_274(),4n):
  Q.assemble(state_274(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},38,G.O{}},0n,target(),3n,(state_269(),(0n,({==},Q.forget(target(),state_269(),3n,program_269()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},37,G.I{}},17n,target(),3n,(state_250(),(0n,({==},Q.forget(target(),state_250(),3n,program_250()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},35,G.S{}},16n,target(),3n,(state_273(),(0n,({==},Q.forget(target(),state_273(),3n,program_273()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,7,7,7,3,1,0,0,0},7,G.L{}},18n,target(),3n,(state_261(),(0n,({==},Q.forget(target(),state_261(),3n,program_261()))))),
    absent(3n))

def program_275() -> D.Program(target(),state_275(),5n):
  Q.assemble(state_275(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},102,G.O{}},7n,target(),4n,(state_27(),(0n,({==},Q.forget(target(),state_27(),4n,program_27()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},101,G.I{}},17n,target(),4n,(state_251(),(0n,({==},Q.forget(target(),state_251(),4n,program_251()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},99,G.S{}},15n,target(),4n,(state_258(),(0n,({==},Q.forget(target(),state_258(),4n,program_258()))))),
    absent(4n),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},71,G.L{}},18n,target(),4n,(state_262(),(0n,({==},Q.forget(target(),state_262(),4n,program_262()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,0,0,0},39,G.J{}},32n,target(),4n,(state_274(),(0n,({==},Q.forget(target(),state_274(),4n,program_274()))))))

def program_276() -> D.Program(target(),state_276(),1n):
  Q.assemble(state_276(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,15,15,31,15},0,G.I{}},0n,target(),0n,(leaf_state_1(),(1n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_277() -> D.Program(target(),state_277(),2n):
  Q.assemble(state_277(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,31,15},64,G.I{}},0n,target(),1n,(state_114(),(1n,({==},Q.forget(target(),state_114(),1n,program_114()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,31,15},2,G.J{}},36n,target(),1n,(state_276(),(0n,({==},Q.forget(target(),state_276(),1n,program_276()))))))

def program_278() -> D.Program(target(),state_278(),2n):
  Q.assemble(state_278(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,31,15},8,G.I{}},0n,target(),1n,(state_115(),(1n,({==},Q.forget(target(),state_115(),1n,program_115()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,31,15},2,G.Z{}},14n,target(),1n,(state_276(),(0n,({==},Q.forget(target(),state_276(),1n,program_276()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_279() -> D.Program(target(),state_279(),3n):
  Q.assemble(state_279(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},72,G.I{}},0n,target(),2n,(state_116(),(1n,({==},Q.forget(target(),state_116(),2n,program_116()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},66,G.Z{}},14n,target(),2n,(state_277(),(0n,({==},Q.forget(target(),state_277(),2n,program_277()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,31,15},10,G.J{}},36n,target(),2n,(state_278(),(0n,({==},Q.forget(target(),state_278(),2n,program_278()))))))

def program_280() -> D.Program(target(),state_280(),2n):
  Q.assemble(state_280(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,15,15,7,3},4,G.I{}},0n,target(),1n,(state_117(),(1n,({==},Q.forget(target(),state_117(),1n,program_117()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,15,15,7,3},2,G.S{}},18n,target(),1n,(state_276(),(0n,({==},Q.forget(target(),state_276(),1n,program_276()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_281() -> D.Program(target(),state_281(),3n):
  Q.assemble(state_281(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,7,3},68,G.I{}},0n,target(),2n,(state_118(),(1n,({==},Q.forget(target(),state_118(),2n,program_118()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,7,3},66,G.S{}},18n,target(),2n,(state_277(),(0n,({==},Q.forget(target(),state_277(),2n,program_277()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,7,15,1,7,7,3},6,G.J{}},36n,target(),2n,(state_280(),(0n,({==},Q.forget(target(),state_280(),2n,program_280()))))))

def program_282() -> D.Program(target(),state_282(),3n):
  Q.assemble(state_282(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,7,3},12,G.I{}},0n,target(),2n,(state_119(),(1n,({==},Q.forget(target(),state_119(),2n,program_119()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,7,3},10,G.S{}},18n,target(),2n,(state_278(),(0n,({==},Q.forget(target(),state_278(),2n,program_278()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,15,15,7,3},6,G.Z{}},14n,target(),2n,(state_280(),(0n,({==},Q.forget(target(),state_280(),2n,program_280()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_283() -> D.Program(target(),state_283(),4n):
  Q.assemble(state_283(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},76,G.I{}},0n,target(),3n,(state_120(),(1n,({==},Q.forget(target(),state_120(),3n,program_120()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},74,G.S{}},18n,target(),3n,(state_279(),(0n,({==},Q.forget(target(),state_279(),3n,program_279()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},70,G.Z{}},14n,target(),3n,(state_281(),(0n,({==},Q.forget(target(),state_281(),3n,program_281()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,7,7,3},14,G.J{}},36n,target(),3n,(state_282(),(0n,({==},Q.forget(target(),state_282(),3n,program_282()))))))

def program_284() -> D.Program(target(),state_284(),1n):
  Q.assemble(state_284(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,7,15,7,7},0,G.J{}},31n,target(),0n,(leaf_state_37(),(1n,({==},leaf_37())))))

def program_285() -> D.Program(target(),state_285(),1n):
  Q.assemble(state_285(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,3,3,1,0,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_37(),(0n,({==},leaf_37())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_286() -> D.Program(target(),state_286(),2n):
  Q.assemble(state_286(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,3,7,7},64,G.Z{}},16n,target(),1n,(state_284(),(0n,({==},Q.forget(target(),state_284(),1n,program_284()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,3,3,1,3,1,3,7,7},8,G.J{}},31n,target(),1n,(state_285(),(1n,({==},Q.forget(target(),state_285(),1n,program_285()))))))

def program_287() -> D.Program(target(),state_287(),1n):
  Q.assemble(state_287(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,7,15,7,7},0,G.I{}},10n,target(),0n,(leaf_state_37(),(1n,({==},leaf_37())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_288() -> D.Program(target(),state_288(),2n):
  Q.assemble(state_288(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,7,15,7,7},64,G.I{}},10n,target(),1n,(state_284(),(0n,({==},Q.forget(target(),state_284(),1n,program_284()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,7,15,7,7},2,G.J{}},31n,target(),1n,(state_287(),(0n,({==},Q.forget(target(),state_287(),1n,program_287()))))))

def program_289() -> D.Program(target(),state_289(),2n):
  Q.assemble(state_289(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,3,7,7},8,G.I{}},10n,target(),1n,(state_285(),(1n,({==},Q.forget(target(),state_285(),1n,program_285()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,1,3,7,7},2,G.Z{}},16n,target(),1n,(state_287(),(0n,({==},Q.forget(target(),state_287(),1n,program_287()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_290() -> D.Program(target(),state_290(),3n):
  Q.assemble(state_290(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,3,7,7},72,G.I{}},10n,target(),2n,(state_286(),(0n,({==},Q.forget(target(),state_286(),2n,program_286()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,3,7,7},66,G.Z{}},16n,target(),2n,(state_288(),(0n,({==},Q.forget(target(),state_288(),2n,program_288()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,3,3,1,3,1,3,7,7},10,G.J{}},31n,target(),2n,(state_289(),(0n,({==},Q.forget(target(),state_289(),2n,program_289()))))))

def program_291() -> D.Program(target(),state_291(),1n):
  Q.assemble(state_291(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,15,7,7},0,G.I{}},10n,target(),0n,(leaf_state_31(),(1n,({==},leaf_31())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_292() -> D.Program(target(),state_292(),1n):
  Q.assemble(state_292(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,7,3,3},0,G.O{}},2n,target(),0n,(leaf_state_31(),(0n,({==},leaf_31())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_293() -> D.Program(target(),state_293(),2n):
  Q.assemble(state_293(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,15,7,7},2,G.O{}},2n,target(),1n,(state_291(),(0n,({==},Q.forget(target(),state_291(),1n,program_291()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,15,7,7},1,G.I{}},10n,target(),1n,(state_292(),(1n,({==},Q.forget(target(),state_292(),1n,program_292()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_294() -> D.Program(target(),state_294(),3n):
  Q.assemble(state_294(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,7,15,7,7},66,G.O{}},2n,target(),2n,(state_288(),(0n,({==},Q.forget(target(),state_288(),2n,program_288()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,7,15,7,7},65,G.I{}},0n,target(),2n,(state_125(),(1n,({==},Q.forget(target(),state_125(),2n,program_125()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,7,15,7,7},3,G.J{}},1n,target(),2n,(state_293(),(0n,({==},Q.forget(target(),state_293(),2n,program_293()))))))

def program_295() -> D.Program(target(),state_295(),1n):
  Q.assemble(state_295(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,3,3,0,1,0,1,3,3},0,G.Z{}},16n,target(),0n,(leaf_state_31(),(0n,({==},leaf_31())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_296() -> D.Program(target(),state_296(),2n):
  Q.assemble(state_296(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,3,7,7},8,G.I{}},10n,target(),1n,(state_295(),(1n,({==},Q.forget(target(),state_295(),1n,program_295()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,3,7,7},2,G.Z{}},16n,target(),1n,(state_291(),(0n,({==},Q.forget(target(),state_291(),1n,program_291()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_297() -> D.Program(target(),state_297(),2n):
  Q.assemble(state_297(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,1,3,3},8,G.O{}},2n,target(),1n,(state_295(),(0n,({==},Q.forget(target(),state_295(),1n,program_295()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,1,3,3},1,G.Z{}},16n,target(),1n,(state_292(),(0n,({==},Q.forget(target(),state_292(),1n,program_292()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_298() -> D.Program(target(),state_298(),3n):
  Q.assemble(state_298(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,3,7,7},10,G.O{}},2n,target(),2n,(state_296(),(0n,({==},Q.forget(target(),state_296(),2n,program_296()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,3,7,7},9,G.I{}},10n,target(),2n,(state_297(),(1n,({==},Q.forget(target(),state_297(),2n,program_297()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,3,7,7},3,G.Z{}},16n,target(),2n,(state_293(),(0n,({==},Q.forget(target(),state_293(),2n,program_293()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_299() -> D.Program(target(),state_299(),4n):
  Q.assemble(state_299(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},74,G.O{}},2n,target(),3n,(state_290(),(0n,({==},Q.forget(target(),state_290(),3n,program_290()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},73,G.I{}},0n,target(),3n,(state_128(),(1n,({==},Q.forget(target(),state_128(),3n,program_128()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},67,G.Z{}},16n,target(),3n,(state_294(),(0n,({==},Q.forget(target(),state_294(),3n,program_294()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,3,7,7},11,G.J{}},1n,target(),3n,(state_298(),(0n,({==},Q.forget(target(),state_298(),3n,program_298()))))))

def program_300() -> D.Program(target(),state_300(),1n):
  Q.assemble(state_300(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,15,7,7,7,3},0,G.J{}},10n,target(),0n,(leaf_state_13(),(1n,({==},leaf_13())))))

def program_301() -> D.Program(target(),state_301(),2n):
  Q.assemble(state_301(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,7,7,3},64,G.S{}},15n,target(),1n,(state_300(),(0n,({==},Q.forget(target(),state_300(),1n,program_300()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,7,7,3},4,G.J{}},10n,target(),1n,(state_49(),(1n,({==},Q.forget(target(),state_49(),1n,program_49()))))))

def program_302() -> D.Program(target(),state_302(),1n):
  Q.assemble(state_302(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,15,7,7,7,3},0,G.I{}},12n,target(),0n,(leaf_state_13(),(1n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_303() -> D.Program(target(),state_303(),2n):
  Q.assemble(state_303(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,7,3},64,G.I{}},12n,target(),1n,(state_300(),(0n,({==},Q.forget(target(),state_300(),1n,program_300()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,7,7,3},2,G.J{}},10n,target(),1n,(state_302(),(0n,({==},Q.forget(target(),state_302(),1n,program_302()))))))

def program_304() -> D.Program(target(),state_304(),2n):
  Q.assemble(state_304(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,7,7,3},4,G.I{}},12n,target(),1n,(state_49(),(1n,({==},Q.forget(target(),state_49(),1n,program_49()))))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,7,7,3},2,G.S{}},15n,target(),1n,(state_302(),(0n,({==},Q.forget(target(),state_302(),1n,program_302()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_305() -> D.Program(target(),state_305(),3n):
  Q.assemble(state_305(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,7,3},68,G.I{}},12n,target(),2n,(state_301(),(0n,({==},Q.forget(target(),state_301(),2n,program_301()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,7,3},66,G.S{}},15n,target(),2n,(state_303(),(0n,({==},Q.forget(target(),state_303(),2n,program_303()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,7,7,3},6,G.J{}},10n,target(),2n,(state_304(),(0n,({==},Q.forget(target(),state_304(),2n,program_304()))))))

def program_306() -> D.Program(target(),state_306(),1n):
  Q.assemble(state_306(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,7,3,0,0,1},0,G.O{}},7n,target(),0n,(leaf_state_13(),(0n,({==},leaf_13())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_307() -> D.Program(target(),state_307(),2n):
  Q.assemble(state_307(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,15,7,1,1,3},64,G.O{}},7n,target(),1n,(state_300(),(0n,({==},Q.forget(target(),state_300(),1n,program_300()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,15,7,1,1,3},1,G.J{}},10n,target(),1n,(state_306(),(1n,({==},Q.forget(target(),state_306(),1n,program_306()))))))

def program_308() -> D.Program(target(),state_308(),2n):
  Q.assemble(state_308(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,1,0,0,0,1},4,G.O{}},7n,target(),1n,(state_49(),(0n,({==},Q.forget(target(),state_49(),1n,program_49()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,1,3,1,0,0,0,1},1,G.S{}},15n,target(),1n,(state_306(),(0n,({==},Q.forget(target(),state_306(),1n,program_306()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_309() -> D.Program(target(),state_309(),3n):
  Q.assemble(state_309(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,1,1,3},68,G.O{}},7n,target(),2n,(state_301(),(0n,({==},Q.forget(target(),state_301(),2n,program_301()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,1,1,3},65,G.S{}},15n,target(),2n,(state_307(),(0n,({==},Q.forget(target(),state_307(),2n,program_307()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,15,3,7,3,1,1,1,3},5,G.J{}},10n,target(),2n,(state_308(),(1n,({==},Q.forget(target(),state_308(),2n,program_308()))))))

def program_310() -> D.Program(target(),state_310(),2n):
  Q.assemble(state_310(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,15,7,1,1,3},2,G.O{}},7n,target(),1n,(state_302(),(0n,({==},Q.forget(target(),state_302(),1n,program_302()))))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,15,7,1,1,3},1,G.I{}},12n,target(),1n,(state_306(),(1n,({==},Q.forget(target(),state_306(),1n,program_306()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_311() -> D.Program(target(),state_311(),3n):
  Q.assemble(state_311(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,1,1,3},66,G.O{}},7n,target(),2n,(state_303(),(0n,({==},Q.forget(target(),state_303(),2n,program_303()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,1,1,3},65,G.I{}},12n,target(),2n,(state_307(),(0n,({==},Q.forget(target(),state_307(),2n,program_307()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,15,7,1,1,3},3,G.J{}},10n,target(),2n,(state_310(),(0n,({==},Q.forget(target(),state_310(),2n,program_310()))))))

def program_312() -> D.Program(target(),state_312(),3n):
  Q.assemble(state_312(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,1,1,3},6,G.O{}},7n,target(),2n,(state_304(),(0n,({==},Q.forget(target(),state_304(),2n,program_304()))))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,1,1,3},5,G.I{}},12n,target(),2n,(state_308(),(1n,({==},Q.forget(target(),state_308(),2n,program_308()))))),
    Q.edge_from_success(G.Turn{G.Board{1,7,0,3,7,3,1,1,1,3},3,G.S{}},15n,target(),2n,(state_310(),(0n,({==},Q.forget(target(),state_310(),2n,program_310()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_313() -> D.Program(target(),state_313(),4n):
  Q.assemble(state_313(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},70,G.O{}},7n,target(),3n,(state_305(),(0n,({==},Q.forget(target(),state_305(),3n,program_305()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},69,G.I{}},12n,target(),3n,(state_309(),(0n,({==},Q.forget(target(),state_309(),3n,program_309()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},67,G.S{}},15n,target(),3n,(state_311(),(0n,({==},Q.forget(target(),state_311(),3n,program_311()))))),
    absent(3n),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,7,3,1,1,1,3},7,G.J{}},10n,target(),3n,(state_312(),(0n,({==},Q.forget(target(),state_312(),3n,program_312()))))))

def program_314() -> D.Program(target(),state_314(),1n):
  Q.assemble(state_314(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,1,3,3,3,3,0,1},0,G.Z{}},12n,target(),0n,(leaf_state_32(),(0n,({==},leaf_32())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_315() -> D.Program(target(),state_315(),1n):
  Q.assemble(state_315(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,3,3,1,0,1,3,3,0,1},0,G.S{}},13n,target(),0n,(leaf_state_41(),(0n,({==},leaf_41())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_316() -> D.Program(target(),state_316(),2n):
  Q.assemble(state_316(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,3,0,1},8,G.S{}},3n,target(),1n,(state_314(),(0n,({==},Q.forget(target(),state_314(),1n,program_314()))))),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,3,3,0,1},4,G.Z{}},1n,target(),1n,(state_315(),(0n,({==},Q.forget(target(),state_315(),1n,program_315()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_317() -> D.Program(target(),state_317(),1n):
  Q.assemble(state_317(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,7,7,7,7,1,3},0,G.I{}},10n,target(),0n,(leaf_state_32(),(1n,({==},leaf_32())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_318() -> D.Program(target(),state_318(),2n):
  Q.assemble(state_318(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,3,7,7,7,7,1,3},8,G.I{}},10n,target(),1n,(state_314(),(1n,({==},Q.forget(target(),state_314(),1n,program_314()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,3,7,7,7,7,1,3},2,G.Z{}},12n,target(),1n,(state_317(),(0n,({==},Q.forget(target(),state_317(),1n,program_317()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_319() -> D.Program(target(),state_319(),1n):
  Q.assemble(state_319(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,15,7,3,7,7,1,3},0,G.I{}},10n,target(),0n,(leaf_state_41(),(1n,({==},leaf_41())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_320() -> D.Program(target(),state_320(),2n):
  Q.assemble(state_320(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,7,7,1,3},4,G.I{}},10n,target(),1n,(state_315(),(1n,({==},Q.forget(target(),state_315(),1n,program_315()))))),
    Q.edge_from_success(G.Turn{G.Board{0,7,7,3,1,3,7,7,1,3},2,G.S{}},13n,target(),1n,(state_319(),(0n,({==},Q.forget(target(),state_319(),1n,program_319()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_321() -> D.Program(target(),state_321(),3n):
  Q.assemble(state_321(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,1,3},12,G.I{}},10n,target(),2n,(state_316(),(1n,({==},Q.forget(target(),state_316(),2n,program_316()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,1,3},10,G.S{}},3n,target(),2n,(state_318(),(0n,({==},Q.forget(target(),state_318(),2n,program_318()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,7,7,1,3},6,G.Z{}},1n,target(),2n,(state_320(),(0n,({==},Q.forget(target(),state_320(),2n,program_320()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_322() -> D.Program(target(),state_322(),1n):
  Q.assemble(state_322(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,3,3,3,3,1,0,1},0,G.S{}},17n,target(),0n,(leaf_state_30(),(0n,({==},leaf_30())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_323() -> D.Program(target(),state_323(),1n):
  Q.assemble(state_323(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,3,3,7,3,1},0,G.O{}},3n,target(),0n,(leaf_state_30(),(0n,({==},leaf_30())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_324() -> D.Program(target(),state_324(),2n):
  Q.assemble(state_324(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,3,3,1,0,1},4,G.O{}},3n,target(),1n,(state_322(),(0n,({==},Q.forget(target(),state_322(),1n,program_322()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,3,3,1,0,1},1,G.S{}},17n,target(),1n,(state_323(),(0n,({==},Q.forget(target(),state_323(),1n,program_323()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_325() -> D.Program(target(),state_325(),3n):
  Q.assemble(state_325(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,0,0,1},12,G.O{}},6n,target(),2n,(state_316(),(0n,({==},Q.forget(target(),state_316(),2n,program_316()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,0,0,1},9,G.S{}},7n,target(),2n,(state_297(),(0n,({==},Q.forget(target(),state_297(),2n,program_297()))))),
    Q.edge_from_success(G.Turn{G.Board{7,1,0,0,0,1,0,0,0,1},5,G.Z{}},5n,target(),2n,(state_324(),(0n,({==},Q.forget(target(),state_324(),2n,program_324()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_326() -> D.Program(target(),state_326(),1n):
  Q.assemble(state_326(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,7,7,7,7,15,7,3},0,G.I{}},10n,target(),0n,(leaf_state_30(),(1n,({==},leaf_30())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_327() -> D.Program(target(),state_327(),2n):
  Q.assemble(state_327(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,7,7,7,7,3,1,3},4,G.I{}},10n,target(),1n,(state_322(),(1n,({==},Q.forget(target(),state_322(),1n,program_322()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,7,7,7,7,3,1,3},2,G.S{}},17n,target(),1n,(state_326(),(0n,({==},Q.forget(target(),state_326(),1n,program_326()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_328() -> D.Program(target(),state_328(),2n):
  Q.assemble(state_328(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,15,7,3},2,G.O{}},3n,target(),1n,(state_326(),(0n,({==},Q.forget(target(),state_326(),1n,program_326()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,15,7,3},1,G.I{}},10n,target(),1n,(state_323(),(1n,({==},Q.forget(target(),state_323(),1n,program_323()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_329() -> D.Program(target(),state_329(),3n):
  Q.assemble(state_329(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,1,3},6,G.O{}},3n,target(),2n,(state_327(),(0n,({==},Q.forget(target(),state_327(),2n,program_327()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,1,3},5,G.I{}},10n,target(),2n,(state_324(),(1n,({==},Q.forget(target(),state_324(),2n,program_324()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,7,7,3,1,3},3,G.S{}},17n,target(),2n,(state_328(),(0n,({==},Q.forget(target(),state_328(),2n,program_328()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_330() -> D.Program(target(),state_330(),4n):
  Q.assemble(state_330(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},14,G.O{}},6n,target(),3n,(state_321(),(0n,({==},Q.forget(target(),state_321(),3n,program_321()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},13,G.I{}},10n,target(),3n,(state_325(),(1n,({==},Q.forget(target(),state_325(),3n,program_325()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},11,G.S{}},7n,target(),3n,(state_298(),(0n,({==},Q.forget(target(),state_298(),3n,program_298()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,1,1,1,3,1,1,1,3},7,G.Z{}},5n,target(),3n,(state_329(),(0n,({==},Q.forget(target(),state_329(),3n,program_329()))))),
    absent(3n),
    absent(3n),
    absent(3n))

def program_331() -> D.Program(target(),state_331(),5n):
  Q.assemble(state_331(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},78,G.O{}},7n,target(),4n,(state_283(),(0n,({==},Q.forget(target(),state_283(),4n,program_283()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},77,G.I{}},0n,target(),4n,(state_142(),(1n,({==},Q.forget(target(),state_142(),4n,program_142()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},75,G.S{}},7n,target(),4n,(state_299(),(0n,({==},Q.forget(target(),state_299(),4n,program_299()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},71,G.Z{}},13n,target(),4n,(state_313(),(0n,({==},Q.forget(target(),state_313(),4n,program_313()))))),
    absent(4n),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,1,1,3},15,G.J{}},1n,target(),4n,(state_330(),(0n,({==},Q.forget(target(),state_330(),4n,program_330()))))))

def program_332() -> D.Program(target(),state_332(),1n):
  Q.assemble(state_332(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{7,1,3,3,0,1,3,1,1,1},0,G.L{}},33n,target(),0n,(leaf_state_23(),(1n,({==},leaf_23())))),
    absent(0n))

def program_333() -> D.Program(target(),state_333(),1n):
  Q.assemble(state_333(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,7,3,3,3},0,G.Z{}},11n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_334() -> D.Program(target(),state_334(),2n):
  Q.assemble(state_334(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,3,3},32,G.Z{}},11n,target(),1n,(state_332(),(1n,({==},Q.forget(target(),state_332(),1n,program_332()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,3,3},8,G.L{}},33n,target(),1n,(state_333(),(0n,({==},Q.forget(target(),state_333(),1n,program_333()))))),
    absent(1n))

def program_335() -> D.Program(target(),state_335(),2n):
  Q.assemble(state_335(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,3,3},32,G.S{}},16n,target(),1n,(state_332(),(1n,({==},Q.forget(target(),state_332(),1n,program_332()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,3,3},4,G.L{}},33n,target(),1n,(state_53(),(0n,({==},Q.forget(target(),state_53(),1n,program_53()))))),
    absent(1n))

def program_336() -> D.Program(target(),state_336(),2n):
  Q.assemble(state_336(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,3,3},8,G.S{}},16n,target(),1n,(state_333(),(0n,({==},Q.forget(target(),state_333(),1n,program_333()))))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,3,3},4,G.Z{}},11n,target(),1n,(state_53(),(0n,({==},Q.forget(target(),state_53(),1n,program_53()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_337() -> D.Program(target(),state_337(),3n):
  Q.assemble(state_337(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,3,3},40,G.S{}},16n,target(),2n,(state_334(),(0n,({==},Q.forget(target(),state_334(),2n,program_334()))))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,3,3},36,G.Z{}},11n,target(),2n,(state_335(),(0n,({==},Q.forget(target(),state_335(),2n,program_335()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,3,3},12,G.L{}},33n,target(),2n,(state_336(),(0n,({==},Q.forget(target(),state_336(),2n,program_336()))))),
    absent(2n))

def program_338() -> D.Program(target(),state_338(),1n):
  Q.assemble(state_338(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,7,3,3,3},0,G.I{}},10n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_339() -> D.Program(target(),state_339(),2n):
  Q.assemble(state_339(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,3,3},32,G.I{}},10n,target(),1n,(state_332(),(1n,({==},Q.forget(target(),state_332(),1n,program_332()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,3,3},2,G.L{}},33n,target(),1n,(state_338(),(0n,({==},Q.forget(target(),state_338(),1n,program_338()))))),
    absent(1n))

def program_340() -> D.Program(target(),state_340(),2n):
  Q.assemble(state_340(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,3,3},8,G.I{}},10n,target(),1n,(state_333(),(0n,({==},Q.forget(target(),state_333(),1n,program_333()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,3,3},2,G.Z{}},11n,target(),1n,(state_338(),(0n,({==},Q.forget(target(),state_338(),1n,program_338()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_341() -> D.Program(target(),state_341(),3n):
  Q.assemble(state_341(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,3,3},40,G.I{}},10n,target(),2n,(state_334(),(0n,({==},Q.forget(target(),state_334(),2n,program_334()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,3,3},34,G.Z{}},11n,target(),2n,(state_339(),(0n,({==},Q.forget(target(),state_339(),2n,program_339()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,3,3},10,G.L{}},33n,target(),2n,(state_340(),(0n,({==},Q.forget(target(),state_340(),2n,program_340()))))),
    absent(2n))

def program_342() -> D.Program(target(),state_342(),2n):
  Q.assemble(state_342(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,3,3},4,G.I{}},10n,target(),1n,(state_53(),(0n,({==},Q.forget(target(),state_53(),1n,program_53()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,3,3},2,G.S{}},16n,target(),1n,(state_338(),(0n,({==},Q.forget(target(),state_338(),1n,program_338()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_343() -> D.Program(target(),state_343(),3n):
  Q.assemble(state_343(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,3,3},36,G.I{}},10n,target(),2n,(state_335(),(0n,({==},Q.forget(target(),state_335(),2n,program_335()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,3,3},34,G.S{}},16n,target(),2n,(state_339(),(0n,({==},Q.forget(target(),state_339(),2n,program_339()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,3,3},6,G.L{}},33n,target(),2n,(state_342(),(0n,({==},Q.forget(target(),state_342(),2n,program_342()))))),
    absent(2n))

def program_344() -> D.Program(target(),state_344(),3n):
  Q.assemble(state_344(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,3,3},12,G.I{}},10n,target(),2n,(state_336(),(0n,({==},Q.forget(target(),state_336(),2n,program_336()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,3,3},10,G.S{}},16n,target(),2n,(state_340(),(0n,({==},Q.forget(target(),state_340(),2n,program_340()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,3,3},6,G.Z{}},11n,target(),2n,(state_342(),(0n,({==},Q.forget(target(),state_342(),2n,program_342()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_345() -> D.Program(target(),state_345(),4n):
  Q.assemble(state_345(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},44,G.I{}},10n,target(),3n,(state_337(),(0n,({==},Q.forget(target(),state_337(),3n,program_337()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},42,G.S{}},16n,target(),3n,(state_341(),(0n,({==},Q.forget(target(),state_341(),3n,program_341()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},38,G.Z{}},11n,target(),3n,(state_343(),(0n,({==},Q.forget(target(),state_343(),3n,program_343()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,3,3},14,G.L{}},33n,target(),3n,(state_344(),(0n,({==},Q.forget(target(),state_344(),3n,program_344()))))),
    absent(3n))

def program_346() -> D.Program(target(),state_346(),1n):
  Q.assemble(state_346(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,7,3,0,0},0,G.O{}},8n,target(),0n,(leaf_state_23(),(2n,({==},leaf_23())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_347() -> D.Program(target(),state_347(),2n):
  Q.assemble(state_347(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,7,3,0,0},32,G.O{}},8n,target(),1n,(state_332(),(1n,({==},Q.forget(target(),state_332(),1n,program_332()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,7,3,0,0},1,G.L{}},33n,target(),1n,(state_346(),(0n,({==},Q.forget(target(),state_346(),1n,program_346()))))),
    absent(1n))

def program_348() -> D.Program(target(),state_348(),2n):
  Q.assemble(state_348(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,7,3,0,0},8,G.O{}},8n,target(),1n,(state_333(),(0n,({==},Q.forget(target(),state_333(),1n,program_333()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,7,3,0,0},1,G.Z{}},11n,target(),1n,(state_346(),(0n,({==},Q.forget(target(),state_346(),1n,program_346()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_349() -> D.Program(target(),state_349(),3n):
  Q.assemble(state_349(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,0,0},40,G.O{}},8n,target(),2n,(state_334(),(0n,({==},Q.forget(target(),state_334(),2n,program_334()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,0,0},33,G.Z{}},11n,target(),2n,(state_347(),(0n,({==},Q.forget(target(),state_347(),2n,program_347()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,7,3,0,0},9,G.L{}},33n,target(),2n,(state_348(),(0n,({==},Q.forget(target(),state_348(),2n,program_348()))))),
    absent(2n))

def program_350() -> D.Program(target(),state_350(),2n):
  Q.assemble(state_350(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,1,0,0,0},4,G.O{}},8n,target(),1n,(state_53(),(0n,({==},Q.forget(target(),state_53(),1n,program_53()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,15,15,3,1,0,0,0},1,G.S{}},16n,target(),1n,(state_346(),(0n,({==},Q.forget(target(),state_346(),1n,program_346()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_351() -> D.Program(target(),state_351(),3n):
  Q.assemble(state_351(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,0,0},36,G.O{}},8n,target(),2n,(state_335(),(0n,({==},Q.forget(target(),state_335(),2n,program_335()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,0,0},33,G.S{}},16n,target(),2n,(state_347(),(0n,({==},Q.forget(target(),state_347(),2n,program_347()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,3,7,7,1,3,1,0,0,0},5,G.L{}},33n,target(),2n,(state_350(),(0n,({==},Q.forget(target(),state_350(),2n,program_350()))))),
    absent(2n))

def program_352() -> D.Program(target(),state_352(),3n):
  Q.assemble(state_352(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,0,0},12,G.O{}},8n,target(),2n,(state_336(),(0n,({==},Q.forget(target(),state_336(),2n,program_336()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,0,0},9,G.S{}},16n,target(),2n,(state_348(),(0n,({==},Q.forget(target(),state_348(),2n,program_348()))))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,15,15,3,1,0,0,0},5,G.Z{}},11n,target(),2n,(state_350(),(0n,({==},Q.forget(target(),state_350(),2n,program_350()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_353() -> D.Program(target(),state_353(),4n):
  Q.assemble(state_353(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},44,G.O{}},8n,target(),3n,(state_337(),(0n,({==},Q.forget(target(),state_337(),3n,program_337()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},41,G.S{}},16n,target(),3n,(state_349(),(0n,({==},Q.forget(target(),state_349(),3n,program_349()))))),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},37,G.Z{}},11n,target(),3n,(state_351(),(0n,({==},Q.forget(target(),state_351(),3n,program_351()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{15,0,1,7,1,3,1,0,0,0},13,G.L{}},33n,target(),3n,(state_352(),(0n,({==},Q.forget(target(),state_352(),3n,program_352()))))),
    absent(3n))

def program_354() -> D.Program(target(),state_354(),2n):
  Q.assemble(state_354(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,7,3,0,0},2,G.O{}},8n,target(),1n,(state_338(),(0n,({==},Q.forget(target(),state_338(),1n,program_338()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,7,3,0,0},1,G.I{}},10n,target(),1n,(state_346(),(0n,({==},Q.forget(target(),state_346(),1n,program_346()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_355() -> D.Program(target(),state_355(),3n):
  Q.assemble(state_355(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,0,0},34,G.O{}},8n,target(),2n,(state_339(),(0n,({==},Q.forget(target(),state_339(),2n,program_339()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,0,0},33,G.I{}},10n,target(),2n,(state_347(),(0n,({==},Q.forget(target(),state_347(),2n,program_347()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,7,3,0,0},3,G.L{}},33n,target(),2n,(state_354(),(0n,({==},Q.forget(target(),state_354(),2n,program_354()))))),
    absent(2n))

def program_356() -> D.Program(target(),state_356(),3n):
  Q.assemble(state_356(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,0,0},10,G.O{}},8n,target(),2n,(state_340(),(0n,({==},Q.forget(target(),state_340(),2n,program_340()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,0,0},9,G.I{}},10n,target(),2n,(state_348(),(0n,({==},Q.forget(target(),state_348(),2n,program_348()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,7,3,0,0},3,G.Z{}},11n,target(),2n,(state_354(),(0n,({==},Q.forget(target(),state_354(),2n,program_354()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_357() -> D.Program(target(),state_357(),4n):
  Q.assemble(state_357(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},42,G.O{}},8n,target(),3n,(state_341(),(0n,({==},Q.forget(target(),state_341(),3n,program_341()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},41,G.I{}},10n,target(),3n,(state_349(),(0n,({==},Q.forget(target(),state_349(),3n,program_349()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},35,G.Z{}},11n,target(),3n,(state_355(),(0n,({==},Q.forget(target(),state_355(),3n,program_355()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,7,3,0,0},11,G.L{}},33n,target(),3n,(state_356(),(0n,({==},Q.forget(target(),state_356(),3n,program_356()))))),
    absent(3n))

def program_358() -> D.Program(target(),state_358(),3n):
  Q.assemble(state_358(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,0,0},6,G.O{}},8n,target(),2n,(state_342(),(0n,({==},Q.forget(target(),state_342(),2n,program_342()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,0,0},5,G.I{}},10n,target(),2n,(state_350(),(0n,({==},Q.forget(target(),state_350(),2n,program_350()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,15,15,3,1,0,0,0},3,G.S{}},16n,target(),2n,(state_354(),(0n,({==},Q.forget(target(),state_354(),2n,program_354()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_359() -> D.Program(target(),state_359(),4n):
  Q.assemble(state_359(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},38,G.O{}},8n,target(),3n,(state_343(),(0n,({==},Q.forget(target(),state_343(),3n,program_343()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},37,G.I{}},10n,target(),3n,(state_351(),(0n,({==},Q.forget(target(),state_351(),3n,program_351()))))),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},35,G.S{}},16n,target(),3n,(state_355(),(0n,({==},Q.forget(target(),state_355(),3n,program_355()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,3,7,7,1,3,1,0,0,0},7,G.L{}},33n,target(),3n,(state_358(),(0n,({==},Q.forget(target(),state_358(),3n,program_358()))))),
    absent(3n))

def program_360() -> D.Program(target(),state_360(),4n):
  Q.assemble(state_360(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},14,G.O{}},8n,target(),3n,(state_344(),(0n,({==},Q.forget(target(),state_344(),3n,program_344()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},13,G.I{}},10n,target(),3n,(state_352(),(0n,({==},Q.forget(target(),state_352(),3n,program_352()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},11,G.S{}},16n,target(),3n,(state_356(),(0n,({==},Q.forget(target(),state_356(),3n,program_356()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,15,15,3,1,0,0,0},7,G.Z{}},11n,target(),3n,(state_358(),(0n,({==},Q.forget(target(),state_358(),3n,program_358()))))),
    absent(3n),
    absent(3n),
    absent(3n))

def program_361() -> D.Program(target(),state_361(),5n):
  Q.assemble(state_361(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},46,G.O{}},8n,target(),4n,(state_345(),(0n,({==},Q.forget(target(),state_345(),4n,program_345()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},45,G.I{}},10n,target(),4n,(state_353(),(0n,({==},Q.forget(target(),state_353(),4n,program_353()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},43,G.S{}},16n,target(),4n,(state_357(),(0n,({==},Q.forget(target(),state_357(),4n,program_357()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},39,G.Z{}},11n,target(),4n,(state_359(),(0n,({==},Q.forget(target(),state_359(),4n,program_359()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,1,3,1,0,0,0},15,G.L{}},33n,target(),4n,(state_360(),(0n,({==},Q.forget(target(),state_360(),4n,program_360()))))),
    absent(4n))

def program_362() -> D.Program(target(),state_362(),6n):
  Q.assemble(state_362(),target(),5n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},110,G.O{}},7n,target(),5n,(state_31(),(0n,({==},Q.forget(target(),state_31(),5n,program_31()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},109,G.I{}},0n,target(),5n,(state_163(),(0n,({==},Q.forget(target(),state_163(),5n,program_163()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},107,G.S{}},7n,target(),5n,(state_236(),(0n,({==},Q.forget(target(),state_236(),5n,program_236()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},103,G.Z{}},13n,target(),5n,(state_275(),(0n,({==},Q.forget(target(),state_275(),5n,program_275()))))),
    absent(5n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},79,G.L{}},7n,target(),5n,(state_331(),(0n,({==},Q.forget(target(),state_331(),5n,program_331()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,0,1,3,1,0,0,0},47,G.J{}},12n,target(),5n,(state_361(),(0n,({==},Q.forget(target(),state_361(),5n,program_361()))))))

# Guarantees: The actual T/R180/column-four opening reaches this exact state with zero lines.
# Why it matters: The suffix witness needs an actual initial move.
law t24_prefix_reaches:
  H.GameHistory(prefix(),G.init(),start())

def t24_prefix_reaches():
  ({==},{==})

# Guarantees: One nonempty finite checked online return tree from this state has depth at most six and ends in one of the 41 explicit exhausted states.
# Why it matters: The prefix and witness cover every residual first-bag order after T24, while other initial draws and safe closure remain separate.
law t24_suffix_program:
  D.Program(target(),start(),6n)

def t24_suffix_program():
  program_362()
