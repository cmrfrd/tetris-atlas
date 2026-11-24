# Literal conditional next-bag response; see ../REFERENCE.md#literal-witnesses.
import Base
import ../Proofs/ReturnDag.bend as Q
import ../Tetris/Policy.bend as P
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Return.bend as R
import ../Tetris/ReturnDag.bend as D

def boundary() -> G.State:
  G.State{G.Board{0,0,0,0,3,7,7,7,15,7},0}

def start() -> G.State:
  G.State{G.Board{0,0,1,7,3,7,7,7,15,7},63}

def leaves() -> +List<G.State>:
  [G.State{G.Board{0,0,0,3,1,3,3,3,7,15},0}]

def target() -> R.ReturnTarget:
  R.Atlas{leaves()}

def prefix() -> +List<H.PlayRecord>:
  [H.PlayRecord{G.J{},G.R90{},2n,start(),0n}]


def absent(+depth: Nat) -> Q.EdgeProof(target(),None{},depth):
  (R.ReturnEdge{P.AtlasMove{G.R0{},0n},G.init(),R.Finish{}},({==},{==}))

def leaf_state_1() -> G.State:
  G.State{G.Board{0,0,0,3,1,3,3,3,7,15},0}

def leaf_1() -> Q.TreeProof(target(),leaf_state_1(),0n):
  (R.Finish{},({==},{==}))

def state_1() -> G.State:
  G.State{G.Board{0,1,1,15,7,15,15,15,31,63},32}

def state_2() -> G.State:
  G.State{G.Board{1,0,1,15,7,15,15,15,31,63},16}

def state_3() -> G.State:
  G.State{G.Board{0,0,1,31,15,31,31,31,63,127},48}

def state_4() -> G.State:
  G.State{G.Board{0,0,0,3,1,3,3,0,1,15},8}

def state_5() -> G.State:
  G.State{G.Board{0,1,1,15,7,15,15,3,7,63},40}

def state_6() -> G.State:
  G.State{G.Board{1,0,1,15,7,15,15,3,7,63},24}

def state_7() -> G.State:
  G.State{G.Board{0,0,1,31,15,31,31,7,15,127},56}

def state_8() -> G.State:
  G.State{G.Board{1,1,1,1,0,7,7,7,15,31},4}

def state_9() -> G.State:
  G.State{G.Board{0,1,1,3,1,15,15,15,31,63},36}

def state_10() -> G.State:
  G.State{G.Board{1,0,1,3,1,15,15,15,31,63},20}

def state_11() -> G.State:
  G.State{G.Board{0,0,1,7,3,31,31,31,63,127},52}

def state_12() -> G.State:
  G.State{G.Board{1,1,1,1,0,7,7,1,3,31},12}

def state_13() -> G.State:
  G.State{G.Board{0,1,1,3,1,15,15,3,7,63},44}

def state_14() -> G.State:
  G.State{G.Board{1,0,1,3,1,15,15,3,7,63},28}

def state_15() -> G.State:
  G.State{G.Board{0,0,1,7,3,31,31,7,15,127},60}

def state_16() -> G.State:
  G.State{G.Board{0,0,0,3,1,3,3,3,7,0},2}

def state_17() -> G.State:
  G.State{G.Board{0,1,1,15,7,15,15,15,31,3},34}

def state_18() -> G.State:
  G.State{G.Board{1,0,1,15,7,15,15,15,31,3},18}

def state_19() -> G.State:
  G.State{G.Board{0,0,1,31,15,31,31,31,63,7},50}

def state_20() -> G.State:
  G.State{G.Board{0,0,0,3,1,3,3,0,1,0},10}

def state_21() -> G.State:
  G.State{G.Board{0,1,1,15,7,15,15,3,7,3},42}

def state_22() -> G.State:
  G.State{G.Board{1,0,1,15,7,15,15,3,7,3},26}

def state_23() -> G.State:
  G.State{G.Board{0,0,1,31,15,31,31,7,15,7},58}

def state_24() -> G.State:
  G.State{G.Board{1,1,1,1,0,7,7,7,15,1},6}

def state_25() -> G.State:
  G.State{G.Board{0,1,1,3,1,15,15,15,31,3},38}

def state_26() -> G.State:
  G.State{G.Board{1,0,1,3,1,15,15,15,31,3},22}

def state_27() -> G.State:
  G.State{G.Board{0,0,1,7,3,31,31,31,63,7},54}

def state_28() -> G.State:
  G.State{G.Board{1,1,1,1,0,7,7,1,3,1},14}

def state_29() -> G.State:
  G.State{G.Board{0,1,1,3,1,15,15,3,7,3},46}

def state_30() -> G.State:
  G.State{G.Board{1,0,1,3,1,15,15,3,7,3},30}

def state_31() -> G.State:
  G.State{G.Board{0,0,1,7,3,31,31,7,15,7},62}

def state_32() -> G.State:
  G.State{G.Board{0,0,0,3,1,0,0,3,7,15},1}

def state_33() -> G.State:
  G.State{G.Board{0,1,1,15,7,3,3,15,31,63},33}

def state_34() -> G.State:
  G.State{G.Board{1,0,1,15,7,3,3,15,31,63},17}

def state_35() -> G.State:
  G.State{G.Board{0,0,1,31,15,7,7,31,63,127},49}

def state_36() -> G.State:
  G.State{G.Board{0,0,0,3,1,0,0,0,1,15},9}

def state_37() -> G.State:
  G.State{G.Board{0,1,1,15,7,3,3,3,7,63},41}

def state_38() -> G.State:
  G.State{G.Board{1,0,1,15,7,3,3,3,7,63},25}

def state_39() -> G.State:
  G.State{G.Board{0,0,1,31,15,7,7,7,15,127},57}

def state_40() -> G.State:
  G.State{G.Board{1,1,1,1,0,1,1,7,15,31},5}

def state_41() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,3,15,31,63},37}

def state_42() -> G.State:
  G.State{G.Board{1,0,1,3,1,3,3,15,31,63},21}

def state_43() -> G.State:
  G.State{G.Board{0,0,1,7,3,7,7,31,63,127},53}

def state_44() -> G.State:
  G.State{G.Board{1,1,1,1,0,1,1,1,3,31},13}

def state_45() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,3,3,7,63},45}

def state_46() -> G.State:
  G.State{G.Board{1,0,1,3,1,3,3,3,7,63},29}

def state_47() -> G.State:
  G.State{G.Board{0,0,1,7,3,7,7,7,15,127},61}

def state_48() -> G.State:
  G.State{G.Board{0,0,0,3,1,0,0,3,7,0},3}

def state_49() -> G.State:
  G.State{G.Board{0,1,1,15,7,3,3,15,31,3},35}

def state_50() -> G.State:
  G.State{G.Board{1,0,1,15,7,3,3,15,31,3},19}

def state_51() -> G.State:
  G.State{G.Board{0,0,1,31,15,7,7,31,63,7},51}

def state_52() -> G.State:
  G.State{G.Board{0,0,0,3,1,0,0,0,1,0},11}

def state_53() -> G.State:
  G.State{G.Board{0,1,1,15,7,3,3,3,7,3},43}

def state_54() -> G.State:
  G.State{G.Board{1,0,1,15,7,3,3,3,7,3},27}

def state_55() -> G.State:
  G.State{G.Board{0,0,1,31,15,7,7,7,15,7},59}

def state_56() -> G.State:
  G.State{G.Board{1,1,1,1,0,1,1,7,15,1},7}

def state_57() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,3,15,31,3},39}

def state_58() -> G.State:
  G.State{G.Board{1,0,1,3,1,3,3,15,31,3},23}

def state_59() -> G.State:
  G.State{G.Board{0,0,1,7,3,7,7,31,63,7},55}

def state_60() -> G.State:
  G.State{G.Board{1,1,1,1,0,1,1,1,3,1},15}

def state_61() -> G.State:
  G.State{G.Board{0,1,1,3,1,3,3,3,7,3},47}

def state_62() -> G.State:
  G.State{G.Board{1,0,1,3,1,3,3,3,7,3},31}

def state_63() -> G.State:
  G.State{G.Board{0,0,1,7,3,7,7,7,15,7},63}

def program_1() -> D.Program(target(),state_1(),1n):
  Q.assemble(state_1(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,15,31,63},0,G.L{}},20n,target(),0n,(leaf_state_1(),(2n,({==},leaf_1())))),
    absent(0n))

def program_2() -> D.Program(target(),state_2(),1n):
  Q.assemble(state_2(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,15,31,63},0,G.T{}},0n,target(),0n,(leaf_state_1(),(2n,({==},leaf_1())))),
    absent(0n),
    absent(0n))

def program_3() -> D.Program(target(),state_3(),2n):
  Q.assemble(state_3(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,31,63,127},32,G.T{}},0n,target(),1n,(state_1(),(1n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,31,63,127},16,G.L{}},20n,target(),1n,(state_2(),(1n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n))

def program_4() -> D.Program(target(),state_4(),1n):
  Q.assemble(state_4(),target(),0n,{==},
    absent(0n),
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,3,3,0,1,15},0,G.Z{}},17n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n))

def program_5() -> D.Program(target(),state_5(),2n):
  Q.assemble(state_5(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,3,7,63},32,G.Z{}},17n,target(),1n,(state_1(),(0n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,3,7,63},8,G.L{}},20n,target(),1n,(state_4(),(2n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    absent(1n))

def program_6() -> D.Program(target(),state_6(),2n):
  Q.assemble(state_6(),target(),1n,{==},
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,3,7,63},16,G.Z{}},17n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,3,7,63},8,G.T{}},0n,target(),1n,(state_4(),(2n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    absent(1n),
    absent(1n))

def program_7() -> D.Program(target(),state_7(),3n):
  Q.assemble(state_7(),target(),2n,{==},
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,127},48,G.Z{}},17n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,127},40,G.T{}},0n,target(),2n,(state_5(),(1n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,127},24,G.L{}},20n,target(),2n,(state_6(),(1n,({==},Q.forget(target(),state_6(),2n,program_6()))))),
    absent(2n))

def program_8() -> D.Program(target(),state_8(),1n):
  Q.assemble(state_8(),target(),0n,{==},
    absent(0n),
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,7,15,31},0,G.S{}},13n,target(),0n,(leaf_state_1(),(1n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_9() -> D.Program(target(),state_9(),2n):
  Q.assemble(state_9(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,15,31,63},32,G.S{}},13n,target(),1n,(state_1(),(0n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,15,31,63},4,G.L{}},20n,target(),1n,(state_8(),(1n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    absent(1n))

def program_10() -> D.Program(target(),state_10(),2n):
  Q.assemble(state_10(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,15,31,63},16,G.S{}},13n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,15,31,63},4,G.T{}},0n,target(),1n,(state_8(),(1n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    absent(1n),
    absent(1n))

def program_11() -> D.Program(target(),state_11(),3n):
  Q.assemble(state_11(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,127},48,G.S{}},13n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,127},36,G.T{}},0n,target(),2n,(state_9(),(1n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,127},20,G.L{}},20n,target(),2n,(state_10(),(1n,({==},Q.forget(target(),state_10(),2n,program_10()))))),
    absent(2n))

def program_12() -> D.Program(target(),state_12(),2n):
  Q.assemble(state_12(),target(),1n,{==},
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,1,3,31},8,G.S{}},13n,target(),1n,(state_4(),(1n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,1,3,31},4,G.Z{}},17n,target(),1n,(state_8(),(0n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_13() -> D.Program(target(),state_13(),3n):
  Q.assemble(state_13(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,63},40,G.S{}},13n,target(),2n,(state_5(),(0n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,63},36,G.Z{}},17n,target(),2n,(state_9(),(0n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,63},12,G.L{}},20n,target(),2n,(state_12(),(1n,({==},Q.forget(target(),state_12(),2n,program_12()))))),
    absent(2n))

def program_14() -> D.Program(target(),state_14(),3n):
  Q.assemble(state_14(),target(),2n,{==},
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,63},24,G.S{}},13n,target(),2n,(state_6(),(0n,({==},Q.forget(target(),state_6(),2n,program_6()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,63},20,G.Z{}},17n,target(),2n,(state_10(),(0n,({==},Q.forget(target(),state_10(),2n,program_10()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,63},12,G.T{}},0n,target(),2n,(state_12(),(1n,({==},Q.forget(target(),state_12(),2n,program_12()))))),
    absent(2n),
    absent(2n))

def program_15() -> D.Program(target(),state_15(),4n):
  Q.assemble(state_15(),target(),3n,{==},
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,127},56,G.S{}},13n,target(),3n,(state_7(),(0n,({==},Q.forget(target(),state_7(),3n,program_7()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,127},52,G.Z{}},17n,target(),3n,(state_11(),(0n,({==},Q.forget(target(),state_11(),3n,program_11()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,127},44,G.T{}},0n,target(),3n,(state_13(),(1n,({==},Q.forget(target(),state_13(),3n,program_13()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,127},28,G.L{}},20n,target(),3n,(state_14(),(1n,({==},Q.forget(target(),state_14(),3n,program_14()))))),
    absent(3n))

def program_16() -> D.Program(target(),state_16(),1n):
  Q.assemble(state_16(),target(),0n,{==},
    absent(0n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,3,3,3,7,0},0,G.I{}},19n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_17() -> D.Program(target(),state_17(),2n):
  Q.assemble(state_17(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,15,31,3},32,G.I{}},19n,target(),1n,(state_1(),(0n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,15,31,3},2,G.L{}},20n,target(),1n,(state_16(),(2n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n))

def program_18() -> D.Program(target(),state_18(),2n):
  Q.assemble(state_18(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,15,31,3},16,G.I{}},19n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,15,31,3},2,G.T{}},0n,target(),1n,(state_16(),(2n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n),
    absent(1n))

def program_19() -> D.Program(target(),state_19(),3n):
  Q.assemble(state_19(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,31,63,7},48,G.I{}},19n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,31,63,7},34,G.T{}},0n,target(),2n,(state_17(),(1n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,31,63,7},18,G.L{}},20n,target(),2n,(state_18(),(1n,({==},Q.forget(target(),state_18(),2n,program_18()))))),
    absent(2n))

def program_20() -> D.Program(target(),state_20(),2n):
  Q.assemble(state_20(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,3,3,0,1,0},8,G.I{}},19n,target(),1n,(state_4(),(0n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,3,3,0,1,0},2,G.Z{}},17n,target(),1n,(state_16(),(0n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_21() -> D.Program(target(),state_21(),3n):
  Q.assemble(state_21(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,3,7,3},40,G.I{}},19n,target(),2n,(state_5(),(0n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,3,7,3},34,G.Z{}},17n,target(),2n,(state_17(),(0n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,15,15,3,7,3},10,G.L{}},20n,target(),2n,(state_20(),(2n,({==},Q.forget(target(),state_20(),2n,program_20()))))),
    absent(2n))

def program_22() -> D.Program(target(),state_22(),3n):
  Q.assemble(state_22(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,3,7,3},24,G.I{}},19n,target(),2n,(state_6(),(0n,({==},Q.forget(target(),state_6(),2n,program_6()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,3,7,3},18,G.Z{}},17n,target(),2n,(state_18(),(0n,({==},Q.forget(target(),state_18(),2n,program_18()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,15,15,3,7,3},10,G.T{}},0n,target(),2n,(state_20(),(2n,({==},Q.forget(target(),state_20(),2n,program_20()))))),
    absent(2n),
    absent(2n))

def program_23() -> D.Program(target(),state_23(),4n):
  Q.assemble(state_23(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,7},56,G.I{}},19n,target(),3n,(state_7(),(0n,({==},Q.forget(target(),state_7(),3n,program_7()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,7},50,G.Z{}},17n,target(),3n,(state_19(),(0n,({==},Q.forget(target(),state_19(),3n,program_19()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,7},42,G.T{}},0n,target(),3n,(state_21(),(1n,({==},Q.forget(target(),state_21(),3n,program_21()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,31,31,7,15,7},26,G.L{}},20n,target(),3n,(state_22(),(1n,({==},Q.forget(target(),state_22(),3n,program_22()))))),
    absent(3n))

def program_24() -> D.Program(target(),state_24(),2n):
  Q.assemble(state_24(),target(),1n,{==},
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,7,15,1},4,G.I{}},19n,target(),1n,(state_8(),(0n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,7,15,1},2,G.S{}},13n,target(),1n,(state_16(),(1n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_25() -> D.Program(target(),state_25(),3n):
  Q.assemble(state_25(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,15,31,3},36,G.I{}},19n,target(),2n,(state_9(),(0n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,15,31,3},34,G.S{}},13n,target(),2n,(state_17(),(0n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,15,31,3},6,G.L{}},20n,target(),2n,(state_24(),(1n,({==},Q.forget(target(),state_24(),2n,program_24()))))),
    absent(2n))

def program_26() -> D.Program(target(),state_26(),3n):
  Q.assemble(state_26(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,15,31,3},20,G.I{}},19n,target(),2n,(state_10(),(0n,({==},Q.forget(target(),state_10(),2n,program_10()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,15,31,3},18,G.S{}},13n,target(),2n,(state_18(),(0n,({==},Q.forget(target(),state_18(),2n,program_18()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,15,31,3},6,G.T{}},0n,target(),2n,(state_24(),(1n,({==},Q.forget(target(),state_24(),2n,program_24()))))),
    absent(2n),
    absent(2n))

def program_27() -> D.Program(target(),state_27(),4n):
  Q.assemble(state_27(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,7},52,G.I{}},19n,target(),3n,(state_11(),(0n,({==},Q.forget(target(),state_11(),3n,program_11()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,7},50,G.S{}},13n,target(),3n,(state_19(),(0n,({==},Q.forget(target(),state_19(),3n,program_19()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,7},38,G.T{}},0n,target(),3n,(state_25(),(1n,({==},Q.forget(target(),state_25(),3n,program_25()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,31,63,7},22,G.L{}},20n,target(),3n,(state_26(),(1n,({==},Q.forget(target(),state_26(),3n,program_26()))))),
    absent(3n))

def program_28() -> D.Program(target(),state_28(),3n):
  Q.assemble(state_28(),target(),2n,{==},
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,1,3,1},12,G.I{}},19n,target(),2n,(state_12(),(0n,({==},Q.forget(target(),state_12(),2n,program_12()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,1,3,1},10,G.S{}},13n,target(),2n,(state_20(),(1n,({==},Q.forget(target(),state_20(),2n,program_20()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,7,7,1,3,1},6,G.Z{}},17n,target(),2n,(state_24(),(0n,({==},Q.forget(target(),state_24(),2n,program_24()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_29() -> D.Program(target(),state_29(),4n):
  Q.assemble(state_29(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,3},44,G.I{}},19n,target(),3n,(state_13(),(0n,({==},Q.forget(target(),state_13(),3n,program_13()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,3},42,G.S{}},13n,target(),3n,(state_21(),(0n,({==},Q.forget(target(),state_21(),3n,program_21()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,3},38,G.Z{}},17n,target(),3n,(state_25(),(0n,({==},Q.forget(target(),state_25(),3n,program_25()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,15,15,3,7,3},14,G.L{}},20n,target(),3n,(state_28(),(1n,({==},Q.forget(target(),state_28(),3n,program_28()))))),
    absent(3n))

def program_30() -> D.Program(target(),state_30(),4n):
  Q.assemble(state_30(),target(),3n,{==},
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,3},28,G.I{}},19n,target(),3n,(state_14(),(0n,({==},Q.forget(target(),state_14(),3n,program_14()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,3},26,G.S{}},13n,target(),3n,(state_22(),(0n,({==},Q.forget(target(),state_22(),3n,program_22()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,3},22,G.Z{}},17n,target(),3n,(state_26(),(0n,({==},Q.forget(target(),state_26(),3n,program_26()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,15,15,3,7,3},14,G.T{}},0n,target(),3n,(state_28(),(1n,({==},Q.forget(target(),state_28(),3n,program_28()))))),
    absent(3n),
    absent(3n))

def program_31() -> D.Program(target(),state_31(),5n):
  Q.assemble(state_31(),target(),4n,{==},
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,7},60,G.I{}},19n,target(),4n,(state_15(),(0n,({==},Q.forget(target(),state_15(),4n,program_15()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,7},58,G.S{}},13n,target(),4n,(state_23(),(0n,({==},Q.forget(target(),state_23(),4n,program_23()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,7},54,G.Z{}},17n,target(),4n,(state_27(),(0n,({==},Q.forget(target(),state_27(),4n,program_27()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,7},46,G.T{}},0n,target(),4n,(state_29(),(1n,({==},Q.forget(target(),state_29(),4n,program_29()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,31,31,7,15,7},30,G.L{}},20n,target(),4n,(state_30(),(1n,({==},Q.forget(target(),state_30(),4n,program_30()))))),
    absent(4n))

def program_32() -> D.Program(target(),state_32(),1n):
  Q.assemble(state_32(),target(),0n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,3,7,15},0,G.O{}},5n,target(),0n,(leaf_state_1(),(0n,({==},leaf_1())))),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n),
    absent(0n))

def program_33() -> D.Program(target(),state_33(),2n):
  Q.assemble(state_33(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,15,31,63},32,G.O{}},5n,target(),1n,(state_1(),(0n,({==},Q.forget(target(),state_1(),1n,program_1()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,15,31,63},1,G.L{}},20n,target(),1n,(state_32(),(2n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    absent(1n))

def program_34() -> D.Program(target(),state_34(),2n):
  Q.assemble(state_34(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,15,31,63},16,G.O{}},5n,target(),1n,(state_2(),(0n,({==},Q.forget(target(),state_2(),1n,program_2()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,15,31,63},1,G.T{}},0n,target(),1n,(state_32(),(2n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    absent(1n),
    absent(1n))

def program_35() -> D.Program(target(),state_35(),3n):
  Q.assemble(state_35(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,127},48,G.O{}},5n,target(),2n,(state_3(),(0n,({==},Q.forget(target(),state_3(),2n,program_3()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,127},33,G.T{}},0n,target(),2n,(state_33(),(1n,({==},Q.forget(target(),state_33(),2n,program_33()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,127},17,G.L{}},20n,target(),2n,(state_34(),(1n,({==},Q.forget(target(),state_34(),2n,program_34()))))),
    absent(2n))

def program_36() -> D.Program(target(),state_36(),2n):
  Q.assemble(state_36(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,0,1,15},8,G.O{}},5n,target(),1n,(state_4(),(0n,({==},Q.forget(target(),state_4(),1n,program_4()))))),
    absent(1n),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,0,1,15},1,G.Z{}},17n,target(),1n,(state_32(),(0n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    absent(1n),
    absent(1n),
    absent(1n))

def program_37() -> D.Program(target(),state_37(),3n):
  Q.assemble(state_37(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,63},40,G.O{}},5n,target(),2n,(state_5(),(0n,({==},Q.forget(target(),state_5(),2n,program_5()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,63},33,G.Z{}},17n,target(),2n,(state_33(),(0n,({==},Q.forget(target(),state_33(),2n,program_33()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,63},9,G.L{}},20n,target(),2n,(state_36(),(2n,({==},Q.forget(target(),state_36(),2n,program_36()))))),
    absent(2n))

def program_38() -> D.Program(target(),state_38(),3n):
  Q.assemble(state_38(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,63},24,G.O{}},5n,target(),2n,(state_6(),(0n,({==},Q.forget(target(),state_6(),2n,program_6()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,63},17,G.Z{}},17n,target(),2n,(state_34(),(0n,({==},Q.forget(target(),state_34(),2n,program_34()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,63},9,G.T{}},0n,target(),2n,(state_36(),(2n,({==},Q.forget(target(),state_36(),2n,program_36()))))),
    absent(2n),
    absent(2n))

def program_39() -> D.Program(target(),state_39(),4n):
  Q.assemble(state_39(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,127},56,G.O{}},5n,target(),3n,(state_7(),(0n,({==},Q.forget(target(),state_7(),3n,program_7()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,127},49,G.Z{}},17n,target(),3n,(state_35(),(0n,({==},Q.forget(target(),state_35(),3n,program_35()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,127},41,G.T{}},0n,target(),3n,(state_37(),(1n,({==},Q.forget(target(),state_37(),3n,program_37()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,127},25,G.L{}},20n,target(),3n,(state_38(),(1n,({==},Q.forget(target(),state_38(),3n,program_38()))))),
    absent(3n))

def program_40() -> D.Program(target(),state_40(),2n):
  Q.assemble(state_40(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,7,15,31},4,G.O{}},5n,target(),1n,(state_8(),(0n,({==},Q.forget(target(),state_8(),1n,program_8()))))),
    absent(1n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,7,15,31},1,G.S{}},13n,target(),1n,(state_32(),(1n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_41() -> D.Program(target(),state_41(),3n):
  Q.assemble(state_41(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,63},36,G.O{}},5n,target(),2n,(state_9(),(0n,({==},Q.forget(target(),state_9(),2n,program_9()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,63},33,G.S{}},13n,target(),2n,(state_33(),(0n,({==},Q.forget(target(),state_33(),2n,program_33()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,63},5,G.L{}},20n,target(),2n,(state_40(),(1n,({==},Q.forget(target(),state_40(),2n,program_40()))))),
    absent(2n))

def program_42() -> D.Program(target(),state_42(),3n):
  Q.assemble(state_42(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,63},20,G.O{}},5n,target(),2n,(state_10(),(0n,({==},Q.forget(target(),state_10(),2n,program_10()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,63},17,G.S{}},13n,target(),2n,(state_34(),(0n,({==},Q.forget(target(),state_34(),2n,program_34()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,63},5,G.T{}},0n,target(),2n,(state_40(),(1n,({==},Q.forget(target(),state_40(),2n,program_40()))))),
    absent(2n),
    absent(2n))

def program_43() -> D.Program(target(),state_43(),4n):
  Q.assemble(state_43(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,127},52,G.O{}},5n,target(),3n,(state_11(),(0n,({==},Q.forget(target(),state_11(),3n,program_11()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,127},49,G.S{}},13n,target(),3n,(state_35(),(0n,({==},Q.forget(target(),state_35(),3n,program_35()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,127},37,G.T{}},0n,target(),3n,(state_41(),(1n,({==},Q.forget(target(),state_41(),3n,program_41()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,127},21,G.L{}},20n,target(),3n,(state_42(),(1n,({==},Q.forget(target(),state_42(),3n,program_42()))))),
    absent(3n))

def program_44() -> D.Program(target(),state_44(),3n):
  Q.assemble(state_44(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,31},12,G.O{}},5n,target(),2n,(state_12(),(0n,({==},Q.forget(target(),state_12(),2n,program_12()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,31},9,G.S{}},13n,target(),2n,(state_36(),(1n,({==},Q.forget(target(),state_36(),2n,program_36()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,31},5,G.Z{}},17n,target(),2n,(state_40(),(0n,({==},Q.forget(target(),state_40(),2n,program_40()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_45() -> D.Program(target(),state_45(),4n):
  Q.assemble(state_45(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,63},44,G.O{}},5n,target(),3n,(state_13(),(0n,({==},Q.forget(target(),state_13(),3n,program_13()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,63},41,G.S{}},13n,target(),3n,(state_37(),(0n,({==},Q.forget(target(),state_37(),3n,program_37()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,63},37,G.Z{}},17n,target(),3n,(state_41(),(0n,({==},Q.forget(target(),state_41(),3n,program_41()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,63},13,G.L{}},20n,target(),3n,(state_44(),(1n,({==},Q.forget(target(),state_44(),3n,program_44()))))),
    absent(3n))

def program_46() -> D.Program(target(),state_46(),4n):
  Q.assemble(state_46(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,63},28,G.O{}},5n,target(),3n,(state_14(),(0n,({==},Q.forget(target(),state_14(),3n,program_14()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,63},25,G.S{}},13n,target(),3n,(state_38(),(0n,({==},Q.forget(target(),state_38(),3n,program_38()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,63},21,G.Z{}},17n,target(),3n,(state_42(),(0n,({==},Q.forget(target(),state_42(),3n,program_42()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,63},13,G.T{}},0n,target(),3n,(state_44(),(1n,({==},Q.forget(target(),state_44(),3n,program_44()))))),
    absent(3n),
    absent(3n))

def program_47() -> D.Program(target(),state_47(),5n):
  Q.assemble(state_47(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,127},60,G.O{}},5n,target(),4n,(state_15(),(0n,({==},Q.forget(target(),state_15(),4n,program_15()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,127},57,G.S{}},13n,target(),4n,(state_39(),(0n,({==},Q.forget(target(),state_39(),4n,program_39()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,127},53,G.Z{}},17n,target(),4n,(state_43(),(0n,({==},Q.forget(target(),state_43(),4n,program_43()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,127},45,G.T{}},0n,target(),4n,(state_45(),(1n,({==},Q.forget(target(),state_45(),4n,program_45()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,127},29,G.L{}},20n,target(),4n,(state_46(),(1n,({==},Q.forget(target(),state_46(),4n,program_46()))))),
    absent(4n))

def program_48() -> D.Program(target(),state_48(),2n):
  Q.assemble(state_48(),target(),1n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,3,7,0},2,G.O{}},5n,target(),1n,(state_16(),(0n,({==},Q.forget(target(),state_16(),1n,program_16()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,3,7,0},1,G.I{}},19n,target(),1n,(state_32(),(0n,({==},Q.forget(target(),state_32(),1n,program_32()))))),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n),
    absent(1n))

def program_49() -> D.Program(target(),state_49(),3n):
  Q.assemble(state_49(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,15,31,3},34,G.O{}},5n,target(),2n,(state_17(),(0n,({==},Q.forget(target(),state_17(),2n,program_17()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,15,31,3},33,G.I{}},19n,target(),2n,(state_33(),(0n,({==},Q.forget(target(),state_33(),2n,program_33()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,15,31,3},3,G.L{}},20n,target(),2n,(state_48(),(2n,({==},Q.forget(target(),state_48(),2n,program_48()))))),
    absent(2n))

def program_50() -> D.Program(target(),state_50(),3n):
  Q.assemble(state_50(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,15,31,3},18,G.O{}},5n,target(),2n,(state_18(),(0n,({==},Q.forget(target(),state_18(),2n,program_18()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,15,31,3},17,G.I{}},19n,target(),2n,(state_34(),(0n,({==},Q.forget(target(),state_34(),2n,program_34()))))),
    absent(2n),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,15,31,3},3,G.T{}},0n,target(),2n,(state_48(),(2n,({==},Q.forget(target(),state_48(),2n,program_48()))))),
    absent(2n),
    absent(2n))

def program_51() -> D.Program(target(),state_51(),4n):
  Q.assemble(state_51(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,7},50,G.O{}},5n,target(),3n,(state_19(),(0n,({==},Q.forget(target(),state_19(),3n,program_19()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,7},49,G.I{}},19n,target(),3n,(state_35(),(0n,({==},Q.forget(target(),state_35(),3n,program_35()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,7},35,G.T{}},0n,target(),3n,(state_49(),(1n,({==},Q.forget(target(),state_49(),3n,program_49()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,31,63,7},19,G.L{}},20n,target(),3n,(state_50(),(1n,({==},Q.forget(target(),state_50(),3n,program_50()))))),
    absent(3n))

def program_52() -> D.Program(target(),state_52(),3n):
  Q.assemble(state_52(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,0,1,0},10,G.O{}},5n,target(),2n,(state_20(),(0n,({==},Q.forget(target(),state_20(),2n,program_20()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,0,1,0},9,G.I{}},19n,target(),2n,(state_36(),(0n,({==},Q.forget(target(),state_36(),2n,program_36()))))),
    absent(2n),
    Q.edge_from_success(G.Turn{G.Board{0,0,0,3,1,0,0,0,1,0},3,G.Z{}},17n,target(),2n,(state_48(),(0n,({==},Q.forget(target(),state_48(),2n,program_48()))))),
    absent(2n),
    absent(2n),
    absent(2n))

def program_53() -> D.Program(target(),state_53(),4n):
  Q.assemble(state_53(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,3},42,G.O{}},5n,target(),3n,(state_21(),(0n,({==},Q.forget(target(),state_21(),3n,program_21()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,3},41,G.I{}},19n,target(),3n,(state_37(),(0n,({==},Q.forget(target(),state_37(),3n,program_37()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,3},35,G.Z{}},17n,target(),3n,(state_49(),(0n,({==},Q.forget(target(),state_49(),3n,program_49()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,15,7,3,3,3,7,3},11,G.L{}},20n,target(),3n,(state_52(),(2n,({==},Q.forget(target(),state_52(),3n,program_52()))))),
    absent(3n))

def program_54() -> D.Program(target(),state_54(),4n):
  Q.assemble(state_54(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,3},26,G.O{}},5n,target(),3n,(state_22(),(0n,({==},Q.forget(target(),state_22(),3n,program_22()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,3},25,G.I{}},19n,target(),3n,(state_38(),(0n,({==},Q.forget(target(),state_38(),3n,program_38()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,3},19,G.Z{}},17n,target(),3n,(state_50(),(0n,({==},Q.forget(target(),state_50(),3n,program_50()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,15,7,3,3,3,7,3},11,G.T{}},0n,target(),3n,(state_52(),(2n,({==},Q.forget(target(),state_52(),3n,program_52()))))),
    absent(3n),
    absent(3n))

def program_55() -> D.Program(target(),state_55(),5n):
  Q.assemble(state_55(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,7},58,G.O{}},5n,target(),4n,(state_23(),(0n,({==},Q.forget(target(),state_23(),4n,program_23()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,7},57,G.I{}},19n,target(),4n,(state_39(),(0n,({==},Q.forget(target(),state_39(),4n,program_39()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,7},51,G.Z{}},17n,target(),4n,(state_51(),(0n,({==},Q.forget(target(),state_51(),4n,program_51()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,7},43,G.T{}},0n,target(),4n,(state_53(),(1n,({==},Q.forget(target(),state_53(),4n,program_53()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,31,15,7,7,7,15,7},27,G.L{}},20n,target(),4n,(state_54(),(1n,({==},Q.forget(target(),state_54(),4n,program_54()))))),
    absent(4n))

def program_56() -> D.Program(target(),state_56(),3n):
  Q.assemble(state_56(),target(),2n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,7,15,1},6,G.O{}},5n,target(),2n,(state_24(),(0n,({==},Q.forget(target(),state_24(),2n,program_24()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,7,15,1},5,G.I{}},19n,target(),2n,(state_40(),(0n,({==},Q.forget(target(),state_40(),2n,program_40()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,7,15,1},3,G.S{}},13n,target(),2n,(state_48(),(1n,({==},Q.forget(target(),state_48(),2n,program_48()))))),
    absent(2n),
    absent(2n),
    absent(2n),
    absent(2n))

def program_57() -> D.Program(target(),state_57(),4n):
  Q.assemble(state_57(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,3},38,G.O{}},5n,target(),3n,(state_25(),(0n,({==},Q.forget(target(),state_25(),3n,program_25()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,3},37,G.I{}},19n,target(),3n,(state_41(),(0n,({==},Q.forget(target(),state_41(),3n,program_41()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,3},35,G.S{}},13n,target(),3n,(state_49(),(0n,({==},Q.forget(target(),state_49(),3n,program_49()))))),
    absent(3n),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,15,31,3},7,G.L{}},20n,target(),3n,(state_56(),(1n,({==},Q.forget(target(),state_56(),3n,program_56()))))),
    absent(3n))

def program_58() -> D.Program(target(),state_58(),4n):
  Q.assemble(state_58(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,3},22,G.O{}},5n,target(),3n,(state_26(),(0n,({==},Q.forget(target(),state_26(),3n,program_26()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,3},21,G.I{}},19n,target(),3n,(state_42(),(0n,({==},Q.forget(target(),state_42(),3n,program_42()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,3},19,G.S{}},13n,target(),3n,(state_50(),(0n,({==},Q.forget(target(),state_50(),3n,program_50()))))),
    absent(3n),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,15,31,3},7,G.T{}},0n,target(),3n,(state_56(),(1n,({==},Q.forget(target(),state_56(),3n,program_56()))))),
    absent(3n),
    absent(3n))

def program_59() -> D.Program(target(),state_59(),5n):
  Q.assemble(state_59(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,7},54,G.O{}},5n,target(),4n,(state_27(),(0n,({==},Q.forget(target(),state_27(),4n,program_27()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,7},53,G.I{}},19n,target(),4n,(state_43(),(0n,({==},Q.forget(target(),state_43(),4n,program_43()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,7},51,G.S{}},13n,target(),4n,(state_51(),(0n,({==},Q.forget(target(),state_51(),4n,program_51()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,7},39,G.T{}},0n,target(),4n,(state_57(),(1n,({==},Q.forget(target(),state_57(),4n,program_57()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,31,63,7},23,G.L{}},20n,target(),4n,(state_58(),(1n,({==},Q.forget(target(),state_58(),4n,program_58()))))),
    absent(4n))

def program_60() -> D.Program(target(),state_60(),4n):
  Q.assemble(state_60(),target(),3n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,1},14,G.O{}},5n,target(),3n,(state_28(),(0n,({==},Q.forget(target(),state_28(),3n,program_28()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,1},13,G.I{}},19n,target(),3n,(state_44(),(0n,({==},Q.forget(target(),state_44(),3n,program_44()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,1},11,G.S{}},13n,target(),3n,(state_52(),(1n,({==},Q.forget(target(),state_52(),3n,program_52()))))),
    Q.edge_from_success(G.Turn{G.Board{1,1,1,1,0,1,1,1,3,1},7,G.Z{}},17n,target(),3n,(state_56(),(0n,({==},Q.forget(target(),state_56(),3n,program_56()))))),
    absent(3n),
    absent(3n),
    absent(3n))

def program_61() -> D.Program(target(),state_61(),5n):
  Q.assemble(state_61(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,3},46,G.O{}},5n,target(),4n,(state_29(),(0n,({==},Q.forget(target(),state_29(),4n,program_29()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,3},45,G.I{}},19n,target(),4n,(state_45(),(0n,({==},Q.forget(target(),state_45(),4n,program_45()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,3},43,G.S{}},13n,target(),4n,(state_53(),(0n,({==},Q.forget(target(),state_53(),4n,program_53()))))),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,3},39,G.Z{}},17n,target(),4n,(state_57(),(0n,({==},Q.forget(target(),state_57(),4n,program_57()))))),
    absent(4n),
    Q.edge_from_success(G.Turn{G.Board{0,1,1,3,1,3,3,3,7,3},15,G.L{}},20n,target(),4n,(state_60(),(1n,({==},Q.forget(target(),state_60(),4n,program_60()))))),
    absent(4n))

def program_62() -> D.Program(target(),state_62(),5n):
  Q.assemble(state_62(),target(),4n,{==},
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,3},30,G.O{}},5n,target(),4n,(state_30(),(0n,({==},Q.forget(target(),state_30(),4n,program_30()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,3},29,G.I{}},19n,target(),4n,(state_46(),(0n,({==},Q.forget(target(),state_46(),4n,program_46()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,3},27,G.S{}},13n,target(),4n,(state_54(),(0n,({==},Q.forget(target(),state_54(),4n,program_54()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,3},23,G.Z{}},17n,target(),4n,(state_58(),(0n,({==},Q.forget(target(),state_58(),4n,program_58()))))),
    Q.edge_from_success(G.Turn{G.Board{1,0,1,3,1,3,3,3,7,3},15,G.T{}},0n,target(),4n,(state_60(),(1n,({==},Q.forget(target(),state_60(),4n,program_60()))))),
    absent(4n),
    absent(4n))

def program_63() -> D.Program(target(),state_63(),6n):
  Q.assemble(state_63(),target(),5n,{==},
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,7},62,G.O{}},5n,target(),5n,(state_31(),(0n,({==},Q.forget(target(),state_31(),5n,program_31()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,7},61,G.I{}},19n,target(),5n,(state_47(),(0n,({==},Q.forget(target(),state_47(),5n,program_47()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,7},59,G.S{}},13n,target(),5n,(state_55(),(0n,({==},Q.forget(target(),state_55(),5n,program_55()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,7},55,G.Z{}},17n,target(),5n,(state_59(),(0n,({==},Q.forget(target(),state_59(),5n,program_59()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,7},47,G.T{}},0n,target(),5n,(state_61(),(1n,({==},Q.forget(target(),state_61(),5n,program_61()))))),
    Q.edge_from_success(G.Turn{G.Board{0,0,1,7,3,7,7,7,15,7},31,G.L{}},20n,target(),5n,(state_62(),(1n,({==},Q.forget(target(),state_62(),5n,program_62()))))),
    absent(5n))

# Guarantees: This exhausted literal boundary refills, draws J and plays R90/column2 to the exact successor, clearing zero rows.
# Why it matters: A next-bag suffix needs the actual requested boundary response.
law t24_leaf_j_response:
  H.GameHistory(prefix(),boundary(),start())

def t24_leaf_j_response():
  ({==},{==})

# Guarantees: One nonempty checked online program of depth at most six returns to the singleton exhausted literal target.
# Why it matters: All720 remaining orders after this J response reach the same target; other current pieces and safe closure remain open.
law t24_leaf_j_suffix_program:
  D.Program(target(),start(),6n)

def t24_leaf_j_suffix_program():
  program_63()
