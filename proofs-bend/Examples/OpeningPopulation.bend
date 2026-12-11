# 18. First-loss coefficients across the opening bag
import Base
import ../Tetris/Game.bend as G
import ../Tetris/OpeningBoundary.bend as O
import ../Proofs/FirstLossPopulation.bend as Pop
import ../Proofs/FirstLossOpening.bend as Loss
import ../Proofs/FirstLossSafety.bend as Safety
import ../Proofs/FirstLossWords.bend as W
import ../Tetris/Policy.bend as P

# Exact intermediate populations for checking the seven draws with bounded
# kernel reductions. Every row records all ten columns, the remaining mask,
# and the number of different input prefixes that arrived at that state.
# The three heaviest draws use four batches of source states. Pop.join_advance
# proves that folding these batches is the same as one complete draw.

def landing() -> +List<Pop.Group>:
  [Pop.Group{O.t_first(),2520n},Pop.Group{O.z_first(),2520n}]

def join(+source: +List<Pop.Group>, +left: +List<Pop.Group>, +right: +List<Pop.Group>, +mid: +List<Pop.Group>, +end: +List<Pop.Group>,
  parts: {source == List.append(&2,Pop.Group,left,right) : +List<Pop.Group>},
  tail: {Pop.advance(~Unit,~O.choose,Unit{},right) == mid : +List<Pop.Group>},
  head: {Pop.push(~Unit,~O.choose,Unit{},left,mid) == end : +List<Pop.Group>}) ->
  {Pop.advance(~Unit,~O.choose,Unit{},source) == end : +List<Pop.Group>}:
  %Equal.sym(+List<Pop.Group>,source,List.append(&2,Pop.Group,left,right),parts) :
    {Pop.advance(~Unit,~O.choose,Unit{},_) == end : +List<Pop.Group>}
  Pop.join_advance(~Unit,~O.choose,Unit{},left,right,mid,end,tail,head)

def layer0() -> +List<Pop.Group>:
  [Pop.Group{G.init(),1n}]

def layer1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,0,0,0,0,0,3,1,1},63},1n},
    Pop.Group{G.State{G.Board{0,0,0,0,0,0,0,1,1,3},95},1n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,0,0,0,0,0},111},1n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,0,0,0,0,0},119},1n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,0,0,0,0,0},123},1n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,0,0,0,0,0},125},1n},
    Pop.Group{G.State{G.Board{0,0,0,0,0,3,3,0,0,0},126},1n}]

def layer2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,0,0,0,3,3,3,1,1},62},2n},
    Pop.Group{G.State{G.Board{0,0,0,0,0,3,3,1,1,3},94},2n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,3,3,0,0,0},110},2n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,3,3,0,0,0},118},2n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,0,0,0},122},2n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,0,0,0},124},2n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,0,0,3,1,1},61},2n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,0,0,1,1,3},93},2n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,0,0,0,0,0},109},2n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,0,0,0,0,0},117},2n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,0,0,0},121},2n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,0,0,3,1,1},59},2n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,0,0,1,1,3},91},2n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,0,0,0,0,0},107},2n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,0,0,0,0,0},115},2n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,0,0,3,1,1},55},2n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,0,0,1,1,3},87},2n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,0,0,0,0,0},103},1n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,0,0,3,1,1},47},2n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,0,0,1,1,3},79},2n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,0,0,0,0,0},103},1n},
    Pop.Group{G.State{G.Board{0,0,0,0,0,0,0,3,15,3},31},2n}]

def batch3_0() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{2,7,0,0,0,0,0,3,15,3},15},6n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,0,0,3,15,3},23},6n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,0,0,3,15,3},27},6n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,0,0,3,15,3},29},6n},
    Pop.Group{G.State{G.Board{0,0,0,0,0,3,3,3,15,3},30},6n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,0,0,3,1,1},39},3n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,0,0,1,1,3},71},3n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,0,0,0},99},3n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,0,0,0},101},3n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,0,0,0},102},3n}]

def batch3_1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{2,7,0,6,3,0,0,1,1,3},75},6n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,0,0,1,1,3},77},6n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,3,3,1,1,3},78},6n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,0,0,3,1,1},43},6n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,0,0,3,1,1},45},6n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,3,3,3,1,1},46},6n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,0,0,3,1,1},39},3n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,0,0,1,1,3},71},3n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,0,0,0},99},3n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,0,0,0},101},3n}]

def batch3_2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,0,0,0},102},3n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,0,0,1,1,3},83},6n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,0,0,1,1,3},85},6n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,3,3,1,1,3},86},6n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,0,0,3,1,1},51},6n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,0,0,3,1,1},53},6n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,3,3,3,1,1},54},6n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,0,0,0},113},6n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,0,0,0},114},6n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,0,0,0},105},6n}]

def batch3_3() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,0,0,0},106},6n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,1,1,3},89},6n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,1,1,3},90},6n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,3,1,1},57},6n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,3,1,1},58},6n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,0,0,0},120},6n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,0,0,0},116},6n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,0,0,0},108},6n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,1,1,3},92},6n},
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,3,1,1},60},6n}]

def part3_2() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch3_2(),batch3_3())

def part3_1() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch3_1(),part3_2())

def layer3() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch3_0(),part3_1())

def batch4_0() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,3,15,3},28},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,1,1},44},24n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,1,1},52},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,3,1,1},56},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,1,1,3},76},24n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,1,1,3},84},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,1,1,3},88},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,0,0,0},100},12n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,0,0,0},104},24n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,0,0,0},100},12n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,0,0,0},112},24n}]

def batch4_1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,3,15,3},26},24n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,1,1},42},24n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,1,1},50},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,3,15,3},25},24n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,1,1},41},24n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,1,1},49},24n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,1,1,3},74},24n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,1,1,3},82},24n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,1,1,3},73},24n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,1,1,3},81},24n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,0,0,0},98},12n}]

def batch4_2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,0,0,0},97},12n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,0,0,0},98},12n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,0,0,0},97},12n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,3,3,3,15,3},22},24n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,1,1},38},12n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,0,0,3,15,3},21},24n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,1,1},37},12n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,0,0,3,15,3},19},24n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,1,1},35},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,1,1,3},70},12n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,1,1,3},69},12n}]

def batch4_3() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,1,1,3},67},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,0,0,3,15,3},7},12n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,3,3,3,15,3},14},24n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,3,1,1},38},12n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,0,0,3,15,3},13},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,3,1,1},37},12n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,0,0,3,15,3},11},24n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,3,1,1},35},12n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,1,1,3},70},12n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,1,1,3},69},12n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,1,1,3},67},12n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,0,0,3,15,3},7},12n}]

def part4_2() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch4_2(),batch4_3())

def part4_1() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch4_1(),part4_2())

def layer4() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch4_0(),part4_1())

def batch5_0() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,3,15,3},6},60n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,1,1,3},65},60n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,1,1,3},66},60n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,1,1,3},68},60n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,3,1,1},33},60n}]

def batch5_1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,3,1,1},34},60n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,15,3},9},120n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,15,3},10},120n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,3,1,1},36},60n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,15,3},12},120n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,15,3},6},60n}]

def batch5_2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,1,1,3},65},60n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,1,1,3},66},60n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,1,1,3},68},60n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,3,1,1},33},60n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,3,1,1},34},60n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,15,3},17},120n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,15,3},18},120n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,1,1},36},60n}]

def batch5_3() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,15,3},20},120n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,0,0,0},96},60n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,0,0,0},96},60n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,1,1,3},80},120n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,1,1,3},72},120n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,3,1,1},48},120n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,3,1,1},40},120n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,3,15,3},24},120n}]

def part5_2() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch5_2(),batch5_3())

def part5_1() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch5_1(),part5_2())

def layer5() -> +List<Pop.Group>:
  List.append(&2,Pop.Group,batch5_0(),part5_1())

def layer6() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,3,7,2,1,1,1,1,7,1},8},720n},
    Pop.Group{G.State{G.Board{1,2,7,2,1,1,1,1,7,1},16},720n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,3,1,1},32},360n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,3,1,1},32},360n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,1,1,3},64},360n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,1,1,3},64},360n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,15,3},4},360n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,3,15,3},2},360n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,3,15,3},1},360n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,3,15,3},4},360n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,3,15,3},2},360n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,3,15,3},1},360n}]

def draw1() -> {Pop.advance(~Unit,~O.choose,Unit{},layer0()) == layer1() : +List<Pop.Group>}:
  {==}

def draw2() -> {Pop.advance(~Unit,~O.choose,Unit{},layer1()) == layer2() : +List<Pop.Group>}:
  {==}

def draw3() -> {Pop.advance(~Unit,~O.choose,Unit{},layer2()) == layer3() : +List<Pop.Group>}:
  {==}

def mid3_1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,3,15,3},28},12n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,1,1},44},24n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,1,1},52},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,3,1,1},56},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,1,1,3},76},24n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,1,1,3},84},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,1,1,3},88},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,0,0,0},100},6n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,0,0,0},104},24n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,0,0,0},100},12n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,0,0,0},112},24n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,3,15,3},26},12n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,1,1},42},24n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,1,1},50},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,3,15,3},25},12n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,1,1},41},24n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,1,1},49},24n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,1,1,3},74},24n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,1,1,3},82},24n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,1,1,3},73},24n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,1,1,3},81},24n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,0,0,0},98},6n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,0,0,0},97},6n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,0,0,0},98},12n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,0,0,0},97},12n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,3,3,3,15,3},22},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,1,1},38},12n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,0,0,3,15,3},21},12n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,1,1},37},12n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,0,0,3,15,3},19},12n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,1,1},35},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,1,1,3},70},12n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,1,1,3},69},12n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,1,1,3},67},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,0,0,3,15,3},7},6n},
    Pop.Group{G.State{G.Board{2,7,0,0,0,3,3,3,15,3},14},12n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,3,1,1},38},6n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,0,0,3,15,3},13},12n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,3,1,1},37},6n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,0,0,3,15,3},11},12n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,3,1,1},35},6n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,1,1,3},70},6n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,1,1,3},69},6n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,1,1,3},67},6n}]

def mid3_2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,3,15,3},28},12n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,1,1},44},12n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,1,1},52},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,3,1,1},56},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,1,1,3},76},12n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,1,1,3},84},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,1,1,3},88},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,0,0,0},100},6n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,0,0,0},104},24n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,0,0,0},100},9n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,0,0,0},112},24n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,3,15,3},26},12n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,1,1},42},12n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,1,1},50},24n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,3,15,3},25},12n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,1,1},41},12n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,1,1},49},24n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,1,1,3},74},12n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,1,1,3},82},24n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,1,1,3},73},12n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,1,1,3},81},24n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,0,0,0},98},6n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,0,0,0},97},6n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,0,0,0},98},9n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,0,0,0},97},6n},
    Pop.Group{G.State{G.Board{3,6,0,0,0,3,3,3,15,3},22},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,1,1},38},9n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,0,0,3,15,3},21},12n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,1,1},37},6n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,0,0,3,15,3},19},12n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,1,1},35},6n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,1,1,3},70},9n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,1,1,3},69},6n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,1,1,3},67},6n}]

def mid3_3() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,0,15,0,0,3,3,3,15,3},28},12n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,1,1},44},12n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,1,1},52},12n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,3,1,1},56},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,1,1,3},76},12n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,1,1,3},84},12n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,1,1,3},88},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,0,0,0},100},6n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,0,0,0},104},18n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,0,0,0},100},6n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,0,0,0},112},12n},
    Pop.Group{G.State{G.Board{0,0,0,6,3,3,3,3,15,3},26},12n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,1,1},42},12n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,1,1},50},6n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,0,0,3,15,3},25},12n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,1,1},41},6n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,1,1},49},6n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,1,1,3},74},12n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,1,1,3},82},6n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,1,1,3},73},6n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,1,1,3},81},6n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,0,0,0},98},6n}]

def end3_3() -> {Pop.advance(~Unit,~O.choose,Unit{},batch3_3()) == mid3_3() : +List<Pop.Group>}:
  {==}

def add3_2() -> {Pop.push(~Unit,~O.choose,Unit{},batch3_2(),mid3_3()) == mid3_2() : +List<Pop.Group>}:
  {==}

def end3_2() -> {Pop.advance(~Unit,~O.choose,Unit{},part3_2()) == mid3_2() : +List<Pop.Group>}:
  join(part3_2(),batch3_2(),batch3_3(),mid3_3(),mid3_2(),{==},end3_3(),add3_2())

def add3_1() -> {Pop.push(~Unit,~O.choose,Unit{},batch3_1(),mid3_2()) == mid3_1() : +List<Pop.Group>}:
  {==}

def end3_1() -> {Pop.advance(~Unit,~O.choose,Unit{},part3_1()) == mid3_1() : +List<Pop.Group>}:
  join(part3_1(),batch3_1(),part3_2(),mid3_2(),mid3_1(),{==},end3_2(),add3_1())

def add3_0() -> {Pop.push(~Unit,~O.choose,Unit{},batch3_0(),mid3_1()) == layer4() : +List<Pop.Group>}:
  {==}

def draw4() -> {Pop.advance(~Unit,~O.choose,Unit{},layer3()) == layer4() : +List<Pop.Group>}:
  join(layer3(),batch3_0(),part3_1(),mid3_1(),layer4(),{==},end3_1(),add3_0())

def mid4_1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,3,15,3},6},60n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,1,1,3},65},60n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,1,1,3},66},60n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,1,1,3},68},24n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,3,1,1},33},60n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,3,1,1},34},60n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,15,3},9},120n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,15,3},10},120n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,3,1,1},36},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,15,3},12},48n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,15,3},6},60n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,1,1,3},65},60n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,1,1,3},66},60n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,1,1,3},68},24n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,3,1,1},33},60n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,3,1,1},34},60n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,15,3},17},120n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,15,3},18},120n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,1,1},36},24n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,15,3},20},48n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,0,0,0},96},24n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,0,0,0},96},24n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,1,1,3},80},48n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,1,1,3},72},48n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,3,3,3,1,1},48},48n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,3,3,3,1,1},40},48n},
    Pop.Group{G.State{G.Board{0,0,15,6,3,3,3,3,15,3},24},48n}]

def mid4_2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,3,15,3},6},60n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,1,1,3},65},36n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,1,1,3},66},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,1,1,3},68},24n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,3,1,1},33},36n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,3,1,1},34},24n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,15,3},9},48n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,15,3},10},48n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,3,1,1},36},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,15,3},12},48n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,15,3},6},60n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,1,1,3},65},36n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,1,1,3},66},36n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,1,1,3},68},24n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,3,1,1},33},36n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,3,1,1},34},36n},
    Pop.Group{G.State{G.Board{3,6,15,6,3,0,0,3,15,3},17},48n},
    Pop.Group{G.State{G.Board{3,6,0,6,3,3,3,3,15,3},18},48n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,1,1},36},24n},
    Pop.Group{G.State{G.Board{3,6,15,0,0,3,3,3,15,3},20},48n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,0,0,0},96},24n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,0,0,0},96},12n}]

def mid4_3() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{14,31,0,6,3,0,0,3,15,3},3},60n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,0,0,3,15,3},5},60n},
    Pop.Group{G.State{G.Board{14,31,0,0,0,3,3,3,15,3},6},60n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,1,1,3},65},24n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,1,1,3},66},24n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,1,1,3},68},24n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,3,1,1},33},24n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,3,1,1},34},24n},
    Pop.Group{G.State{G.Board{2,7,15,6,3,0,0,3,15,3},9},48n},
    Pop.Group{G.State{G.Board{2,7,0,6,3,3,3,3,15,3},10},48n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,3,1,1},36},24n},
    Pop.Group{G.State{G.Board{2,7,15,0,0,3,3,3,15,3},12},48n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,0,0,3,15,3},3},24n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,0,0,3,15,3},5},12n},
    Pop.Group{G.State{G.Board{31,14,0,0,0,3,3,3,15,3},6},12n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,1,1,3},65},12n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,1,1,3},66},12n}]

def end4_3() -> {Pop.advance(~Unit,~O.choose,Unit{},batch4_3()) == mid4_3() : +List<Pop.Group>}:
  {==}

def add4_2() -> {Pop.push(~Unit,~O.choose,Unit{},batch4_2(),mid4_3()) == mid4_2() : +List<Pop.Group>}:
  {==}

def end4_2() -> {Pop.advance(~Unit,~O.choose,Unit{},part4_2()) == mid4_2() : +List<Pop.Group>}:
  join(part4_2(),batch4_2(),batch4_3(),mid4_3(),mid4_2(),{==},end4_3(),add4_2())

def add4_1() -> {Pop.push(~Unit,~O.choose,Unit{},batch4_1(),mid4_2()) == mid4_1() : +List<Pop.Group>}:
  {==}

def end4_1() -> {Pop.advance(~Unit,~O.choose,Unit{},part4_1()) == mid4_1() : +List<Pop.Group>}:
  join(part4_1(),batch4_1(),part4_2(),mid4_2(),mid4_1(),{==},end4_2(),add4_1())

def add4_0() -> {Pop.push(~Unit,~O.choose,Unit{},batch4_0(),mid4_1()) == layer5() : +List<Pop.Group>}:
  {==}

def draw5() -> {Pop.advance(~Unit,~O.choose,Unit{},layer4()) == layer5() : +List<Pop.Group>}:
  join(layer4(),batch4_0(),part4_1(),mid4_1(),layer5(),{==},end4_1(),add4_0())

def mid5_1() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,3,7,2,1,1,1,1,7,1},8},720n},
    Pop.Group{G.State{G.Board{1,2,7,2,1,1,1,1,7,1},16},720n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,3,1,1},32},300n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,3,1,1},32},360n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,1,1,3},64},180n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,1,1,3},64},360n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,15,3},4},360n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,3,15,3},2},360n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,3,15,3},1},360n},
    Pop.Group{G.State{G.Board{14,31,15,0,0,3,3,3,15,3},4},180n},
    Pop.Group{G.State{G.Board{14,31,0,6,3,3,3,3,15,3},2},180n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,0,0,3,15,3},1},120n}]

def mid5_2() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,3,7,2,1,1,1,1,7,1},8},360n},
    Pop.Group{G.State{G.Board{1,2,7,2,1,1,1,1,7,1},16},720n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,3,1,1},32},180n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,3,1,1},32},360n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,1,1,3},64},180n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,1,1,3},64},360n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,15,3},4},240n},
    Pop.Group{G.State{G.Board{31,14,0,6,3,3,3,3,15,3},2},240n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,0,0,3,15,3},1},240n}]

def mid5_3() -> +List<Pop.Group>:
  [
    Pop.Group{G.State{G.Board{0,3,7,2,1,1,1,1,7,1},8},360n},
    Pop.Group{G.State{G.Board{1,2,7,2,1,1,1,1,7,1},16},480n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,3,1,1},32},180n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,3,1,1},32},180n},
    Pop.Group{G.State{G.Board{14,31,15,6,3,3,3,1,1,3},64},180n},
    Pop.Group{G.State{G.Board{31,14,15,6,3,3,3,1,1,3},64},180n},
    Pop.Group{G.State{G.Board{31,14,15,0,0,3,3,3,15,3},4},120n}]

def end5_3() -> {Pop.advance(~Unit,~O.choose,Unit{},batch5_3()) == mid5_3() : +List<Pop.Group>}:
  {==}

def add5_2() -> {Pop.push(~Unit,~O.choose,Unit{},batch5_2(),mid5_3()) == mid5_2() : +List<Pop.Group>}:
  {==}

def end5_2() -> {Pop.advance(~Unit,~O.choose,Unit{},part5_2()) == mid5_2() : +List<Pop.Group>}:
  join(part5_2(),batch5_2(),batch5_3(),mid5_3(),mid5_2(),{==},end5_3(),add5_2())

def add5_1() -> {Pop.push(~Unit,~O.choose,Unit{},batch5_1(),mid5_2()) == mid5_1() : +List<Pop.Group>}:
  {==}

def end5_1() -> {Pop.advance(~Unit,~O.choose,Unit{},part5_1()) == mid5_1() : +List<Pop.Group>}:
  join(part5_1(),batch5_1(),part5_2(),mid5_2(),mid5_1(),{==},end5_2(),add5_1())

def add5_0() -> {Pop.push(~Unit,~O.choose,Unit{},batch5_0(),mid5_1()) == layer6() : +List<Pop.Group>}:
  {==}

def draw6() -> {Pop.advance(~Unit,~O.choose,Unit{},layer5()) == layer6() : +List<Pop.Group>}:
  join(layer5(),batch5_0(),part5_1(),mid5_1(),layer6(),{==},end5_1(),add5_0())

def draw7() -> {Pop.advance(~Unit,~O.choose,Unit{},layer6()) == landing() : +List<Pop.Group>}:
  {==}

def then_draw(+d: Nat, +x: +List<Pop.Group>, +next: +List<Pop.Group>, +end: +List<Pop.Group>,
  step: {Pop.advance(~Unit,~O.choose,Unit{},x) == next : +List<Pop.Group>},
  rest: {Pop.after(~Unit,~O.choose,Unit{},d,next) == end : +List<Pop.Group>}) ->
  {Pop.after(~Unit,~O.choose,Unit{},1n+d,x) == end : +List<Pop.Group>}:
  %Equal.sym(+List<Pop.Group>,Pop.advance(~Unit,~O.choose,Unit{},x),next,step) :
    {Pop.after(~Unit,~O.choose,Unit{},d,_) == end : +List<Pop.Group>}
  rest

# Guarantees: 2,520 first-bag orders reach each of the two exact exhausted-bag states under the five-lane opening.
law first_loss_opening_population:
  {Pop.after(~Unit,~O.choose,Unit{},7n,layer0()) == landing() : +List<Pop.Group>}
def first_loss_opening_population():
  then_draw(6n,layer0(),layer1(),landing(),draw1(),
    then_draw(5n,layer1(),layer2(),landing(),draw2(),
    then_draw(4n,layer2(),layer3(),landing(),draw3(),
    then_draw(3n,layer3(),layer4(),landing(),draw4(),
    then_draw(2n,layer4(),layer5(),landing(),draw5(),
    then_draw(1n,layer5(),layer6(),landing(),draw6(),
    draw7()))))))

# Guarantees: for every continuation observation, the weighted path sum from the one empty starting state equals its observation on the two counted endpoint groups.
law first_loss_opening_observation:
  for ~C: Data
  for ~v: C -> G.State -> Nat
  for +c: C
  {Pop.total(~Unit,~O.choose,~C,~v,Unit{},c,7n,layer0()) == Pop.observe(~C,~v,c,landing()) : Nat}
def first_loss_opening_observation(C,v,c):
  Pop.observe_after(~Unit,~O.choose,~C,~v,Unit{},c,7n,layer0(),landing(),first_loss_opening_population())

# Keep the observation v and its context abstract while rewriting the two
# table rows. This lets the verifier check the law without evaluating v on
# thousands of complete histories.
def weighted_pair(~C: Data, ~v: C -> G.State -> Nat, +c: C) -> Nat:
  Nat.mul(2520n,Nat.add(v(c,O.t_first()),v(c,O.z_first())))

def coefficients(~C: Data, ~v: C -> G.State -> Nat, +c: C) ->
  {Pop.total(~Unit,~O.choose,~C,~v,Unit{},c,7n,layer0()) == weighted_pair(~C,~v,c) : Nat}:
  Equal.trans(Nat,Pop.total(~Unit,~O.choose,~C,~v,Unit{},c,7n,layer0()),Pop.observe(~C,~v,c,landing()),weighted_pair(~C,~v,c),
    first_loss_opening_observation(~C,~v,c),Loss.read_pair(~C,~v,c,landing(),2520n,O.t_first(),O.z_first(),{==}))

# Guarantees: the numerator on draw 8+j from empty is 2,520 times the sum of the two first-loss numerators on draw 1+j from the exact exhausted-bag states.
law first_loss_opening_formula:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +j: Nat
  {Pop.total(~Unit,~O.choose,~Loss.Tail<D>,~(u => x => Loss.losses(~D,~choose,u,x)),Unit{},Loss.Tail{ctx,j},7n,layer0()) ==
    weighted_pair(~Loss.Tail<D>,~(u => x => Loss.losses(~D,~choose,u,x)),Loss.Tail{ctx,j}) : Nat}
def first_loss_opening_formula(D,choose,ctx,j):
  coefficients(~Loss.Tail<D>,~(u => x => Loss.losses(~D,~choose,u,x)),Loss.Tail{ctx,j})

# Guarantees: a policy chosen at refill using the reached endpoint gives the same exact opening formula. Each continuation can have its own parameters and move rule.
law first_loss_opening_separate_policies:
  for ~D: Data
  for ~t_move: D -> G.Turn -> P.AtlasMove
  for ~Z: Data
  for ~z_move: Z -> G.Turn -> P.AtlasMove
  for +t: D
  for +z: Z
  for +j: Nat
  {Pop.total(~Unit,~O.choose,~Loss.Endpoints<D,Z>,~(q => x => Loss.endpoint_count(~D,~t_move,~Z,~z_move,q,x)),Unit{},Loss.Endpoints{t,z,j},7n,layer0()) ==
    weighted_pair(~Loss.Endpoints<D,Z>,~(q => x => Loss.endpoint_count(~D,~t_move,~Z,~z_move,q,x)),Loss.Endpoints{t,z,j}) : Nat}
def first_loss_opening_separate_policies(D,t_move,Z,z_move,t,z,j):
  coefficients(~Loss.Endpoints<D,Z>,~(q => x => Loss.endpoint_count(~D,~t_move,~Z,~z_move,q,x)),Loss.Endpoints{t,z,j})

# Cancel the positive scale using the two named observations. Keeping total
# and weighted_pair opaque here avoids replaying the opening during cancellation.
def zero_at_observation(~C: Data, ~v: C -> G.State -> Nat, +c: C, +count: Nat,
  equation: {count == weighted_pair(~C,~v,c) : Nat}) ->
  Loss.iff_at(count,v(c,O.t_first()),v(c,O.z_first())):
  Loss.zero_pair(2519n,v(c,O.t_first()),v(c,O.z_first()),count,equation)

def zero_observation(~C: Data, ~v: C -> G.State -> Nat, +c: C) ->
  Loss.iff_at(Pop.total(~Unit,~O.choose,~C,~v,Unit{},c,7n,layer0()),v(c,O.t_first()),v(c,O.z_first())):
  zero_at_observation(~C,~v,c,Pop.total(~Unit,~O.choose,~C,~v,Unit{},c,7n,layer0()),coefficients(~C,~v,c))

# Guarantees: for the certified opening and any online continuation, a later first-loss count is zero if and only if both endpoint counts are zero at the corresponding draw.
law first_loss_opening_zero:
  for ~D: Data
  for ~choose: D -> G.Turn -> P.AtlasMove
  for +ctx: D
  for +j: Nat
  Loss.iff_at(Pop.total(~Unit,~O.choose,~Loss.Tail<D>,~(u => x => Loss.losses(~D,~choose,u,x)),Unit{},Loss.Tail{ctx,j},7n,layer0()),
    Loss.losses(~D,~choose,Loss.Tail{ctx,j},O.t_first()),Loss.losses(~D,~choose,Loss.Tail{ctx,j},O.z_first()))
def first_loss_opening_zero(D,choose,ctx,j):
  zero_observation(~Loss.Tail<D>,~(u => x => Loss.losses(~D,~choose,u,x)),Loss.Tail{ctx,j})

# Guarantees: with endpoint-specific policies, a later first-loss count vanishes exactly when the chosen continuation at each endpoint has zero first losses at that offset.
law first_loss_opening_separate_zero:
  for ~D: Data
  for ~t_move: D -> G.Turn -> P.AtlasMove
  for ~Z: Data
  for ~z_move: Z -> G.Turn -> P.AtlasMove
  for +t: D
  for +z: Z
  for +j: Nat
  Loss.iff_at(Pop.total(~Unit,~O.choose,~Loss.Endpoints<D,Z>,~(q => x => Loss.endpoint_count(~D,~t_move,~Z,~z_move,q,x)),Unit{},Loss.Endpoints{t,z,j},7n,layer0()),
    Loss.endpoint_count(~D,~t_move,~Z,~z_move,Loss.Endpoints{t,z,j},O.t_first()),
    Loss.endpoint_count(~D,~t_move,~Z,~z_move,Loss.Endpoints{t,z,j},O.z_first()))
def first_loss_opening_separate_zero(D,t_move,Z,z_move,t,z,j):
  zero_observation(~Loss.Endpoints<D,Z>,~(q => x => Loss.endpoint_count(~D,~t_move,~Z,~z_move,q,x)),Loss.Endpoints{t,z,j})

# The offset is supplied by the series. Both policies retain their own parameters.
type Continuations<D: Data,Z: Data> is Data:
  Continuations{after_t: D,after_z: Z}

def combined(~D: Data, ~t_move: D -> G.Turn -> P.AtlasMove, ~Z: Data, ~z_move: Z -> G.Turn -> P.AtlasMove,
  pair: Continuations<D,Z>, j: Nat) -> Nat:
  Continuations{t,z} = pair
  +j = j
  Nat.mul(2520n,Nat.add(W.mass(~D,~t_move,t,j,G.pieces(),O.t_first()),W.mass(~Z,~z_move,z,j,G.pieces(),O.z_first())))

def combined_zero(~D: Data, ~t_move: D -> G.Turn -> P.AtlasMove, ~Z: Data, ~z_move: Z -> G.Turn -> P.AtlasMove,
  +t: D, +z: Z, +j: Nat) ->
  Loss.iff_at(combined(~D,~t_move,~Z,~z_move,Continuations{t,z},j),W.mass(~D,~t_move,t,j,G.pieces(),O.t_first()),W.mass(~Z,~z_move,z,j,G.pieces(),O.z_first())):
  +a = W.mass(~D,~t_move,t,j,G.pieces(),O.t_first())
  +b = W.mass(~Z,~z_move,z,j,G.pieces(),O.z_first())
  Loss.zero_pair(2519n,a,b,Nat.mul(2520n,Nat.add(a,b)),{==})

# Guarantees: zero tail coefficients at every offset imply survival of every legal continuation from either actual opening endpoint, under its own policy.
law first_loss_opening_endpoint_survives:
  for ~D: Data
  for ~t_move: D -> G.Turn -> P.AtlasMove
  for ~Z: Data
  for ~z_move: Z -> G.Turn -> P.AtlasMove
  for +t: D
  for +z: Z
  for side: Bool
  for empty: Loss.ZeroSeries(~Continuations<D,Z>,~(pair => j => combined(~D,~t_move,~Z,~z_move,pair,j)),Continuations{t,z})
  Loss.SideSafe(~D,~t_move,~Z,~z_move,t,z,O.t_first(),O.z_first(),side)
def first_loss_opening_endpoint_survives(D,t_move,Z,z_move,t,z,side,empty):
  Loss.first_loss_endpoint_survives(~Continuations<D,Z>,~(pair => j => combined(~D,~t_move,~Z,~z_move,pair,j)),
    ~D,~t_move,~Z,~z_move,Continuations{t,z},t,z,O.t_first(),O.z_first(),side,
    +j => combined_zero(~D,~t_move,~Z,~z_move,t,z,j),empty)

# Guarantees: two endpoint policies that each survive every continuation give an all-zero tail series for the actual opening from empty.
law first_loss_opening_safe_endpoints_zero:
  for ~D: Data
  for ~t_move: D -> G.Turn -> P.AtlasMove
  for ~Z: Data
  for ~z_move: Z -> G.Turn -> P.AtlasMove
  for +t: D
  for +z: Z
  for safe_t: Safety.safe(~D,~t_move,t,O.t_first())
  for safe_z: Safety.safe(~Z,~z_move,z,O.z_first())
  Loss.ZeroSeries(~Continuations<D,Z>,~(pair => j => combined(~D,~t_move,~Z,~z_move,pair,j)),Continuations{t,z})
def first_loss_opening_safe_endpoints_zero(D,t_move,Z,z_move,t,z,safe_t,safe_z):
  Loss.first_loss_safe_endpoints_zero(~Continuations<D,Z>,~(pair => j => combined(~D,~t_move,~Z,~z_move,pair,j)),
    ~D,~t_move,~Z,~z_move,Continuations{t,z},t,z,O.t_first(),O.z_first(),
    +j => combined_zero(~D,~t_move,~Z,~z_move,t,z,j),safe_t,safe_z)
