# 08. Online policies and entry
import Base
import ../Tetris/Game.bend as G
import ../Tetris/Chain.bend as Chain
import ../Tetris/MirrorLayers.bend as ML
import ../Tetris/StrategyTable.bend as T
import ./ChainLink1Table.bend as Rows
import ./StrategyTable.bend as Table

# Check the actual strategy trie in short runs. The final equality covers
# the rest of its entry list, including any additional rows if it changes.
# A separate reflexivity proof gives each four-row batch its own reduction
# budget. The joins reconstruct the original full-list checker.
def target(board: G.Board) -> Bool:
  ML.either_side([Chain.layer2()],board)

def rest(batch: Nat) -> +List<T.Entry>:
  match batch:
    case 0n: T.entries(Rows.table1())
    case 1n+n: List.drop(&2,T.Entry,rest(n),4n)

def Checked(rows: +List<T.Entry>) -> Data:
  {T.check_entries(~target,Rows.table1(),rows) == True{} : Bool}

def Batch(+i: Nat) -> Data:
  Checked(List.take(&2,T.Entry,rest(i),4n))

def join(+i: Nat, head: Batch(i), tail: Checked(rest(1n+i))) -> Checked(rest(i)):
  Table.check_take_drop(~target,Rows.table1(),rest(i),4n,rest(1n+i),{==},head,tail)

def run0() -> Batch(0n):
  {==}

def run1() -> Batch(1n):
  {==}

def run2() -> Batch(2n):
  {==}

def run3() -> Batch(3n):
  {==}

def run4() -> Batch(4n):
  {==}

def run5() -> Batch(5n):
  {==}

def run6() -> Batch(6n):
  {==}

def run7() -> Batch(7n):
  {==}

def run8() -> Batch(8n):
  {==}

def run9() -> Batch(9n):
  {==}

def run10() -> Batch(10n):
  {==}

def run11() -> Batch(11n):
  {==}

def run12() -> Batch(12n):
  {==}

def run13() -> Batch(13n):
  {==}

def run14() -> Batch(14n):
  {==}

def run15() -> Batch(15n):
  {==}

def run16() -> Batch(16n):
  {==}

def run17() -> Batch(17n):
  {==}

def run18() -> Batch(18n):
  {==}

def run19() -> Batch(19n):
  {==}

def run20() -> Batch(20n):
  {==}

def run21() -> Batch(21n):
  {==}

def run22() -> Batch(22n):
  {==}

def run23() -> Batch(23n):
  {==}

def run24() -> Batch(24n):
  {==}

def run25() -> Batch(25n):
  {==}

def run26() -> Batch(26n):
  {==}

def run27() -> Batch(27n):
  {==}

def run28() -> Batch(28n):
  {==}

def run29() -> Batch(29n):
  {==}

def run30() -> Batch(30n):
  {==}

def run31() -> Batch(31n):
  {==}

def run32() -> Batch(32n):
  {==}

def run33() -> Batch(33n):
  {==}

def run34() -> Batch(34n):
  {==}

def run35() -> Batch(35n):
  {==}

def run36() -> Batch(36n):
  {==}

def run37() -> Batch(37n):
  {==}

def run38() -> Batch(38n):
  {==}

def run39() -> Batch(39n):
  {==}

def run40() -> Batch(40n):
  {==}

def run41() -> Batch(41n):
  {==}

def run42() -> Batch(42n):
  {==}

def run43() -> Batch(43n):
  {==}

def run44() -> Batch(44n):
  {==}

def run45() -> Batch(45n):
  {==}

def run46() -> Batch(46n):
  {==}

def run47() -> Batch(47n):
  {==}

def run48() -> Batch(48n):
  {==}

def run49() -> Batch(49n):
  {==}

def run50() -> Batch(50n):
  {==}

def run51() -> Batch(51n):
  {==}

def run52() -> Batch(52n):
  {==}

def run53() -> Batch(53n):
  {==}

def run54() -> Batch(54n):
  {==}

def run55() -> Batch(55n):
  {==}

def run56() -> Batch(56n):
  {==}

def run57() -> Batch(57n):
  {==}

def run58() -> Batch(58n):
  {==}

def run59() -> Batch(59n):
  {==}

def run60() -> Batch(60n):
  {==}

def run61() -> Batch(61n):
  {==}

def run62() -> Batch(62n):
  {==}

def run63() -> Batch(63n):
  {==}

def run64() -> Batch(64n):
  {==}

def run65() -> Batch(65n):
  {==}

def run66() -> Batch(66n):
  {==}

def run67() -> Batch(67n):
  {==}

def run68() -> Batch(68n):
  {==}

def run69() -> Batch(69n):
  {==}

def run70() -> Batch(70n):
  {==}

def run71() -> Batch(71n):
  {==}

def run72() -> Batch(72n):
  {==}

def run73() -> Batch(73n):
  {==}

def run74() -> Batch(74n):
  {==}

def run75() -> Batch(75n):
  {==}

def run76() -> Batch(76n):
  {==}

def run77() -> Batch(77n):
  {==}

def run78() -> Batch(78n):
  {==}

def run79() -> Batch(79n):
  {==}

def run80() -> Batch(80n):
  {==}

def run81() -> Batch(81n):
  {==}

def run82() -> Batch(82n):
  {==}

def run83() -> Batch(83n):
  {==}

def run84() -> Batch(84n):
  {==}

def run85() -> Batch(85n):
  {==}

def run86() -> Batch(86n):
  {==}

def run87() -> Batch(87n):
  {==}

def run88() -> Batch(88n):
  {==}

def run89() -> Batch(89n):
  {==}

def run90() -> Batch(90n):
  {==}

def run91() -> Batch(91n):
  {==}

def run92() -> Batch(92n):
  {==}

def run93() -> Batch(93n):
  {==}

def run94() -> Batch(94n):
  {==}

def run95() -> Batch(95n):
  {==}

def run96() -> Batch(96n):
  {==}

def run97() -> Batch(97n):
  {==}

def run98() -> Batch(98n):
  {==}

def run99() -> Batch(99n):
  {==}

def run100() -> Batch(100n):
  {==}

def run101() -> Batch(101n):
  {==}

def run102() -> Batch(102n):
  {==}

def run103() -> Batch(103n):
  {==}

def run104() -> Batch(104n):
  {==}

def run105() -> Batch(105n):
  {==}

def run106() -> Batch(106n):
  {==}

def run107() -> Batch(107n):
  {==}

def run108() -> Batch(108n):
  {==}

def run109() -> Batch(109n):
  {==}

def run110() -> Batch(110n):
  {==}

def run111() -> Batch(111n):
  {==}

def run112() -> Batch(112n):
  {==}

def run113() -> Batch(113n):
  {==}

def run114() -> Batch(114n):
  {==}

def run115() -> Batch(115n):
  {==}

def run116() -> Batch(116n):
  {==}

def run117() -> Batch(117n):
  {==}

def tail118() -> Checked(rest(118n)):
  {==}

def tail117() -> Checked(rest(117n)):
  join(117n,run117(),tail118())

def tail116() -> Checked(rest(116n)):
  join(116n,run116(),tail117())

def tail115() -> Checked(rest(115n)):
  join(115n,run115(),tail116())

def tail114() -> Checked(rest(114n)):
  join(114n,run114(),tail115())

def tail113() -> Checked(rest(113n)):
  join(113n,run113(),tail114())

def tail112() -> Checked(rest(112n)):
  join(112n,run112(),tail113())

def tail111() -> Checked(rest(111n)):
  join(111n,run111(),tail112())

def tail110() -> Checked(rest(110n)):
  join(110n,run110(),tail111())

def tail109() -> Checked(rest(109n)):
  join(109n,run109(),tail110())

def tail108() -> Checked(rest(108n)):
  join(108n,run108(),tail109())

def tail107() -> Checked(rest(107n)):
  join(107n,run107(),tail108())

def tail106() -> Checked(rest(106n)):
  join(106n,run106(),tail107())

def tail105() -> Checked(rest(105n)):
  join(105n,run105(),tail106())

def tail104() -> Checked(rest(104n)):
  join(104n,run104(),tail105())

def tail103() -> Checked(rest(103n)):
  join(103n,run103(),tail104())

def tail102() -> Checked(rest(102n)):
  join(102n,run102(),tail103())

def tail101() -> Checked(rest(101n)):
  join(101n,run101(),tail102())

def tail100() -> Checked(rest(100n)):
  join(100n,run100(),tail101())

def tail99() -> Checked(rest(99n)):
  join(99n,run99(),tail100())

def tail98() -> Checked(rest(98n)):
  join(98n,run98(),tail99())

def tail97() -> Checked(rest(97n)):
  join(97n,run97(),tail98())

def tail96() -> Checked(rest(96n)):
  join(96n,run96(),tail97())

def tail95() -> Checked(rest(95n)):
  join(95n,run95(),tail96())

def tail94() -> Checked(rest(94n)):
  join(94n,run94(),tail95())

def tail93() -> Checked(rest(93n)):
  join(93n,run93(),tail94())

def tail92() -> Checked(rest(92n)):
  join(92n,run92(),tail93())

def tail91() -> Checked(rest(91n)):
  join(91n,run91(),tail92())

def tail90() -> Checked(rest(90n)):
  join(90n,run90(),tail91())

def tail89() -> Checked(rest(89n)):
  join(89n,run89(),tail90())

def tail88() -> Checked(rest(88n)):
  join(88n,run88(),tail89())

def tail87() -> Checked(rest(87n)):
  join(87n,run87(),tail88())

def tail86() -> Checked(rest(86n)):
  join(86n,run86(),tail87())

def tail85() -> Checked(rest(85n)):
  join(85n,run85(),tail86())

def tail84() -> Checked(rest(84n)):
  join(84n,run84(),tail85())

def tail83() -> Checked(rest(83n)):
  join(83n,run83(),tail84())

def tail82() -> Checked(rest(82n)):
  join(82n,run82(),tail83())

def tail81() -> Checked(rest(81n)):
  join(81n,run81(),tail82())

def tail80() -> Checked(rest(80n)):
  join(80n,run80(),tail81())

def tail79() -> Checked(rest(79n)):
  join(79n,run79(),tail80())

def tail78() -> Checked(rest(78n)):
  join(78n,run78(),tail79())

def tail77() -> Checked(rest(77n)):
  join(77n,run77(),tail78())

def tail76() -> Checked(rest(76n)):
  join(76n,run76(),tail77())

def tail75() -> Checked(rest(75n)):
  join(75n,run75(),tail76())

def tail74() -> Checked(rest(74n)):
  join(74n,run74(),tail75())

def tail73() -> Checked(rest(73n)):
  join(73n,run73(),tail74())

def tail72() -> Checked(rest(72n)):
  join(72n,run72(),tail73())

def tail71() -> Checked(rest(71n)):
  join(71n,run71(),tail72())

def tail70() -> Checked(rest(70n)):
  join(70n,run70(),tail71())

def tail69() -> Checked(rest(69n)):
  join(69n,run69(),tail70())

def tail68() -> Checked(rest(68n)):
  join(68n,run68(),tail69())

def tail67() -> Checked(rest(67n)):
  join(67n,run67(),tail68())

def tail66() -> Checked(rest(66n)):
  join(66n,run66(),tail67())

def tail65() -> Checked(rest(65n)):
  join(65n,run65(),tail66())

def tail64() -> Checked(rest(64n)):
  join(64n,run64(),tail65())

def tail63() -> Checked(rest(63n)):
  join(63n,run63(),tail64())

def tail62() -> Checked(rest(62n)):
  join(62n,run62(),tail63())

def tail61() -> Checked(rest(61n)):
  join(61n,run61(),tail62())

def tail60() -> Checked(rest(60n)):
  join(60n,run60(),tail61())

def tail59() -> Checked(rest(59n)):
  join(59n,run59(),tail60())

def tail58() -> Checked(rest(58n)):
  join(58n,run58(),tail59())

def tail57() -> Checked(rest(57n)):
  join(57n,run57(),tail58())

def tail56() -> Checked(rest(56n)):
  join(56n,run56(),tail57())

def tail55() -> Checked(rest(55n)):
  join(55n,run55(),tail56())

def tail54() -> Checked(rest(54n)):
  join(54n,run54(),tail55())

def tail53() -> Checked(rest(53n)):
  join(53n,run53(),tail54())

def tail52() -> Checked(rest(52n)):
  join(52n,run52(),tail53())

def tail51() -> Checked(rest(51n)):
  join(51n,run51(),tail52())

def tail50() -> Checked(rest(50n)):
  join(50n,run50(),tail51())

def tail49() -> Checked(rest(49n)):
  join(49n,run49(),tail50())

def tail48() -> Checked(rest(48n)):
  join(48n,run48(),tail49())

def tail47() -> Checked(rest(47n)):
  join(47n,run47(),tail48())

def tail46() -> Checked(rest(46n)):
  join(46n,run46(),tail47())

def tail45() -> Checked(rest(45n)):
  join(45n,run45(),tail46())

def tail44() -> Checked(rest(44n)):
  join(44n,run44(),tail45())

def tail43() -> Checked(rest(43n)):
  join(43n,run43(),tail44())

def tail42() -> Checked(rest(42n)):
  join(42n,run42(),tail43())

def tail41() -> Checked(rest(41n)):
  join(41n,run41(),tail42())

def tail40() -> Checked(rest(40n)):
  join(40n,run40(),tail41())

def tail39() -> Checked(rest(39n)):
  join(39n,run39(),tail40())

def tail38() -> Checked(rest(38n)):
  join(38n,run38(),tail39())

def tail37() -> Checked(rest(37n)):
  join(37n,run37(),tail38())

def tail36() -> Checked(rest(36n)):
  join(36n,run36(),tail37())

def tail35() -> Checked(rest(35n)):
  join(35n,run35(),tail36())

def tail34() -> Checked(rest(34n)):
  join(34n,run34(),tail35())

def tail33() -> Checked(rest(33n)):
  join(33n,run33(),tail34())

def tail32() -> Checked(rest(32n)):
  join(32n,run32(),tail33())

def tail31() -> Checked(rest(31n)):
  join(31n,run31(),tail32())

def tail30() -> Checked(rest(30n)):
  join(30n,run30(),tail31())

def tail29() -> Checked(rest(29n)):
  join(29n,run29(),tail30())

def tail28() -> Checked(rest(28n)):
  join(28n,run28(),tail29())

def tail27() -> Checked(rest(27n)):
  join(27n,run27(),tail28())

def tail26() -> Checked(rest(26n)):
  join(26n,run26(),tail27())

def tail25() -> Checked(rest(25n)):
  join(25n,run25(),tail26())

def tail24() -> Checked(rest(24n)):
  join(24n,run24(),tail25())

def tail23() -> Checked(rest(23n)):
  join(23n,run23(),tail24())

def tail22() -> Checked(rest(22n)):
  join(22n,run22(),tail23())

def tail21() -> Checked(rest(21n)):
  join(21n,run21(),tail22())

def tail20() -> Checked(rest(20n)):
  join(20n,run20(),tail21())

def tail19() -> Checked(rest(19n)):
  join(19n,run19(),tail20())

def tail18() -> Checked(rest(18n)):
  join(18n,run18(),tail19())

def tail17() -> Checked(rest(17n)):
  join(17n,run17(),tail18())

def tail16() -> Checked(rest(16n)):
  join(16n,run16(),tail17())

def tail15() -> Checked(rest(15n)):
  join(15n,run15(),tail16())

def tail14() -> Checked(rest(14n)):
  join(14n,run14(),tail15())

def tail13() -> Checked(rest(13n)):
  join(13n,run13(),tail14())

def tail12() -> Checked(rest(12n)):
  join(12n,run12(),tail13())

def tail11() -> Checked(rest(11n)):
  join(11n,run11(),tail12())

def tail10() -> Checked(rest(10n)):
  join(10n,run10(),tail11())

def tail9() -> Checked(rest(9n)):
  join(9n,run9(),tail10())

def tail8() -> Checked(rest(8n)):
  join(8n,run8(),tail9())

def tail7() -> Checked(rest(7n)):
  join(7n,run7(),tail8())

def tail6() -> Checked(rest(6n)):
  join(6n,run6(),tail7())

def tail5() -> Checked(rest(5n)):
  join(5n,run5(),tail6())

def tail4() -> Checked(rest(4n)):
  join(4n,run4(),tail5())

def tail3() -> Checked(rest(3n)):
  join(3n,run3(),tail4())

def tail2() -> Checked(rest(2n)):
  join(2n,run2(),tail3())

def tail1() -> Checked(rest(1n)):
  join(1n,run1(),tail2())

def checked() -> {T.check(~target,Rows.table1()) == True{} : Bool}:
  Table.check_split(~target,Rows.table1(),List.take(&2,T.Entry,rest(0n),4n),rest(1n),{==},run0(),tail1())
