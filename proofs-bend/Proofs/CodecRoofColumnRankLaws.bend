import Base
import ../Tetris/BoardCodec.bend as Codec

# 432. Rank by a prefix block

type Read<-left: Nat> is Data:
  Read{before: Nat, rest: Codec.Table<left>}

def charge(-left: Nat,before: Nat,tail: Read<left>) -> Read<left>:
  Read{later,rest} = tail
  Read{Nat.add(before,later),rest}

def read(-left: Nat,width: Nat,table: Codec.Table<Nat.add(width,left)>,prefix: Word(width)) -> Read<left>:
  match width table prefix:
    case 0n _ WNil{}: Read{0n,table}
    case 1n+k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},tail}: read(left,k,zero,tail)
    case 1n+k Codec.Table{_,Codec.Fork{zero,one}} WCon{True{},tail}:
      charge(left,Codec.count(Nat.add(k,left),zero),read(left,k,one,tail))

def append(-left: Nat,width: Nat,prefix: Word(width),suffix: Word(left)) -> Word(Nat.add(width,left)):
  match width prefix:
    case 0n WNil{}: suffix
    case 1n+k WCon{bit,tail}: WCon{bit,append(left,k,tail,suffix)}

def finish(left: Nat,suffix: Word(left),route: Read<left>) -> Maybe<&2,Nat>:
  Read{before,rest} = route
  Codec.offset(before,Codec.rank(left,rest,suffix))

# Guarantees: an exact skipped count for a prefix block and ordinary ranking in its remaining subtree give the original rank.
# Why it matters: upper bytes, lower row bits and entire columns can use batch counts without changing the dense order.
law codec_roof_prefix_block_rank:
  for +left: Nat
  for +width: Nat
  for +table: Codec.Table<Nat.add(width,left)>
  for +prefix: Word(width)
  for +suffix: Word(left)
  {finish(left,suffix,read(left,width,table,prefix)) ==
    Codec.rank(Nat.add(width,left),table,append(left,width,prefix,suffix)) : Maybe<&2,Nat>}

def compare(n: Nat,word: Word(n),bound: Word(n)) -> Cmp:
  match n word bound:
    case 0n WNil{} WNil{}: EQ{}
    case 1n+k WCon{False{},a} WCon{False{},b}: compare(k,a,b)
    case 1n+_ WCon{False{},_} WCon{True{},_}: LT{}
    case 1n+_ WCon{True{},_} WCon{False{},_}: GT{}
    case 1n+k WCon{True{},a} WCon{True{},b}: compare(k,a,b)

def first_difference(upper: Cmp,lower: Cmp) -> Cmp:
  match upper:
    case LT{}: LT{}
    case EQ{}: lower
    case GT{}: GT{}

# Guarantees: the lower block can affect lexicographic comparison only when the upper blocks agree.
# Why it matters: counting earlier columns can combine a strict upper interval and an equal-upper lower interval without overlap.
law codec_roof_prefix_block_compare:
  for +left: Nat
  for +width: Nat
  for +prefix: Word(width)
  for +bound: Word(width)
  for +suffix: Word(left)
  for +limit: Word(left)
  {compare(Nat.add(width,left),append(left,width,prefix,suffix),append(left,width,bound,limit)) ==
    first_difference(compare(width,prefix,bound),compare(left,suffix,limit)) : Cmp}

def skipped(-left: Nat,route: Read<left>) -> Nat:
  Read{before,_} = route
  before

def before(~D: Data,~rule: D -> +List<Bool> -> Bool,+left: Nat,+width: Nat,context: D,
  visited: +List<Bool>,prefix: Word(width)) -> Nat:
  skipped(left,read(left,width,Codec.build(~D,~rule,Nat.add(width,left),context,visited),prefix))

# Guarantees: the skipped structural mass before any block equals the skipped removed mass plus the skipped retained mass.
# Why it matters: an encoder can compute structural rank once and subtract the total earlier excluded mass in column groups.
law codec_roof_prefix_block_partition:
  for ~D: Data
  for ~base: D -> +List<Bool> -> Bool
  for ~exclude: D -> +List<Bool> -> Bool
  for +left: Nat
  for +width: Nat
  for +context: D
  for +visited: +List<Bool>
  for +prefix: Word(width)
  {before(~D,~base,left,width,context,visited,prefix) ==
    Nat.add(before(~D,~(+d => +bits => Bool.and(base(d,bits),exclude(d,bits))),left,width,context,visited,prefix),
      before(~D,~(+d => +bits => Bool.and(base(d,bits),Bool.not(exclude(d,bits)))),left,width,context,visited,prefix)) : Nat}

# Count the earlier words even when the requested complete word is absent.
def before_word(n: Nat,table: Codec.Table<n>,word: Word(n)) -> Nat:
  match n table word:
    case 0n _ WNil{}: 0n
    case 1n+k Codec.Table{_,Codec.Fork{zero,_}} WCon{False{},tail}: before_word(k,zero,tail)
    case 1n+k Codec.Table{_,Codec.Fork{zero,one}} WCon{True{},tail}:
      Nat.add(Codec.count(k,zero),before_word(k,one,tail))

def complete_before(left: Nat,suffix: Word(left),route: Read<left>) -> Nat:
  Read{before,rest} = route
  Nat.add(before,before_word(left,rest,suffix))

# Guarantees: the mass before a complete word is the skipped block mass plus the earlier mass in its descendant subtree.
# Why it matters: the encoder can add excluded masses for successive columns even when the target is absent from the exclusion tree.
law codec_roof_prefix_block_complete_before:
  for +left: Nat
  for +width: Nat
  for +table: Codec.Table<Nat.add(width,left)>
  for +prefix: Word(width)
  for +suffix: Word(left)
  {complete_before(left,suffix,read(left,width,table,prefix)) ==
    before_word(Nat.add(width,left),table,append(left,width,prefix,suffix)) : Nat}
