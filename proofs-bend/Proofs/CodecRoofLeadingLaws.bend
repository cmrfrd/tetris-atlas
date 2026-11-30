import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofLeading.bend as Lead
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ./BoardCodecLaws.bend as Table
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofDenseRankLaws.bend as Rank
import ./CodecRoofDenseSelectLaws.bend as Select
import ./CodecWideSelectLaws.bend as Wide

# 108. The first exclusion-free roof interval

def key(holes: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,holes}

type RightSides is Data:
  RightSides{first: Codec.Table<199n>, second: Codec.Table<198n>, third: Codec.Table<197n>, fourth: Codec.Table<196n>}

def root(front: Codec.Table<196n>, rest: RightSides) -> Codec.Table<200n>:
  RightSides{first,second,third,fourth} = rest
  Codec.fork(199n,Codec.fork(198n,Codec.fork(197n,Codec.fork(196n,front,fourth),third),second),first)

# Guarantees: fixing the first four bits to zero yields zero exclusions for every supported hole cap, including at zero fuel.
# Why it matters: opening this interval needs only the structural count.
law codec_roof_leading_count_zero:
  for +holes: Nat
  for +fuel: Nat
  {Bound.exact(key(holes),Lead.prefix(),fuel) ==
    Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}

# Guarantees: opening the leading interval produces the same suffix plan as the ordinary dense compiler at this prefix.
# Why it matters: the optimized entry uses only the structural cursor and inserts zero exclusions without calling the roof counter.
law codec_roof_leading_open_exact:
  for +holes: Nat
  for +fuel: Nat
  {Lead.open(key(holes),fuel) ==
    Dense.bind(Dense.Plan<196n>,Lead.Plan,Dense.focus(196n,key(holes),Lead.prefix(),fuel),
      +front => Dense.Found{Lead.Plan{front,None{}}}) : Dense.Outcome<Lead.Plan>}

# Guarantees: ranking a word prefixed by four zero bits gives its suffix rank at the complete reference root.
# Why it matters: IDs returned inside the first interval need no offset or translation.
law codec_roof_leading_rank_reference:
  for +front: Codec.Table<196n>
  for +rest: RightSides
  for +suffix: Word(196n)
  {Codec.rank(200n,root(front,rest),Lead.attach(suffix)) == Codec.rank(196n,front,suffix) : Maybe<&2,Nat>}

# Guarantees: a canonical ID below the leading capacity decodes to the same full word as the complete reference tree.
# Why it matters: the four zero branches can be removed from the native walk without changing any IDs in the interval.
law codec_roof_leading_decode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +front: Codec.Table<196n>
  for +rest: RightSides
  for +id: Digits.Number
  for -other: Digits.Number -> Dense.Outcome<Word(200n)>
  for +exact: Wide.Weight(1n+quota,11n,Dense.capacity_at(1n+quota,196n,Dense.Plan{key,fuel,cursor}),Codec.count(196n,front))
  for +ready: Select.Ready(~count,~weight,1n+quota,key,fuel,196n,cursor,front)
  for +counted: Table.Counted(196n,front)
  for +id_ok: Sub.Valid(1n+quota,11n,id)
  for +inside: {Nat.is_lt(Values.value(1n+quota,id),Codec.count(196n,front)) == True{} : Bool}
  {Lead.decode_from(~count,~weight,1n+quota,Dense.Plan{key,fuel,cursor},id,other) ==
    Dense.lift(Word(200n),Codec.select(200n,root(front,rest),Values.value(1n+quota,id))) : Dense.Outcome<Word(200n)>}

# Guarantees: a leading board's native rank equals its numeric rank in the root reference when the suffix codec is ready.
# Why it matters: a board in the leading interval can be encoded even if the expensive count for the full key is deferred.
law codec_roof_leading_encode_exact:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +key: Catalog.Key
  for +fuel: Nat
  for +cursor: Dense.Cursor
  for +front: Codec.Table<196n>
  for +rest: RightSides
  for +suffix: Word(196n)
  for -other: Word(200n) -> Dense.Outcome<Digits.Number>
  for ready: Select.Ready(~count,~weight,1n+quota,key,fuel,196n,cursor,front)
  {Rank.value(1n+quota,Lead.encode_from(~count,~weight,1n+quota,Dense.Plan{key,fuel,cursor},Lead.attach(suffix),other)) ==
    Dense.lift(Nat,Codec.rank(200n,root(front,rest),Lead.attach(suffix))) : Dense.Outcome<Nat>}

# Guarantees: a canonical ID at or above the cut reaches the unrestricted decoder at its original ID.
# Why it matters: the shortcut does not renumber any of the later intervals.
law codec_roof_leading_decode_outside:
  for ~count: Dense.Counter()
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +front: Dense.Plan<196n>
  for +id: Digits.Number
  for -other: Digits.Number -> Dense.Outcome<Word(200n)>
  for valid: Sub.Valid(base,11n,id)
  for outside: {Digits.lt(id,Dense.capacity_at(base,196n,front)) == False{} : Bool}
  {Lead.decode_from(~count,~weight,base,front,id,other) == other(id) : Dense.Outcome<Word(200n)>}
