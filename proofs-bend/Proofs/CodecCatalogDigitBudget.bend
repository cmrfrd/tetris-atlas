import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./Arithmetic.bend as A
import ./BoardCodec.bend as RefProof
import ./BoardCodecLaws.bend as Ref
import ./CodecCatalogDigitBudgetLaws.bend as Laws
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitPower.bend as PowerProof
import ./CodecDigitPowerLaws.bend as Power
import ./CodecResidualNatural.bend as Natural
import ./CodecDigitSubtract.bend as Sub
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWide.bend as Order
import ./CodecWordPopulationLaws.bend as Words
import ./Equality.bend as E

def width_bound(+key: Catalog.Key, +valid: {Catalog.valid(key) == True{} : Bool}) ->
  {Nat.is_le(Catalog.width(key),392n) == True{} : Bool}:
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{+columns,+playable},+rows,+holes}:
      +limits = Bool.and(Nat.is_le(2n,rows),Bool.and(Nat.is_le(rows,playable),Nat.is_le(playable,28n)))
      +sizes = E.and_right(Nat.is_le(1n,columns),Bool.and(Nat.is_le(columns,14n),limits),valid)
      Natural.area_bound(columns,rows,E.and_left(Nat.is_le(columns,14n),limits,sizes),
        Natural.row_bound(columns,playable,rows,holes,valid))

def low_room() -> {Nat.is_le(Nat.pow(2n,23n),1n+Digits.lower_quota()) == True{} : Bool}:
  {==}

def Laws.codec_catalog_native_digit_ceiling():
  PowerProof.fit(392n,11n,Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Nat.add(13n,23n),
    PowerProof.radix_room(Digits.upper_quota(),Digits.lower_quota(),13n,23n,PowerProof.high_room(),low_room()),{==})

def fitting_suffix(+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat}) ->
  {Nat.is_le(n,392n) == True{} : Bool}:
  +read = List.length(&2,Bool,prefix)
  +span = Nat.add(n,read)
  +size = Catalog.width(key)
  A.le_trans(n,size,392n,A.le_right(n,span,size,
    Equal.trans(Nat,span,Nat.add(read,n),size,A.add_comm(n,read),fits),Order.le_append(n,read)),width_bound(key,valid))

def count_ceiling(+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,
  valid: {Catalog.valid(key) == True{} : Bool},
  fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat}) ->
  {Nat.is_le(Codec.count(n,Laws.table(n,key,prefix)),Nat.pow(2n,392n)) == True{} : Bool}:
  +table = Laws.table(n,key,prefix)
  A.le_trans(Codec.count(n,table),Nat.pow(2n,n),Nat.pow(2n,392n),
    Ref.board_codec_count_fits_words(n,table,
      Ref.board_codec_build_counted(~Catalog.Key,~Catalog.structural,n,key,Words.seen(Route.grow(prefix,Words.Root{})))),
    Order.pow_exponent(n,392n,2n,fitting_suffix(n,key,prefix,valid,fits),{==}))

def Laws.codec_catalog_prefix_digits_fit(n,key,prefix,room,number,valid,fits,normal,exact):
  +base = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  +target = Codec.count(n,Laws.table(n,key,prefix))
  (exact,Power.codec_digits_fit_below_power(base,11n,room,number,PowerProof.native_positive(),normal,
    PowerProof.bounded_value(base,11n,number,target,Nat.pow(2n,392n),exact,count_ceiling(n,key,prefix,valid,fits),Laws.codec_catalog_native_digit_ceiling())))

def radix_ceiling(+base: Nat,radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  {Nat.is_le(1n+Nat.pow(2n,392n),Nat.pow(base,11n)) == True{} : Bool}:
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  %Equal.sym(Nat,base,fixed,radix) : {Nat.is_le(1n+Nat.pow(2n,392n),Nat.pow(_,11n)) == True{} : Bool}
  Laws.codec_catalog_native_digit_ceiling()

def positive(+base: Nat,radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat}) ->
  {Nat.is_le(2n,base) == True{} : Bool}:
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  %Equal.sym(Nat,base,fixed,radix) : {Nat.is_le(2n,_) == True{} : Bool}
  PowerProof.native_positive()

def fit_at(+base: Nat,+n: Nat,+key: Catalog.Key,+prefix: +List<Bool>,+number: Digits.Number,+limbs: Nat,
  valid: {Catalog.valid(key) == True{} : Bool},fits: {Nat.add(List.length(&2,Bool,prefix),n) == Catalog.width(key) : Nat},
  +radix: {base == Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()) : Nat},
  canonical: Sub.Valid(base,limbs,number),+exact: {Values.value(base,number) == Codec.count(n,Laws.table(n,key,prefix)) : Nat}) ->
  Wide.Weight(base,11n,number,Codec.count(n,Laws.table(n,key,prefix))):
  +target = Codec.count(n,Laws.table(n,key,prefix))
  (exact,Power.codec_digits_fit_below_power(base,11n,limbs,number,positive(base,radix),canonical,
    PowerProof.bounded_value(base,11n,number,target,Nat.pow(2n,392n),exact,count_ceiling(n,key,prefix,valid,fits),radix_ceiling(base,radix))))
