import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecDigitPower.bend as Power
import ./CodecFreeDigitNormalLaws.bend as Laws
import ./CodecFreeNormal.bend as NormalProof
import ./CodecFreeNormalLaws.bend as Normal
import ./CodecFreeRows.bend as RowProof
import ./CodecFreeRowsLaws.bend as Row
import ./CodecRoofBandDigits.bend as BandProof
import ./CodecRoofBandDigitsLaws.bend as Band
import ./CodecRoofFactorBounds.bend as Weight

def radix_room() ->
  {Nat.is_le(Nat.pow(2n,14n),Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())) == True{} : Bool}:
  Power.radix_room(Digits.upper_quota(),Digits.lower_quota(),0n,14n,{==},Power.low_room())

def scaled_native(+factor: Nat,+number: Digits.Number,
  fine: {Nat.is_le(factor,Nat.pow(2n,14n)) == True{} : Bool},
  ready: Band.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number)) ->
  Band.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.scale_weight(factor,number)):
  %Equal.sym(Digits.Number,Digits.scale_weight(factor,number),
    Digits.scale_weight_at(Digits.lower_quota(),Digits.upper_quota(),factor,number),Weight.native_call(factor,number)) :
    Band.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),_)
  BandProof.scale(Digits.lower_quota(),Digits.upper_quota(),factor,number,
    A.le_trans(factor,Nat.pow(2n,14n),Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),fine,radix_room()),ready)

def zero_ready() -> Band.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.from_nat(0n)):
  (0n,{==})

def one_ready() -> Band.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),Digits.from_nat(1n)):
  (1n,{==})

def retag(+from: Nat,+to: Nat,+number: Digits.Number,same: {from == to : Nat},ready: Band.Normal(from,number)) ->
  Band.Normal(to,number):
  (+limbs,valid) = ready
  +before = Digits.valid_through_at(from,limbs,number)
  +after = Digits.valid_through_at(to,limbs,number)
  (limbs,Equal.trans(Bool,after,before,True{},
    Equal.cong(Nat,Bool,n => Digits.valid_through_at(n,limbs,number),to,from,Equal.sym(Nat,from,to,same)),valid))

def add_at(radix: Laws.Radix,+a: Digits.Number,+b: Digits.Number,left: Laws.Ready(radix,a),right: Laws.Ready(radix,b)) ->
  Laws.Ready(radix,Digits.add(a,b)):
  Laws.Radix{+base,_,+exact,_} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  retag(fixed,base,Digits.add(a,b),Equal.sym(Nat,base,fixed,exact),
    Band.codec_roof_native_add_normal(a,b,retag(base,fixed,a,exact,left),retag(base,fixed,b,exact,right)))

def Small(radix: Laws.Radix,factor: Nat) -> Data:
  Laws.Radix{_,ceiling,_,_} = radix
  {Nat.is_le(factor,ceiling) == True{} : Bool}

def scale_at(radix: Laws.Radix,+factor: Nat,+number: Digits.Number,fine: Small(radix,factor),
  ready: Laws.Ready(radix,number)) -> Laws.Ready(radix,Digits.scale_weight(factor,number)):
  Laws.Radix{+base,+ceiling,+exact,bound} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  retag(fixed,base,Digits.scale_weight(factor,number),Equal.sym(Nat,base,fixed,exact),
    scaled_native(factor,number,A.le_right(factor,ceiling,Nat.pow(2n,14n),bound,fine),retag(base,fixed,number,exact,ready)))

def weight_at(radix: Laws.Radix,+suffix: Nat,+modulus: Nat,+row: Free.Row,+residue: Nat,
  width: {Nat.is_le(suffix,13n) == True{} : Bool}) ->
  Small(radix,Free.bin(~Nat,residue,Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n)))):
  Laws.Radix{_,+ceiling,_,bound} = radix
  +weight = Free.bin(~Nat,residue,Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n)))
  A.le_right(weight,Nat.pow(2n,14n),ceiling,Equal.sym(Nat,ceiling,Nat.pow(2n,14n),bound),
    Row.codec_free_row_catalog_weight_bounded(suffix,modulus,row,residue,width))

def native_add() -> Normal.AddClosed(~Laws.Radix,~Digits.Number,~Laws.Ready,~Digits.add):
  +radix => +a => +b => left => right => add_at(radix,a,b,left,right)

def native_scale() -> Normal.ScaleClosed(~Laws.Radix,~Digits.Number,~Laws.Ready,~Digits.scale_weight,~Small):
  +radix => +factor => +number => fine => ready => scale_at(radix,factor,number,fine,ready)

def native_weights() -> Normal.WeightsClosed(~Laws.Radix,~Small):
  +radix => +suffix => +modulus => +row => +residue => width => weight_at(radix,suffix,modulus,row,residue,width)

def seed_at(radix: Laws.Radix,+number: Digits.Number,
  ready: Band.Normal(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number)) -> Laws.Ready(radix,number):
  Laws.Radix{+base,_,exact,_} = radix
  +fixed = Digits.radix_at(Digits.upper_quota(),Digits.lower_quota())
  retag(fixed,base,number,Equal.sym(Nat,base,fixed,exact),ready)

def verified(+radix: Laws.Radix,+rows: Nat,+suffix: Nat,+modulus: Nat,+need: Nat,
  +ones: U32,+zeros: U32,+common: U32,+occupied: U32,width: {Nat.is_le(suffix,13n) == True{} : Bool}) ->
  Laws.Ready(radix,Free.count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,suffix,modulus,need,ones,zeros,common,occupied)):
  Normal.codec_free_row_count_closed(~Laws.Radix,~Digits.Number,~Laws.Ready,~Digits.add,~Digits.scale_weight,~Digits.from_nat,~native_add(),
    ~Small,~native_scale(),~native_weights(),radix,rows,suffix,modulus,need,ones,zeros,common,occupied,width,
    seed_at(radix,Digits.from_nat(0n),zero_ready()),seed_at(radix,Digits.from_nat(1n),one_ready()))

def Laws.codec_free_row_native_normal(rows,suffix,modulus,need,ones,zeros,common,occupied,width):
  verified(Laws.native_radix(),
    rows,suffix,modulus,need,ones,zeros,common,occupied,width)
