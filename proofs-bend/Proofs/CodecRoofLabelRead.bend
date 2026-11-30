import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRoofBucket.bend as Bucket
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofRawCount.bend as RawProof
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofTerminalBin.bend as Bin
import ./CodecRoofUpper.bend as UpperProof
import ./CodecRoofUpperLaws.bend as UpperRules
import ./ParityResidue.bend as Residue
import ./CodecRoofLabelReadLaws.bend as Laws

def slot_match(+holes: Nat,odd: Bool) -> {Nat.add(Nat.mul(holes,2n),Bool.pick(Nat,odd,1n,0n)) == Bucket.slot(holes,odd) : Nat}:
  match odd:
    case False{}: A.add_zero(Nat.mul(holes,2n))
    case True{}: A.add_comm(Nat.mul(holes,2n),1n)

def slot_parity(+holes: Nat,+cells: Nat) -> {Upper.bucket(holes,cells) == Bucket.slot(holes,Residue.bit(cells)) : Nat}:
  +base = Nat.mul(holes,2n)
  +flag = Residue.bit(cells)
  Equal.trans(Nat,Upper.bucket(holes,cells),Nat.add(base,Bool.pick(Nat,flag,1n,0n)),Bucket.slot(holes,flag),
    Equal.cong(Nat,Nat,p => Nat.add(base,p),Nat.mod(cells,2n),Bool.pick(Nat,flag,1n,0n),Residue.canonical(cells)),
    slot_match(holes,flag))

def xor_comm(a: Bool,b: Bool) -> {Bool.xor(a,b) == Bool.xor(b,a) : Bool}:
  match a b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def numeric_label(+left: Nat,+right: Nat,+cells: Nat,+odd: Bool) ->
  {Nat.is_eq(Upper.bucket(left,cells),Bucket.slot(right,odd)) ==
    Bool.and(Nat.is_eq(left,right),Bool.not(Bool.xor(odd,Residue.bit(cells)))) : Bool}:
  +flag = Residue.bit(cells)
  +index = Bucket.slot(right,odd)
  +same_holes = Nat.is_eq(left,right)
  +matches = Bool.and(same_holes,Bool.not(Bool.xor(flag,odd)))
  +expected = Bool.and(same_holes,Bool.not(Bool.xor(odd,flag)))
  Equal.trans(Bool,Nat.is_eq(Upper.bucket(left,cells),index),Nat.is_eq(Bucket.slot(left,flag),index),expected,
    Equal.cong(Nat,Bool,n => Nat.is_eq(n,index),Upper.bucket(left,cells),Bucket.slot(left,flag),slot_parity(left,cells)),
    Equal.trans(Bool,Nat.is_eq(Bucket.slot(left,flag),index),matches,expected,Bucket.paired_match(left,right,flag,odd),
      Equal.cong(Bool,Bool,x => Bool.and(same_holes,Bool.not(x)),Bool.xor(flag,odd),Bool.xor(odd,flag),xor_comm(flag,odd))))

def routed_label(+bin: Bin.Bin,+depth: Nat,+read: U32,+cursor: Upper.Cursor,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool},
  +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +exact: {U32.to_nat(read) == Laws.index(bin) : Nat},
  routing: {Nat.is_le(1n+U32.to_nat(Upper.bucket_of(cursor)),Upper.spectrum_slots(Bin.cap(bin))) == True{} : Bool} &
    {U32.to_nat(Upper.bucket_of(cursor)) == Upper.bucket(UpperRules.spent(cursor),UpperRules.parity(cursor)) : Nat}) ->
  {Mask.same_address(depth,Upper.bucket_of(cursor),read) == Bin.same_label(bin,cursor) : Bool}:
  match bin cursor routing:
    case Bin.Bin{+cap,+border,+wanted,+odd} Upper.Cursor{_,_,_,_,+holes,+cells} Tuple{+in_slots,+native}:
      +write = Upper.bucket_of(cursor)
      +maximum = Bits.word_range(depth)
      +code = Upper.bucket(holes,cells)
      +target = Bucket.slot(wanted,odd)
      +fit = Address.successor_le_lt(U32.to_nat(write),maximum,
        A.le_trans(1n+U32.to_nat(write),Upper.spectrum_slots(cap),maximum,in_slots,room))
      Equal.trans(Bool,Mask.same_address(depth,write,read),Nat.is_eq(U32.to_nat(write),U32.to_nat(read)),Bin.same_label(bin,cursor),
        Mask.codec_histogram_in_range_mask_exact(depth,write,read,scope,fit,read_fit),
        Equal.trans(Bool,Nat.is_eq(U32.to_nat(write),U32.to_nat(read)),Nat.is_eq(code,target),Bin.same_label(bin,cursor),
          Equal.trans(Bool,Nat.is_eq(U32.to_nat(write),U32.to_nat(read)),Nat.is_eq(code,U32.to_nat(read)),Nat.is_eq(code,target),
            Equal.cong(Nat,Bool,n => Nat.is_eq(n,U32.to_nat(read)),U32.to_nat(write),code,native),
            Equal.cong(Nat,Bool,n => Nat.is_eq(code,n),U32.to_nat(read),target,exact)),
          numeric_label(holes,wanted,cells,odd)))

def label_match(+bin: Bin.Bin,+depth: Nat,+read: U32,+cursor: Upper.Cursor,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool},
  +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +exact: {U32.to_nat(read) == Laws.index(bin) : Nat},
  +geometric: {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool},
  +accepted: {Upper.terminal(cursor,Bin.cap(bin),Bin.border(bin)) == True{} : Bool}) ->
  {Mask.same_address(depth,Upper.bucket_of(cursor),read) == Bin.same_label(bin,cursor) : Bool}:
  match bin cursor:
    case Bin.Bin{+cap,+border,+wanted,+odd} Upper.Cursor{_,_,_,_,+holes,+cells}:
      routed_label(bin,depth,read,cursor,scope,room,read_fit,exact,
        UpperProof.bucket_at(cursor,cap,UpperProof.terminal_within(cursor,cap,border,accepted),geometric))

def selected_case(pass: Bool,+bin: Bin.Bin,+depth: Nat,+read: U32,+cursor: Upper.Cursor,
  +known: {Upper.terminal(cursor,Bin.cap(bin),Bin.border(bin)) == pass : Bool},
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},
  +room: {Nat.is_le(Upper.spectrum_slots(Bin.cap(bin)),Bits.word_range(depth)) == True{} : Bool},
  +read_fit: {Nat.is_lt(U32.to_nat(read),Bits.word_range(depth)) == True{} : Bool},
  +exact: {U32.to_nat(read) == Laws.index(bin) : Nat},
  +geometric: {Nat.is_le(Forward.holes(cursor),70n) == True{} : Bool}) ->
  {Raw.leaf_amount(pass,depth,Upper.bucket_of(cursor),read) ==
    Bool.pick(Nat,Bool.and(pass,Bin.same_label(bin,cursor)),1n,0n) : Nat}:
  match pass:
    case False{}: {==}
    case True{}: Equal.cong(Bool,Nat,hit => Bool.pick(Nat,hit,1n,0n),
      Mask.same_address(depth,Upper.bucket_of(cursor),read),Bin.same_label(bin,cursor),
      label_match(bin,depth,read,cursor,scope,room,read_fit,exact,geometric,known))

def Laws.codec_roof_cursor_label_read_exact(bin,depth,read,cursor,scope,room,read_fit,exact,geometric):
  match bin cursor:
    case Bin.Bin{+cap,+border,+wanted,+odd} Upper.Cursor{_,_,_,_,_,_}:
      selected_case(Upper.terminal(cursor,cap,border),bin,depth,read,cursor,{==},scope,room,read_fit,exact,geometric)
