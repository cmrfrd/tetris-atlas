import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecPrefix.bend as Words
import ../Tetris/CodecCatalog.bend as Catalog
import ./Arithmetic.bend as A
import ./CodecCapCarrier.bend as CarrierProof
import ./CodecCapCarrierLaws.bend as Carrier
import ./CodecCapGeometryLaws.bend as Geometry
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecRoofPrefix.bend as PrefixProof
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWord.bend as GridWords
import ./CodecRoofWordLaws.bend as GridWord
import ./CodecRoofWordPrefixLaws.bend as Laws

def collect_extend(+above: Nat,+n: Nat,top: Word(above),+bit: Bool,+suffix: Word(n),+acc: +List<Bool>) ->
  {Codec.collect(Nat.add(above,1n+n),acc,Words.join(above,1n+n,top,WCon{bit,suffix})) ==
    Codec.collect(Nat.add(1n+above,n),acc,Words.join(1n+above,n,GridWord.snoc(above,bit,top),suffix)) : +List<Bool>}:
  match above top:
    case 0n WNil{}: {==}
    case 1n++k WCon{head,tail}: collect_extend(k,n,tail,bit,suffix,Con{head,acc})

def preserve_mask(+above: Nat,+n: Nat,+top: Word(above),+bit: Bool,+suffix: Word(n)) ->
  {Mask.word_mask(Nat.add(above,1n+n),Words.join(above,1n+n,top,WCon{bit,suffix})) ==
    Mask.word_mask(Nat.add(1n+above,n),Words.join(1n+above,n,GridWord.snoc(above,bit,top),suffix)) : U32}:
  +old_length = Nat.add(above,1n+n)
  +new_length = Nat.add(1n+above,n)
  +old = Codec.collect(old_length,[],Words.join(above,1n+n,top,WCon{bit,suffix}))
  +new = Codec.collect(new_length,[],Words.join(1n+above,n,GridWord.snoc(above,bit,top),suffix))
  Equal.trans(U32,Mask.word_mask(old_length,Words.join(above,1n+n,top,WCon{bit,suffix})),
    Catalog.mask(new_length,old),Catalog.mask(new_length,new),
    Equal.cong(Nat,U32,len => Catalog.mask(len,old),old_length,new_length,A.add_succ(above,n)),
    Equal.cong(+List<Bool>,U32,bits => Catalog.mask(new_length,bits),old,new,collect_extend(above,n,top,bit,suffix,[])))

def below_total(+above: Nat,+n: Nat) -> {Nat.is_lt(n,Nat.add(above,1n+n)) == True{} : Bool}:
  +inside = A.le_lt(n,Nat.add(above,n),A.add_right(0n,above,n,A.zero_le(above)))
  Equal.trans(Bool,Nat.is_lt(n,Nat.add(above,1n+n)),Nat.is_lt(n,1n+Nat.add(above,n)),True{},
    Equal.cong(Nat,Bool,limit => Nat.is_lt(n,limit),Nat.add(above,1n+n),1n+Nat.add(above,n),A.add_succ(above,n)),inside)

def no_prefix(n: Nat,word: Word(n)) -> {Laws.observe(n,word,[]) == True{} : Bool}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{_,_}: {==}

def mask_prefix(n: Nat,word: Word(n),prefix: +List<Bool>,+above: Nat,+top: Word(above),
  +within: {Nat.is_le(n,32n) == True{} : Bool}) ->
  {Prefix.column(n,Mask.word_mask(Nat.add(above,n),Words.join(above,n,top,word)),prefix) == Laws.observe(n,word,prefix) : Bool}:
  match n word prefix:
    case 0n WNil{} _: {==}
    case 1n+k WCon{_,_} Nil{}: {==}
    case 1n++k WCon{+cell,+tail} Con{+bit,+rest}:
      +mask = Mask.word_mask(Nat.add(above,1n+k),Words.join(above,1n+k,top,WCon{cell,tail}))
      +next_top = GridWord.snoc(above,cell,top)
      +next_mask = Mask.word_mask(Nat.add(1n+above,k),Words.join(1n+above,k,next_top,tail))
      +seen = Cells.cell(mask,k)
      +later = Prefix.column(k,mask,rest)
      +suffix = Laws.observe(k,tail,rest)
      +k_le = A.le_trans(k,1n+k,32n,A.le_step(k,k,A.le_refl(k)),within)
      +bit_lt = A.le_lt(k,31n,within)
      +physical = Mask.codec_catalog_mask_join_cell_exact(above,k,top,cell,tail,bit_lt,below_total(above,k))
      +same = Equal.trans(Bool,later,Prefix.column(k,next_mask,rest),suffix,
        Equal.cong(U32,Bool,m => Prefix.column(k,m,rest),mask,next_mask,preserve_mask(above,k,top,cell,tail)),
        mask_prefix(k,tail,rest,1n+above,next_top,k_le))
      Equal.trans(Bool,Bool.and(Prefix.agrees(bit,seen),later),Bool.and(Prefix.agrees(bit,cell),later),Bool.and(Prefix.agrees(bit,cell),suffix),
        Equal.cong(Bool,Bool,b => Bool.and(Prefix.agrees(bit,b),later),seen,cell,physical),
        Equal.cong(Bool,Bool,b => Bool.and(Prefix.agrees(bit,cell),b),later,suffix,same))

def and_assoc(x: Bool,+y: Bool,+z: Bool) ->
  {Bool.and(Bool.and(x,y),z) == Bool.and(x,Bool.and(y,z)) : Bool}:
  match x:
    case True{}: {==}
    case False{}: {==}

def drop_zero(prefix: +List<Bool>) -> {List.drop(&2,Bool,prefix,0n) == prefix : +List<Bool>}:
  match prefix:
    case Nil{}: {==}
    case Con{_,_}: {==}

def observe_join(n: Nat,+m: Nat,head: Word(n),+tail: Word(m),prefix: +List<Bool>) ->
  {Laws.observe(Nat.add(n,m),Words.join(n,m,head,tail),prefix) ==
    Bool.and(Laws.observe(n,head,prefix),Laws.observe(m,tail,List.drop(&2,Bool,prefix,n))) : Bool}:
  match n head prefix:
    case 0n WNil{} _:
      Equal.cong(+List<Bool>,Bool,bits => Laws.observe(m,tail,bits),prefix,List.drop(&2,Bool,prefix,0n),
        Equal.sym(+List<Bool>,List.drop(&2,Bool,prefix,0n),prefix,drop_zero(prefix)))
    case 1n++k WCon{+cell,+rest} Nil{}:
      +size : Nat = 1n+Nat.add(k,m)
      +joined : Word(size) = WCon{cell,Words.join(k,m,rest,tail)}
      Equal.trans(Bool,Laws.observe(size,joined,[]),True{},Laws.observe(m,tail,List.drop(&2,Bool,[],1n+k)),
        no_prefix(size,joined),Equal.sym(Bool,Laws.observe(m,tail,List.drop(&2,Bool,[],1n+k)),True{},no_prefix(m,tail)))
    case 1n++k WCon{+cell,+rest} Con{+bit,+remaining}:
      +current = Prefix.agrees(bit,cell)
      +a = Laws.observe(k,rest,remaining)
      +b = Laws.observe(m,tail,List.drop(&2,Bool,remaining,k))
      +here = Laws.observe(Nat.add(k,m),Words.join(k,m,rest,tail),remaining)
      Equal.trans(Bool,Bool.and(current,here),Bool.and(current,Bool.and(a,b)),Bool.and(Bool.and(current,a),b),
        Equal.cong(Bool,Bool,c => Bool.and(current,c),here,Bool.and(a,b),observe_join(k,m,rest,tail,remaining)),
        Equal.sym(Bool,Bool.and(Bool.and(current,a),b),Bool.and(current,Bool.and(a,b)),and_assoc(current,a,b)))

def observed_columns(n: Nat,layout: Geometry.Columns(n),+prefix: +List<Bool>) ->
  {Prefix.observed(n,prefix,Geometry.masks(n,layout)) == Laws.observe(Nat.mul(n,20n),Carrier.flatten(n,layout),prefix) : Bool}:
  match n layout:
    case 0n Unit{}: {==}
    case 1n++k Geometry.ColumnCons{+head,+tail}:
      +mask = Mask.word_mask(20n,head)
      +m = Nat.mul(k,20n)
      +bits = Carrier.flatten(k,tail)
      +kept = List.drop(&2,Bool,prefix,20n)
      +before = Prefix.column(20n,mask,prefix)
      +after = Prefix.observed(k,kept,Geometry.masks(k,tail))
      +x = Laws.observe(20n,head,prefix)
      +y = Laws.observe(m,bits,kept)
      +joined = Laws.observe(Nat.add(20n,m),Words.join(20n,m,head,bits),prefix)
      Equal.trans(Bool,Bool.and(before,after),Bool.and(x,after),joined,
        Equal.cong(Bool,Bool,b => Bool.and(b,after),before,x,mask_prefix(20n,head,prefix,0n,WNil{},{==})),
        Equal.trans(Bool,Bool.and(x,after),Bool.and(x,y),joined,
          Equal.cong(Bool,Bool,b => Bool.and(x,b),after,y,observed_columns(k,tail,kept)),
          Equal.sym(Bool,joined,Bool.and(x,y),observe_join(20n,m,head,bits,prefix))))

def Laws.codec_roof_grid_word_prefix(n,word,prefix):
  +layout = Geometry.split_columns(n,word)
  +native = Grid.native_columns(n,20n,GridWord.decode(n,word))
  +masks = Geometry.masks(n,layout)
  +encoded = Carrier.flatten(n,layout)
  +size = Nat.mul(n,20n)
  Equal.trans(Bool,Prefix.observed(n,prefix,native),Prefix.observed(n,prefix,masks),Laws.observe(size,word,prefix),
    Equal.cong(+List<U32>,Bool,cols => Prefix.observed(n,prefix,cols),native,masks,GridWords.decoded_masks(n,layout)),
    Equal.trans(Bool,Prefix.observed(n,prefix,masks),Laws.observe(size,encoded,prefix),Laws.observe(size,word,prefix),
      observed_columns(n,layout,prefix),
      Equal.cong(Word(size),Bool,bits => Laws.observe(size,bits,prefix),encoded,word,CarrierProof.flatten_split(n,word))))
