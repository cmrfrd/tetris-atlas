import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRows.bend as GateProof
import ./CodecRoofBandRowsLaws.bend as Gates
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasks.bend as MaskProof
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRoofUpper.bend as UpperProof
import ./CodecRoofUpperLaws.bend as Cursor
import ./WordEquality.bend as WordEq
import ./CodecRoofTerminalRowsLaws.bend as Laws

def compose_bit(all: Bool,a: Bool,+b: Bool,+c: Bool) ->
  {Masks.combine(all,Masks.combine(all,a,b),c) == Masks.combine(all,a,Masks.combine(all,c,b)) : Bool}:
  match all a:
    case False{} False{}: GateProof.or_same(b,c)
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: GateProof.and_same(b,c)

def cons_equal(+n: Nat,+a: Bool,+x: Bool,+left: Word(n),+right: Word(n),head: {a == x : Bool},tail: {left == right : Word(n)}) ->
  {WCon{a,left} == WCon{x,right} : Word(1n+n)}:
  Equal.trans(Word(1n+n),WCon{a,left},WCon{x,left},WCon{x,right},
    Equal.cong(Bool,Word(1n+n),bit => WCon{bit,left},a,x,head),WordEq.cons(n,x,left,right,tail))

def compose_word(+mode: Bool,n: Nat,+a: Word(n),+b: Word(n),+c: Word(n)) ->
  {Masks.merge(mode,n,Masks.merge(mode,n,a,b),c) == Masks.merge(mode,n,a,Masks.merge(mode,n,c,b)) : Word(n)}:
  match mode n a b c:
    case False{} 0n WNil{} WNil{} WNil{}: {==}
    case True{} 0n WNil{} WNil{} WNil{}: {==}
    case False{} 1n++k WCon{+x,+p} WCon{+y,+q} WCon{+z,+r}:
      cons_equal(k,Bool.or(Bool.or(x,y),z),Bool.or(x,Bool.or(z,y)),Word.or(k,Word.or(k,p,q),r),Word.or(k,p,Word.or(k,r,q)),
        compose_bit(False{},x,y,z),compose_word(False{},k,p,q,r))
    case True{} 1n++k WCon{+x,+p} WCon{+y,+q} WCon{+z,+r}:
      cons_equal(k,Bool.and(Bool.and(x,y),z),Bool.and(x,Bool.and(z,y)),Word.and(k,Word.and(k,p,q),r),Word.and(k,p,Word.and(k,r,q)),
        compose_bit(True{},x,y,z),compose_word(True{},k,p,q,r))

def add_right_seed(+all: Bool,+n: Nat,+word: Word(n)) ->
  {Masks.merge(all,n,word,Masks.fill(all,n)) == word : Word(n)}:
  +seed = Masks.fill(all,n)
  +first = Masks.merge(all,n,seed,word)
  +proof = MaskProof.merge_identity(all,n,word)
  +left = Masks.merge(all,n,word,seed)
  +middle = Masks.merge(all,n,first,seed)
  +right = Masks.merge(all,n,seed,first)
  Equal.trans(Word(n),left,middle,word,
    Equal.cong(Word(n),Word(n),v => Masks.merge(all,n,v,seed),word,first,Equal.sym(Word(n),first,word,proof)),
    Equal.trans(Word(n),middle,right,word,compose_word(all,n,seed,word,seed),
      Equal.trans(Word(n),right,first,word,MaskProof.merge_identity(all,n,first),proof)))

def compose_native(+all: Bool,a: U32,b: U32,c: U32) ->
  {MaskProof.packed_merge(all,MaskProof.packed_merge(all,a,b),c) ==
    MaskProof.packed_merge(all,a,MaskProof.packed_merge(all,c,b)) : U32}:
  match a b c:
    case U32{+x} U32{+y} U32{+z}:
      WordEq.u32(Masks.merge(all,32n,Masks.merge(all,32n,x,y),z),Masks.merge(all,32n,x,Masks.merge(all,32n,z,y)),compose_word(all,32n,x,y,z))

def native_seed(+all: Bool,source: U32) ->
  {source == MaskProof.packed_merge(all,source,Masks.native_read(all,Catalog.measure([]))) : U32}:
  match source:
    case U32{+bits}:
      +anchor : U32 = U32{Masks.fill(all,32n)}
      +expected = MaskProof.packed_merge(all,U32{bits},anchor)
      Equal.trans(U32,U32{bits},expected,MaskProof.packed_merge(all,U32{bits},Masks.native_read(all,Catalog.measure([]))),
        Equal.sym(U32,expected,U32{bits},WordEq.u32(Masks.merge(all,32n,bits,Masks.fill(all,32n)),bits,add_right_seed(all,32n,bits))),
        Equal.cong(U32,U32,MaskProof.packed_merge(all,U32{bits}),anchor,Masks.native_read(all,Catalog.measure([])),
          Equal.sym(U32,Masks.native_read(all,Catalog.measure([])),anchor,MaskProof.read_empty(all))))

def byte_bits(byte: Upper.Byte) -> U32:
  Upper.Byte{bits,_,_} = byte
  bits

def join_read(all: Bool,byte: Upper.Byte,cursor: Upper.Cursor) ->
  {Laws.read(all,Upper.join(cursor,byte)) == MaskProof.packed_merge(all,Laws.read(all,cursor),byte_bits(byte)) : U32}:
  match all byte cursor:
    case False{} Upper.Byte{U32{_},_,_} Upper.Cursor{Upper.Tail{_,_,_},_,_,U32{_},_,_}: {==}
    case True{} Upper.Byte{U32{_},_,_} Upper.Cursor{Upper.Tail{_,_,_},_,U32{_},_,_,_}: {==}

def append_read(+all: Bool,word: +List<Upper.Byte>,+cursor: Upper.Cursor) ->
  {Laws.read(all,Cursor.append_word(word,cursor)) ==
    MaskProof.packed_merge(all,Laws.read(all,cursor),Masks.native_read(all,Catalog.measure(Upper.codes(word)))) : U32}:
  match word:
    case Nil{}: native_seed(all,Laws.read(all,cursor))
    case Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      +next = Upper.join(cursor,byte)
      +seed = Laws.read(all,cursor)
      +saved = Laws.read(all,next)
      +folded = Masks.native_read(all,Catalog.measure(Upper.codes(rest)))
      +acc = MaskProof.packed_merge(all,seed,bits)
      +src = Catalog.measure(Upper.codes(Con{byte,rest}))
      +row = Masks.native_read(all,src)
      +target = MaskProof.packed_merge(all,seed,row)
      +old = MaskProof.packed_merge(all,saved,folded)
      +joined = MaskProof.packed_merge(all,acc,folded)
      +next_row = MaskProof.packed_merge(all,folded,bits)
      Equal.trans(U32,Laws.read(all,Cursor.append_word(rest,next)),old,target,append_read(all,rest,next),
        Equal.trans(U32,old,joined,target,Equal.cong(U32,U32,v => MaskProof.packed_merge(all,v,folded),saved,acc,join_read(all,byte,cursor)),
          Equal.trans(U32,joined,MaskProof.packed_merge(all,seed,next_row),target,compose_native(all,seed,bits,folded),
            Equal.cong(U32,U32,MaskProof.packed_merge(all,seed),next_row,row,
              Equal.sym(U32,row,next_row,MaskProof.read_add(all,bits,Catalog.measure(Upper.codes(rest))))))))

def initial_read(all: Bool) -> {Laws.read(all,Upper.initial()) == U32{Grid.fit(32n,8n,Masks.fill(all,8n))} : U32}:
  match all:
    case True{}: {==}
    case False{}: {==}

def initial_packed(+all: Bool,+word: Word(8n)) ->
  {MaskProof.packed_merge(all,Laws.read(all,Upper.initial()),U32{Grid.fit(32n,8n,word)}) == U32{Grid.fit(32n,8n,word)} : U32}:
  +pad = Grid.fit(32n,8n,word)
  +seed = Masks.fill(all,8n)
  +clipped = Grid.fit(32n,8n,seed)
  +full = Masks.merge(all,32n,clipped,pad)
  +reduced = Grid.fit(32n,8n,Masks.merge(all,8n,seed,word))
  Equal.trans(U32,MaskProof.packed_merge(all,Laws.read(all,Upper.initial()),U32{pad}),U32{full},U32{pad},
    Equal.cong(U32,U32,v => MaskProof.packed_merge(all,v,U32{pad}),Laws.read(all,Upper.initial()),U32{clipped},initial_read(all)),
    Equal.trans(U32,U32{full},U32{reduced},U32{pad},
      WordEq.u32(full,reduced,MaskProof.fit_merge(all,32n,8n,seed,word)),
      Equal.cong(Word(8n),U32,w => U32{Grid.fit(32n,8n,w)},Masks.merge(all,8n,seed,word),word,MaskProof.merge_identity(all,8n,word))))

def initial_catalog(+all: Bool,+others: Nat,+upper: Grid.Grid(1n+others,8n)) ->
  {MaskProof.packed_merge(all,Laws.read(all,Upper.initial()),Masks.native_read(all,Catalog.measure(Grid.native_columns(1n+others,8n,upper)))) ==
    Masks.native_read(all,Catalog.measure(Grid.native_columns(1n+others,8n,upper))) : U32}:
  +word = Masks.mask(all,1n+others,8n,upper)
  +raw = Masks.native_read(all,Catalog.measure(Grid.native_columns(1n+others,8n,upper)))
  +packed : U32 = U32{Grid.fit(32n,8n,word)}
  +seed = Laws.read(all,Upper.initial())
  +same = Masks.codec_roof_catalog_row_mask(all,others,8n,upper)
  Equal.trans(U32,MaskProof.packed_merge(all,seed,raw),MaskProof.packed_merge(all,seed,packed),raw,
    Equal.cong(U32,U32,MaskProof.packed_merge(all,seed),raw,packed,same),
    Equal.trans(U32,MaskProof.packed_merge(all,seed,packed),packed,raw,initial_packed(all,word),Equal.sym(U32,raw,packed,same)))

def observe_exact(+all: Bool,+others: Nat,+upper: Grid.Grid(1n+others,8n),+word: +List<Upper.Byte>,
  same: {Upper.codes(word) == Grid.native_columns(1n+others,8n,upper) : +List<U32>}) ->
  {Laws.read(all,Cursor.append_word(word,Upper.initial())) == Masks.native_read(all,Catalog.measure(Grid.native_columns(1n+others,8n,upper))) : U32}:
  +seed = Laws.read(all,Upper.initial())
  +cols = Grid.native_columns(1n+others,8n,upper)
  +from = Upper.codes(word)
  +old = MaskProof.packed_merge(all,seed,Masks.native_read(all,Catalog.measure(from)))
  +new = MaskProof.packed_merge(all,seed,Masks.native_read(all,Catalog.measure(cols)))
  +out = Masks.native_read(all,Catalog.measure(cols))
  Equal.trans(U32,Laws.read(all,Cursor.append_word(word,Upper.initial())),old,out,append_read(all,word,Upper.initial()),
    Equal.trans(U32,old,new,out,
      Equal.cong(+List<U32>,U32,cs => MaskProof.packed_merge(all,seed,Masks.native_read(all,Catalog.measure(cs))),from,cols,same),
      initial_catalog(all,others,upper)))

def terminal_shape(+cap: Nat,+border: Frontier.Border,cursor: Upper.Cursor) ->
  {Upper.terminal(cursor,cap,border) == Bool.and(Bool.and(U32.is_zero(Laws.read(True{},cursor)),U32.is_eq(Laws.read(False{},cursor),255)),
    Laws.rest(cursor,cap,border)) : Bool}:
  match cursor:
    case Upper.Cursor{_,_,_,_,_,_}: {==}

def Laws.codec_roof_terminal_rows_exact(others,upper,word,cap,border,matches):
  +cursor = Cursor.append_word(word,Upper.initial())
  +summary = Catalog.measure(Grid.native_columns(1n+others,8n,upper))
  +common = Laws.read(True{},cursor)
  +occupied = Laws.read(False{},cursor)
  +full = Masks.native_read(True{},summary)
  +some = Masks.native_read(False{},summary)
  +old = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
  +new = Gates.columns(1n+others,8n,upper)
  +rest = Laws.rest(cursor,cap,border)
  +same = Equal.trans(Bool,old,Gates.upper_gate(summary),new,
    GateProof.and_cong(U32.is_zero(common),U32.is_eq(occupied,255),U32.is_zero(full),U32.is_eq(some,255),
      Equal.cong(U32,Bool,U32.is_zero,common,full,observe_exact(True{},others,upper,word,matches)),
      Equal.cong(U32,Bool,p => U32.is_eq(p,255),occupied,some,observe_exact(False{},others,upper,word,matches))),
    Gates.codec_roof_eight_row_mask_gate(others,upper))
  Equal.trans(Bool,Upper.terminal(cursor,cap,border),Bool.and(old,rest),Bool.and(new,rest),terminal_shape(cap,border,cursor),
    Equal.cong(Bool,Bool,b => Bool.and(b,rest),old,new,same))
