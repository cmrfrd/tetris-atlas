import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./BoundaryKey.bend as Boundary
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecPrefixCharge.bend as ChargeProof
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasks.bend as MaskProof
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepHoleGeometryLaws.bend as Laws
import ./CodecRowSweepLabels.bend as LabelsProof
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./Reflection.bend as Reflect

def column_holes(width: Nat,+height: Nat,columns: Grid.Grid(width,height)) -> Nat:
  match width columns:
    case 0n Unit{}: 0n
    case 1n+k Grid.Line{head,tail}: Nat.add(ChargeProof.word_charge(height,head),column_holes(k,height,tail))

def row_union_mask(height: Nat,+width: Nat,rows: Grid.Grid(height,width)) ->
  {Grid.row_union(width,Grid.row_words(height,width,rows)) == Masks.mask(False{},height,width,rows) : Word(width)}:
  match height rows:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +union = Grid.row_union(width,Grid.row_words(k,width,tail))
      +mask = Masks.mask(False{},k,width,tail)
      Equal.cong(Word(width),Word(width),w => Word.or(width,w,head),union,mask,row_union_mask(k,width,tail))

def presence(height: Nat,word: Word(height)) ->
  {Bits.nonzero(height,word) == Masks.reduce(False{},height,word) : Bool}:
  match height word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+head,+tail}:
      +seen = Bits.nonzero(k,tail)
      +mask = Masks.reduce(False{},k,tail)
      Equal.trans(Bool,Bool.or(head,seen),Bool.or(head,mask),Bool.or(mask,head),
        Equal.cong(Bool,Bool,Bool.or(head),seen,mask,presence(k,tail)),Reflect.or_comm(head,mask))

def drop_cons(+n: Nat,seen: Bool,filled: Bool,+before: Word(n),+now: Word(n)) ->
  {Labels.dropped(1n+n,WCon{seen,before},WCon{filled,now}) ==
    Nat.add(Charge.debit(seen,filled),Labels.dropped(n,before,now)) : Nat}:
  match seen filled:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def interleave(+debit: Nat,+head: Nat,+tail: Nat,+more: Nat) ->
  {Nat.add(Nat.add(debit,head),Nat.add(tail,more)) ==
    Nat.add(Nat.add(head,tail),Nat.add(debit,more)) : Nat}:
  +rest = Nat.add(tail,more)
  Equal.trans(Nat,Nat.add(Nat.add(debit,head),rest),Nat.add(debit,Nat.add(head,rest)),Nat.add(Nat.add(head,tail),Nat.add(debit,more)),
    A.add_assoc(debit,head,rest),
    Equal.trans(Nat,Nat.add(debit,Nat.add(head,rest)),Nat.add(head,Nat.add(debit,rest)),Nat.add(Nat.add(head,tail),Nat.add(debit,more)),
      A.add_swap(debit,head,rest),
      Equal.trans(Nat,Nat.add(head,Nat.add(debit,rest)),Nat.add(head,Nat.add(tail,Nat.add(debit,more))),
        Nat.add(Nat.add(head,tail),Nat.add(debit,more)),
        Equal.cong(Nat,Nat,Nat.add(head),Nat.add(debit,rest),Nat.add(tail,Nat.add(debit,more)),A.add_swap(debit,tail,more)),
        Equal.sym(Nat,Nat.add(Nat.add(head,tail),Nat.add(debit,more)),Nat.add(head,Nat.add(tail,Nat.add(debit,more))),
          A.add_assoc(head,tail,Nat.add(debit,more))))))

def column_step(+height: Nat,+bit: Bool,+word: Word(height)) ->
  {ChargeProof.word_charge(1n+height,WCon{bit,word}) ==
    Nat.add(Charge.debit(Masks.reduce(False{},height,word),bit),ChargeProof.word_charge(height,word)) : Nat}:
  +old = ChargeProof.word_charge(height,word)
  +seen = Bits.nonzero(height,word)
  +expected = Masks.reduce(False{},height,word)
  Equal.trans(Nat,ChargeProof.word_charge(1n+height,WCon{bit,word}),Nat.add(Charge.debit(seen,bit),old),
    Nat.add(Charge.debit(expected,bit),old),ChargeProof.word_charge_step(bit,height,word),
    Equal.cong(Bool,Nat,k => Nat.add(Charge.debit(k,bit),old),seen,expected,presence(height,word)))

def push_holes(width: Nat,+height: Nat,+row: Word(width),+columns: Grid.Grid(width,height)) ->
  {column_holes(width,1n+height,Grid.push(width,height,row,columns)) ==
    Nat.add(column_holes(width,height,columns),Labels.dropped(width,Masks.rows_mask(False{},width,height,columns),row)) : Nat}:
  match width row columns:
    case 0n WNil{} Unit{}: {==}
    case 1n++k WCon{+bit,+rest} Grid.Line{+col,+tail}:
      +a = ChargeProof.word_charge(height,col)
      +b = column_holes(k,height,tail)
      +seen = Masks.reduce(False{},height,col)
      +debit = Charge.debit(seen,bit)
      +mask = Masks.rows_mask(False{},k,height,tail)
      +more = Labels.dropped(k,mask,rest)
      +first = ChargeProof.word_charge(1n+height,WCon{bit,col})
      +second = column_holes(k,1n+height,Grid.push(k,height,rest,tail))
      +drops = Labels.dropped(1n+k,WCon{seen,mask},WCon{bit,rest})
      +prior = Nat.add(a,b)
      Equal.trans(Nat,Nat.add(first,second),Nat.add(Nat.add(debit,a),Nat.add(b,more)),Nat.add(prior,drops),
        Equal.trans(Nat,Nat.add(first,second),Nat.add(Nat.add(debit,a),second),Nat.add(Nat.add(debit,a),Nat.add(b,more)),
          Equal.cong(Nat,Nat,x => Nat.add(x,second),first,Nat.add(debit,a),column_step(height,bit,col)),
          Equal.cong(Nat,Nat,Nat.add(Nat.add(debit,a)),second,Nat.add(b,more),push_holes(k,height,rest,tail))),
        Equal.trans(Nat,Nat.add(Nat.add(debit,a),Nat.add(b,more)),Nat.add(prior,Nat.add(debit,more)),Nat.add(prior,drops),
          interleave(debit,a,b,more),
          Equal.cong(Nat,Nat,Nat.add(prior),Nat.add(debit,more),drops,Equal.sym(Nat,drops,Nat.add(debit,more),drop_cons(k,seen,bit,mask,rest)))))

def empty_holes(width: Nat) -> {column_holes(width,0n,Grid.empty_lines(width)) == 0n : Nat}:
  match width:
    case 0n: {==}
    case 1n+k: empty_holes(k)

def row_holes(+height: Nat,+width: Nat,rows: Grid.Grid(height,width)) ->
  {Laws.holes(height,width,rows) == column_holes(width,height,Grid.transpose(height,width,rows)) : Nat}:
  match height rows:
    case 0n Unit{}: Equal.sym(Nat,column_holes(width,0n,Grid.empty_lines(width)),0n,empty_holes(width))
    case 1n++k Grid.Line{+head,+above}:
      +cols = Grid.transpose(k,width,above)
      +column_mask = Masks.rows_mask(False{},width,k,cols)
      +board_mask = Masks.mask(False{},k,width,above)
      +union = Grid.row_union(width,Grid.row_words(k,width,above))
      +before = Laws.holes(k,width,above)
      +older = column_holes(width,k,cols)
      +new = column_holes(width,1n+k,Grid.push(width,k,head,cols))
      +mask = Equal.trans(Word(width),union,board_mask,column_mask,row_union_mask(k,width,above),
        Masks.codec_roof_transposed_row_mask(False{},k,width,above))
      +spent = Labels.dropped(width,column_mask,head)
      Equal.trans(Nat,Nat.add(before,Labels.dropped(width,union,head)),Nat.add(older,spent),new,
        Equal.trans(Nat,Nat.add(before,Labels.dropped(width,union,head)),Nat.add(older,Labels.dropped(width,union,head)),Nat.add(older,spent),
          Equal.cong(Nat,Nat,x => Nat.add(x,Labels.dropped(width,union,head)),before,older,row_holes(k,width,above)),
          Equal.cong(Word(width),Nat,w => Nat.add(older,Labels.dropped(width,w,head)),union,column_mask,mask)),
        Equal.sym(Nat,new,Nat.add(older,spent),push_holes(width,k,head,cols)))

def height_fit(dst: Nat,src: Nat,+word: Word(src),fits: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Cells.height(dst,Grid.fit(dst,src,word)) == Cells.height(src,word) : Nat}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({0n == Cells.height(1n+k,word) : Nat},A.false_true(fits))
    case 1n+k 0n WNil{}: Boundary.height_zero(1n+k)
    case 1n++k 1n++j WCon{+bit,+tail}:
      Equal.cong(Nat,Nat,Cells.height_cons(bit),Cells.height(k,Grid.fit(k,j,tail)),Cells.height(j,tail),height_fit(k,j,tail,fits))

def packed_charge(+height: Nat,+word: Word(height),+fits: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {Bound.packed_holes(U32{Grid.fit(32n,height,word)}) == ChargeProof.word_charge(height,word) : Nat}:
  +padded = Grid.fit(32n,height,word)
  +a = ChargeProof.word_charge(32n,padded)
  +b = ChargeProof.word_charge(height,word)
  Equal.trans(Nat,Bound.packed_holes(U32{padded}),a,b,ChargeProof.packed_to_word(padded),
    ChargeProof.subtract_equal(Cells.height(32n,padded),Cells.count(32n,padded),Cells.height(height,word),Cells.count(height,word),
      height_fit(32n,height,word,fits),GridProof.count_fit(32n,height,word,fits)))

def charged_add(+column: U32,stats: Catalog.BoardStats) ->
  {Bound.charged(Catalog.add_column(column,Cells.column_count(column),stats)) ==
    Nat.add(Bound.packed_holes(column),Bound.charged(stats)) : Nat}:
  match stats:
    case Catalog.Stats{_,_,_,spent}: A.add_comm(spent,Bound.packed_holes(column))

def native_holes(width: Nat,+height: Nat,columns: Grid.Grid(width,height),+fits: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {Bound.charged(Catalog.measure(Grid.native_columns(width,height,columns))) == column_holes(width,height,columns) : Nat}:
  match width columns:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +packed : U32 = U32{Grid.fit(32n,height,head)}
      +rest = Catalog.measure(Grid.native_columns(k,height,tail))
      +a = Bound.packed_holes(packed)
      +b = Bound.charged(rest)
      +c = ChargeProof.word_charge(height,head)
      +d = column_holes(k,height,tail)
      Equal.trans(Nat,Bound.charged(Catalog.add_column(packed,Cells.column_count(packed),rest)),Nat.add(a,b),Nat.add(c,d),
        charged_add(packed,rest),
        Equal.trans(Nat,Nat.add(a,b),Nat.add(c,b),Nat.add(c,d),
          Equal.cong(Nat,Nat,x => Nat.add(x,b),a,c,packed_charge(height,head,fits)),
          Equal.cong(Nat,Nat,Nat.add(c),b,d,native_holes(k,height,tail,fits))))

def Laws.codec_row_sweep_geometry_holes(height,width,rows,fits):
  +columns = Grid.transpose(height,width,rows)
  +total = column_holes(width,height,columns)
  +catalog = Bound.charged(Catalog.measure(Grid.native_columns(width,height,columns)))
  Equal.trans(Nat,Laws.holes(height,width,rows),total,catalog,row_holes(height,width,rows),
    Equal.sym(Nat,catalog,total,native_holes(width,height,columns,fits)))
