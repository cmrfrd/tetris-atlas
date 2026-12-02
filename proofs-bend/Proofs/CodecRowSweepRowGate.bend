import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/Solid.bend as Solid
import ./Arithmetic.bend as A
import ./CodecRoofBandRows.bend as BandProof
import ./CodecRoofBandRowsLaws.bend as Band
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasks.bend as MaskProof
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepRowGateLaws.bend as Laws

def not_not(a: Bool) -> {Bool.not(Bool.not(a)) == a : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def strict_not_equal(a: Nat,+b: Nat,lt: {Nat.is_lt(a,b) == True{} : Bool}) ->
  {Nat.is_eq(a,b) == False{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(lt))
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: strict_not_equal(k,j,lt)

def full_exact(width: Nat,row: Word(width)) ->
  {Nat.is_eq(Cells.count(width,row),width) == Masks.reduce(True{},width,row) : Bool}:
  match width row:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+rest}:
      +count = Cells.count(k,rest)
      +full = Masks.reduce(True{},k,rest)
      Equal.trans(Bool,Nat.is_eq(count,1n+k),False{},Bool.and(full,False{}),
        strict_not_equal(count,1n+k,A.le_lt(count,k,BandProof.word_area(k,rest))),
        A.and_false(full))
    case 1n++k WCon{True{},+rest}:
      +full = Masks.reduce(True{},k,rest)
      Equal.trans(Bool,Nat.is_eq(Cells.count(k,rest),k),full,Bool.and(full,True{}),
        full_exact(k,rest),Equal.sym(Bool,Bool.and(full,True{}),full,BandProof.and_true(full)))

def row_gate(+width: Nat,+row: Word(width),+complete_full: Bool,+complete_occupied: Bool,+above: Bool) ->
  {Free.allows_row(width,Cells.count(width,row),complete_full,complete_occupied,above) ==
    Bool.and(Bool.not(Bool.and(complete_full,Masks.reduce(True{},width,row))),
      Bool.or(Bool.or(complete_occupied,Masks.reduce(False{},width,row)),Bool.not(above))) : Bool}:
  +cells = Cells.count(width,row)
  +full = Masks.reduce(True{},width,row)
  +occupied = Masks.reduce(False{},width,row)
  +nonempty = Nat.is_lt(0n,cells)
  +left = Bool.not(Bool.and(complete_full,Nat.is_eq(cells,width)))
  +right = Bool.or(Bool.or(complete_occupied,nonempty),Bool.not(above))
  BandProof.and_cong(left,right,Bool.not(Bool.and(complete_full,full)),
    Bool.or(Bool.or(complete_occupied,occupied),Bool.not(above)),
    Equal.cong(Bool,Bool,b => Bool.not(Bool.and(complete_full,b)),Nat.is_eq(cells,width),full,full_exact(width,row)),
    Equal.cong(Bool,Bool,b => Bool.or(Bool.or(complete_occupied,b),Bool.not(above)),nonempty,occupied,
      Equal.sym(Bool,occupied,nonempty,BandProof.row_nonempty(width,row))))

def Laws.codec_row_sweep_entire_row_gate(width,row,above):
  row_gate(width,row,True{},False{},above)

def combine_swap(all: Bool,a: Bool,+b: Bool,+c: Bool) ->
  {Masks.combine(all,Masks.combine(all,a,b),c) == Masks.combine(all,Masks.combine(all,a,c),b) : Bool}:
  match all a:
    case True{} True{}: BandProof.and_same(b,c)
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: BandProof.or_same(b,c)

def initial_combine(all: Bool,value: Bool) -> {Masks.combine(all,all,value) == value : Bool}:
  match all:
    case False{}: {==}
    case True{}: {==}

def reduce_join(+all: Bool,+done: Nat,+pending: Nat,closed: Word(done),+open: Word(pending)) ->
  {Masks.reduce(all,Nat.add(done,pending),Prefix.join(done,pending,closed,open)) ==
    Masks.combine(all,Masks.reduce(all,done,closed),Masks.reduce(all,pending,open)) : Bool}:
  match done closed:
    case 0n WNil{}:
      +value = Masks.reduce(all,pending,open)
      Equal.sym(Bool,Masks.combine(all,all,value),value,initial_combine(all,value))
    case 1n++k WCon{+bit,+tail}:
      +a = Masks.reduce(all,k,tail)
      +b = Masks.reduce(all,pending,open)
      +first = Masks.reduce(all,Nat.add(k,pending),Prefix.join(k,pending,tail,open))
      Equal.trans(Bool,Masks.combine(all,first,bit),Masks.combine(all,Masks.combine(all,a,b),bit),
        Masks.combine(all,Masks.combine(all,a,bit),b),
        Equal.cong(Bool,Bool,x => Masks.combine(all,x,bit),first,Masks.combine(all,a,b),reduce_join(all,k,pending,tail,open)),
        combine_swap(all,a,b,bit))

def Laws.codec_row_sweep_split_row_gate(done,pending,closed,open,above):
  +width = Nat.add(done,pending)
  +joined = Prefix.join(done,pending,closed,open)
  +complete_full = Masks.reduce(True{},done,closed)
  +complete_occ = Masks.reduce(False{},done,closed)
  +partial = Free.allows_row(pending,Cells.count(pending,open),complete_full,complete_occ,above)
  +entire = Free.allows_row(width,Cells.count(width,joined),True{},False{},above)
  +a = Bool.and(complete_full,Masks.reduce(True{},pending,open))
  +b = Bool.or(complete_occ,Masks.reduce(False{},pending,open))
  +full = Masks.reduce(True{},width,joined)
  +occ = Masks.reduce(False{},width,joined)
  +goal = Bool.and(Bool.not(full),Bool.or(occ,Bool.not(above)))
  Equal.trans(Bool,partial,Bool.and(Bool.not(a),Bool.or(b,Bool.not(above))),entire,
    row_gate(pending,open,complete_full,complete_occ,above),
    Equal.trans(Bool,Bool.and(Bool.not(a),Bool.or(b,Bool.not(above))),goal,entire,
      BandProof.and_cong(Bool.not(a),Bool.or(b,Bool.not(above)),Bool.not(full),Bool.or(occ,Bool.not(above)),
        Equal.cong(Bool,Bool,Bool.not,a,full,Equal.sym(Bool,full,a,reduce_join(True{},done,pending,closed,open))),
        Equal.cong(Bool,Bool,x => Bool.or(x,Bool.not(above)),b,occ,
          Equal.sym(Bool,occ,b,reduce_join(False{},done,pending,closed,open)))),
      Equal.sym(Bool,entire,goal,Laws.codec_row_sweep_entire_row_gate(width,joined,above))))

def and_self(bit: Bool) -> {Bool.and(bit,bit) == bit : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def zero_implies_prefix(+height: Nat,word: Word(height)) ->
  {Bool.and(Solid.zero_bits(height,word),Solid.prefix_bits(height,word)) == Solid.zero_bits(height,word) : Bool}:
  match height word:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},rest}: and_self(Solid.zero_bits(k,rest))
    case 1n+k WCon{True{},_}: {==}

def prefix_row(bit: Bool,+height: Nat,+above: Word(height)) ->
  {Bool.and(Bool.or(bit,Solid.zero_bits(height,above)),Solid.prefix_bits(height,above)) ==
    Solid.prefix_bits(1n+height,WCon{bit,above}) : Bool}:
  match bit:
    case False{}: zero_implies_prefix(height,above)
    case True{}: {==}

def row_scan(+height: Nat,+width: Nat,rows: Grid.Grid(height,width)) ->
  {Laws.scan(height,width,rows) ==
    Bool.and(Band.uniform(False{},height,Masks.rows_mask(True{},height,width,rows)),
      Solid.prefix_bits(height,Masks.rows_mask(False{},height,width,rows))) : Bool}:
  match height rows:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+rest}:
      +full = Masks.reduce(True{},width,head)
      +occ = Masks.reduce(False{},width,head)
      +full_tail = Masks.rows_mask(True{},k,width,rest)
      +occ_tail = Masks.rows_mask(False{},k,width,rest)
      +empty = Solid.zero_bits(k,occ_tail)
      +a = Bool.not(full)
      +b = Bool.or(occ,empty)
      +c = Band.uniform(False{},k,full_tail)
      +d = Solid.prefix_bits(k,occ_tail)
      +row = Free.allows_row(width,Cells.count(width,head),True{},False{},Bool.not(empty))
      +scan = Laws.scan(k,width,rest)
      +local = Equal.trans(Bool,row,Bool.and(a,Bool.or(occ,Bool.not(Bool.not(empty)))),Bool.and(a,b),
        Laws.codec_row_sweep_entire_row_gate(width,head,Bool.not(empty)),
        Equal.cong(Bool,Bool,x => Bool.and(a,Bool.or(occ,x)),Bool.not(Bool.not(empty)),empty,not_not(empty)))
      +done = Bool.and(Band.uniform(False{},1n+k,WCon{full,full_tail}),
        Solid.prefix_bits(1n+k,WCon{occ,occ_tail}))
      Equal.trans(Bool,Bool.and(row,scan),Bool.and(Bool.and(a,b),Bool.and(c,d)),done,
        BandProof.and_cong(row,scan,Bool.and(a,b),Bool.and(c,d),local,row_scan(k,width,rest)),
        Equal.trans(Bool,Bool.and(Bool.and(a,b),Bool.and(c,d)),Bool.and(Bool.and(a,c),Bool.and(b,d)),done,
          BandProof.cross(a,b,c,d),
          BandProof.and_cong(Bool.and(a,c),Bool.and(b,d),Band.uniform(False{},1n+k,WCon{full,full_tail}),
            Solid.prefix_bits(1n+k,WCon{occ,occ_tail}),
            Equal.cong(Bool,Bool,x => Bool.and(x,c),a,Band.bit_matches(False{},full),
              Equal.sym(Bool,Band.bit_matches(False{},full),a,BandProof.wanted_bit(False{},full))),
            prefix_row(occ,k,occ_tail))))

def catalog_mask(+all: Bool,+others: Nat,+height: Nat,+rows: Grid.Grid(height,1n+others)) ->
  {Masks.native_read(all,Catalog.measure(Grid.native_columns(1n+others,height,Grid.transpose(height,1n+others,rows)))) ==
    U32{Grid.fit(32n,height,Masks.rows_mask(all,height,1n+others,rows))} : U32}:
  +width : Nat = 1n+others
  +cols = Grid.transpose(height,width,rows)
  +target = Masks.rows_mask(all,height,width,rows)
  Equal.trans(U32,Masks.native_read(all,Catalog.measure(Grid.native_columns(width,height,cols))),
    U32{Grid.fit(32n,height,Masks.mask(all,width,height,cols))},U32{Grid.fit(32n,height,target)},
    Masks.codec_roof_catalog_row_mask(all,others,height,cols),
    Equal.cong(Word(height),U32,w => U32{Grid.fit(32n,height,w)},Masks.mask(all,width,height,cols),target,
      MaskProof.row_mask_transpose(all,height,width,rows)))

def Laws.codec_row_sweep_catalog_row_gate(others,height,rows,inside):
  +width : Nat = 1n+others
  +stats = Catalog.measure(Grid.native_columns(width,height,Grid.transpose(height,width,rows)))
  +full = Masks.rows_mask(True{},height,width,rows)
  +occ = Masks.rows_mask(False{},height,width,rows)
  +some = Masks.native_read(False{},stats)
  +all = Masks.native_read(True{},stats)
  +packed_full : U32 = U32{Grid.fit(32n,height,full)}
  +packed_occ : U32 = U32{Grid.fit(32n,height,occ)}
  +no_full = Band.uniform(False{},height,full)
  +no_gap = Solid.prefix_bits(height,occ)
  +native = Bool.and(U32.is_zero(all),Solid.column_prefix(some))
  +scanned = Laws.scan(height,width,rows)
  Equal.trans(Bool,Band.catalog(stats),native,scanned,BandProof.read_catalog(stats),
    Equal.trans(Bool,native,Bool.and(no_full,no_gap),scanned,
      BandProof.and_cong(U32.is_zero(all),Solid.column_prefix(some),no_full,no_gap,
        Equal.trans(Bool,U32.is_zero(all),U32.is_zero(packed_full),no_full,
          Equal.cong(U32,Bool,U32.is_zero,all,packed_full,catalog_mask(True{},others,height,rows)),
          BandProof.native_zero(height,full,inside)),
        Equal.trans(Bool,Solid.column_prefix(some),Solid.column_prefix(packed_occ),no_gap,
          Equal.cong(U32,Bool,Solid.column_prefix,some,packed_occ,catalog_mask(False{},others,height,rows)),
          BandProof.prefix_pad(32n,height,occ,inside))),
      Equal.sym(Bool,scanned,Bool.and(no_full,no_gap),row_scan(height,width,rows))))
