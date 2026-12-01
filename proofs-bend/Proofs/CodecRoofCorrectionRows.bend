import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofUpperLaws.bend as Cursor
import ./CodecRoofTerminalRows.bend as TerminalProof
import ./CodecRoofTerminalRowsLaws.bend as Terminal
import ./CodecRoofTraceRoll.bend as RollProof
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofUnion.bend as UnionProof
import ./CodecRoofUnionLaws.bend as Union
import ./Equality.bend as Logic
import ./Arithmetic.bend as A
import ./Rows.bend as BitsAnd
import ./Occupancy.bend as BitsOr
import ./CodecRoofRowMasks.bend as MaskProof
import ../Tetris/Cells.bend as Cells
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofBandRows.bend as RowProof
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRoofRowPartition.bend as PartitionProof
import ./CodecRoofRowPartitionLaws.bend as Partition
import ./CodecRoofPrefixLaws.bend as Prefix

import ./Bits.bend as Bits
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofRelaxedBudget.bend as Budget
import ./CodecRoofRelaxedPopulation.bend as RelaxedProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofUnionLaws.bend as Weight
import ./CodecRoofCorrectionRowsLaws.bend as Laws

def reduce_step(fill: Bool,bit: Bool,tail: Bool) ->
  {Bool.and(Prefix.agrees(fill,bit),Prefix.agrees(fill,tail)) ==
    Prefix.agrees(fill,Masks.combine(fill,tail,bit)) : Bool}:
  match fill bit tail:
    case False{} False{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def initial(fill: Bool) -> {True{} == Prefix.agrees(fill,fill) : Bool}:
  match fill:
    case True{}: {==}
    case False{}: {==}

def mix_shape(+occupied: Bool,+full: Bool) ->
  {Bool.and(Bool.not(Prefix.agrees(False{},occupied)),Bool.not(Prefix.agrees(True{},full))) ==
    Bool.and(Rows.bit_matches(False{},full),Rows.bit_matches(True{},occupied)) : Bool}:
  match occupied full:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def filled_bit(+all: Bool,height: Nat,+row: Nat,inside: {Nat.is_lt(row,height) == True{} : Bool}) ->
  {Cells.bit(height,Masks.fill(all,height),row) == all : Bool}:
  match height row:
    case 0n r:
      Empty.absurd({False{} == all : Bool},GridProof.below_zero(r,inside))
    case 1n++h 0n:
      %Equal.sym(Word(1n+h),Masks.fill(all,1n+h),WCon{all,Masks.fill(all,h)},MaskProof.fill_cons(all,h)) :
        {Cells.bit(1n+h,_,0n) == all : Bool}
      {==}
    case 1n++h 1n+r:
      %Equal.sym(Word(1n+h),Masks.fill(all,1n+h),WCon{all,Masks.fill(all,h)},MaskProof.fill_cons(all,h)) :
        {Cells.bit(1n+h,_,1n+r) == all : Bool}
      filled_bit(all,h,r,inside)

def merged_bit(all: Bool,+height: Nat,+left: Word(height),+right: Word(height),+row: Nat) ->
  {Cells.bit(height,Masks.merge(all,height,left,right),row) ==
    Masks.combine(all,Cells.bit(height,left,row),Cells.bit(height,right,row)) : Bool}:
  match all:
    case True{}: BitsAnd.bit_and(height,left,right,row)
    case False{}: BitsOr.bit_or(height,left,right,row)

def uniform_mask(+all: Bool,width: Nat,+height: Nat,grid: Grid.Grid(width,height),+row: Nat,
  +inside: {Nat.is_lt(row,height) == True{} : Bool},+fits: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Partition.uniform(Grid.native_columns(width,height,grid),row,all) ==
    Prefix.agrees(all,Cells.bit(height,Masks.mask(all,width,height,grid),row)) : Bool}:
  match width grid:
    case 0n Unit{}:
      +seed = Cells.bit(height,Masks.fill(all,height),row)
      Equal.trans(Bool,True{},Prefix.agrees(all,all),Prefix.agrees(all,seed),initial(all),
        Equal.cong(Bool,Bool,Prefix.agrees(all),all,seed,
          Equal.sym(Bool,seed,all,filled_bit(all,height,row,inside))))
    case 1n++k Grid.Line{+column,+tail}:
      +prior = Masks.mask(all,k,height,tail)
      +native = Cells.cell(U32{Grid.fit(32n,height,column)},row)
      +cell = Cells.bit(height,column,row)
      +raw = Cells.bit(height,prior,row)
      +merged = Cells.bit(height,Masks.merge(all,height,prior,column),row)
      +both = Masks.combine(all,raw,cell)
      +more = Partition.uniform(Grid.native_columns(k,height,tail),row,all)
      Equal.trans(Bool,Bool.and(Prefix.agrees(all,native),more),Bool.and(Prefix.agrees(all,cell),Prefix.agrees(all,raw)),Prefix.agrees(all,merged),
        RowProof.and_cong(Prefix.agrees(all,native),more,Prefix.agrees(all,cell),Prefix.agrees(all,raw),
          Equal.cong(Bool,Bool,Prefix.agrees(all),native,cell,GridProof.fit_cell(32n,height,column,row,fits)),
          uniform_mask(all,k,height,tail,row,inside,fits)),
        Equal.trans(Bool,Bool.and(Prefix.agrees(all,cell),Prefix.agrees(all,raw)),Prefix.agrees(all,both),Prefix.agrees(all,merged),
          reduce_step(all,cell,raw),
          Equal.cong(Bool,Bool,Prefix.agrees(all),both,merged,
            Equal.sym(Bool,merged,both,merged_bit(all,height,prior,column,row)))))

def row_pass(+height: Nat, full: Word(height), occupied: Word(height),+row: Nat) -> Bool:
  Bool.and(Rows.bit_matches(False{},Cells.bit(height,full,row)),Rows.bit_matches(True{},Cells.bit(height,occupied,row)))

def mask_rows(count: Nat,+height: Nat,+full: Word(height),+occupied: Word(height)) -> Bool:
  match count:
    case 0n: True{}
    case 1n++k: Bool.and(mask_rows(k,height,full,occupied),row_pass(height,full,occupied,k))

def masks_tail(count: Nat,+height: Nat,+full: Word(height),+occupied: Word(height),+f: Bool,+o: Bool) ->
  {mask_rows(1n+count,1n+height,WCon{f,full},WCon{o,occupied}) ==
    Bool.and(Bool.and(Rows.bit_matches(False{},f),Rows.bit_matches(True{},o)),mask_rows(count,height,full,occupied)) : Bool}:
  match count:
    case 0n:
      +head = Bool.and(Rows.bit_matches(False{},f),Rows.bit_matches(True{},o))
      Equal.sym(Bool,Bool.and(head,True{}),head,RowProof.and_true(head))
    case 1n++k:
      +head = Bool.and(Rows.bit_matches(False{},f),Rows.bit_matches(True{},o))
      +low = Bool.and(head,mask_rows(k,height,full,occupied))
      +prior = mask_rows(1n+k,1n+height,WCon{f,full},WCon{o,occupied})
      +last = row_pass(height,full,occupied,k)
      Equal.trans(Bool,Bool.and(prior,last),Bool.and(low,last),Bool.and(head,Bool.and(mask_rows(k,height,full,occupied),last)),
        Equal.cong(Bool,Bool,v => Bool.and(v,last),prior,low,masks_tail(k,height,full,occupied,f,o)),
        RowProof.and_assoc(head,mask_rows(k,height,full,occupied),last))

def paired_exact(height: Nat,+full: Word(height),+occupied: Word(height)) ->
  {mask_rows(height,height,full,occupied) == Rows.paired(height,full,occupied) : Bool}:
  match height full occupied:
    case 0n WNil{} WNil{}: {==}
    case 1n++h WCon{+f,+left} WCon{+o,+right}:
      +a = Rows.bit_matches(False{},f)
      +b = Rows.uniform(False{},h,left)
      +c = Rows.bit_matches(True{},o)
      +d = Rows.uniform(True{},h,right)
      Equal.trans(Bool,mask_rows(1n+h,1n+h,WCon{f,left},WCon{o,right}),Bool.and(Bool.and(a,c),mask_rows(h,h,left,right)),
        Bool.and(Bool.and(a,b),Bool.and(c,d)),masks_tail(h,h,left,right,f,o),
        Equal.trans(Bool,Bool.and(Bool.and(a,c),mask_rows(h,h,left,right)),Bool.and(Bool.and(a,c),Bool.and(b,d)),
          Bool.and(Bool.and(a,b),Bool.and(c,d)),
          Equal.cong(Bool,Bool,v => Bool.and(Bool.and(a,c),v),mask_rows(h,h,left,right),Bool.and(b,d),paired_exact(h,left,right)),
          Equal.sym(Bool,Bool.and(Bool.and(a,b),Bool.and(c,d)),Bool.and(Bool.and(a,c),Bool.and(b,d)),RowProof.cross(a,b,c,d))))

def row_pass_exact(+width: Nat,+height: Nat,+grid: Grid.Grid(width,height),+row: Nat,
  +inside: {Nat.is_lt(row,height) == True{} : Bool},+fits: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Partition.mixed_row(Grid.native_columns(width,height,grid),row) ==
    row_pass(height,Masks.mask(True{},width,height,grid),Masks.mask(False{},width,height,grid),row) : Bool}:
  +columns = Grid.native_columns(width,height,grid)
  +blank = Partition.uniform(columns,row,False{})
  +filled = Partition.uniform(columns,row,True{})
  +full = Cells.bit(height,Masks.mask(True{},width,height,grid),row)
  +occupied = Cells.bit(height,Masks.mask(False{},width,height,grid),row)
  +empty = Prefix.agrees(False{},occupied)
  +solid = Prefix.agrees(True{},full)
  Equal.trans(Bool,Partition.mixed_row(columns,row),Bool.and(Bool.not(empty),Bool.not(solid)),
    row_pass(height,Masks.mask(True{},width,height,grid),Masks.mask(False{},width,height,grid),row),
    RowProof.and_cong(Bool.not(blank),Bool.not(filled),Bool.not(empty),Bool.not(solid),
      Equal.cong(Bool,Bool,Bool.not,blank,empty,uniform_mask(False{},width,height,grid,row,inside,fits)),
      Equal.cong(Bool,Bool,Bool.not,filled,solid,uniform_mask(True{},width,height,grid,row,inside,fits))),
    mix_shape(occupied,full))

def next_inside(+row: Nat,height: Nat,within: {Nat.is_le(1n+row,height) == True{} : Bool}) ->
  {Nat.is_lt(row,height) == True{} : Bool}:
  match height:
    case 0n: Empty.absurd({Nat.is_lt(row,0n) == True{} : Bool},A.false_true(within))
    case 1n+h: A.le_lt(row,h,within)

def mixed_mask(count: Nat,+width: Nat,+height: Nat,+grid: Grid.Grid(width,height),
  +room: {Nat.is_le(count,height) == True{} : Bool},+native: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {Partition.mixed(count,Grid.native_columns(width,height,grid)) ==
    mask_rows(count,height,Masks.mask(True{},width,height,grid),Masks.mask(False{},width,height,grid)) : Bool}:
  match count:
    case 0n: {==}
    case 1n++k:
      +columns = Grid.native_columns(width,height,grid)
      +full = Masks.mask(True{},width,height,grid)
      +occupied = Masks.mask(False{},width,height,grid)
      +low = A.le_trans(k,1n+k,height,A.le_step(k,k,A.le_refl(k)),room)
      +inside = next_inside(k,height,room)
      +fits = next_inside(k,32n,A.le_trans(1n+k,height,32n,room,native))
      RowProof.and_cong(Partition.mixed(k,columns),Partition.mixed_row(columns,k),mask_rows(k,height,full,occupied),row_pass(height,full,occupied,k),
        mixed_mask(k,width,height,grid,low,native),row_pass_exact(width,height,grid,k,inside,fits))

def Laws.codec_roof_mixed_rows_grid_exact(width,height,grid,native):
  +full = Masks.mask(True{},width,height,grid)
  +occupied = Masks.mask(False{},width,height,grid)
  Equal.trans(Bool,Partition.mixed(height,Grid.native_columns(width,height,grid)),mask_rows(height,height,full,occupied),Rows.columns(width,height,grid),
    mixed_mask(height,width,height,grid,A.le_refl(height),native),paired_exact(height,full,occupied))

def put_bit(size: Nat,word: Word(size),+insert: Bool,+row: Nat,inside: {Nat.is_lt(1n+row,size) == True{} : Bool}) ->
  {Cells.bit(size,Word.shl.put(size,insert,word),1n+row) == Cells.bit(size,word,row) : Bool}:
  match size word row:
    case 0n WNil{} _: {==}
    case 1n WCon{+head,WNil{}} _:
      Empty.absurd({False{} == Cells.bit(1n,WCon{head,WNil{}},row) : Bool},GridProof.below_zero(row,inside))
    case 2n++k WCon{+head,WCon{+bit,+tail}} 0n: {==}
    case 2n++k WCon{+head,WCon{+bit,+tail}} 1n+r:
      put_bit(1n+k,WCon{bit,tail},head,r,inside)

def shifted_one(column: U32,+row: Nat,inside: {Nat.is_lt(1n+row,32n) == True{} : Bool}) ->
  {Cells.cell(U32.shln(column,1n),1n+row) == Cells.cell(column,row) : Bool}:
  match column:
    case U32{WCon{+head,+tail}}: put_bit(32n,WCon{head,tail},False{},row,inside)

def shift_reads(shift: Nat,+column: U32,+row: Nat,+inside: {Nat.is_lt(Nat.add(shift,row),32n) == True{} : Bool}) ->
  {Cells.cell(U32.shln(column,shift),Nat.add(shift,row)) == Cells.cell(column,row) : Bool}:
  match shift:
    case 0n: {==}
    case 1n++k:
      +at = Nat.add(k,row)
      +shifted = U32.shln(column,k)
      +bound = A.le_trans(1n+at,2n+at,32n,A.le_step(1n+at,1n+at,A.le_refl(1n+at)),A.lt_succ_le(1n+at,32n,inside))
      Equal.trans(Bool,Cells.cell(U32.shl(shifted),1n+at),Cells.cell(shifted,at),Cells.cell(column,row),
        shifted_one(shifted,at,inside),shift_reads(k,column,row,next_inside(at,32n,bound)))

def agrees_sound(fill: Bool,bit: Bool,known: {Prefix.agrees(fill,bit) == True{} : Bool}) ->
  {bit == fill : Bool}:
  match fill bit:
    case False{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: Empty.absurd({True{} == False{} : Bool},A.false_true(known))
    case True{} False{}: known

def uniform_ceiling(+filled: Bool,word: +List<Upper.Byte>,+known: {Partition.uniform(Upper.codes(word),7n,filled) == True{} : Bool}) ->
  {Cells.row_bits(Roll.lanes(word),19n) == List.replicate(Bool,List.length(&2,Upper.Byte,word),filled) : +List<Bool>}:
  match word:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,_,_},+tail}:
      +bit = Cells.cell(bits,7n)
      +rest = Partition.uniform(Upper.codes(tail),7n,filled)
      +head = Equal.trans(Bool,Cells.cell(U32.shln(bits,12n),19n),bit,filled,shift_reads(12n,bits,7n,{==}),
        agrees_sound(filled,bit,Logic.and_left(Prefix.agrees(filled,bit),rest,known)))
      %Equal.sym(Bool,Cells.cell(U32.shln(bits,12n),19n),filled,head) :
        {Con{_,Cells.row_bits(Roll.lanes(tail),19n)} == Con{filled,List.replicate(Bool,List.length(&2,Upper.Byte,tail),filled)} : +List<Bool>}
      Equal.cong(+List<Bool>,+List<Bool>,items => Con{filled,items},Cells.row_bits(Roll.lanes(tail),19n),
        List.replicate(Bool,List.length(&2,Upper.Byte,tail),filled),
        uniform_ceiling(filled,tail,Logic.and_right(Prefix.agrees(filled,bit),rest,known)))

def uniform_rejected(+filled: Bool,+word: +List<Upper.Byte>,
  accepted: {Frontier.separated(Roll.runs(Cursor.append_word(word,Upper.initial()))) == True{} : Bool},
  same: {Partition.uniform(Upper.codes(word),7n,filled) == True{} : Bool}) -> Empty:
  +ceiling = Cells.row_bits(Roll.lanes(word),19n)
  +uniform = List.replicate(Bool,List.length(&2,Upper.Byte,word),filled)
  +result = Frontier.separated(Roll.runs(Cursor.append_word(word,Upper.initial())))
  +closed = Equal.trans(Bool,result,Frontier.ceiling(ceiling,Frontier.Leading{}),False{},
    Roll.codec_roof_chosen_run_ceiling_exact(word,Upper.initial()),
    Equal.trans(Bool,Frontier.ceiling(ceiling,Frontier.Leading{}),Frontier.ceiling(uniform,Frontier.Leading{}),False{},
      Equal.cong(+List<Bool>,Bool,row => Frontier.ceiling(row,Frontier.Leading{}),ceiling,uniform,uniform_ceiling(filled,word,same)),
      Union.codec_roof_uniform_ceiling_closed(List.length(&2,Upper.Byte,word),filled)))
  A.false_true(Equal.trans(Bool,False{},result,True{},Equal.sym(Bool,result,False{},closed),accepted))

def uniform_rejected_flag(+amount: Bool,refute: {amount == True{} : Bool} -> Empty) -> {amount == False{} : Bool}:
  match amount:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool},refute({==}))

def Laws.codec_roof_separated_ceiling_mixed(word,accepted):
  +blank = Partition.uniform(Upper.codes(word),7n,False{})
  +solid = Partition.uniform(Upper.codes(word),7n,True{})
  %Equal.sym(Bool,blank,False{},uniform_rejected_flag(blank,yes => uniform_rejected(False{},word,accepted,yes))) :
    {Bool.and(Bool.not(_),Bool.not(solid)) == True{} : Bool}
  %Equal.sym(Bool,solid,False{},uniform_rejected_flag(solid,yes => uniform_rejected(True{},word,accepted,yes))) :
    {Bool.not(_) == True{} : Bool}
  {==}

def drop_ceiling(+body: Bool,+top: Bool,gate: Bool,implies_top: {gate == True{} : Bool} -> {top == True{} : Bool}) ->
  {Bool.and(Bool.and(body,top),gate) == Bool.and(body,gate) : Bool}:
  match gate:
    case False{}:
      Equal.trans(Bool,Bool.and(Bool.and(body,top),False{}),False{},Bool.and(body,False{}),
        RowProof.and_false(Bool.and(body,top)),Equal.sym(Bool,Bool.and(body,False{}),False{},RowProof.and_false(body)))
    case True{}:
      %Equal.sym(Bool,top,True{},implies_top({==})) :
        {Bool.and(Bool.and(body,_),True{}) == Bool.and(body,True{}) : Bool}
      Equal.cong(Bool,Bool,ok => Bool.and(ok,True{}),Bool.and(body,True{}),body,RowProof.and_true(body))

def rest_ceiling(+cursor: Upper.Cursor,+cap: Nat,+border: Frontier.Border,passed: {Terminal.rest(cursor,cap,border) == True{} : Bool}) ->
  {Frontier.separated(Roll.runs(cursor)) == True{} : Bool}:
  match cursor:
    case Upper.Cursor{+tail,+runs,_,_,+holes,_}:
      +fit = Nat.is_le(holes,cap)
      +split = Frontier.separated(runs)
      +wall = Bool.not(Upper.at_wall(tail,border))
      Logic.and_left(split,wall,Logic.and_right(fit,Bool.and(split,wall),passed))

def Laws.codec_roof_correction_terminal_exact(others,grid,word,cap,border,matches):
  +cursor = Cursor.append_word(word,Upper.initial())
  +layout = Upper.codes(word)
  +gate = Terminal.rest(cursor,cap,border)
  +cols = Grid.native_columns(1n+others,8n,grid)
  +rows = Rows.columns(1n+others,8n,grid)
  +mixed = Partition.mixed(8n,layout)
  +converted = Equal.trans(Bool,rows,Partition.mixed(8n,cols),mixed,
    Equal.sym(Bool,Partition.mixed(8n,cols),rows,Laws.codec_roof_mixed_rows_grid_exact(1n+others,8n,grid,{==})),
    Equal.cong(+List<U32>,Bool,layout => Partition.mixed(8n,layout),cols,layout,Equal.sym(+List<U32>,layout,cols,matches)))
  Equal.trans(Bool,Upper.terminal(cursor,cap,border),Bool.and(rows,gate),Bool.and(Partition.mixed(7n,layout),gate),
    Terminal.codec_roof_terminal_rows_exact(others,grid,word,cap,border,matches),
    Equal.trans(Bool,Bool.and(rows,gate),Bool.and(mixed,gate),Bool.and(Partition.mixed(7n,layout),gate),
      Equal.cong(Bool,Bool,ok => Bool.and(ok,gate),rows,mixed,converted),
      drop_ceiling(Partition.mixed(7n,layout),Partition.mixed_row(layout,7n),gate,yes => Laws.codec_roof_separated_ceiling_mixed(word,rest_ceiling(cursor,cap,border,yes)))))

def zero_masks(column: U32) -> {Upper.matches(column,0,0) == True{} : Bool}:
  match column:
    case U32{+bits}:
      %Equal.sym(Word(32n),Word.and(32n,bits,Word.zero(32n)),Word.zero(32n),Bits.and_zero_right(32n,bits)) :
        {Bool.and(U32.is_eq(U32{_},0),U32.is_zero(U32{_})) == True{} : Bool}
      {==}

def no_mask(layout: +List<U32>) -> {Partition.fits(layout,0,0) == True{} : Bool}:
  match layout:
    case Nil{}: {==}
    case Con{+bits,+tail}:
      %Equal.sym(Bool,Upper.matches(bits,0,0),True{},zero_masks(bits)) :
        {Bool.and(_,Partition.fits(tail,0,0)) == True{} : Bool}
      no_mask(tail)

def recorded_weight(open: Bool,+layout: +List<U32>,+amount: Nat) ->
  {Partition.count(7n,0,0,Relaxed.record(open,layout,amount,[])) ==
    Weight.charge(Bool.and(open,Partition.mixed(7n,layout)),amount) : Nat}:
  match open layout:
    case False{} _: {==}
    case True{} Nil{}: {==}
    case True{} Con{+head,+tail}:
      +word : +List<U32> = Con{head,tail}
      +mixed = Partition.mixed(7n,word)
      %Equal.sym(Bool,Partition.fits(word,0,0),True{},no_mask(word)) :
        {Nat.add(Weight.charge(Bool.and(mixed,_),amount),0n) == Weight.charge(mixed,amount) : Nat}
      +both = Weight.charge(Bool.and(mixed,True{}),amount)
      +kept = Weight.charge(mixed,amount)
      Equal.trans(Nat,Nat.add(both,0n),both,kept,A.add_zero(both),
        Equal.cong(Bool,Nat,pass => Weight.charge(pass,amount),Bool.and(mixed,True{}),mixed,RowProof.and_true(mixed)))

def capped_charge(fit: Bool,roof: Bool,mixed: Bool,+amount: Nat,over: {fit == False{} : Bool} -> {amount == 0n : Nat}) ->
  {Weight.charge(Bool.and(roof,mixed),amount) == Weight.charge(Bool.and(mixed,Bool.and(fit,roof)),amount) : Nat}:
  match fit roof mixed:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: over({==})
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

def charge_guard(+model: Polynomial.Polynomial,+cap: Nat,+border: Frontier.Border,+mixed: Bool,cursor: Upper.Cursor) ->
  {Weight.charge(Bool.and(Geometry.roof_only(cursor,border),mixed),Relaxed.weight(Relaxed.Query{model,cap,border},cursor)) ==
    Bool.pick(Nat,Bool.and(mixed,Terminal.rest(cursor,cap,border)),Relaxed.weight(Relaxed.Query{model,cap,border},cursor),0n) : Nat}:
  match cursor:
    case Upper.Cursor{+tail,+runs,_,_,+holes,+cells}:
      capped_charge(Nat.is_le(holes,cap),Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border))),mixed,
        Relaxed.weight(Relaxed.Query{model,cap,border},cursor),
        over => Budget.rejected_total(model,120n,120n,0n,holes,cells,cap,over))

def Laws.codec_roof_corrected_terminal_weight(others,grid,word,cap,border,model,matches):
  +cursor = Cursor.append_word(word,Upper.initial())
  +layout = Upper.codes(word)
  +mixed = Partition.mixed(7n,layout)
  +roof = Geometry.roof_only(cursor,border)
  +amount = Relaxed.weight(Relaxed.Query{model,cap,border},cursor)
  +weighted = Partition.count(7n,0,0,Relaxed.record(roof,layout,amount,[]))
  +passes = Upper.terminal(cursor,cap,border)
  +ordinary = Bool.and(mixed,Terminal.rest(cursor,cap,border))
  +first = Weight.charge(Bool.and(roof,mixed),amount)
  Equal.trans(Nat,weighted,first,Bool.pick(Nat,passes,amount,0n),recorded_weight(roof,layout,amount),
    Equal.trans(Nat,first,Bool.pick(Nat,ordinary,amount,0n),Bool.pick(Nat,passes,amount,0n),charge_guard(model,cap,border,mixed,cursor),
      Equal.cong(Bool,Nat,gate => Bool.pick(Nat,gate,amount,0n),ordinary,passes,
        Equal.sym(Bool,passes,ordinary,Laws.codec_roof_correction_terminal_exact(others,grid,word,cap,border,matches)))))
