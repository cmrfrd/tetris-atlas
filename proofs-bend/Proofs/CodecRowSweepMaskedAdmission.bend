import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPrefix.bend as Marker
import ./CodecRoofWordLaws.bend as Physical
import ./CodecRowSweepFixedColumn.bend as FixedProof
import ./CodecRowSweepFixedColumnLaws.bend as Fixed
import ./CodecRowSweepFixedMasks.bend as MasksProof
import ./CodecRowSweepFixedMasksLaws.bend as Masks
import ./CodecRowSweepMaskedAdmissionLaws.bend as Laws
import ./CodecRowSweepPhysical.bend as Bounds
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace
import ./Equality.bend as Eq
import ./FilterIndex.bend as Index

def compatible(fill: Bool,yes: Bool,no: Bool) ->
  {Bool.pick(Bool,fill,Bool.not(no),Bool.not(yes)) == Marker.compatible(fill,yes,no) : Bool}:
  match fill yes:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def low_bit(+native: U32,+at: Nat,+n: Nat,+bit: Bool,+tail: Word(n),
  shifted: {U32.shrn(native,at) == U32{Grid.fit(32n,1n+n,WCon{bit,tail})} : U32}) ->
  {Cells.cell(native,at) == bit : Bool}:
  +a = Cells.cell(U32.shrn(native,at),0n)
  +column : U32 = U32{Grid.fit(32n,1n+n,WCon{bit,tail})}
  Equal.trans(Bool,Cells.cell(native,at),a,bit,Equal.sym(Bool,a,Cells.cell(native,at),Index.shrn_cell_index(native,at,0n)),
    Equal.cong(U32,Bool,x => Cells.cell(x,0n),U32.shrn(native,at),column,shifted))

def past_low(+native: U32,+at: Nat,+n: Nat,+bit: Bool,+tail: Word(n),
  shifted: {U32.shrn(native,at) == U32{Grid.fit(32n,1n+n,WCon{bit,tail})} : U32},
  within: {Nat.is_le(n,31n) == True{} : Bool}) ->
  {U32.shrn(native,1n+at) == U32{Grid.fit(32n,n,tail)} : U32}:
  +column : U32 = U32{Grid.fit(32n,1n+n,WCon{bit,tail})}
  Equal.trans(U32,U32.shr(U32.shrn(native,at)),U32.shr(column),U32{Grid.fit(32n,n,tail)},
    Equal.cong(U32,U32,U32.shr,U32.shrn(native,at),column,shifted),GridProof.strip_fitted(n,bit,tail,within))

def direct_cell(+ones: U32,+zeros: U32,+at: Nat,fill: Bool,+yes: Bool,+no: Bool,
  need: {Cells.cell(ones,at) == yes : Bool},forbid: {Cells.cell(zeros,at) == no : Bool}) ->
  {Fixed.mask_allows(ones,zeros,at,fill) == Marker.compatible(fill,yes,no) : Bool}:
  match fill:
    case False{}:
      Equal.trans(Bool,Bool.not(Cells.cell(ones,at)),Bool.not(yes),Marker.compatible(False{},yes,no),
        Equal.cong(Bool,Bool,Bool.not,Cells.cell(ones,at),yes,need),compatible(False{},yes,no))
    case True{}:
      Equal.trans(Bool,Bool.not(Cells.cell(zeros,at)),Bool.not(no),Marker.compatible(True{},yes,no),
        Equal.cong(Bool,Bool,Bool.not,Cells.cell(zeros,at),no,forbid),compatible(True{},yes,no))

def observations(+n: Nat,word: Word(n),+yes: Word(n),+no: Word(n),+ones: U32,+zeros: U32,+at: Nat,
  +need: {U32.shrn(ones,at) == U32{Grid.fit(32n,n,yes)} : U32},
  +forbid: {U32.shrn(zeros,at) == U32{Grid.fit(32n,n,no)} : U32},
  +fits: {Nat.is_le(Nat.add(at,n),32n) == True{} : Bool}) ->
  {Fixed.matches(n,word,ones,zeros,at) == Marker.observations(n,word,yes,no) : Bool}:
  match n word yes no:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n++k WCon{+head,+tail} WCon{+one,+required} WCon{+zero,+forbidden}:
      +sum = Nat.add(at,k)
      +deeper = A.le_left(Nat.add(at,1n+k),1n+sum,32n,A.add_succ(at,k),fits)
      +room = A.le_trans(k,sum,31n,A.add_right(0n,at,k,A.zero_le(at)),deeper)
      +a = Fixed.mask_allows(ones,zeros,at,head)
      +b = Marker.compatible(head,one,zero)
      +old = Fixed.matches(k,tail,ones,zeros,1n+at)
      +expected = Marker.observations(k,tail,required,forbidden)
      +cell = direct_cell(ones,zeros,at,head,one,zero,low_bit(ones,at,k,one,required,need),low_bit(zeros,at,k,zero,forbidden,forbid))
      +rest = observations(k,tail,required,forbidden,ones,zeros,1n+at,
        past_low(ones,at,k,one,required,need,room),past_low(zeros,at,k,zero,forbidden,forbid,room),deeper)
      Equal.trans(Bool,Bool.and(a,old),Bool.and(b,old),Bool.and(b,expected),
        Equal.cong(Bool,Bool,x => Bool.and(x,old),a,b,cell),Equal.cong(Bool,Bool,Bool.and(b),old,expected,rest))

def compared(fill: Bool,expected: Bool,rest: Cmp) ->
  {Bool.and(Marker.compatible(fill,expected,Bool.not(expected)),Cmp.is_eq(rest)) ==
    Cmp.is_eq(Word.cmp.fin(fill,expected,rest)) : Bool}:
  match fill expected:
    case False{} False{}: Equal.sym(Bool,Cmp.is_eq(Word.cmp.fin(False{},False{},rest)),Cmp.is_eq(rest),Eq.cmp_equal_heads(False{},rest))
    case True{} True{}: Equal.sym(Bool,Cmp.is_eq(Word.cmp.fin(True{},True{},rest)),Cmp.is_eq(rest),Eq.cmp_equal_heads(True{},rest))
    case False{} True{}: Equal.sym(Bool,Cmp.is_eq(Word.cmp.fin(False{},True{},rest)),False{},Eq.cmp_different_heads(False{},rest))
    case True{} False{}: Equal.sym(Bool,Cmp.is_eq(Word.cmp.fin(True{},False{},rest)),False{},Eq.cmp_different_heads(True{},rest))

def exact_slice(seen: Nat,candidate: Word(seen),+expected: Word(seen)) ->
  {Marker.observations(seen,candidate,expected,Word.not(seen,expected)) == Cmp.is_eq(Word.cmp(seen,candidate,expected)) : Bool}:
  match seen candidate expected:
    case 0n WNil{} WNil{}: {==}
    case 1n++k WCon{+one,+tail} WCon{+fixed,+rest}:
      +head = Marker.compatible(one,fixed,Bool.not(fixed))
      +before = Marker.observations(k,tail,rest,Word.not(k,rest))
      +order = Word.cmp(k,tail,rest)
      Equal.trans(Bool,Bool.and(head,before),Bool.and(head,Cmp.is_eq(order)),Cmp.is_eq(Word.cmp.fin(one,fixed,order)),
        Equal.cong(Bool,Bool,Bool.and(head),before,Cmp.is_eq(order),exact_slice(k,tail,rest)),compared(one,fixed,order))

def ignore_lower(open: Nat,+seen: Nat,lower: Word(open),+candidate: Word(seen),+expected: Word(seen)) ->
  {Marker.observations(Nat.add(open,seen),Prefix.join(open,seen,lower,candidate),
    Masks.low_pad(open,seen,expected),Masks.low_pad(open,seen,Word.not(seen,expected))) ==
      Cmp.is_eq(Word.cmp(seen,candidate,expected)) : Bool}:
  match open lower:
    case 0n WNil{}: exact_slice(seen,candidate,expected)
    case 1n+k WCon{False{},tail}: ignore_lower(k,seen,tail,candidate,expected)
    case 1n+k WCon{True{},tail}: ignore_lower(k,seen,tail,candidate,expected)

def Laws.codec_row_sweep_native_fixed_admission(open,seen,prefix,candidate,lower,modulus,suffix,common,occupied,left,residue,fits):
  +height = Nat.add(open,seen)
  +first = Prefix.join(open,seen,lower,candidate)
  +expected = Physical.flip(seen,prefix)
  +one = Masks.low_pad(open,seen,expected)
  +zero = Masks.low_pad(open,seen,Word.not(seen,expected))
  +wanted = Masks.physical(open,seen,prefix)
  +actual = Masks.from_prefix(Factored.prefix_factors(height,modulus,suffix,open,common,occupied,
    Charge.pack_prefix(seen,0,prefix),left,residue,Factors.OnDemand{}))
  +decision = Cmp.is_eq(Word.cmp(seen,candidate,expected))
  Equal.trans(Bool,Laws.matches(height,first,actual),Laws.matches(height,first,wanted),decision,
    Equal.cong(Masks.Masks,Bool,Laws.matches(height,first),actual,wanted,
      Masks.codec_row_sweep_native_fixed_masks(open,seen,prefix,modulus,suffix,common,occupied,left,residue)),
    Equal.trans(Bool,Laws.matches(height,first,wanted),Marker.observations(height,first,one,zero),decision,
      observations(height,first,one,zero,Masks.packed(open,seen,expected),Masks.packed(open,seen,Word.not(seen,expected)),0n,{==},{==},fits),
      ignore_lower(open,seen,lower,candidate,expected)))

def factor_matches(+height: Nat,+n: Nat,+rows: Grid.Grid(height,1n+n),+quota: Nat,+factors: Factored.Prefix,
  fits: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {Replay.fixed_cells(height,n,rows,Trace.factor_context(quota,factors),0n) ==
    Laws.matches(height,Fixed.first(n,height,Grid.transpose(height,1n+n,rows)),Masks.from_prefix(factors)) : Bool}:
  match factors:
    case Factored.TailFactors{_,_,cap,_,ones,zeros,common,occupied,_}:
      Fixed.codec_row_sweep_fixed_column(height,n,rows,cap,quota,ones,zeros,common,occupied,0n,fits)

def Laws.codec_row_sweep_native_fixed_replay(open,seen,prefix,candidate,lower,quota,suffix,remaining,common,occupied,left,residue,fits):
  +height = Nat.add(open,seen)
  +first = Prefix.join(open,seen,lower,candidate)
  +cols : Grid.Grid(1n+suffix,height) = Grid.Line{first,remaining}
  +rows = Grid.transpose(1n+suffix,height,cols)
  +factors = Factored.prefix_factors(height,1n+quota,suffix,open,common,occupied,Charge.pack_prefix(seen,0,prefix),left,residue,Factors.OnDemand{})
  +masks = Masks.from_prefix(factors)
  +geometry = Grid.transpose(height,1n+suffix,rows)
  +output = Cmp.is_eq(Word.cmp(seen,candidate,Physical.flip(seen,prefix)))
  Equal.trans(Bool,Replay.fixed_cells(height,suffix,rows,Trace.factor_context(quota,factors),0n),
    Laws.matches(height,Fixed.first(suffix,height,geometry),masks),output,
    factor_matches(height,suffix,rows,quota,factors,fits),
    Equal.trans(Bool,Laws.matches(height,Fixed.first(suffix,height,geometry),masks),Laws.matches(height,first,masks),output,
      Equal.cong(Grid.Grid(1n+suffix,height),Bool,g => Laws.matches(height,Fixed.first(suffix,height,g),masks),geometry,cols,
        Grid.codec_roof_grid_transpose_involution(1n+suffix,height,cols)),
      Laws.codec_row_sweep_native_fixed_admission(open,seen,prefix,candidate,lower,1n+quota,suffix,common,occupied,left,residue,fits)))
