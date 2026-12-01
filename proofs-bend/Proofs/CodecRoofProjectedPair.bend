import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBands.bend as BandsProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPairCarrier.bend as CarrierProof
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofNativeEligibilityLaws.bend as Eligible
import ./CodecRoofNativeProjection.bend as NativeProof
import ./CodecRoofNativeProjectionLaws.bend as Native
import ./CodecRoofNativeRowsLaws.bend as Width
import ./CodecRoofProjectedPairLaws.bend as Laws

def row_cong(+a: +List<Bool>,+b: +List<Bool>,+tail: Assembly.Layout,+rest: Assembly.Layout,
  bits: {a == b : +List<Bool>},older: {tail == rest : Assembly.Layout}) ->
  {Assembly.RowLayout{a,tail} == Assembly.RowLayout{b,rest} : Assembly.Layout}:
  Equal.trans(Assembly.Layout,Assembly.RowLayout{a,tail},Assembly.RowLayout{b,tail},Assembly.RowLayout{b,rest},
    Equal.cong(+List<Bool>,Assembly.Layout,word => Assembly.RowLayout{word,tail},a,b,bits),
    Equal.cong(Assembly.Layout,Assembly.Layout,rows => Assembly.RowLayout{b,rows},tail,rest,older))

def heads(width: Nat,+height: Nat,board: Grid.Grid(width,1n+height)) -> Word(width):
  match width board:
    case 0n Unit{}: WNil{}
    case 1n+k Grid.Line{WCon{head,_},tail}: WCon{head,heads(k,height,tail)}

def tails(width: Nat,+height: Nat,board: Grid.Grid(width,1n+height)) -> Grid.Grid(width,height):
  match width board:
    case 0n Unit{}: Unit{}
    case 1n+k Grid.Line{WCon{_,head},tail}: Grid.Line{head,tails(k,height,tail)}

def bits(width: Nat,+height: Nat,board: Grid.Grid(width,height),+row: Nat) -> +List<Bool>:
  match width board:
    case 0n Unit{}: []
    case 1n+k Grid.Line{head,tail}: Con{Cells.bit(height,head,row),bits(k,height,tail,row)}

def scan(count: Nat,+first: Nat,+width: Nat,+height: Nat,+board: Grid.Grid(width,height)) -> Assembly.Layout:
  match count:
    case 0n: Assembly.Ground{}
    case 1n+k: Assembly.RowLayout{bits(width,height,board,first),scan(k,1n+first,width,height,board)}

def first_bits(width: Nat,+height: Nat,board: Grid.Grid(width,1n+height)) ->
  {Assembly.bits(width,heads(width,height,board)) == bits(width,1n+height,board,0n) : +List<Bool>}:
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{WCon{bit,_},+tail}:
      Equal.cong(+List<Bool>,+List<Bool>,xs => Con{bit,xs},Assembly.bits(k,heads(k,height,tail)),bits(k,1n+height,tail,0n),
        first_bits(k,height,tail))

def later_bits(width: Nat,+height: Nat,board: Grid.Grid(width,1n+height),+row: Nat) ->
  {bits(width,height,tails(width,height,board),row) == bits(width,1n+height,board,1n+row) : +List<Bool>}:
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{WCon{_,part},+tail}:
      Equal.cong(+List<Bool>,+List<Bool>,xs => Con{Cells.bit(height,part,row),xs},
        bits(k,height,tails(k,height,tail),row),bits(k,1n+height,tail,1n+row),later_bits(k,height,tail,row))

def later_scan(count: Nat,+first: Nat,+width: Nat,+height: Nat,+board: Grid.Grid(width,1n+height)) ->
  {scan(count,first,width,height,tails(width,height,board)) == scan(count,1n+first,width,1n+height,board) : Assembly.Layout}:
  match count:
    case 0n: {==}
    case 1n++k:
      +rest = tails(width,height,board)
      row_cong(bits(width,height,rest,first),bits(width,1n+height,board,1n+first),
        scan(k,1n+first,width,height,rest),scan(k,2n+first,width,1n+height,board),
        later_bits(width,height,board,first),later_scan(k,1n+first,width,height,board))

def lower_push(width: Nat,+low: Nat,+high: Nat,board: Grid.Grid(width,1n+Nat.add(low,high))) ->
  {Grid.push(width,low,heads(width,Nat.add(low,high),board),Bands.lower_columns(width,low,high,tails(width,Nat.add(low,high),board))) ==
    Bands.lower_columns(width,1n+low,high,board) : Grid.Grid(width,1n+low)}:
  match width board:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{WCon{bit,part},+tail}:
      +height = Nat.add(low,high)
      +column : Word(1n+low) = WCon{bit,Grid.fit(low,height,part)}
      +pushed = Grid.push(k,low,heads(k,height,tail),Bands.lower_columns(k,low,high,tails(k,height,tail)))
      +lower = Bands.lower_columns(k,1n+low,high,tail)
      Equal.cong(Grid.Grid(k,1n+low),Grid.Grid(1n+k,1n+low),xs => Grid.Line{column,xs},
        pushed,lower,lower_push(k,low,high,tail))

def empty_erase(+width: Nat,grid: Grid.Grid(0n,width)) -> {Lower.erase(0n,width,grid) == Assembly.Ground{} : Assembly.Layout}:
  match grid:
    case Unit{}: {==}

def lower_scan(low: Nat,+width: Nat,+high: Nat,+board: Grid.Grid(width,Nat.add(low,high))) ->
  {Lower.erase(low,width,Grid.transpose(width,low,Bands.lower_columns(width,low,high,board))) ==
    scan(low,0n,width,Nat.add(low,high),board) : Assembly.Layout}:
  match low:
    case 0n: empty_erase(width,Grid.transpose(width,0n,Bands.lower_columns(width,0n,high,board)))
    case 1n++k:
      +height = Nat.add(k,high)
      +rest = tails(width,height,board)
      +top = heads(width,height,board)
      +lower = Bands.lower_columns(width,k,high,rest)
      +extended = Grid.push(width,k,top,lower)
      +original = Bands.lower_columns(width,1n+k,high,board)
      +first = Assembly.bits(width,top)
      +suffix = Lower.erase(k,width,Grid.transpose(width,k,lower))
      +rest_scan = scan(k,0n,width,height,rest)
      +right = scan(1n+k,0n,width,1n+height,board)
      +old = Lower.erase(1n+k,width,Grid.transpose(width,1n+k,original))
      +now = Lower.erase(1n+k,width,Grid.transpose(width,1n+k,extended))
      +same = Equal.cong(Grid.Grid(width,1n+k),Assembly.Layout,
        grid => Lower.erase(1n+k,width,Grid.transpose(width,1n+k,grid)),extended,original,lower_push(width,k,high,board))
      +front = Equal.cong(Grid.Grid(1n+k,width),Assembly.Layout,Lower.erase(1n+k,width),
        Grid.transpose(width,1n+k,extended),Grid.Line{top,Grid.transpose(width,k,lower)},GridProof.push_inverse(width,k,top,lower))
      +step = row_cong(first,bits(width,1n+height,board,0n),suffix,scan(k,1n,width,1n+height,board),first_bits(width,height,board),
        Equal.trans(Assembly.Layout,suffix,rest_scan,scan(k,1n,width,1n+height,board),
          lower_scan(k,width,high,rest),later_scan(k,0n,width,height,board)))
      Equal.trans(Assembly.Layout,old,now,right,Equal.sym(Assembly.Layout,now,old,same),
        Equal.trans(Assembly.Layout,now,Assembly.RowLayout{first,suffix},right,front,step))

def width_impossible(+width: Nat,proof: {0n == 1n+width : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),0n,1n+width,proof))

def native_bits(+row: Nat,+height: Nat,width: Nat,board: Grid.Grid(width,height),fixed: +List<Count.Fixed>,
  wide: {Width.fixed_width(fixed) == width : Nat},+inside: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {bits(width,height,board,row) == Native.native_bits(row,fixed,Grid.native_columns(width,height,board)) : +List<Bool>}:
  match width board fixed:
    case 0n Unit{} Nil{}: {==}
    case 0n Unit{} Con{Count.Fixed{yes,no},+tail}:
      Empty.absurd({[] == Native.native_bits(row,Con{Count.Fixed{yes,no},tail},[]) : +List<Bool>},
        width_impossible(Width.fixed_width(tail),Equal.sym(Nat,1n+Width.fixed_width(tail),0n,wide)))
    case 1n++k Grid.Line{+column,+tail} Nil{}:
      Empty.absurd({bits(1n+k,height,Grid.Line{column,tail},row) == [] : +List<Bool>},width_impossible(k,wide))
    case 1n++k Grid.Line{+column,+tail} Con{Count.Fixed{+yes,+no},+rest}:
      +a = Cells.bit(height,column,row)
      +packed = Grid.fit(32n,height,column)
      +b = Cells.bit(32n,packed,row)
      +xs = bits(k,height,tail,row)
      +ys = Native.native_bits(row,rest,Grid.native_columns(k,height,tail))
      +fit = GridProof.fit_cell(32n,height,column,row,inside)
      +remaining = Equal.cong(Nat,Nat,A.predecessor,1n+Width.fixed_width(rest),1n+k,wide)
      Equal.trans(+List<Bool>,Con{a,xs},Con{b,xs},Con{b,ys},
        Equal.cong(Bool,+List<Bool>,bit => Con{bit,xs},a,b,Equal.sym(Bool,b,a,fit)),
        Equal.cong(+List<Bool>,+List<Bool>,items => Con{b,items},xs,ys,native_bits(row,height,k,tail,rest,remaining,inside)))

def native_scan(count: Nat,+first: Nat,+width: Nat,+height: Nat,+board: Grid.Grid(width,height),+fixed: +List<Count.Fixed>,
  +wide: {Width.fixed_width(fixed) == width : Nat},+range: {Nat.is_le(Nat.add(count,first),32n) == True{} : Bool}) ->
  {scan(count,first,width,height,board) == Native.physical_rows(count,first,fixed,Grid.native_columns(width,height,board),Assembly.Ground{}) : Assembly.Layout}:
  match count:
    case 0n: {==}
    case 1n++k:
      +columns = Grid.native_columns(width,height,board)
      +end = Nat.add(k,first)
      +room = A.le_trans(first,end,31n,A.add_right(0n,k,first,A.zero_le(k)),range)
      +next = A.le_left(1n+end,Nat.add(k,1n+first),32n,Equal.sym(Nat,Nat.add(k,1n+first),1n+end,A.add_succ(k,first)),range)
      row_cong(bits(width,height,board,first),Native.native_bits(first,fixed,columns),
        scan(k,1n+first,width,height,board),Native.physical_rows(k,1n+first,fixed,columns,Assembly.Ground{}),
        native_bits(first,height,width,board,fixed,wide,A.le_lt(first,31n,room)),
        native_scan(k,1n+first,width,height,board,fixed,wide,next))

def lower_projection(+rows: Nat,+width: Nat,+slots: Nat,+limit: Nat,+board: Grid.Grid(width,Nat.add(rows,8n)),+fixed: +List<Count.Fixed>,
  +wide: {Width.fixed_width(fixed) == width : Nat},inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool}) ->
  {Lower.erase(rows,width,Grid.transpose(width,rows,Bands.lower_columns(width,rows,8n,board))) ==
    Eligible.layout(Sweep.inspected(rows,slots,limit,fixed,Sweep.native_rows(rows,fixed,Grid.native_columns(width,Nat.add(rows,8n),board)))) : Assembly.Layout}:
  +height = Nat.add(rows,8n)
  +cols = Grid.native_columns(width,height,board)
  +prior = Lower.erase(rows,width,Grid.transpose(width,rows,Bands.lower_columns(width,rows,8n,board)))
  +later = Eligible.layout(Sweep.inspected(rows,slots,limit,fixed,Sweep.native_rows(rows,fixed,cols)))
  +physical = Native.physical_rows(rows,0n,fixed,cols,Assembly.Ground{})
  +ranged = scan(rows,0n,width,height,board)
  +space = A.le_trans(Nat.add(rows,0n),height,32n,A.add_left(rows,0n,8n,{==}),inside)
  Equal.trans(Assembly.Layout,prior,ranged,later,lower_scan(rows,width,8n,board),
    Equal.trans(Assembly.Layout,ranged,physical,later,native_scan(rows,0n,width,height,board,fixed,wide,space),
      Equal.sym(Assembly.Layout,later,physical,Native.codec_roof_native_sweep_layout(rows,slots,limit,fixed,cols))))

def Laws.codec_roof_native_pair_projection(rows,width,slots,limit,board,fixed,wide,inside):
  +cols = Grid.native_columns(width,Nat.add(rows,8n),board)
  +low = Lower.erase(rows,width,Grid.transpose(width,rows,Bands.lower_columns(width,rows,8n,board)))
  +high = Bands.native_upper(width,rows,8n,board)
  +swept = Eligible.layout(Sweep.inspected(rows,slots,limit,fixed,Sweep.native_rows(rows,fixed,cols)))
  +shifted = Upper.shifted_layout(rows,cols)
  Equal.trans(Pairs.BandPair,Pairs.BandPair{low,high},Pairs.BandPair{swept,high},Pairs.BandPair{swept,shifted},
    Equal.cong(Assembly.Layout,Pairs.BandPair,part => Pairs.BandPair{part,high},low,swept,lower_projection(rows,width,slots,limit,board,fixed,wide,inside)),
    Equal.cong(+List<U32>,Pairs.BandPair,part => Pairs.BandPair{swept,part},high,shifted,
      Bands.codec_roof_bands_native_upper(width,rows,8n,board,inside)))
