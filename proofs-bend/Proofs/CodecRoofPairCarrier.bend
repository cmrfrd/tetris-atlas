import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Native
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBands.bend as BandProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLayoutWeightLaws.bend as Weighted
import ./CodecRoofLowerCarrier.bend as LowerProof
import ./CodecRoofLowerCarrierLaws.bend as Lower
import ./CodecRoofPairCarrierLaws.bend as Laws
import ./CodecRoofPairLabels.bend as ScanProof
import ./CodecRoofPairLabelsLaws.bend as Scan
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperCarrier.bend as UpperProof
import ./CodecRoofUpperCarrierLaws.bend as Upper
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join

def upper_roundtrip(width: Nat,grid: Grid.Grid(width,8n)) ->
  {Laws.upper_grid(width,Grid.native_columns(width,8n,grid)) == grid : Grid.Grid(width,8n)}:
  match width grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +padded = Grid.fit(32n,8n,head)
      +top = Grid.fit(8n,32n,padded)
      +rest = Laws.upper_grid(k,Grid.native_columns(k,8n,tail))
      %Equal.sym(Word(8n),top,head,Grid.codec_roof_grid_fit_roundtrip(8n,32n,head,{==})) :
        {Grid.Line{_,rest} == Grid.Line{head,tail} : Grid.Grid(1n+k,8n)}
      Equal.cong(Grid.Grid(k,8n),Grid.Grid(1n+k,8n),body => Grid.Line{head,body},rest,tail,upper_roundtrip(k,tail))

def unpack_roundtrip(+rows: Nat,+width: Nat,bands: Bands.Bands<width,rows,8n>) ->
  {Laws.unpack(rows,width,Laws.pack(rows,width,bands)) == bands : Bands.Bands<width,rows,8n>}:
  Bands.Bands{+bottom,+top} = bands
  +lower = Lower.restore(rows,width,Lower.erase(rows,width,bottom))
  +upper = Laws.upper_grid(width,Grid.native_columns(width,8n,top))
  %Equal.sym(Grid.Grid(rows,width),lower,bottom,Lower.codec_roof_lower_carrier_restore(rows,width,bottom)) :
    {Bands.Bands{_,upper} == Bands.Bands{bottom,top} : Bands.Bands<width,rows,8n>}
  Equal.cong(Grid.Grid(width,8n),Bands.Bands<width,rows,8n>,up => Bands.Bands{bottom,up},upper,top,upper_roundtrip(width,top))

def Laws.codec_roof_pair_board_roundtrip(rows,width,board):
  +raw = Laws.project(rows,width,board)
  +bands = Bands.split(width,rows,8n,board)
  +mid = Bands.join(width,rows,8n,bands)
  Equal.trans(Grid.Grid(width,Nat.add(rows,8n)),Laws.reconstruct(rows,width,raw),mid,board,
    Equal.cong(Bands.Bands<width,rows,8n>,Grid.Grid(width,Nat.add(rows,8n)),Bands.join(width,rows,8n),Laws.unpack(rows,width,raw),bands,
      unpack_roundtrip(rows,width,bands)),Bands.codec_roof_bands_join_split(width,rows,8n,board))

def Laws.codec_roof_pair_raw_roundtrip(rows,width,raw,represented):
  (+board,+same) = represented
  +visible = Laws.project(rows,width,board)
  +left = Laws.reconstruct(rows,width,raw)
  +right = Laws.reconstruct(rows,width,visible)
  +to_board = Equal.trans(Grid.Grid(width,Nat.add(rows,8n)),left,right,board,
    Equal.cong(Pairs.BandPair,Grid.Grid(width,Nat.add(rows,8n)),Laws.reconstruct(rows,width),raw,visible,Equal.sym(Pairs.BandPair,visible,raw,same)),
    Laws.codec_roof_pair_board_roundtrip(rows,width,board))
  Equal.trans(Pairs.BandPair,Laws.project(rows,width,left),visible,raw,
    Equal.cong(Grid.Grid(width,Nat.add(rows,8n)),Pairs.BandPair,Laws.project(rows,width),left,board,to_board),same)

def join(+rows: Nat,+width: Nat,+raw: Assembly.Layout,+top: Words.Layout(),
  lower: Lower.Represented(rows,width,raw),upper: Upper.Represented(width,top)) ->
  Laws.Reconstructed(Lower.Size{rows,width},Pairs.BandPair{raw,top}):
  (+bottom,+exact_lower) = lower
  (+up,+exact_upper) = upper
  +bands : Bands.Bands<width,rows,8n> = Bands.Bands{bottom,up}
  +board = Bands.join(width,rows,8n,bands)
  +split = Bands.split(width,rows,8n,board)
  +a = Lower.erase(rows,width,bottom)
  +b = Grid.native_columns(width,8n,up)
  +shape = Equal.cong(Bands.Bands<width,rows,8n>,Pairs.BandPair,Laws.pack(rows,width),split,bands,
    Bands.codec_roof_bands_split_join(width,rows,8n,bands))
  +same_lower = Equal.cong(Assembly.Layout,Pairs.BandPair,part => Pairs.BandPair{part,b},a,raw,exact_lower)
  +same_upper = Equal.cong(Words.Layout(),Pairs.BandPair,part => Pairs.BandPair{raw,part},b,top,exact_upper)
  +exact = Equal.trans(Pairs.BandPair,Pairs.BandPair{a,b},Pairs.BandPair{raw,b},Pairs.BandPair{raw,top},same_lower,same_upper)
  (board,Equal.trans(Pairs.BandPair,Laws.project(rows,width,board),Pairs.BandPair{a,b},Pairs.BandPair{raw,top},shape,exact))

def Attached(+rows: Nat,+width: Nat,items: +List<Pairs.BandPair>) -> Data:
  Lower.All(~Lower.Size,~Pairs.BandPair,~Laws.Reconstructed,Lower.Size{rows,width},items)

def attach(+rows: Nat,+width: Nat,+top: Words.Layout(),layouts: +List<Assembly.Layout>,
  lower: LowerProof.Layouts(Lower.Size{rows,width},layouts),+upper: Upper.Represented(width,top)) ->
  Attached(rows,width,Pairs.attach(top,layouts)):
  match layouts:
    case Nil{}: Unit{}
    case Con{head,tail}:
      (bottom,more) = lower
      (join(rows,width,head,top,bottom,upper),attach(rows,width,top,tail,more,upper))

def cross(+rows: Nat,+width: Nat,upper: +List<Words.Layout()>,+lower: +List<Assembly.Layout>,
  known_upper: UpperProof.Carriers(width,upper),+known_lower: LowerProof.Layouts(Lower.Size{rows,width},lower)) ->
  Attached(rows,width,Pairs.cross(upper,lower)):
  match upper:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      (top,more) = known_upper
      LowerProof.both(~Lower.Size,~Pairs.BandPair,~Laws.Reconstructed,Lower.Size{rows,width},Pairs.attach(head,lower),Pairs.cross(rest,lower),
        attach(rows,width,head,lower,known_lower,top),cross(rows,width,rest,lower,more,known_lower))

def scan_bins(source: Scan.PairScan) -> Assembly.Bins:
  Scan.PairScan{_,bins,_,_,_} = source
  bins

def labeled(+rows: Nat,source: Scan.PairScan,+holes: Nat,+odd: Bool,
  known: LowerProof.Known(Lower.Size{rows,10n},scan_bins(source))) -> Attached(rows,10n,Scan.at(source,holes,odd)):
  Scan.PairScan{+prefix,+bins,+area,+cap,+modulus} = source
  +size : Lower.Size = Lower.Size{rows,10n}
  +cells = Terms.parity(odd)
  +top = Weighted.layouts(prefix,cap,holes,odd)
  +bottom = Pairs.lower(bins,area,area,0n,holes,cells,cap,modulus)
  cross(rows,10n,top,bottom,Upper.codec_roof_upper_layout_carriers(prefix,cap,holes,odd),
    LowerProof.budget_buckets(size,bins,area,area,0n,holes,cells,cap,modulus,known))

def done(+rows: Nat,source: Scan.PairScan,+first: Nat,+prior: +List<Pairs.BandPair>,before: Attached(rows,10n,prior)) ->
  Attached(rows,10n,Scan.collect(source,0n,first,prior)):
  match source:
    case Scan.PairScan{_,_,_,_,_}: before

def scan_next(source: Scan.PairScan,+k: Nat,+first: Nat,+prior: +List<Pairs.BandPair>) ->
  {Scan.collect(source,k,1n+first,List.append(&2,Pairs.BandPair,Scan.at(source,first,True{}),
    List.append(&2,Pairs.BandPair,Scan.at(source,first,False{}),prior))) ==
    Scan.collect(source,1n+k,first,prior) : +List<Pairs.BandPair>}:
  match source:
    case Scan.PairScan{_,_,_,_,_}: {==}

def collect(+rows: Nat,+source: Scan.PairScan,count: Nat,+first: Nat,+prior: +List<Pairs.BandPair>,before: Attached(rows,10n,prior),
  +known: LowerProof.Known(Lower.Size{rows,10n},scan_bins(source))) ->
  Attached(rows,10n,Scan.collect(source,count,first,prior)):
  match count:
    case 0n: done(rows,source,first,prior,before)
    case 1n++k:
      +size : Lower.Size = Lower.Size{rows,10n}
      +even = Scan.at(source,first,False{})
      +odd = Scan.at(source,first,True{})
      +tail = List.append(&2,Pairs.BandPair,even,prior)
      +next = List.append(&2,Pairs.BandPair,odd,tail)
      +even_fit = LowerProof.both(~Lower.Size,~Pairs.BandPair,~Laws.Reconstructed,size,even,prior,labeled(rows,source,first,False{},known),before)
      %scan_next(source,k,first,prior) : Attached(rows,10n,_)
      collect(rows,source,k,1n+first,next,
        LowerProof.both(~Lower.Size,~Pairs.BandPair,~Laws.Reconstructed,size,odd,tail,labeled(rows,source,first,True{},known),even_fit),known)

def lower_known(+prefix: +List<Bool>,+rows: Nat,+slots: Nat) ->
  LowerProof.Known(Lower.Size{rows,10n},Assembly.assemble(rows,10n,slots,Native.masks(10n,prefix),Assembly.Seed{})):
  +fixed = Native.masks(10n,prefix)
  +bins = Assembly.assemble(rows,10n,slots,fixed,Assembly.Seed{})
  %Width.masks_length(10n,prefix) : LowerProof.Known(Lower.Size{rows,_},bins)
  LowerProof.assembled(rows,10n,slots,fixed)

def Laws.codec_roof_full_pair_carriers(prefix,rows,cap):
  +fixed = Native.masks(10n,prefix)
  +area = Join.area(rows,10n)
  +slots : Nat = 1n+area
  +bins = Assembly.assemble(rows,10n,slots,fixed,Assembly.Seed{})
  collect(rows,Scan.PairScan{prefix,bins,area,cap,Join.modulus(10n)},1n+Terms.max_holes(cap),0n,[],Unit{},lower_known(prefix,rows,slots))
