import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecFreeConvolutionLaws.bend as Conv
import ./CodecFreeHistory.bend as HistoryProof
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecFreeReplay.bend as ReplayProof
import ./CodecFreeReplayLaws.bend as Replay
import ./CodecFreeSupportLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepReplay.bend as FixedProof
import ./CodecRowSweepReplayLaws.bend as Fixed
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWords.bend as GridProof
import ./CodecRowSweepWordsLaws.bend as Grid
import ./CodecRowWordListLaws.bend as Words
import ./Equality.bend as Eq

def prepend(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+fill: Bool,+cells: Word(n),+layout: History.Layout(n),
  allowed: {Fixed.allowed(Trace.row(context,at),fill) == True{} : Bool},fit: Laws.Fits(n,depth,context,1n+at,layout)) ->
  Laws.Fits(n,1n+depth,context,at,Con{WCon{fill,cells},layout}):
  (sized,fixed) = fit
  +test = Fixed.fixed_cells(depth,n,Grid.to_grid(depth,1n+n,layout),context,1n+at)
  (Equal.cong(Nat,Nat,p => 1n+p,List.length(&2,Word(1n+n),layout),depth,sized),
    Equal.trans(Bool,Bool.and(Fixed.allowed(Trace.row(context,at),fill),test),test,True{},
      Equal.cong(Bool,Bool,u => Bool.and(u,test),Fixed.allowed(Trace.row(context,at),fill),True{},allowed),fixed))

def attached(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+fill: Bool,+cells: Word(n),+layouts: History.Histories(n),
  +tail: History.Histories(n),+allowed: {Fixed.allowed(Trace.row(context,at),fill) == True{} : Bool},
  items: Laws.Supported(n,depth,context,1n+at,layouts),next: Laws.Supported(n,1n+depth,context,at,tail)) ->
  Laws.Supported(n,1n+depth,context,at,History.attach(n,WCon{fill,cells},layouts,tail)):
  match layouts:
    case Nil{}: next
    case Con{+head,+rest}:
      (first,later) = items
      (prepend(n,depth,context,at,fill,cells,head,allowed,first),
        attached(n,depth,context,at,fill,cells,rest,tail,allowed,later,next))

def recorded(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+fill: Bool,+cells: Word(n),+layouts: History.Histories(n),
  +tail: History.Histories(n),allowed: Bool,
  permits: {allowed == True{} : Bool} -> {Fixed.allowed(Trace.row(context,at),fill) == True{} : Bool},
  items: Laws.Supported(n,depth,context,1n+at,layouts),next: Laws.Supported(n,1n+depth,context,at,tail)) ->
  Laws.Supported(n,1n+depth,context,at,History.record(n,allowed,WCon{fill,cells},layouts,tail)):
  match allowed:
    case False{}: next
    case True{}: attached(n,depth,context,at,fill,cells,layouts,tail,permits({==}),items,next)

def row_allows(+width: Nat,+modulus: Nat,+need: Nat,+allowed: Bool,+full: Bool,+occupied: Bool,+filled: Nat,
  yes: {Physical.allowed_row(width,modulus,need,allowed,full,occupied,filled) == True{} : Bool}) ->
  {allowed == True{} : Bool}:
  +accept = Free.allows_row(width,filled,full,occupied,True{})
  Eq.and_left(allowed,accept,
    Eq.and_left(Bool.and(allowed,accept),Physical.same_lane(need,Nat.mod(filled,modulus)),yes))

def expanded(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+modulus: Nat,+need: Nat,
  +row: Free.Row,+layouts: History.Histories(n),words: +List<Words.Bits()>,+tail: History.Histories(n),
  +same: {row == Trace.row(context,at) : Free.Row},+items: Laws.Supported(n,depth,context,1n+at,layouts),
  next: Laws.Supported(n,1n+depth,context,at,tail)) ->
  Laws.Supported(n,1n+depth,context,at,History.expand(n,modulus,need,row,layouts,words,tail)):
  match row words:
    case _ Nil{}: next
    case Free.Row{+zero,+one,+full,+occupied,+above} Con{bits,+rest}:
      +options : Free.Row = Free.Row{zero,one,full,occupied,above}
      +cells = Words.read(n,bits)
      +filled = Cells.count(n,cells)
      +zero_ok = Physical.allowed_row(1n+n,modulus,need,zero,full,occupied,filled)
      +one_ok = Physical.allowed_row(1n+n,modulus,need,one,full,occupied,1n+filled)
      +more = History.expand(n,modulus,need,options,layouts,rest,tail)
      +after_one = History.record(n,one_ok,WCon{True{},cells},layouts,more)
      recorded(n,depth,context,at,False{},cells,layouts,after_one,zero_ok,
        yes => Equal.trans(Bool,Fixed.allowed(Trace.row(context,at),False{}),zero,True{},
          Equal.sym(Bool,zero,Fixed.allowed(Trace.row(context,at),False{}),
            Equal.cong(Free.Row,Bool,r => Fixed.allowed(r,False{}),options,Trace.row(context,at),same)),
          row_allows(1n+n,modulus,need,zero,full,occupied,filled,yes)),items,
        recorded(n,depth,context,at,True{},cells,layouts,more,one_ok,
          yes => Equal.trans(Bool,Fixed.allowed(Trace.row(context,at),True{}),one,True{},
            Equal.sym(Bool,one,Fixed.allowed(Trace.row(context,at),True{}),
              Equal.cong(Free.Row,Bool,r => Fixed.allowed(r,True{}),options,Trace.row(context,at),same)),
            row_allows(1n+n,modulus,need,one,full,occupied,1n+filled,yes)),items,
          expanded(n,depth,context,at,modulus,need,options,layouts,rest,tail,same,items,next)))

def FitsBins(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,bins: Free.Bins<History.Histories(n)>) -> Data:
  Free.Bins{a,b,c,d} = bins
  Sigma<&2,&2,Laws.Supported(n,depth,context,at,a),_ =>
    Sigma<&2,&2,Laws.Supported(n,depth,context,at,b),_ =>
      Sigma<&2,&2,Laws.Supported(n,depth,context,at,c),_ => Laws.Supported(n,depth,context,at,d)>>>

def bin_at(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,need: Nat,+bins: Free.Bins<History.Histories(n)>,
  fits: FitsBins(n,depth,context,at,bins)) -> Laws.Supported(n,depth,context,at,History.history_bin(n,need,bins)):
  match need bins:
    case 0n Free.Bins{_,_,_,_}:
      (a,_) = fits
      a
    case 1n Free.Bins{_,_,_,_}:
      (_,(b,_)) = fits
      b
    case 2n Free.Bins{_,_,_,_}:
      (_,(_,(c,_))) = fits
      c
    case 3n+k Free.Bins{_,_,_,_}:
      (_,(_,(_,d))) = fits
      d

def outputs(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+modulus: Nat,+target: Nat,
  +bins: Free.Bins<History.Histories(n)>,lanes: +List<Nat>,+fits: FitsBins(n,depth,context,1n+at,bins)) ->
  Laws.Supported(n,1n+depth,context,at,History.outputs(n,modulus,target,Trace.row(context,at),bins,lanes)):
  match lanes:
    case Nil{}: Unit{}
    case Con{+prior,+rest}:
      expanded(n,depth,context,at,modulus,Conv.row_residue(modulus,target,prior),Trace.row(context,at),
        History.history_bin(n,prior,bins),Words.words(n),History.outputs(n,modulus,target,Trace.row(context,at),bins,rest),{==},
        bin_at(n,depth,context,1n+at,prior,bins,fits),outputs(n,depth,context,at,modulus,target,bins,rest,fits))

def extended(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,radix: Residue.Radix,+bins: Free.Bins<History.Histories(n)>,
  +fits: FitsBins(n,depth,context,1n+at,bins)) ->
  FitsBins(n,1n+depth,context,at,History.extend_bins(n,radix,Trace.row(context,at),bins)):
  match radix:
    case Residue.Mod1{}:
      (outputs(n,depth,context,at,1n,0n,bins,Conv.lanes(Residue.Mod1{}),fits),(Unit{},(Unit{},Unit{})))
    case Residue.Mod2{}:
      +lanes = Conv.lanes(Residue.Mod2{})
      (outputs(n,depth,context,at,2n,0n,bins,lanes,fits),(outputs(n,depth,context,at,2n,1n,bins,lanes,fits),(Unit{},Unit{})))
    case Residue.Mod4{}:
      +lanes = Conv.lanes(Residue.Mod4{})
      (outputs(n,depth,context,at,4n,0n,bins,lanes,fits),(outputs(n,depth,context,at,4n,1n,bins,lanes,fits),
        (outputs(n,depth,context,at,4n,2n,bins,lanes,fits),outputs(n,depth,context,at,4n,3n,bins,lanes,fits))))

def Leading(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,flag: Bool) -> Data:
  match flag:
    case True{}: Laws.Fits(n,depth,context,at,History.zero_rows(n,depth))
    case False{}: Unit

def effective(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,flag: Bool,+bins: Free.Bins<History.Histories(n)>,
  leading: Leading(n,depth,context,at,flag),fits: FitsBins(n,depth,context,at,bins)) ->
  FitsBins(n,depth,context,at,History.effective(n,depth,flag,bins)):
  match flag bins:
    case False{} _: fits
    case True{} Free.Bins{_,_,_,_}:
      (a,others) = fits
      ((leading,a),others)

def zero_allowed(row: Free.Row,ok: {Free.may_be_empty(row) == True{} : Bool}) ->
  {Fixed.allowed(row,False{}) == True{} : Bool}:
  match row:
    case Free.Row{zero,_,_,occupied,_}: Eq.and_left(zero,Bool.not(occupied),ok)

def keep_leading(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,flag: Bool,keep: Bool,
  allows: {keep == True{} : Bool} -> {Fixed.allowed(Trace.row(context,at),False{}) == True{} : Bool},
  prior: Leading(n,depth,context,1n+at,flag)) ->
  Leading(n,1n+depth,context,at,Bool.and(flag,keep)):
  match flag keep:
    case True{} True{}: prepend(n,depth,context,at,False{},Word.zero(n),History.zero_rows(n,depth),allows({==}),prior)
    case False{} _: Unit{}
    case True{} False{}: Unit{}

def Verified(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,population: History.Population<n>) -> Data:
  History.Population{flag,bins} = population
  Sigma<&2,&2,Leading(n,depth,context,at,flag),_ => FitsBins(n,depth,context,at,bins)>

def advance(+n: Nat,+depth: Nat,+context: Trace.Context,+at: Nat,+radix: Residue.Radix,+population: History.Population<n>,
  verified: Verified(n,depth,context,1n+at,population)) ->
  Verified(n,1n+depth,context,at,History.advance(n,depth,radix,Trace.row(context,at),population)):
  match population:
    case History.Population{+flag,+bins}:
      (+leading,fits) = verified
      +row = Trace.row(context,at)
      (keep_leading(n,depth,context,at,flag,Free.may_be_empty(row),zero_allowed(row),leading),
        extended(n,depth,context,at,radix,History.effective(n,depth,flag,bins),
          effective(n,depth,context,1n+at,flag,bins,leading,fits)))

def run(+n: Nat,left: Nat,+depth: Nat,+context: Trace.Context,+radix: Residue.Radix,+population: History.Population<n>,
  verified: Verified(n,depth,context,left,population)) ->
  Verified(n,Nat.add(depth,left),context,0n,History.run(n,left,depth,radix,context,population)):
  match left:
    case 0n:
      %Equal.sym(Nat,Nat.add(depth,0n),depth,A.add_zero(depth)) : Verified(n,_,context,0n,population)
      verified
    case 1n++k:
      +next = History.advance(n,depth,radix,Trace.row(context,k),population)
      +target = History.run(n,k,1n+depth,radix,context,next)
      %Equal.sym(Nat,Nat.add(depth,1n+k),1n+Nat.add(depth,k),A.add_succ(depth,k)) : Verified(n,_,context,0n,target)
      run(n,k,1n+depth,context,radix,next,advance(n,depth,context,k,radix,population,verified))

def readout(+n: Nat,+depth: Nat,+context: Trace.Context,+need: Nat,+population: History.Population<n>,
  verified: Verified(n,depth,context,0n,population)) ->
  Laws.Supported(n,depth,context,0n,History.readout(n,depth,need,population)):
  match population:
    case History.Population{+flag,+bins}:
      (leading,fits) = verified
      bin_at(n,depth,context,0n,need,History.effective(n,depth,flag,bins),effective(n,depth,context,0n,flag,bins,leading,fits))

def Laws.codec_free_histories_supported(n,rows,radix,context,need):
  +initial = Replay.initial(n)
  +result = History.run(n,rows,0n,radix,context,initial)
  +proof = run(n,rows,0n,context,radix,initial,(({==},{==}),(Unit{},(Unit{},(Unit{},Unit{})))))
  readout(n,rows,context,need,result,proof)
