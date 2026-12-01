import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofBands.bend as BandsProof
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBandRows.bend as RowsProof
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBandStats.bend as StatsProof
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofCatalogBudgetLaws.bend as Laws
import ./CodecRoofCountLaws.bend as Count
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofJointBudget.bend as JoinProof
import ./CodecRoofTerms.bend as TermsProof
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofUpperCatalog.bend as CatalogProof
import ./CodecRoofUpperCatalogLaws.bend as Totals
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperTraceLaws.bend as Trace
import ./CodecRoofWeightedPolynomialLaws.bend as Weighted
import ./ParityResidue.bend as Residue

def parity_join(+upper: Nat,+lower: Nat) ->
  {Nat.mod(Nat.add(Terms.parity(Residue.bit(upper)),lower),2n) == Nat.mod(Nat.add(lower,upper),2n) : Nat}:
  +label = Terms.parity(Residue.bit(upper))
  +rem = Nat.mod(upper,2n)
  +a = Nat.mod(Nat.add(label,lower),2n)
  +b = Nat.mod(Nat.add(rem,lower),2n)
  +c = Nat.mod(Nat.add(upper,lower),2n)
  +d = Nat.mod(Nat.add(lower,upper),2n)
  Equal.trans(Nat,a,b,d,
    Equal.cong(Nat,Nat,n => Nat.mod(Nat.add(n,lower),2n),label,rem,Equal.sym(Nat,rem,label,Residue.canonical(upper))),
    Equal.trans(Nat,b,c,d,Residue.add(upper,lower),
      Equal.cong(Nat,Nat,n => Nat.mod(n,2n),Nat.add(upper,lower),Nat.add(lower,upper),A.add_comm(upper,lower))))

def cap_sum(+area: Nat,+lo: Nat,+up: Nat,+cap: Nat) ->
  {Nat.is_le(Nat.add(up,Nat.sub(area,lo)),cap) == Nat.is_le(Nat.add(Nat.sub(area,lo),up),cap) : Bool}:
  +missing = Nat.sub(area,lo)
  Equal.cong(Nat,Bool,n => Nat.is_le(n,cap),Nat.add(up,missing),Nat.add(missing,up),A.add_comm(up,missing))

def observed(+width: Nat,+cap: Nat,stats: Catalog.BoardStats) ->
  {Rows.budget(width,cap,stats) ==
    Bool.and(Nat.is_le(Count.holes(stats),cap),Nat.is_eq(Nat.mod(Count.cells(stats),Weighted.modulus(width)),0n)) : Bool}:
  match stats:
    case Catalog.Stats{_,_,_,_}: {==}

def labeled_half(+area: Nat,+lo: Nat,+cap: Nat,up: Catalog.BoardStats) ->
  {Laws.accepts(area,lo,cap,Totals.accumulate(up,Options.Metrics{0n,0n})) ==
    Bool.and(Nat.is_le(Nat.add(Nat.sub(area,lo),Count.holes(up)),cap),Nat.is_eq(Nat.mod(Nat.add(lo,Count.cells(up)),2n),0n)) : Bool}:
  match up:
    case Catalog.Stats{_,_,+cells,+holes}:
      +cap_before = Nat.is_le(Nat.add(holes,Nat.sub(area,lo)),cap)
      +cap_after = Nat.is_le(Nat.add(Nat.sub(area,lo),holes),cap)
      +old = Nat.mod(Nat.add(Terms.parity(Residue.bit(cells)),lo),2n)
      +new = Nat.mod(Nat.add(lo,cells),2n)
      Equal.trans(Bool,Bool.and(cap_before,Nat.is_eq(old,0n)),Bool.and(cap_after,Nat.is_eq(old,0n)),Bool.and(cap_after,Nat.is_eq(new,0n)),
        Equal.cong(Bool,Bool,good => Bool.and(good,Nat.is_eq(old,0n)),cap_before,cap_after,cap_sum(area,lo,holes,cap)),
        Equal.cong(Nat,Bool,n => Bool.and(cap_after,Nat.is_eq(n,0n)),old,new,parity_join(cells,lo)))

def match_budget(+width: Nat,+cap: Nat,+lo: Nat,+area: Nat,+upper: Catalog.BoardStats,+whole: Catalog.BoardStats,
  holes: {Count.holes(whole) == Nat.add(Nat.sub(area,lo),Count.holes(upper)) : Nat},
  cells: {Count.cells(whole) == Nat.add(lo,Count.cells(upper)) : Nat},
  modulus: {Weighted.modulus(width) == 2n : Nat}) ->
  {Rows.budget(width,cap,whole) == Laws.accepts(area,lo,cap,Totals.accumulate(upper,Options.Metrics{0n,0n})) : Bool}:
  +x = Count.holes(whole)
  +y = Count.cells(whole)
  +u = Nat.add(Nat.sub(area,lo),Count.holes(upper))
  +v = Nat.add(lo,Count.cells(upper))
  +m = Weighted.modulus(width)
  +old = Bool.and(Nat.is_le(x,cap),Nat.is_eq(Nat.mod(y,m),0n))
  +with_two = Bool.and(Nat.is_le(x,cap),Nat.is_eq(Nat.mod(y,2n),0n))
  +with_holes = Bool.and(Nat.is_le(u,cap),Nat.is_eq(Nat.mod(y,2n),0n))
  +complete = Bool.and(Nat.is_le(u,cap),Nat.is_eq(Nat.mod(v,2n),0n))
  +expected = Laws.accepts(area,lo,cap,Totals.accumulate(upper,Options.Metrics{0n,0n}))
  Equal.trans(Bool,Rows.budget(width,cap,whole),old,expected,observed(width,cap,whole),
    Equal.trans(Bool,old,with_two,expected,Equal.cong(Nat,Bool,n => Bool.and(Nat.is_le(x,cap),Nat.is_eq(Nat.mod(y,n),0n)),m,2n,modulus),
      Equal.trans(Bool,with_two,with_holes,expected,
        Equal.cong(Nat,Bool,h => Bool.and(Nat.is_le(h,cap),Nat.is_eq(Nat.mod(y,2n),0n)),x,u,holes),
        Equal.trans(Bool,with_holes,complete,expected,
          Equal.cong(Nat,Bool,n => Bool.and(Nat.is_le(u,cap),Nat.is_eq(Nat.mod(n,2n),0n)),y,v,cells),
          Equal.sym(Bool,expected,complete,labeled_half(area,lo,cap,upper))))))

def Laws.codec_roof_catalog_budget_from_bands(rows,width,high,board,cap,inside,tall,modulus):
  +cols = Grid.native_columns(width,Nat.add(rows,high),board)
  +top = Upper.shifted_layout(rows,cols)
  +packed = Bands.native_upper(width,rows,high,board)
  +first = Trace.measure(top,Options.Metrics{0n,0n})
  +canonical = Totals.accumulate(Catalog.measure(packed),Options.Metrics{0n,0n})
  +area = Weighted.area(rows,width)
  +lo = Stats.lower_cells(width,rows,high,board)
  +whole = Catalog.measure(cols)
  +expected = Rows.budget(width,cap,whole)
  +stats = Equal.trans(Options.Metrics,first,Totals.accumulate(Catalog.measure(top),Options.Metrics{0n,0n}),canonical,
    Totals.codec_roof_upper_catalog_totals(top,Options.Metrics{0n,0n}),
    Equal.cong(+List<U32>,Options.Metrics,masks => Totals.accumulate(Catalog.measure(masks),Options.Metrics{0n,0n}),top,packed,
      Equal.sym(+List<U32>,packed,top,Bands.codec_roof_bands_native_upper(width,rows,high,board,inside))))
  Equal.trans(Bool,Laws.accepts(area,lo,cap,first),Laws.accepts(area,lo,cap,canonical),expected,
    Equal.cong(Options.Metrics,Bool,Laws.accepts(area,lo,cap),first,canonical,stats),
    Equal.sym(Bool,expected,Laws.accepts(area,lo,cap,canonical),match_budget(width,cap,lo,area,Catalog.measure(packed),whole,
      Stats.codec_roof_bands_catalog_holes(width,rows,high,board,inside,tall),
      Stats.codec_roof_bands_catalog_cells(width,rows,high,board,inside),modulus)))
