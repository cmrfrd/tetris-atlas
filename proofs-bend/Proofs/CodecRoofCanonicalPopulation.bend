import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofAcceptedLabel.bend as LabelProof
import ./CodecRoofAcceptedLabelLaws.bend as Label
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofBandPrefix.bend as BandPrefixProof
import ./CodecRoofBandPrefixLaws.bend as BandPrefix
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBinGateLaws.bend as UpperGate
import ./CodecRoofCanonicalGate.bend as Gate
import ./CodecRoofCanonicalPopulationLaws.bend as Laws
import ./CodecRoofCatalogBudget.bend as BudgetProof
import ./CodecRoofCatalogBudgetLaws.bend as Budget
import ./CodecRoofCatalogStructure.bend as StructureProof
import ./CodecRoofCatalogStructureLaws.bend as Structure
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofGridPopulation.bend as PopulationProof
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofNativeEligibilityLaws.bend as Native
import ./CodecRoofOccupiedCeiling.bend as CeilingProof
import ./CodecRoofOccupiedCeilingLaws.bend as Ceiling
import ./CodecRoofPairMembershipLaws.bend as Member
import ./CodecRoofPhysicalLower.bend as LowerProof
import ./CodecRoofPhysicalLowerLaws.bend as Lower
import ./CodecRoofPlayableGrid.bend as PlayProof
import ./CodecRoofPlayableGridLaws.bend as Playable
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofTraceAdmissionLaws.bend as Admission
import ./CodecRoofTraceGuarded.bend as GuardProof
import ./CodecRoofTraceGuardedLaws.bend as Guard
import ./CodecRoofTraceRangeLaws.bend as Range
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperWordsLaws.bend as Words
import ./CodecRoofWeightedPolynomialLaws.bend as Join
import ./Equality.bend as Eq

def prefix_fit(+rows: Nat,+width: Nat,+prefix: +List<Bool>,+grid: Grid.Grid(width,Nat.add(rows,8n)),
  +inside: {Nat.is_le(Nat.add(rows,8n),32n) == True{} : Bool},
  observed: {Prefix.observed(width,prefix,Grid.native_columns(width,Nat.add(rows,8n),grid)) == True{} : Bool}) ->
  {Upper.fits_masks(rows,Upper.masks(width,prefix),Upper.shifted_layout(rows,Grid.native_columns(width,Nat.add(rows,8n),grid))) == True{} : Bool}:
  +fixed = Upper.masks(width,prefix)
  +cols = Grid.native_columns(width,Nat.add(rows,8n),grid)
  +canonical = Prefix.observed(width,prefix,cols)
  +lower = Native.column_masks(rows,fixed,cols)
  +before = Bands.native_upper(width,rows,8n,grid)
  +after = Upper.shifted_layout(rows,cols)
  +up = Upper.fits_masks(rows,fixed,before)
  +gate = Equal.trans(Bool,Bool.and(lower,up),canonical,True{},
    Equal.sym(Bool,canonical,Bool.and(lower,up),BandPrefix.codec_roof_bands_prefix_exact(width,rows,8n,prefix,grid,inside)),observed)
  Equal.trans(Bool,Upper.fits_masks(rows,fixed,after),up,True{},
    Equal.cong(+List<U32>,Bool,words => Upper.fits_masks(rows,fixed,words),after,before,
      Equal.sym(+List<U32>,before,after,Bands.codec_roof_bands_native_upper(width,rows,8n,grid,inside))),
    Eq.and_right(lower,up,gate))

def geometry_match(+prefix: +List<Bool>,+grid: Grid.Grid(10n,20n)) ->
  {Member.geometry(prefix,Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid))) ==
    Bool.and(Admission.admitted(Upper.masks(10n,prefix),Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid))),
      Roof.excluded(Playable.game(grid))) : Bool}:
  +game = Playable.game(grid)
  +native = Grid.native_columns(10n,20n,grid)
  +a = Top.upper_layout(game)
  +b = Upper.shifted_layout(12n,native)
  +roof = Roof.excluded(game)
  +fixed = Upper.masks(10n,prefix)
  +exact = Equal.cong(+List<U32>,+List<U32>,Upper.shifted_layout(12n),Cells.columns(game),native,Playable.codec_roof_grid_game_columns(grid))
  Equal.trans(Bool,Member.geometry(prefix,b),Member.geometry(prefix,a),Bool.and(Admission.admitted(fixed,b),roof),
    Equal.cong(+List<U32>,Bool,Member.geometry(prefix),b,a,Equal.sym(+List<U32>,a,b,exact)),
    Equal.trans(Bool,Member.geometry(prefix,a),Bool.and(Admission.admitted(fixed,a),roof),Bool.and(Admission.admitted(fixed,b),roof),
      Guard.codec_roof_full_board_trace_guarded(prefix,game,Playable.codec_roof_grid_game_playable(grid)),
      Equal.cong(+List<U32>,Bool,words => Bool.and(Admission.admitted(fixed,words),roof),a,b,exact)))

def at_least(+low: Nat,+high: Nat,columns: +List<U32>,+le: {Nat.is_le(low,high) == True{} : Bool},
  tall: Roof.Tall(high,columns)) -> Roof.Tall(low,columns):
  match columns:
    case Nil{}: Unit{}
    case Con{head,rest}:
      (here,more) = tall
      (A.le_trans(low,high,Game.height(head),le,here),at_least(low,high,rest,le,more))

def pop_exact(target: Sweep.Target) -> {Member.population(target) == Native.total(target) : Maybe<&2,Nat>}:
  match target:
    case Sweep.Target{_,_}: {==}

def select_budget(+area: Nat,+cap: Nat,metric: Options.Metrics,open: Bool,+cells: Nat) ->
  {Member.lower_pass(area,cap,2n,Member.holes(metric),Member.parity(metric),Choices.keep(open,cells)) ==
    Bool.and(open,Budget.accepts(area,cells,cap,metric)) : Bool}:
  match metric open:
    case Options.Metrics{_,_} False{}: {==}
    case Options.Metrics{_,_} True{}: {==}

def swept(+prefix: +List<Bool>,grid: Grid.Grid(10n,20n)) -> Sweep.Target:
  +fixed = Upper.masks(10n,prefix)
  Sweep.inspected(12n,121n,10n,fixed,Sweep.native_rows(12n,fixed,Grid.native_columns(10n,20n,grid)))

def lower_payload(+prefix: +List<Bool>,+cap: Nat,+grid: Grid.Grid(10n,20n),
  fits: {Upper.fits_masks(12n,Upper.masks(10n,prefix),Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid))) == True{} : Bool},
  height: {Upper.tall_bytes(Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid))) == True{} : Bool}) ->
  {Member.lower_pass(120n,cap,2n,Member.holes(Member.metrics(Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid)))),
    Member.parity(Member.metrics(Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid)))),
    Member.population(swept(prefix,grid))) ==
    Bool.and(Bool.and(Prefix.observed(10n,prefix,Grid.native_columns(10n,20n,grid)),Structure.lower_ok(12n,10n,grid)),
      Rows.budget(10n,cap,Catalog.measure(Grid.native_columns(10n,20n,grid)))) : Bool}:
  +cols = Grid.native_columns(10n,20n,grid)
  +upper = Upper.shifted_layout(12n,cols)
  +metrics = Member.metrics(upper)
  +h = Member.holes(metrics)
  +c = Member.parity(metrics)
  +target = swept(prefix,grid)
  +original = Member.population(target)
  +physical = Lower.with_full_prefix(12n,10n,prefix,grid)
  +gate = Bool.and(Prefix.observed(10n,prefix,cols),Structure.lower_ok(12n,10n,grid))
  +cell_count = Stats.lower_cells(10n,12n,8n,grid)
  +label_budget = Budget.accepts(120n,cell_count,cap,metrics)
  +catalog = Rows.budget(10n,cap,Catalog.measure(cols))
  +tall = at_least(12n,17n,cols,{==},Admission.codec_roof_upper_codes_imply_tall(cols,height))
  +pop = Equal.trans(Maybe<&2,Nat>,original,Native.total(target),physical,pop_exact(target),
    Lower.codec_roof_physical_lower_full_prefix(12n,10n,prefix,grid,{==},fits))
  +old = Member.lower_pass(120n,cap,2n,h,c,original)
  +new = Member.lower_pass(120n,cap,2n,h,c,physical)
  Equal.trans(Bool,old,new,Bool.and(gate,catalog),
    Equal.cong(Maybe<&2,Nat>,Bool,Member.lower_pass(120n,cap,2n,h,c),original,physical,pop),
    Equal.trans(Bool,new,Bool.and(gate,label_budget),Bool.and(gate,catalog),
      select_budget(120n,cap,metrics,gate,cell_count),
      Equal.cong(Bool,Bool,flag => Bool.and(gate,flag),label_budget,catalog,
        Budget.codec_roof_catalog_budget_from_bands(12n,10n,8n,grid,cap,{==},tall,{==}))))

def and_true(flag: Bool,+tail: Bool,head: {flag == True{} : Bool},more: {tail == True{} : Bool}) ->
  {Bool.and(flag,tail) == True{} : Bool}:
  match flag:
    case False{}: head
    case True{}: more

def from_tall(columns: +List<U32>,evidence: Roof.Tall(17n,columns)) -> {Laws.tall(columns) == True{} : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+rest}:
      (here,more) = evidence
      and_true(Nat.is_le(17n,Game.height(head)),Laws.tall(rest),here,from_tall(rest,more))

def to_tall(columns: +List<U32>,+known: {Laws.tall(columns) == True{} : Bool}) -> Roof.Tall(17n,columns):
  match columns:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      +flag = Nat.is_le(17n,Game.height(head))
      +tail = Laws.tall(rest)
      (Eq.and_left(flag,tail,known),to_tall(rest,Eq.and_right(flag,tail,known)))

def implies_same(a: Bool,b: Bool,forward: {a == True{} : Bool} -> {b == True{} : Bool},
  backward: {b == True{} : Bool} -> {a == True{} : Bool}) ->
  {a == b : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: backward({==})
    case True{} False{}: Equal.sym(Bool,False{},True{},forward({==}))
    case True{} True{}: {==}

def transport_height(+left: +List<U32>,+right: +List<U32>,same: {left == right : +List<U32>},
  bounded: Roof.Tall(17n,right)) -> Roof.Tall(17n,left):
  %Equal.sym(+List<U32>,left,right,same) : Roof.Tall(17n,_)
  bounded

def range_back(+grid: Grid.Grid(10n,20n),known: {Laws.tall(Grid.native_columns(10n,20n,grid)) == True{} : Bool}) ->
  {Upper.tall_bytes(Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid))) == True{} : Bool}:
  +cols = Grid.native_columns(10n,20n,grid)
  +game = Playable.game(grid)
  +moves = Cells.columns(game)
  +same = Playable.codec_roof_grid_game_columns(grid)
  +evidence = transport_height(moves,cols,same,to_tall(cols,known))
  +first = Upper.shifted_layout(12n,moves)
  +last = Upper.shifted_layout(12n,cols)
  Equal.trans(Bool,Upper.tall_bytes(last),Upper.tall_bytes(first),True{},
    Equal.cong(+List<U32>,Bool,cs => Upper.tall_bytes(Upper.shifted_layout(12n,cs)),cols,moves,
      Equal.sym(+List<U32>,moves,cols,same)),Range.codec_roof_live_upper_codes_fit(game,Playable.codec_roof_grid_game_playable(grid),evidence))

def height_exact(+grid: Grid.Grid(10n,20n)) ->
  {Upper.tall_bytes(Upper.shifted_layout(12n,Grid.native_columns(10n,20n,grid))) ==
    Laws.tall(Grid.native_columns(10n,20n,grid)) : Bool}:
  +cols = Grid.native_columns(10n,20n,grid)
  implies_same(Upper.tall_bytes(Upper.shifted_layout(12n,cols)),Laws.tall(cols),
    known => from_tall(cols,Admission.codec_roof_upper_codes_imply_tall(cols,known)),known => range_back(grid,known))

def accepted_exact(+prefix: +List<Bool>,+cap: Nat,+grid: Grid.Grid(10n,20n)) ->
  {Population.accepted(prefix,12n,cap,grid) == Board.size(Laws.eligible(prefix,cap,grid)) : Nat}:
  +cols = Grid.native_columns(10n,20n,grid)
  +upper = Upper.shifted_layout(12n,cols)
  +metrics = Member.metrics(upper)
  +target = swept(prefix,grid)
  +geo = Member.geometry(prefix,upper)
  +top = UpperGate.rows(upper)
  +low = Member.lower_pass(120n,cap,2n,Member.holes(metrics),Member.parity(metrics),Member.population(target))
  +game = Playable.game(grid)
  +roof = Roof.excluded(game)
  +stats = Catalog.measure(cols)
  +rules = Catalog.accepts_stats(10n,cap,stats)
  +budget = Rows.budget(10n,cap,stats)
  +tall = Upper.tall_bytes(upper)
  +fits = Upper.fits_masks(12n,Upper.masks(10n,prefix),upper)
  +observed = Prefix.observed(10n,prefix,cols)
  +proper = Structure.lower_ok(12n,10n,grid)
  +split = Gate.exact(geo,tall,fits,observed,roof,rules,top,proper,budget,low,geometry_match(prefix,grid),
    seen => prefix_fit(12n,10n,prefix,grid,{==},seen),
    gapped => Structure.codec_roof_catalog_structure_from_bands(12n,9n,cap,grid,{==},
      Ceiling.codec_roof_excluded_ceiling_occupied(grid,game,Playable.codec_roof_grid_game_columns(grid),gapped)),
    upper_fits => height => lower_payload(prefix,cap,grid,upper_fits,height))
  Equal.trans(Nat,Population.accepted(prefix,12n,cap,grid),Board.size(Label.gate(120n,cap,2n,prefix,upper,target)),Board.size(Laws.eligible(prefix,cap,grid)),
    Label.codec_roof_expected_label_gate(120n,cap,2n,prefix,upper,target),
    Equal.cong(Bool,Nat,Board.size,Label.gate(120n,cap,2n,prefix,upper,target),Laws.eligible(prefix,cap,grid),
      Equal.trans(Bool,Label.gate(120n,cap,2n,prefix,upper,target),Gate.eligible(tall,observed,roof,rules),Laws.eligible(prefix,cap,grid),
        split,Equal.cong(Bool,Bool,high => Gate.eligible(high,observed,roof,rules),tall,Laws.tall(cols),height_exact(grid)))))

def Laws.codec_roof_canonical_grid_occurrences(prefix,cap,grid):
  Equal.trans(Nat,Population.copies(12n,10n,grid,Population.population(prefix,12n,cap)),
    Population.accepted(prefix,12n,cap,grid),Board.size(Laws.eligible(prefix,cap,grid)),
    Population.codec_roof_grid_population_occurrences(prefix,12n,cap,grid,{==}),accepted_exact(prefix,cap,grid))
