import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Prefix
import ./Arithmetic.bend as A
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecQuery.bend as Sum
import ./CodecResidualColumns.bend as ColumnProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecRoofBandStats.bend as StatsProof
import ./CodecRoofBandStatsLaws.bend as Stats
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordLaws.bend as Word
import ./CodecRowSweepResidue.bend as ResidueProof
import ./CodecRowSweepResidueLaws.bend as Residue
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecRowSweepRestoredLaws.bend as Laws

def count_snoc(+n: Nat,+bit: Bool,+w: Word(n)) ->
  {Cells.count(1n+n,Word.snoc(n,bit,w)) == Nat.add(Cells.count(n,w),Cells.weight(bit)) : Nat}:
  match n bit w:
    case 0n False{} WNil{}: {==}
    case 0n True{} WNil{}: {==}
    case 1n++k _ WCon{False{},+tail}: count_snoc(k,bit,tail)
    case 1n++k _ WCon{True{},+tail}:
      Equal.cong(Nat,Nat,k => 1n+k,Cells.count(1n+k,Word.snoc(k,bit,tail)),
        Nat.add(Cells.count(k,tail),Cells.weight(bit)),count_snoc(k,bit,tail))

def count_flip(+n: Nat,+w: Word(n)) -> {Cells.count(n,Word.flip(n,w)) == Cells.count(n,w) : Nat}:
  match n w:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+tail}:
      +raw = Cells.count(k,tail)
      +flipped = Cells.count(k,Word.flip(k,tail))
      +cell = Cells.weight(bit)
      Equal.trans(Nat,Cells.count(1n+k,Word.flip(1n+k,w)),Nat.add(flipped,cell),Cells.count(1n+k,w),
        count_snoc(k,bit,Word.flip(k,tail)),
        Equal.trans(Nat,Nat.add(flipped,cell),Nat.add(raw,cell),Cells.count(1n+k,w),
          Equal.cong(Nat,Nat,k => Nat.add(k,cell),flipped,raw,count_flip(k,tail)),
          Equal.trans(Nat,Nat.add(raw,cell),Nat.add(cell,raw),Cells.count(1n+k,w),A.add_comm(raw,cell),
            Equal.sym(Nat,Cells.count(1n+k,w),Nat.add(cell,raw),StatsProof.count_cons(k,bit,tail)))))

def flattened_population(+columns: Nat,+rows: Nat,+grid: Grid.Grid(columns,rows)) ->
  {Cells.count(Nat.mul(columns,rows),Layout.flatten(columns,rows,grid)) == Stats.population(columns,rows,grid) : Nat}:
  match columns grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      +n = Nat.mul(k,rows)
      +upper = Word.flip(rows,head)
      +rest = Layout.flatten(k,rows,tail)
      +a = Cells.count(rows,upper)
      +b = Cells.count(n,rest)
      +c = Cells.count(rows,head)
      +d = Stats.population(k,rows,tail)
      Equal.trans(Nat,Cells.count(Nat.add(rows,n),Prefix.join(rows,n,upper,rest)),Nat.add(a,b),Nat.add(c,d),
        StatsProof.count_join(rows,n,upper,rest),Sum.sum_exact(a,b,c,d,count_flip(rows,head),flattened_population(k,rows,tail)))

def encoded_population(+rows: Nat,+columns: Nat,+reverse: +List<Word(columns)>,
  sized: {List.length(&2,Word(columns),reverse) == rows : Nat}) ->
  {Cells.count(Nat.mul(columns,rows),Layout.encode(rows,columns,reverse)) == Residue.cells(columns,reverse) : Nat}:
  +grid = Layout.to_grid(rows,columns,reverse)
  +transposed = Grid.transpose(rows,columns,grid)
  +col_count = Stats.population(columns,rows,transposed)
  +row_count = Stats.population(rows,columns,grid)
  +wanted = Residue.cells(columns,reverse)
  Equal.trans(Nat,Cells.count(Nat.mul(columns,rows),Layout.encode(rows,columns,reverse)),col_count,wanted,
    flattened_population(columns,rows,transposed),
    Equal.trans(Nat,col_count,row_count,wanted,Stats.codec_roof_grid_population_transpose(rows,columns,grid),
      ResidueProof.rows_population(rows,columns,reverse,sized)))

def Laws.codec_row_sweep_catalog_word_population(rows,width,packed,bounded):
  +count = Residue.catalog_cells(rows,width,packed)
  +decoded = Layout.decode(rows,width,packed)
  +word = Layout.encode(rows,width,decoded)
  +bits = Nat.mul(width,rows)
  +raw = Cells.count(bits,word)
  +total = Residue.cells(width,decoded)
  Equal.trans(Nat,count,total,Cells.count(bits,packed),Residue.codec_row_sweep_catalog_cell_count(rows,width,packed,bounded),
    Equal.trans(Nat,total,raw,Cells.count(bits,packed),
      Equal.sym(Nat,raw,total,encoded_population(rows,width,decoded,Layout.codec_row_sweep_decoded_height(rows,width,packed))),
      Equal.cong(Word(bits),Nat,w => Cells.count(bits,w),word,packed,Layout.codec_row_sweep_encode_decode(rows,width,packed))))

def packed_population(+seen: Nat,+word: Word(seen),inside: {Nat.is_le(seen,32n) == True{} : Bool}) ->
  {Cells.column_count(Charge.pack_prefix(seen,0,word)) == Cells.count(seen,word) : Nat}:
  +raw = Codec.collect(seen,[],word)
  +old = Catalog.mask(seen,raw)
  +before = Catalog.mask(Nat.add(seen,0n),raw)
  +goal = Charge.pack_prefix(seen,0,word)
  +same = Equal.trans(U32,old,before,goal,
    Equal.cong(Nat,U32,k => Catalog.mask(k,raw),seen,Nat.add(seen,0n),Equal.sym(Nat,Nat.add(seen,0n),seen,A.add_zero(seen))),
    Columns.codec_residual_catalog_word_mask(seen,0n,[],word))
  Equal.trans(Nat,Cells.column_count(goal),Cells.column_count(old),Cells.count(seen,word),
    Equal.cong(U32,Nat,Cells.column_count,goal,old,Equal.sym(U32,old,goal,same)),Mask.codec_catalog_mask_population_exact(seen,word,inside))

def Laws.codec_row_sweep_restored_cell_split(seen,open,suffix,upper,lower,rest,bounded):
  +rows = Nat.add(seen,open)
  +width = {1n+suffix : Nat}
  +n = Nat.mul(suffix,rows)
  +front = Prefix.join(seen,open,upper,lower)
  +board = Laws.word(seen,open,suffix,upper,lower,rest)
  +mass = Residue.catalog_cells(rows,width,board)
  +raw = Cells.count(Nat.mul(width,rows),board)
  +head = Cells.count(rows,front)
  +top = Cells.count(seen,upper)
  +bottom = Cells.count(open,lower)
  +untouched = Cells.count(n,rest)
  +packed = Cells.column_count(Charge.pack_prefix(seen,0,upper))
  +wanted = Laws.unread(open,n,lower,rest)
  +seen_fits = A.le_trans(seen,rows,32n,
    A.le_left(Nat.add(seen,0n),seen,rows,A.add_zero(seen),A.add_left(seen,0n,open,A.zero_le(open))),bounded)
  Equal.trans(Nat,mass,raw,Nat.add(packed,wanted),Laws.codec_row_sweep_catalog_word_population(rows,width,board,bounded),
    Equal.trans(Nat,raw,Nat.add(head,untouched),Nat.add(packed,wanted),StatsProof.count_join(rows,n,front,rest),
      Equal.trans(Nat,Nat.add(head,untouched),Nat.add(Nat.add(top,bottom),untouched),Nat.add(packed,wanted),
        Equal.cong(Nat,Nat,k => Nat.add(k,untouched),head,Nat.add(top,bottom),StatsProof.count_join(seen,open,upper,lower)),
        Equal.trans(Nat,Nat.add(Nat.add(top,bottom),untouched),Nat.add(top,wanted),Nat.add(packed,wanted),A.add_assoc(top,bottom,untouched),
          Equal.cong(Nat,Nat,k => Nat.add(k,wanted),top,packed,Equal.sym(Nat,packed,top,packed_population(seen,upper,seen_fits)))))))
