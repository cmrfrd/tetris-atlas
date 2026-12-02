import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWord.bend as WordProof
import ./CodecRoofWordLaws.bend as Word
import ./CodecRowSweepBoardWordLaws.bend as Laws
import ./CodecRowSweepCompleted.bend as CompletedProof
import ./CodecRowSweepCompletedLaws.bend as Completed
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepWords.bend as WordsProof
import ./CodecRowSweepWordsLaws.bend as Words

def join_empty(rows: Nat,+width: Nat,grid: Grid.Grid(rows,width)) ->
  {Plane.join_rows(rows,0n,width,Grid.empty_lines(rows),grid) == grid : Grid.Grid(rows,width)}:
  match rows grid:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{+head,+tail}:
      Equal.cong(Grid.Grid(k,width),Grid.Grid(1n+k,width),more => Grid.Line{head,more},
        Plane.join_rows(k,0n,width,Grid.empty_lines(k),tail),tail,join_empty(k,width,tail))

def join_push(+rows: Nat,+left: Nat,+right: Nat,front: Word(rows),closed: Grid.Grid(rows,left),pending: Grid.Grid(rows,right)) ->
  {Plane.join_rows(rows,1n+left,right,Grid.push(rows,left,front,closed),pending) ==
    Grid.push(rows,Nat.add(left,right),front,Plane.join_rows(rows,left,right,closed,pending)) : Grid.Grid(rows,1n+Nat.add(left,right))}:
  match rows front closed pending:
    case 0n WNil{} Unit{} Unit{}: {==}
    case 1n++k WCon{+bit,+rest} Grid.Line{+a,+below} Grid.Line{+b,+more}:
      +width = {1n+Nat.add(left,right) : Nat}
      +head : Word(width) = WCon{bit,Prefix.join(left,right,a,b)}
      Equal.cong(Grid.Grid(k,width),Grid.Grid(1n+k,width),tail => Grid.Line{head,tail},
        Plane.join_rows(k,1n+left,right,Grid.push(k,left,rest,below),more),
        Grid.push(k,Nat.add(left,right),rest,Plane.join_rows(k,left,right,below,more)),
        join_push(k,left,right,rest,below,more))

def split_first(+rows: Nat,+width: Nat,+head: Word(rows),+rest: Word(Nat.mul(width,rows))) ->
  {Words.split(1n+width,rows,Prefix.join(rows,Nat.mul(width,rows),head,rest)) ==
    Grid.Line{Word.flip(rows,head),Words.split(width,rows,rest)} : Grid.Grid(1n+width,rows)}:
  +n = Nat.mul(width,rows)
  Equal.cong(Cut.Cut<rows,n>,Grid.Grid(1n+width,rows),
    split => Cut.use_cut(Grid.Grid(1n+width,rows),rows,n,split,
      +front => +tail => Grid.Line{Word.flip(rows,front),Words.split(width,rows,tail)}),
    Cut.cut_word(rows,n,Prefix.join(rows,n,head,rest)),Cut.Cut{head,rest},WordProof.cut_join(rows,n,head,rest))

def layout(+rows: Nat,+suffix: Nat,done: +List<Word(rows)>,+word: Word(Nat.mul(1n+suffix,rows))) ->
  {Laws.joined(rows,suffix,done,word) ==
    Grid.transpose(Live.columns(rows,suffix,done),rows,
      Words.split(Live.columns(rows,suffix,done),rows,Live.prepend_columns(rows,suffix,done,word))) :
    Grid.Grid(rows,Live.columns(rows,suffix,done))}:
  match done:
    case Nil{}:
      +right = {1n+suffix : Nat}
      +pending = Words.to_grid(rows,right,Words.decode(rows,right,word))
      +decoded = Grid.transpose(right,rows,Words.split(right,rows,word))
      Equal.trans(Grid.Grid(rows,right),Laws.joined(rows,suffix,[],word),pending,decoded,
        join_empty(rows,right,pending),WordsProof.grid_from_list(rows,right,decoded))
    case Con{+head,+tail}:
      +right = {1n+suffix : Nat}
      +pending = Words.to_grid(rows,right,Words.decode(rows,right,word))
      +left = List.length(&2,Word(rows),tail)
      +width = Live.columns(rows,suffix,tail)
      +front = Word.flip(rows,head)
      +left_grid = Grid.transpose(left,rows,Completed.columns(rows,tail))
      +joined = Laws.joined(rows,suffix,tail,word)
      +rest = Live.prepend_columns(rows,suffix,tail,word)
      +split = Words.split(width,rows,rest)
      +decoded = Grid.transpose(width,rows,split)
      +whole = Live.prepend_columns(rows,suffix,Con{head,tail},word)
      +target = Grid.transpose(1n+width,rows,Words.split(1n+width,rows,whole))
      Equal.trans(Grid.Grid(rows,1n+width),Laws.joined(rows,suffix,Con{head,tail},word),Grid.push(rows,width,front,joined),target,
        join_push(rows,left,right,front,left_grid,pending),
        Equal.trans(Grid.Grid(rows,1n+width),Grid.push(rows,width,front,joined),Grid.push(rows,width,front,decoded),target,
          Equal.cong(Grid.Grid(rows,width),Grid.Grid(rows,1n+width),Grid.push(rows,width,front),
            joined,decoded,layout(rows,suffix,tail,word)),
          Equal.cong(Grid.Grid(1n+width,rows),Grid.Grid(rows,1n+width),Grid.transpose(1n+width,rows),
            Grid.Line{front,split},Words.split(1n+width,rows,whole),
            Equal.sym(Grid.Grid(1n+width,rows),Words.split(1n+width,rows,whole),Grid.Line{front,split},
              split_first(rows,width,head,rest)))))

def Laws.codec_row_sweep_joined_board_word(rows,suffix,done,word):
  +width = Live.columns(rows,suffix,done)
  +whole = Live.prepend_columns(rows,suffix,done,word)
  +split = Grid.transpose(width,rows,Words.split(width,rows,whole))
  +decoded = Words.to_grid(rows,width,Words.decode(rows,width,whole))
  Equal.trans(Grid.Grid(rows,width),Laws.joined(rows,suffix,done,word),split,decoded,
    layout(rows,suffix,done,word),
    Equal.sym(Grid.Grid(rows,width),decoded,split,WordsProof.grid_from_list(rows,width,split)))

def Laws.codec_row_sweep_joined_catalog_measure(rows,suffix,done,word):
  +width = Live.columns(rows,suffix,done)
  +whole = Live.prepend_columns(rows,suffix,done,word)
  +bits = Codec.collect(Nat.mul(width,rows),[],whole)
  +decoded = Words.to_grid(rows,width,Words.decode(rows,width,whole))
  +joined = Laws.joined(rows,suffix,done,word)
  Equal.trans(Catalog.BoardStats,Catalog.measure(Catalog.columns(width,rows,bits)),
    Catalog.measure(Grid.from_rows(rows,width,decoded)),Catalog.measure(Grid.from_rows(rows,width,joined)),
    Words.codec_row_sweep_catalog_measure(rows,width,whole),
    Equal.cong(Grid.Grid(rows,width),Catalog.BoardStats,grid => Catalog.measure(Grid.from_rows(rows,width,grid)),
      decoded,joined,Equal.sym(Grid.Grid(rows,width),joined,decoded,Laws.codec_row_sweep_joined_board_word(rows,suffix,done,word))))
