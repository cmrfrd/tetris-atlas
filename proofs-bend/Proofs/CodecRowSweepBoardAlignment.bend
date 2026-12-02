import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPrefix.bend as Marker
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepBoardAlignmentLaws.bend as Laws
import ./CodecRowSweepBoardReplay.bend as BoardProof
import ./CodecRowSweepBoardReplayLaws.bend as Board
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepPhysical.bend as Bounds
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowGateLaws.bend as Gate
import ./CodecRowSweepRowMasks.bend as Decode
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace
import ./FilterIndex.bend as Index
import ./WordEquality.bend as W

def pad_zeros(n: Nat) -> {Word.shr.pad(n,Word.zero(n)) == Word.zero(1n+n) : Word(1n+n)}:
  match n:
    case 0n: {==}
    case 1n++k: W.cons(1n+k,False{},Word.shr.pad(k,Word.zero(k)),Word.zero(1n+k),pad_zeros(k))

def fit_pad(dst: Nat,src: Nat,word: Word(src),fits: {Nat.is_le(src,dst) == True{} : Bool}) ->
  {Word.shr.pad(dst,Grid.fit(dst,src,word)) == Grid.fit(1n+dst,src,word) : Word(1n+dst)}:
  match dst src word:
    case 0n 0n WNil{}: {==}
    case 0n 1n+k _:
      Empty.absurd({WCon{False{},WNil{}} == Grid.fit(1n,1n+k,word) : Word(1n)},A.false_true(fits))
    case 1n+k 0n WNil{}: pad_zeros(1n+k)
    case 1n++k 1n++j WCon{+bit,+rest}:
      W.cons(1n+k,bit,Word.shr.pad(k,Grid.fit(k,j,rest)),Grid.fit(1n+k,j,rest),fit_pad(k,j,rest,fits))

def pack_tail(+all: Bool,+higher: Nat,+done: Nat,+row: Word(done),+above: Grid.Grid(higher,done),
  fits: {Nat.is_le(higher,31n) == True{} : Bool}) ->
  {U32.shr(Laws.pack(all,1n+higher,done,Grid.Line{row,above})) == Laws.pack(all,higher,done,above) : U32}:
  +tail = Masks.rows_mask(all,higher,done,above)
  W.u32(Word.shr.pad(31n,Grid.fit(31n,higher,tail)),Grid.fit(32n,higher,tail),fit_pad(31n,higher,tail,fits))

def after_row(+src: U32,+at: Nat,+all: Bool,+higher: Nat,+done: Nat,+row: Word(done),+above: Grid.Grid(higher,done),
  known: {U32.shrn(src,at) == Laws.pack(all,1n+higher,done,Grid.Line{row,above}) : U32},
  fits: {Nat.is_le(higher,31n) == True{} : Bool}) ->
  {U32.shrn(src,1n+at) == Laws.pack(all,higher,done,above) : U32}:
  +current = Laws.pack(all,1n+higher,done,Grid.Line{row,above})
  Equal.trans(U32,U32.shr(U32.shrn(src,at)),U32.shr(current),Laws.pack(all,higher,done,above),
    Equal.cong(U32,U32,U32.shr,U32.shrn(src,at),current,known),pack_tail(all,higher,done,row,above,fits))

def row_bit(+src: U32,+at: Nat,+all: Bool,+higher: Nat,+done: Nat,+row: Word(done),+above: Grid.Grid(higher,done),
  known: {U32.shrn(src,at) == Laws.pack(all,1n+higher,done,Grid.Line{row,above}) : U32},
  fits: {Nat.is_lt(at,32n) == True{} : Bool}) ->
  {U32.is_ne(U32.and(src,U32.shln(1,at)),0) == Masks.reduce(all,done,row) : Bool}:
  +word = Laws.pack(all,1n+higher,done,Grid.Line{row,above})
  +shifted = U32.shrn(src,at)
  +bare = Cells.cell(src,at)
  +low = Cells.cell(shifted,0n)
  +found = Masks.reduce(all,done,row)
  Equal.trans(Bool,U32.is_ne(U32.and(src,U32.shln(1,at)),0),bare,found,Marker.present(src,at,fits),
    Equal.trans(Bool,bare,low,found,Equal.sym(Bool,low,bare,Index.shrn_cell_index(src,at,0n)),
      Equal.cong(U32,Bool,k => Cells.cell(k,0n),shifted,word,known)))

def higher_bit(+src: U32,+at: Nat,+higher: Nat,+done: Nat,+above: Grid.Grid(higher,done),
  known: {U32.shrn(src,1n+at) == Laws.pack(False{},higher,done,above) : U32},
  fits: {Nat.is_le(higher,32n) == True{} : Bool}) ->
  {U32.is_ne(U32.shrn(src,1n+at),0) == Plane.occupied(higher,done,above) : Bool}:
  +word = Laws.pack(False{},higher,done,above)
  Equal.trans(Bool,U32.is_ne(U32.shrn(src,1n+at),0),U32.is_ne(word,0),Plane.occupied(higher,done,above),
    Equal.cong(U32,Bool,mask => U32.is_ne(mask,0),U32.shrn(src,1n+at),word,known),
    Decode.above_packed(higher,Masks.rows_mask(False{},higher,done,above),0n,fits))

def row_aligned(+at: Nat,+higher: Nat,+done: Nat,+row: Word(done),+above: Grid.Grid(higher,done),
  +cap: Nat,+quota: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,
  +full: {U32.shrn(common,at) == Laws.pack(True{},1n+higher,done,Grid.Line{row,above}) : U32},
  +here: {U32.shrn(occupied,at) == Laws.pack(False{},1n+higher,done,Grid.Line{row,above}) : U32},
  +high: {U32.shrn(occupied,1n+at) == Laws.pack(False{},higher,done,above) : U32},
  +fits: {Nat.is_le(higher,32n) == True{} : Bool},+inside: {Nat.is_lt(at,32n) == True{} : Bool}) ->
  {Trace.row(Trace.Context{cap,quota,ones,zeros,common,occupied},at) ==
    Board.physical_row(done,higher,row,above,Trace.row(Trace.Context{cap,quota,ones,zeros,common,occupied},at)) : Free.Row}:
  +actual = Free.row_masks(at,ones,zeros,common,occupied)
  +zero = Replay.allowed(actual,False{})
  +one = Replay.allowed(actual,True{})
  +bit = U32.shln(1,at)
  +common_now = U32.is_ne(U32.and(common,bit),0)
  +occupied_now = U32.is_ne(U32.and(occupied,bit),0)
  +above_now = U32.is_ne(U32.shrn(occupied,1n+at),0)
  +all = Masks.reduce(True{},done,row)
  +some = Masks.reduce(False{},done,row)
  +seen = Plane.occupied(higher,done,above)
  +logical : Free.Row = Free.Row{zero,one,all,some,seen}
  %Equal.sym(Bool,common_now,all,row_bit(common,at,True{},higher,done,row,above,full,inside)) :
    {Free.Row{zero,one,_,occupied_now,above_now} == logical : Free.Row}
  %Equal.sym(Bool,occupied_now,some,row_bit(occupied,at,False{},higher,done,row,above,here,inside)) :
    {Free.Row{zero,one,all,_,above_now} == logical : Free.Row}
  %Equal.sym(Bool,above_now,seen,higher_bit(occupied,at,higher,done,above,high,fits)) :
    {Free.Row{zero,one,all,some,_} == logical : Free.Row}
  {==}

def full_mask(context: Trace.Context) -> U32:
  Trace.Context{_,_,_,_,full,_} = context
  full

def occupied_mask(context: Trace.Context) -> U32:
  Trace.Context{_,_,_,_,_,occupied} = context
  occupied

def aligned_from(+height: Nat,+done: Nat,+closed: Grid.Grid(height,done),+context: Trace.Context,+at: Nat,
  +full: {U32.shrn(full_mask(context),at) == Laws.pack(True{},height,done,closed) : U32},
  +occupied: {U32.shrn(occupied_mask(context),at) == Laws.pack(False{},height,done,closed) : U32},
  +fits: {Nat.is_le(Nat.add(at,height),32n) == True{} : Bool}) ->
  Board.Aligned(height,done,closed,context,at):
  match height closed context:
    case 0n Unit{} _: Unit{}
    case 1n++k Grid.Line{+row,+above} Trace.Context{+cap,+quota,+ones,+zeros,+common,+some}:
      +sum = Nat.add(at,k)
      +next_fit = A.le_left(Nat.add(at,1n+k),1n+sum,32n,A.add_succ(at,k),fits)
      +rows_fit = A.le_trans(k,sum,31n,A.add_right(0n,at,k,A.zero_le(at)),next_fit)
      +in_word = A.le_lt(at,31n,A.le_trans(at,sum,31n,Bounds.leading_sum_le(at,k),next_fit))
      +higher_full = after_row(common,at,True{},k,done,row,above,full,rows_fit)
      +higher_occupied = after_row(some,at,False{},k,done,row,above,occupied,rows_fit)
      (row_aligned(at,k,done,row,above,cap,quota,ones,zeros,common,some,full,occupied,higher_occupied,A.le_step(k,31n,rows_fit),in_word),
        aligned_from(k,done,above,Trace.Context{cap,quota,ones,zeros,common,some},1n+at,higher_full,higher_occupied,next_fit))

def Laws.codec_row_sweep_board_alignment(height,done,closed,cap,quota,ones,zeros,fits):
  aligned_from(height,done,closed,Laws.context(height,done,closed,cap,quota,ones,zeros),0n,{==},{==},fits)

def catalog_exact(+height: Nat,+done: Nat,+n: Nat,+board: Grid.Grid(height,Nat.add(done,1n+n)),
  fits: {Nat.is_le(height,32n) == True{} : Bool}) ->
  {Laws.catalog_gate(height,Nat.add(done,1n+n),board) == Gate.scan(height,Nat.add(done,1n+n),board) : Bool}:
  match done:
    case 0n: Gate.codec_row_sweep_catalog_row_gate(n,height,board,fits)
    case 1n+k: Gate.codec_row_sweep_catalog_row_gate(Nat.add(k,1n+n),height,board,fits)

def Laws.codec_row_sweep_board_catalog_geometry(height,done,n,closed,pending,cap,quota,ones,zeros,fits):
  +ctx = Laws.context(height,done,closed,cap,quota,ones,zeros)
  +raw = Replay.replay(n,ctx,Grid.row_words(height,1n+n,pending),0n)
  +check = Replay.replay_checks(height,n,pending,ctx,0n)
  +joined = Plane.join_rows(height,done,1n+n,closed,pending)
  +catalog = Laws.catalog_gate(height,Nat.add(done,1n+n),joined)
  +physical = Board.board_geometry(height,done,n,closed,pending)
  Equal.trans(Maybe<&2,History.Partial<n>>,raw,Board.require_geometry(n,physical,check),Board.require_geometry(n,catalog,check),
    Board.codec_row_sweep_board_replay_geometry(height,done,n,closed,pending,ctx,0n,
      Laws.codec_row_sweep_board_alignment(height,done,closed,cap,quota,ones,zeros,fits)),
    Equal.cong(Bool,Maybe<&2,History.Partial<n>>,b => Board.require_geometry(n,b,check),physical,catalog,
      Equal.sym(Bool,catalog,physical,catalog_exact(height,done,n,joined,fits))))
