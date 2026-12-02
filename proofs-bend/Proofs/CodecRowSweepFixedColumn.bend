import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecRoofGrid.bend as GridProof
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPrefix.bend as Marker
import ./CodecRowSweepReplay.bend as ReplayProof
import ./CodecRowSweepFixedColumnLaws.bend as Laws
import ./CodecRowSweepPhysical.bend as Physical
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace

def allowed_exact(+at: Nat,+yes: U32,+no: U32,+common: U32,+occupied: U32,fill: Bool,
  inside: {Nat.is_lt(at,32n) == True{} : Bool}) ->
  {Replay.allowed(Free.row_masks(at,yes,no,common,occupied),fill) == Laws.mask_allows(yes,no,at,fill) : Bool}:
  match fill:
    case False{}: Marker.absent(yes,at,inside)
    case True{}: Marker.absent(no,at,inside)

def first_push(+n: Nat,+height: Nat,+fill: Bool,+row: Word(n),columns: Grid.Grid(1n+n,height)) ->
  {Laws.first(n,1n+height,Grid.push(1n+n,height,WCon{fill,row},columns)) ==
    WCon{fill,Laws.first(n,height,columns)} : Word(1n+height)}:
  match columns:
    case Grid.Line{_,_}: {==}

def Laws.codec_row_sweep_fixed_column(height,n,rows,cap,quota,ones,zeros,common,occupied,at,fits):
  match height rows:
    case 0n Unit{}: {==}
    case 1n++k Grid.Line{WCon{+fill,+tail},+above}:
      +columns = Grid.transpose(k,1n+n,above)
      +old = Laws.first(n,k,columns)
      +word = Laws.first(n,1n+k,Grid.push(1n+n,k,WCon{fill,tail},columns))
      +term = Replay.allowed(Free.row_masks(at,ones,zeros,common,occupied),fill)
      +test = Laws.mask_allows(ones,zeros,at,fill)
      +ctx : Trace.Context = Trace.Context{cap,quota,ones,zeros,common,occupied}
      +prior = Replay.fixed_cells(k,n,above,ctx,1n+at)
      +wanted = Laws.matches(k,old,ones,zeros,1n+at)
      +sum = Nat.add(at,k)
      +deeper = A.le_left(Nat.add(at,1n+k),1n+sum,32n,A.add_succ(at,k),fits)
      +inside = A.le_lt(at,31n,A.le_trans(at,sum,31n,Physical.leading_sum_le(at,k),deeper))
      +rest = Laws.codec_row_sweep_fixed_column(k,n,above,cap,quota,ones,zeros,common,occupied,1n+at,deeper)
      Equal.trans(Bool,Bool.and(term,prior),Bool.and(test,wanted),Laws.matches(1n+k,word,ones,zeros,at),
        Equal.trans(Bool,Bool.and(term,prior),Bool.and(test,prior),Bool.and(test,wanted),
          Equal.cong(Bool,Bool,b => Bool.and(b,prior),term,test,allowed_exact(at,ones,zeros,common,occupied,fill,inside)),
          Equal.cong(Bool,Bool,Bool.and(test),prior,wanted,rest)),
        Equal.cong(Word(1n+k),Bool,w => Laws.matches(1n+k,w,ones,zeros,at),WCon{fill,old},word,
          Equal.sym(Word(1n+k),word,WCon{fill,old},first_push(n,k,fill,tail,columns))))
