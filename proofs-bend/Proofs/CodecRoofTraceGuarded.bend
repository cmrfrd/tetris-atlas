import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofFullTrace.bend as FullProof
import ./CodecRoofFullTraceLaws.bend as Full
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofTraceAdmission.bend as AdmissionProof
import ./CodecRoofTraceAdmissionLaws.bend as Available
import ./CodecRoofTraceGuardedLaws.bend as Laws
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofTraceRoofLaws.bend as Trace
import ./CodecRoofUpperTraceLaws.bend as Native
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq

def unavailable_result(border: Frontier.Border,+fixed: +List<Count.Fixed>,+layout: Words.Layout(),result: Maybe<&2,Upper.Cursor>,
  out: {Available.admitted(fixed,layout) == False{} : Bool},known: Available.Traced(fixed,layout,result)) ->
  {Roll.ceiling_pass(Roll.wall(border,result)) == False{} : Bool}:
  match result:
    case None{}: {==}
    case Some{cursor}:
      Empty.absurd({Roll.ceiling_pass(Roll.wall(border,Some{cursor})) == False{} : Bool},
        A.false_true(Equal.trans(Bool,False{},Available.admitted(fixed,layout),True{},
          Equal.sym(Bool,Available.admitted(fixed,layout),False{},out),known)))

def unavailable_plan(+prefix: +List<Bool>,+layout: Words.Layout(),plan: Frontier.Plan,
  out: {Available.admitted(Upper.masks(10n,prefix),layout) == False{} : Bool},
  known: Available.Traced(Upper.masks(10n,prefix),layout,
    Native.follow(Words.prefix_schedule(prefix,plan),Upper.head_options(Words.prefix_schedule(prefix,plan)),Upper.initial(),layout))) ->
  {Trace.roof_trace(prefix,layout,plan) == False{} : Bool}:
  Frontier.Plan{+layers,+border} = plan
  +at : Frontier.Plan = Frontier.Plan{layers,border}
  +stages = Words.prefix_schedule(prefix,at)
  unavailable_result(border,Upper.masks(10n,prefix),layout,Native.follow(stages,Upper.head_options(stages),Upper.initial(),layout),out,known)

def under_guard(valid: Bool,+actual: Bool,+wanted: Bool,
  yes: {valid == True{} : Bool} -> {actual == wanted : Bool},
  no: {valid == False{} : Bool} -> {actual == False{} : Bool}) ->
  {actual == Bool.and(valid,wanted) : Bool}:
  match valid:
    case False{}: no({==})
    case True{}: yes({==})

def available_geometry(+prefix: +List<Bool>,+board: Game.Board,live: {Game.is_lost(board) == False{} : Bool},
  +seen: {Laws.guard(prefix,board) == True{} : Bool}) ->
  {Trace.roof_trace(prefix,Top.upper_layout(board),Frontier.compile()) == Roof.excluded(board) : Bool}:
  +layout = Top.upper_layout(board)
  +range = Upper.tall_bytes(layout)
  +fits = Upper.fits_masks(12n,Upper.masks(10n,prefix),layout)
  Full.codec_roof_full_board_trace_exact(prefix,board,live,
    Available.codec_roof_upper_codes_imply_tall(Cells.columns(board),Eq.and_left(range,fits,seen)),Eq.and_right(range,fits,seen))

def Laws.codec_roof_full_board_trace_guarded(prefix,board,live):
  +layout = Top.upper_layout(board)
  under_guard(Laws.guard(prefix,board),Trace.roof_trace(prefix,layout,Frontier.compile()),Roof.excluded(board),
    seen => available_geometry(prefix,board,live,seen),
    seen => unavailable_plan(prefix,layout,Frontier.compile(),seen,Available.codec_roof_prefix_trace_admitted(prefix,layout)))
