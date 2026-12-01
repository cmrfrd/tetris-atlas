import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofFullTraceLaws.bend as Laws
import ./CodecRoofTop.bend as TopProof
import ./CodecRoofTopLaws.bend as Top
import ./CodecRoofTraceAvailable.bend as AvailableProof
import ./CodecRoofTraceAvailableLaws.bend as Available
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofTraceRange.bend as RangeProof
import ./CodecRoofTraceRangeLaws.bend as Range
import ./CodecRoofTraceRollLaws.bend as Roll
import ./CodecRoofTraceRoof.bend as TraceProof
import ./CodecRoofTraceRoofLaws.bend as Trace

def geometry(+board: Game.Board,+prefix: +List<Bool>,word: Available.Chosen(Top.upper_layout(board),Choice.chosen(prefix,Top.upper_layout(board)))) ->
  {Trace.roof_trace(prefix,Top.upper_layout(board),Frontier.compile()) == Roof.excluded(Top.upper_board(board)) : Bool}:
  (+bytes,(found,codes)) = word
  +layout = Top.upper_layout(board)
  +projection = Top.upper_board(board)
  +from = Upper.physical_layout(Upper.codes(bytes))
  +to = Upper.physical_layout(layout)
  +columns = Cells.columns(projection)
  +physical = Equal.trans(+List<U32>,Roll.lanes(bytes),from,columns,Roll.codec_roof_chosen_lanes_exact(bytes),
    Equal.trans(+List<U32>,from,to,columns,
      Equal.cong(+List<U32>,+List<U32>,Upper.physical_layout,Upper.codes(bytes),layout,codes),Top.codec_roof_projected_columns_exact(board)))
  Trace.codec_roof_compiled_trace_excludes(prefix,layout,bytes,projection,found,physical)

def Laws.codec_roof_full_board_trace_exact(prefix,board,live,tall,fits):
  +layout = Top.upper_layout(board)
  +trimmed = Top.upper_board(board)
  +known = Available.codec_roof_prefix_upper_word_available(prefix,layout,Range.codec_roof_live_upper_codes_fit(board,live,tall),fits)
  Equal.trans(Bool,Trace.roof_trace(prefix,layout,Frontier.compile()),Roof.excluded(trimmed),Roof.excluded(board),geometry(board,prefix,known),
    Equal.sym(Bool,Roof.excluded(board),Roof.excluded(trimmed),Top.codec_roof_projected_board_exact(board,live,tall)))
