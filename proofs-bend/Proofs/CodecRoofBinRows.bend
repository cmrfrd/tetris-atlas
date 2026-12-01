import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandRows.bend as RowsProof
import ./CodecRoofBandRowsLaws.bend as Rows
import ./CodecRoofBinGate.bend as GateProof
import ./CodecRoofBinGateLaws.bend as Gate
import ./CodecRoofBinRowsLaws.bend as Laws
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRoofTerminalRows.bend as Terminal
import ./CodecRoofTerminalRowsLaws.bend as TerminalView
import ./CodecRoofUpperLaws.bend as Cursor

def code_word(layout: +List<U32>) -> +List<Upper.Byte>:
  match layout:
    case Nil{}: []
    case Con{head,rest}: Con{Upper.Byte{head,0n,0n},code_word(rest)}

def codes_exact(+layout: +List<U32>) -> {Upper.codes(code_word(layout)) == layout : +List<U32>}:
  match layout:
    case Nil{}: {==}
    case Con{+head,+rest}:
      Equal.cong(+List<U32>,+List<U32>,tail => Con{head,tail},Upper.codes(code_word(rest)),rest,codes_exact(rest))

def masks_exact(+word: +List<Upper.Byte>,+cursor: Upper.Cursor) ->
  {Gate.read(Cursor.append_word(word,cursor)) == Gate.scan(Upper.codes(word),Gate.read(cursor)) : Gate.Masks}:
  match word:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      +next = Upper.join(cursor,byte)
      +from = Gate.read(next)
      +to = Gate.advance(bits,Gate.read(cursor))
      +tail = Upper.codes(rest)
      Equal.trans(Gate.Masks,Gate.read(Cursor.append_word(rest,next)),Gate.scan(tail,from),Gate.scan(tail,to),masks_exact(rest,next),
        Equal.cong(Gate.Masks,Gate.Masks,Gate.scan(tail),from,to,GateProof.read_join(byte,cursor)))

def same_row_test(cursor: Upper.Cursor) ->
  {Gate.complete(Gate.read(cursor)) ==
    Bool.and(U32.is_zero(TerminalView.read(True{},cursor)),U32.is_eq(TerminalView.read(False{},cursor),255)) : Bool}:
  match cursor:
    case Upper.Cursor{_,_,_,_,_,_}: {==}

def word_gate(+others: Nat,+upper: Grid.Grid(1n+others,8n),+word: +List<Upper.Byte>,
  +codes: {Upper.codes(word) == Grid.native_columns(1n+others,8n,upper) : +List<U32>}) ->
  {Gate.rows(Grid.native_columns(1n+others,8n,upper)) == Rows.upper_gate(Catalog.measure(Grid.native_columns(1n+others,8n,upper))) : Bool}:
  +layout = Grid.native_columns(1n+others,8n,upper)
  +stats = Catalog.measure(layout)
  +folded = Cursor.append_word(word,Upper.initial())
  +old = Gate.complete(Gate.read(folded))
  +common = TerminalView.read(True{},folded)
  +occupied = TerminalView.read(False{},folded)
  +checks = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
  +mask = Equal.trans(Bool,old,Gate.rows(Upper.codes(word)),Gate.rows(layout),
    Equal.cong(Gate.Masks,Bool,Gate.complete,Gate.read(folded),Gate.scan(Upper.codes(word),Gate.read(Upper.initial())),masks_exact(word,Upper.initial())),
    Equal.cong(+List<U32>,Bool,Gate.rows,Upper.codes(word),layout,codes))
  Equal.trans(Bool,Gate.rows(layout),old,Rows.upper_gate(stats),Equal.sym(Bool,old,Gate.rows(layout),mask),
    Equal.trans(Bool,old,checks,Rows.upper_gate(stats),same_row_test(folded),
      RowsProof.and_cong(U32.is_zero(common),U32.is_eq(occupied,255),U32.is_zero(Masks.native_read(True{},stats)),
        U32.is_eq(Masks.native_read(False{},stats),255),
        Equal.cong(U32,Bool,U32.is_zero,common,Masks.native_read(True{},stats),Terminal.observe_exact(True{},others,upper,word,codes)),
        Equal.cong(U32,Bool,bits => U32.is_eq(bits,255),occupied,Masks.native_read(False{},stats),Terminal.observe_exact(False{},others,upper,word,codes)))))

def Laws.codec_roof_bin_rows_catalog_exact(others,upper):
  +layout = Grid.native_columns(1n+others,8n,upper)
  +catalog = Rows.upper_gate(Catalog.measure(layout))
  +physical = Rows.columns(1n+others,8n,upper)
  +same = word_gate(others,upper,code_word(layout),codes_exact(layout))
  (same,Equal.trans(Bool,Gate.rows(layout),catalog,physical,same,Rows.codec_roof_eight_row_mask_gate(others,upper)))
