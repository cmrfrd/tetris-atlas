import Base
import ../Tetris/ReturnCursor.bend as Cursor
import ../Tetris/ReturnRowAddress.bend as Row
import ./ReturnDag.bend as Fixture

law oldest_cursor:
  {Row.at(2n, Fixture.two_pieces()) == Cursor.find(Fixture.two_pieces(), 1n) : Maybe<&2, Cursor.Cursor>}

law newest_cursor:
  {Row.at(0n, Fixture.two_pieces()) == Cursor.find(Fixture.two_pieces(), 3n) : Maybe<&2, Cursor.Cursor>}

law past_end:
  {Row.at(3n, Fixture.two_pieces()) == None{} : Maybe<&2, Cursor.Cursor>}

law third_file_slot:
  {Row.byte_offset(2n) == 208n : Nat}

def oldest_cursor():
  {==}

def newest_cursor():
  {==}

def past_end():
  {==}

def third_file_slot():
  {==}
