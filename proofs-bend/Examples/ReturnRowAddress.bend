import Base
import ../Tetris/ReturnCursor.bend as Cursor
import ./ReturnDag.bend as Fixture

law oldest_cursor:
  {Cursor.at(2n, Fixture.two_pieces()) == Cursor.find(Fixture.two_pieces(), 1n) : Maybe<&2, Cursor.Cursor>}

law newest_cursor:
  {Cursor.at(0n, Fixture.two_pieces()) == Cursor.find(Fixture.two_pieces(), 3n) : Maybe<&2, Cursor.Cursor>}

law past_end:
  {Cursor.at(3n, Fixture.two_pieces()) == None{} : Maybe<&2, Cursor.Cursor>}

law third_file_slot:
  {Cursor.byte_offset(2n) == 208n : Nat}

def oldest_cursor():
  {==}

def newest_cursor():
  {==}

def past_end():
  {==}

def third_file_slot():
  {==}
