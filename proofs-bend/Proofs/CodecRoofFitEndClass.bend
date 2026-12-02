import Base
import ../Tetris/CodecRoofFit.bend as Fit
import ../Tetris/Game.bend as Game
import ./CodecRoofClass.bend as ClassProof
import ./CodecRoofClassLaws.bend as Geometry
import ./CodecRoofFitEndClassLaws.bend as Laws
import ./CodecRoofFitProfile.bend as Profile

def same_column(+c: U32) -> Geometry.Column(c,c):
  ({==},raw => shift => member => bound => {==})

def match_ending(+width: Nat,+left: Game.Window4,+right: Game.Window4,match_columns: Geometry.WindowMatch(left,right)) ->
  Geometry.WindowMatch(Fit.end_window(width,left),Fit.end_window(width,right)):
  match width left right:
    case 1n Game.Window4{_,_,_,_} Game.Window4{_,_,_,_}:
      (_,_,_,fourth) = match_columns
      (fourth,same_column(0),same_column(0),same_column(0))
    case 2n Game.Window4{_,_,_,_} Game.Window4{_,_,_,_}:
      (_,_,third,fourth) = match_columns
      (third,fourth,same_column(0),same_column(0))
    case 3n Game.Window4{_,_,_,_} Game.Window4{_,_,_,_}:
      (_,second,third,fourth) = match_columns
      (second,third,fourth,same_column(0))
    case 0n Game.Window4{_,_,_,_} Game.Window4{_,_,_,_}: match_columns
    case 4n++k Game.Window4{_,_,_,_} Game.Window4{_,_,_,_}: match_columns

def ending_guarded(+left: Game.Window4,+right: Game.Window4,+shape: Game.Shape,lanes: ClassProof.ShapeLanes(shape),
  columns: Geometry.WindowMatch(left,right)) ->
  {Fit.ending(left,shape) == Fit.ending(right,shape) : Bool}:
  Game.Shape{_,_,_,_,width} = shape
  +l = Fit.end_window(width,left)
  +r = Fit.end_window(width,right)
  Profile.class_fit(l,r,shape,lanes,ClassProof.lead_height(l,r,match_ending(width,left,right,columns)))

def Laws.codec_roof_fit_ending_guarded(left,right,piece,rotation,columns):
  ending_guarded(left,right,Game.shape(piece,rotation),ClassProof.canonical(piece,rotation),columns)
