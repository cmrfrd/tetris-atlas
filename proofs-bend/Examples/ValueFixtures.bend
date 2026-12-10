# Small fixed cases used by the numerical reference, with values chosen for the test.
import Base
import ../Tetris/Game.bend as Game
import ../Training/Train.bend as Train

def samples() -> +List<Train.Sample>:
  [Train.Sample{Game.Turn{Game.empty(),126,Game.O{}},0.25},
   Train.Sample{Game.Turn{Game.Board{3,3,0,0,0,0,0,0,0,0},124,Game.I{}},0.5},
   Train.Sample{Game.Turn{Game.Board{1,0,4,0,16,0,64,0,256,524288},0,Game.J{}},0.75}]
