import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A

def live(schedule: +List<Upper.Stage>) -> Bool:
  match schedule:
    case Nil{}: True{}
    case Con{Upper.Stage{choices,_},tail}: Bool.and(Upper.nonempty(choices),live(tail))

def available(schedule: +List<Upper.Stage>,choices: +List<Upper.Byte>) -> Bool:
  match schedule:
    case Nil{}: True{}
    case Con{_,tail}: Bool.and(Upper.nonempty(choices),live(tail))

def from_head(schedule: +List<Upper.Stage>,absent: {live(schedule) == False{} : Bool}) ->
  {available(schedule,Upper.head_options(schedule)) == False{} : Bool}:
  match schedule:
    case Nil{}: absent
    case Con{Upper.Stage{_,_},_}: absent

def any_head(choices: +List<Upper.Byte>,+tail_live: Bool,absent: {tail_live == False{} : Bool}) ->
  {Bool.and(Upper.nonempty(choices),tail_live) == False{} : Bool}:
  match choices:
    case Nil{}: {==}
    case Con{_,_}: absent

def stage_guard(+choices: +List<Upper.Byte>,+stages: +List<Upper.Stage>,+columns: +List<+List<Upper.Byte>>,
  same: {live(stages) == List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns) : Bool}) ->
  {Bool.and(Upper.nonempty(choices),live(stages)) ==
    List.all(&2,+List<Upper.Byte>,Upper.nonempty,Con{choices,columns}) : Bool}:
  match choices:
    case Nil{}: {==}
    case Con{_,_}: same

def keep_options(columns: +List<+List<Upper.Byte>>,plans: +List<+List<Game.Shape>>,
  fits: {Nat.is_le(List.length(&2,+List<Upper.Byte>,columns),List.length(&2,+List<Game.Shape>,plans)) == True{} : Bool}) ->
  {live(Upper.stages(columns,plans)) == List.all(&2,+List<Upper.Byte>,Upper.nonempty,columns) : Bool}:
  match columns plans:
    case Nil{} _: {==}
    case Con{+choices,+tail} Nil{}:
      Empty.absurd({True{} == List.all(&2,+List<Upper.Byte>,Upper.nonempty,Con{choices,tail}) : Bool},A.false_true(fits))
    case Con{+choices,+tail} Con{_,+more}:
      stage_guard(choices,Upper.stages(tail,more),tail,keep_options(tail,more,fits))
