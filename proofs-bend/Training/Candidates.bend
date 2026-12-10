# A score threshold proposes the support. The exact policy checker owns the verdict.
import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Value.bend as Value
import ./Model.bend as Model

def keep(accepted: Bool, turn: Game.Turn, tail: Value.Keys()) -> Value.Keys():
  match accepted:
    case False{}: tail
    case True{}: Con{turn,tail}

def select_result(+threshold: F32, turn: Game.Turn, forward: Model.Forward,
  select_tail: Model.Model -> Array<F32> -> Value.Keys()) -> Value.Keys():
  Model.Forward{model,scratch,logit,active} = forward
  keep(F32.is_ge(Model.sigmoid(logit),threshold),turn,select_tail(model,scratch))

def select(+threshold: F32, turns: +List<Game.Turn>, model: Model.Model, scratch: Array<F32>) -> Value.Keys():
  match turns:
    case Nil{}: []
    case Con{+turn,rest}:
      select_result(threshold,turn,Model.forward(model,turn,scratch),
        weights => buffer => select(threshold,rest,weights,buffer))

def propose(threshold: F32, turns: +List<Game.Turn>, model: Model.Model) -> Value.Keys():
  select(threshold,turns,model,Model.scratch())

def verified(+keys: Value.Keys()) -> Bool:
  Bool.and(Value.keys_closed(keys,keys),Value.keys_entry(keys))
