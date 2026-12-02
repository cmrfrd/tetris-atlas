import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./CodecRoofRelaxedFold.bend as Fold
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

# 435. Additivity over one roof column

def current(+query: Relaxed.Query,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,
  +options: +List<Upper.Byte>,+cursor: Upper.Cursor,+path: +List<U32>) -> Nat:
  Fold.count(query,Con{Upper.Stage{options,shapes},tail},options,cursor,path)

# Guarantees: partitioning the choices of the current column adds exactly, including all later shapes and lower completion weights.
# Why it matters: one upper-byte interval can replace several disjoint prefix scans without changing their total.
law codec_roof_range_choices_add:
  for +query: Relaxed.Query
  for +shapes: +List<Game.Shape>
  for +tail: +List<Upper.Stage>
  for +first: +List<Upper.Byte>
  for +second: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +path: +List<U32>
  {current(query,shapes,tail,List.append(&2,Upper.Byte,first,second),cursor,path) ==
    Nat.add(current(query,shapes,tail,first,cursor,path),current(query,shapes,tail,second,cursor,path)) : Nat}

def with_stage(prior: +List<Upper.Stage>,stage: Upper.Stage,tail: +List<Upper.Stage>) -> +List<Upper.Stage>:
  List.append(&2,Upper.Stage,prior,Con{stage,tail})

def head(prior: +List<Upper.Stage>,active: +List<Upper.Byte>,selected: +List<Upper.Byte>) -> +List<Upper.Byte>:
  match prior:
    case Nil{}: selected
    case Con{_,_}: active

def visit(+query: Relaxed.Query,+prior: +List<Upper.Stage>,+active: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,+selected: +List<Upper.Byte>,+cursor: Upper.Cursor,+path: +List<U32>) -> Nat:
  Fold.count(query,with_stage(prior,Upper.Stage{selected,shapes},tail),head(prior,active,selected),cursor,path)

# Guarantees: splitting any selected column's option list adds its two weighted counts, even after arbitrary earlier columns.
# Why it matters: upper intervals partition the weighted words at exactly the column that contributes to the dense rank.
law codec_roof_range_stage_add:
  for +query: Relaxed.Query
  for +prior: +List<Upper.Stage>
  for +active: +List<Upper.Byte>
  for +shapes: +List<Game.Shape>
  for +tail: +List<Upper.Stage>
  for +first: +List<Upper.Byte>
  for +second: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +path: +List<U32>
  {visit(query,prior,active,shapes,tail,List.append(&2,Upper.Byte,first,second),cursor,path) ==
    Nat.add(visit(query,prior,active,shapes,tail,first,cursor,path),visit(query,prior,active,shapes,tail,second,cursor,path)) : Nat}

def at_least(+limit: Nat,options: +List<Upper.Byte>) -> +List<Upper.Byte>:
  match options:
    case Nil{}: []
    case Con{+head,rest}: List.filter.put(Upper.Byte,head,at_least(limit,rest),Bool.not(Range.accepts(limit,head)))

type Context is Data:
  Context{query: Relaxed.Query,prior: +List<Upper.Stage>,active: +List<Upper.Byte>,
    shapes: +List<Game.Shape>,tail: +List<Upper.Stage>,cursor: Upper.Cursor,path: +List<U32>}

def mass(context: Context,options: +List<Upper.Byte>) -> Nat:
  Context{query,prior,active,shapes,tail,cursor,path} = context
  visit(query,prior,active,shapes,tail,options,cursor,path)

# Guarantees: the strict range and its exact complement partition weighted mass at any selected column.
# Why it matters: a range scan has the same branch weights as the union of the corresponding disjoint byte choices.
law codec_roof_range_weight_partition:
  for +context: Context
  for +limit: Nat
  for +options: +List<Upper.Byte>
  {mass(context,options) == Nat.add(mass(context,Range.below(limit,options)),mass(context,at_least(limit,options))) : Nat}
