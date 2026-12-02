import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecDifference.bend as Difference
import ./CodecRoofRangeAddLaws.bend as Laws
import ./CodecRoofRelaxedFold.bend as Fold
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed

def fixed_meta(+query: Relaxed.Query,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,
  +before: +List<Upper.Byte>,+after: +List<Upper.Byte>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,+path: +List<U32>) ->
  {Fold.count(query,Con{Upper.Stage{before,shapes},tail},options,cursor,path) ==
    Fold.count(query,Con{Upper.Stage{after,shapes},tail},options,cursor,path) : Nat}:
  match options:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      +weight = Fold.contribution(Relaxed.blocked(query,cursor,byte,shapes),
        Fold.count(query,tail,Upper.head_options(tail),Upper.join(cursor,byte),Con{bits,path}))
      +same = fixed_meta(query,shapes,tail,before,after,rest,cursor,path)
      %Equal.sym(Nat,Fold.count(query,Con{Upper.Stage{before,shapes},tail},options,cursor,path),
        Nat.add(weight,Fold.count(query,Con{Upper.Stage{before,shapes},tail},rest,cursor,path)),
        Fold.expanded(query,before,shapes,tail,bits,holes,cells,rest,cursor,path)) :
        {_ == Fold.count(query,Con{Upper.Stage{after,shapes},tail},options,cursor,path) : Nat}
      %Equal.sym(Nat,Fold.count(query,Con{Upper.Stage{after,shapes},tail},options,cursor,path),
        Nat.add(weight,Fold.count(query,Con{Upper.Stage{after,shapes},tail},rest,cursor,path)),
        Fold.expanded(query,after,shapes,tail,bits,holes,cells,rest,cursor,path)) :
        {Nat.add(weight,Fold.count(query,Con{Upper.Stage{before,shapes},tail},rest,cursor,path)) == _ : Nat}
      Equal.cong(Nat,Nat,Nat.add(weight),Fold.count(query,Con{Upper.Stage{before,shapes},tail},rest,cursor,path),
        Fold.count(query,Con{Upper.Stage{after,shapes},tail},rest,cursor,path),same)

def expand_current(+query: Relaxed.Query,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,
  +bits: U32,+holes: Nat,+cells: Nat,+rest: +List<Upper.Byte>,+cursor: Upper.Cursor,+path: +List<U32>) ->
  {Laws.current(query,shapes,tail,Con{Upper.Byte{bits,holes,cells},rest},cursor,path) ==
    Nat.add(Fold.contribution(Relaxed.blocked(query,cursor,Upper.Byte{bits,holes,cells},shapes),
      Fold.count(query,tail,Upper.head_options(tail),Upper.join(cursor,Upper.Byte{bits,holes,cells}),Con{bits,path})),
      Laws.current(query,shapes,tail,rest,cursor,path)) : Nat}:
  +head : Upper.Byte = Upper.Byte{bits,holes,cells}
  +all : +List<Upper.Byte> = Con{head,rest}
  +score = Fold.contribution(Relaxed.blocked(query,cursor,head,shapes),
    Fold.count(query,tail,Upper.head_options(tail),Upper.join(cursor,head),Con{bits,path}))
  Equal.trans(Nat,Laws.current(query,shapes,tail,all,cursor,path),
    Nat.add(score,Fold.count(query,Con{Upper.Stage{all,shapes},tail},rest,cursor,path)),
    Nat.add(score,Laws.current(query,shapes,tail,rest,cursor,path)),
    Fold.expanded(query,all,shapes,tail,bits,holes,cells,rest,cursor,path),
    Equal.cong(Nat,Nat,Nat.add(score),Fold.count(query,Con{Upper.Stage{all,shapes},tail},rest,cursor,path),
      Laws.current(query,shapes,tail,rest,cursor,path),fixed_meta(query,shapes,tail,all,rest,rest,cursor,path)))

def Laws.codec_roof_range_choices_add(query,shapes,tail,first,second,cursor,path):
  match first:
    case Nil{}: {==}
    case Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +score = Fold.contribution(Relaxed.blocked(query,cursor,head,shapes),
        Fold.count(query,tail,Upper.head_options(tail),Upper.join(cursor,head),Con{bits,path}))
      +after = List.append(&2,Upper.Byte,rest,second)
      +whole = Laws.current(query,shapes,tail,Con{head,after},cursor,path)
      +left = Laws.current(query,shapes,tail,Con{head,rest},cursor,path)
      +right = Laws.current(query,shapes,tail,second,cursor,path)
      +remaining = Laws.current(query,shapes,tail,rest,cursor,path)
      +combined = Laws.current(query,shapes,tail,after,cursor,path)
      %Equal.sym(Nat,whole,Nat.add(score,combined),expand_current(query,shapes,tail,bits,holes,cells,after,cursor,path)) :
        {_ == Nat.add(left,right) : Nat}
      %Equal.sym(Nat,left,Nat.add(score,remaining),expand_current(query,shapes,tail,bits,holes,cells,rest,cursor,path)) :
        {Nat.add(score,combined) == Nat.add(_,right) : Nat}
      Equal.trans(Nat,Nat.add(score,combined),Nat.add(score,Nat.add(remaining,right)),Nat.add(Nat.add(score,remaining),right),
        Equal.cong(Nat,Nat,Nat.add(score),combined,Nat.add(remaining,right),Laws.codec_roof_range_choices_add(query,shapes,tail,rest,second,cursor,path)),
        Equal.sym(Nat,Nat.add(Nat.add(score,remaining),right),Nat.add(score,Nat.add(remaining,right)),A.add_assoc(score,remaining,right)))

def head_at(prior: +List<Upper.Stage>,+options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>) ->
  {Upper.head_options(Laws.with_stage(prior,Upper.Stage{options,shapes},tail)) ==
    Laws.head(prior,Upper.head_options(prior),options) : +List<Upper.Byte>}:
  match prior:
    case Nil{}: {==}
    case Con{Upper.Stage{_,_},_}: {==}

def expand_stage(+query: Relaxed.Query,+all: +List<Upper.Byte>,+earlier: +List<Game.Shape>,+prior: +List<Upper.Stage>,
  +bits: U32,+holes: Nat,+cells: Nat,+rest: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,
  +selected: +List<Upper.Byte>,+cursor: Upper.Cursor,+path: +List<U32>) ->
  {Laws.visit(query,Con{Upper.Stage{all,earlier},prior},Con{Upper.Byte{bits,holes,cells},rest},shapes,tail,selected,cursor,path) ==
    Nat.add(Fold.contribution(Relaxed.blocked(query,cursor,Upper.Byte{bits,holes,cells},earlier),
      Laws.visit(query,prior,Upper.head_options(prior),shapes,tail,selected,Upper.join(cursor,Upper.Byte{bits,holes,cells}),Con{bits,path})),
      Laws.visit(query,Con{Upper.Stage{all,earlier},prior},rest,shapes,tail,selected,cursor,path)) : Nat}:
  +remaining = Laws.with_stage(prior,Upper.Stage{selected,shapes},tail)
  +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
  +next = Upper.join(cursor,byte)
  +prefix : +List<U32> = Con{bits,path}
  +blocked = Relaxed.blocked(query,cursor,byte,earlier)
  +siblings = Laws.visit(query,Con{Upper.Stage{all,earlier},prior},rest,shapes,tail,selected,cursor,path)
  %head_at(prior,selected,shapes,tail) :
    {Laws.visit(query,Con{Upper.Stage{all,earlier},prior},Con{byte,rest},shapes,tail,selected,cursor,path) ==
      Nat.add(Fold.contribution(blocked,Fold.count(query,remaining,_,next,prefix)),siblings) : Nat}
  Fold.expanded(query,all,earlier,remaining,bits,holes,cells,rest,cursor,path)

def reorder(blocked: Bool,+first: Nat,+second: Nat,+left: Nat,+right: Nat) ->
  {Nat.add(Fold.contribution(blocked,Nat.add(first,second)),Nat.add(left,right)) ==
    Nat.add(Nat.add(Fold.contribution(blocked,first),left),Nat.add(Fold.contribution(blocked,second),right)) : Nat}:
  match blocked:
    case False{}: Difference.regroup(first,second,left,right)
    case True{}: {==}

def joined(+blocked: Bool,+branch: Nat,+sibling: Nat,+first: Nat,+second: Nat,+left: Nat,+right: Nat,
  children: {branch == Nat.add(first,second) : Nat},siblings: {sibling == Nat.add(left,right) : Nat}) ->
  {Nat.add(Fold.contribution(blocked,branch),sibling) ==
    Nat.add(Nat.add(Fold.contribution(blocked,first),left),Nat.add(Fold.contribution(blocked,second),right)) : Nat}:
  %Equal.sym(Nat,branch,Nat.add(first,second),children) :
    {Nat.add(Fold.contribution(blocked,_),sibling) ==
      Nat.add(Nat.add(Fold.contribution(blocked,first),left),Nat.add(Fold.contribution(blocked,second),right)) : Nat}
  %Equal.sym(Nat,sibling,Nat.add(left,right),siblings) :
    {Nat.add(Fold.contribution(blocked,Nat.add(first,second)),_) ==
      Nat.add(Nat.add(Fold.contribution(blocked,first),left),Nat.add(Fold.contribution(blocked,second),right)) : Nat}
  reorder(blocked,first,second,left,right)

def Laws.codec_roof_range_stage_add(query,prior,active,shapes,tail,first,second,cursor,path):
  match prior active:
    case Nil{} _: Laws.codec_roof_range_choices_add(query,shapes,tail,first,second,cursor,path)
    case Con{Upper.Stage{_,_},_} Nil{}: {==}
    case Con{Upper.Stage{+all,+earlier},+prev} Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +stem : +List<Upper.Stage> = Con{Upper.Stage{all,earlier},prev}
      +branches : +List<Upper.Byte> = Con{head,rest}
      +combined = List.append(&2,Upper.Byte,first,second)
      +next = Upper.join(cursor,head)
      +prefix : +List<U32> = Con{bits,path}
      +blocked = Relaxed.blocked(query,cursor,head,earlier)
      +whole = Laws.visit(query,stem,branches,shapes,tail,combined,cursor,path)
      +left_run = Laws.visit(query,stem,branches,shapes,tail,first,cursor,path)
      +right_run = Laws.visit(query,stem,branches,shapes,tail,second,cursor,path)
      +branch = Laws.visit(query,prev,Upper.head_options(prev),shapes,tail,combined,next,prefix)
      +a = Laws.visit(query,prev,Upper.head_options(prev),shapes,tail,first,next,prefix)
      +b = Laws.visit(query,prev,Upper.head_options(prev),shapes,tail,second,next,prefix)
      +sibling = Laws.visit(query,stem,rest,shapes,tail,combined,cursor,path)
      +c = Laws.visit(query,stem,rest,shapes,tail,first,cursor,path)
      +d = Laws.visit(query,stem,rest,shapes,tail,second,cursor,path)
      +one = Nat.add(Fold.contribution(blocked,a),c)
      +two = Nat.add(Fold.contribution(blocked,b),d)
      +total = Nat.add(Fold.contribution(blocked,branch),sibling)
      %Equal.sym(Nat,whole,total,expand_stage(query,all,earlier,prev,bits,holes,cells,rest,shapes,tail,combined,cursor,path)) :
        {_ == Nat.add(left_run,right_run) : Nat}
      %Equal.sym(Nat,left_run,one,expand_stage(query,all,earlier,prev,bits,holes,cells,rest,shapes,tail,first,cursor,path)) :
        {total == Nat.add(_,right_run) : Nat}
      %Equal.sym(Nat,right_run,two,expand_stage(query,all,earlier,prev,bits,holes,cells,rest,shapes,tail,second,cursor,path)) :
        {total == Nat.add(one,_) : Nat}
      joined(blocked,branch,sibling,a,b,c,d,
        Laws.codec_roof_range_stage_add(query,prev,Upper.head_options(prev),shapes,tail,first,second,next,prefix),
        Laws.codec_roof_range_stage_add(query,stem,rest,shapes,tail,first,second,cursor,path))

def mass_cons(+context: Laws.Context,+head: Upper.Byte,+tail: +List<Upper.Byte>) ->
  {Laws.mass(context,Con{head,tail}) == Nat.add(Laws.mass(context,[head]),Laws.mass(context,tail)) : Nat}:
  Laws.Context{query,prior,active,shapes,suffix,cursor,path} = context
  Laws.codec_roof_range_stage_add(query,prior,active,shapes,suffix,[head],tail,cursor,path)

def contribution_zero(blocked: Bool) -> {Nat.add(Fold.contribution(blocked,0n),0n) == 0n : Nat}:
  match blocked:
    case False{}: {==}
    case True{}: {==}

def mass_empty(prior: +List<Upper.Stage>,active: +List<Upper.Byte>,+query: Relaxed.Query,+shapes: +List<Game.Shape>,
  +tail: +List<Upper.Stage>,+cursor: Upper.Cursor,+path: +List<U32>) ->
  {Laws.visit(query,prior,active,shapes,tail,[],cursor,path) == 0n : Nat}:
  match prior active:
    case Nil{} _: {==}
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{+all,+earlier},+before} Con{Upper.Byte{+bits,+holes,+cells},+rest}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +stem : +List<Upper.Stage> = Con{Upper.Stage{all,earlier},before}
      +next = Upper.join(cursor,head)
      +prefix : +List<U32> = Con{bits,path}
      +block = Relaxed.blocked(query,cursor,head,earlier)
      +branch = Laws.visit(query,before,Upper.head_options(before),shapes,tail,[],next,prefix)
      +siblings = Laws.visit(query,stem,rest,shapes,tail,[],cursor,path)
      %Equal.sym(Nat,Laws.visit(query,stem,Con{head,rest},shapes,tail,[],cursor,path),Nat.add(Fold.contribution(block,branch),siblings),
        expand_stage(query,all,earlier,before,bits,holes,cells,rest,shapes,tail,[],cursor,path)) : {_ == 0n : Nat}
      %Equal.sym(Nat,branch,0n,mass_empty(before,Upper.head_options(before),query,shapes,tail,next,prefix)) :
        {Nat.add(Fold.contribution(block,_),siblings) == 0n : Nat}
      %Equal.sym(Nat,siblings,0n,mass_empty(stem,rest,query,shapes,tail,cursor,path)) :
        {Nat.add(Fold.contribution(block,0n),_) == 0n : Nat}
      contribution_zero(block)

def empty_context(+context: Laws.Context) ->
  {Laws.mass(context,[]) == Nat.add(Laws.mass(context,[]),Laws.mass(context,[])) : Nat}:
  Laws.Context{query,prior,active,shapes,tail,cursor,path} = context
  +zero = Laws.visit(query,prior,active,shapes,tail,[],cursor,path)
  %Equal.sym(Nat,zero,0n,mass_empty(prior,active,query,shapes,tail,cursor,path)) : {_ == Nat.add(zero,zero) : Nat}
  %Equal.sym(Nat,zero,0n,mass_empty(prior,active,query,shapes,tail,cursor,path)) : {0n == Nat.add(_,zero) : Nat}
  Equal.sym(Nat,zero,0n,mass_empty(prior,active,query,shapes,tail,cursor,path))

def partition_cons(test: Bool,+context: Laws.Context,+head: Upper.Byte,+rest: +List<Upper.Byte>,
  +below: +List<Upper.Byte>,+above: +List<Upper.Byte>,
  split: {Laws.mass(context,rest) == Nat.add(Laws.mass(context,below),Laws.mass(context,above)) : Nat}) ->
  {Laws.mass(context,Con{head,rest}) ==
    Nat.add(Laws.mass(context,List.filter.put(Upper.Byte,head,below,test)),
      Laws.mass(context,List.filter.put(Upper.Byte,head,above,Bool.not(test)))) : Nat}:
  match test:
    case True{}:
      +one = Laws.mass(context,[head])
      +left = Laws.mass(context,below)
      +right = Laws.mass(context,above)
      %Equal.sym(Nat,Laws.mass(context,Con{head,rest}),Nat.add(one,Laws.mass(context,rest)),mass_cons(context,head,rest)) :
        {_ == Nat.add(Laws.mass(context,Con{head,below}),right) : Nat}
      %Equal.sym(Nat,Laws.mass(context,rest),Nat.add(left,right),split) :
        {Nat.add(one,_) == Nat.add(Laws.mass(context,Con{head,below}),right) : Nat}
      %Equal.sym(Nat,Laws.mass(context,Con{head,below}),Nat.add(one,left),mass_cons(context,head,below)) :
        {Nat.add(one,Nat.add(left,right)) == Nat.add(_,right) : Nat}
      Equal.sym(Nat,Nat.add(Nat.add(one,left),right),Nat.add(one,Nat.add(left,right)),A.add_assoc(one,left,right))
    case False{}:
      +one = Laws.mass(context,[head])
      +left = Laws.mass(context,below)
      +right = Laws.mass(context,above)
      %Equal.sym(Nat,Laws.mass(context,Con{head,rest}),Nat.add(one,Laws.mass(context,rest)),mass_cons(context,head,rest)) :
        {_ == Nat.add(left,Laws.mass(context,Con{head,above})) : Nat}
      %Equal.sym(Nat,Laws.mass(context,rest),Nat.add(left,right),split) :
        {Nat.add(one,_) == Nat.add(left,Laws.mass(context,Con{head,above})) : Nat}
      %Equal.sym(Nat,Laws.mass(context,Con{head,above}),Nat.add(one,right),mass_cons(context,head,above)) :
        {Nat.add(one,Nat.add(left,right)) == Nat.add(left,_) : Nat}
      A.add_swap(one,left,right)

def Laws.codec_roof_range_weight_partition(context,limit,options):
  match options:
    case Nil{}: empty_context(context)
    case Con{+head,+rest}:
      partition_cons(Range.accepts(limit,head),context,head,rest,Range.below(limit,rest),Laws.at_least(limit,rest),
        Laws.codec_roof_range_weight_partition(context,limit,rest))
