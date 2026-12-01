import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofMergeLaws.bend as Geometry
import ./CodecRoofRelaxedPopulation.bend as PopulationProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

def count(+query: Relaxed.Query,+stages: +List<Upper.Stage>,+options: +List<Upper.Byte>,+cursor: Upper.Cursor,+reversed: +List<U32>) -> Nat:
  Relaxed.mass(Relaxed.enumerate(stages,options,cursor,reversed,query,[]))

def contribution(denied: Bool,value: Nat) -> Nat:
  Bool.pick(Nat,denied,0n,value)

def append_value(+value: Nat,+rest: Nat,same: {Nat.add(value,0n) == value : Nat}) ->
  {Nat.add(value,rest) == Nat.add(Nat.add(value,0n),rest) : Nat}:
  %same : {Nat.add(_,rest) == Nat.add(Nat.add(value,0n),rest) : Nat}
  {==}

def record_step(allowed: Bool,layout: +List<U32>,+value: Nat,+rest: +List<Row.Entry>) ->
  {Relaxed.mass(Relaxed.record(allowed,layout,value,rest)) ==
    Nat.add(Relaxed.mass(Relaxed.record(allowed,layout,value,[])),Relaxed.mass(rest)) : Nat}:
  match allowed layout:
    case False{} _: {==}
    case True{} Nil{}: {==}
    case True{} Con{_,_}: append_value(value,Relaxed.mass(rest),A.add_zero(value))

def visit_count(denied: Bool,+part: Nat,+rest: +List<Row.Entry>,-descend: +List<Row.Entry> -> +List<Row.Entry>,
  checked: {Relaxed.mass(descend(rest)) == Nat.add(part,Relaxed.mass(rest)) : Nat}) ->
  {Relaxed.mass(Relaxed.visit(denied,rest,descend)) == Nat.add(contribution(denied,part),Relaxed.mass(rest)) : Nat}:
  match denied:
    case True{}: {==}
    case False{}: checked

def summed(+query: Relaxed.Query,+stages: +List<Upper.Stage>,options: +List<Upper.Byte>,+cursor: Upper.Cursor,+reversed: +List<U32>,
  +rest: +List<Row.Entry>) ->
  {Relaxed.mass(Relaxed.enumerate(stages,options,cursor,reversed,query,rest)) ==
    Nat.add(count(query,stages,options,cursor,reversed),Relaxed.mass(rest)) : Nat}:
  match stages options:
    case Nil{} _: record_step(Geometry.roof_only(cursor,Relaxed.border(query)),List.reverse(&2,U32,reversed),Relaxed.weight(query,cursor),rest)
    case Con{Upper.Stage{_,_},_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+later}:
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      +next = Upper.join(cursor,byte)
      +source : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +path : +List<U32> = Con{bits,reversed}
      +children = Upper.head_options(tail)
      +blocked = Relaxed.blocked(query,cursor,byte,shapes)
      +part = count(query,tail,children,next,path)
      +chosen = contribution(blocked,part)
      +siblings = Relaxed.enumerate(source,later,cursor,reversed,query,rest)
      +empty = Relaxed.enumerate(source,later,cursor,reversed,query,[])
      +more = Relaxed.mass(empty)
      +suffix = Relaxed.mass(rest)
      -walk : +List<Row.Entry> -> +List<Row.Entry> = kept => Relaxed.enumerate(tail,children,next,path,query,kept)
      Equal.trans(Nat,Relaxed.mass(Relaxed.enumerate(source,options,cursor,reversed,query,rest)),Nat.add(chosen,Relaxed.mass(siblings)),
        Nat.add(count(query,source,options,cursor,reversed),suffix),
        visit_count(blocked,part,siblings,walk,summed(query,tail,children,next,path,siblings)),
        Equal.trans(Nat,Nat.add(chosen,Relaxed.mass(siblings)),Nat.add(chosen,Nat.add(more,suffix)),Nat.add(count(query,source,options,cursor,reversed),suffix),
          Equal.cong(Nat,Nat,n => Nat.add(chosen,n),Relaxed.mass(siblings),Nat.add(more,suffix),summed(query,source,later,cursor,reversed,rest)),
          Equal.trans(Nat,Nat.add(chosen,Nat.add(more,suffix)),Nat.add(Nat.add(chosen,more),suffix),Nat.add(count(query,source,options,cursor,reversed),suffix),
            Equal.sym(Nat,Nat.add(Nat.add(chosen,more),suffix),Nat.add(chosen,Nat.add(more,suffix)),A.add_assoc(chosen,more,suffix)),
            Equal.cong(Nat,Nat,n => Nat.add(n,suffix),Nat.add(chosen,more),count(query,source,options,cursor,reversed),
              Equal.sym(Nat,count(query,source,options,cursor,reversed),Nat.add(chosen,more),
                visit_count(blocked,part,empty,kept => Relaxed.enumerate(tail,children,next,path,query,kept),summed(query,tail,children,next,path,empty)))))))

def expanded(+query: Relaxed.Query,+all: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,
  +bits: U32,+holes: Nat,+cells: Nat,+later: +List<Upper.Byte>,+cursor: Upper.Cursor,+reversed: +List<U32>) ->
  {count(query,Con{Upper.Stage{all,shapes},tail},Con{Upper.Byte{bits,holes,cells},later},cursor,reversed) ==
    Nat.add(contribution(Relaxed.blocked(query,cursor,Upper.Byte{bits,holes,cells},shapes),
      count(query,tail,Upper.head_options(tail),Upper.join(cursor,Upper.Byte{bits,holes,cells}),Con{bits,reversed})),
      count(query,Con{Upper.Stage{all,shapes},tail},later,cursor,reversed)) : Nat}:
  +source : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
  +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
  +rest = Relaxed.enumerate(source,later,cursor,reversed,query,[])
  +children = Upper.head_options(tail)
  +next = Upper.join(cursor,byte)
  +path : +List<U32> = Con{bits,reversed}
  visit_count(Relaxed.blocked(query,cursor,byte,shapes),count(query,tail,children,next,path),rest,
    kept => Relaxed.enumerate(tail,children,next,path,query,kept),summed(query,tail,children,next,path,rest))
