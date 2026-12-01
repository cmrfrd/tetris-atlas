import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecPacked.bend as Packed
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecQuery.bend as Query
import ./CodecRoofRawCount.bend as RawProof
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofUpperWordsLaws.bend as Laws

def append_length(+a: +List<Laws.Layout()>,+b: +List<Laws.Layout()>) ->
  {List.length(&2,Laws.Layout(),List.append(&2,Laws.Layout(),a,b)) ==
    Nat.add(List.length(&2,Laws.Layout(),a),List.length(&2,Laws.Layout(),b)) : Nat}:
  match a:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Laws.Layout(),List.append(&2,Laws.Layout(),rest,b)),
        Nat.add(List.length(&2,Laws.Layout(),rest),List.length(&2,Laws.Layout(),b)),append_length(rest,b))

def finish_length(pass: Bool,physical: Laws.Layout()) ->
  {List.length(&2,Laws.Layout(),Laws.finish(pass,physical)) == Bool.pick(Nat,pass,1n,0n) : Nat}:
  match pass:
    case False{}: {==}
    case True{}: {==}

def leaf_length(+query: Raw.Query,+cursor: Upper.Cursor,physical: Laws.Layout()) ->
  {List.length(&2,Laws.Layout(),Laws.finish(Laws.accepts(query,cursor),physical)) == Raw.leaf(query,cursor) : Nat}:
  match query:
    case Raw.Query{+depth,+read,+cap,+border}:
      finish_length(Laws.accepts(Raw.Query{depth,read,cap,border},cursor),physical)

def open_length(blocked: Bool,-layouts: Unit -> +List<Laws.Layout()>,-counts: Unit -> Nat,
  proves: Unit -> {List.length(&2,Laws.Layout(),layouts(Unit{})) == counts(Unit{}) : Nat}) ->
  {List.length(&2,Laws.Layout(),Laws.open_branch(blocked,layouts)) == Raw.branch(blocked,counts) : Nat}:
  match blocked:
    case True{}: {==}
    case False{}: proves(Unit{})

def Laws.codec_roof_upper_enumeration_length(schedule,options,cursor,query,physical):
  match schedule options:
    case Nil{} _: leaf_length(query,cursor,physical)
    case Con{_,_} Nil{}: {==}
    case Con{Upper.Stage{+all,+shapes},+tail} Con{+head,+rest}:
      +blocked = Frontier.possible(Upper.window(cursor,head),shapes)
      +current = Upper.join(cursor,head)
      +child = Laws.append_column(head,physical)
      +steps = Upper.head_options(tail)
      +same : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +a = Laws.open_branch(blocked,_ => Laws.enumerate(tail,steps,current,query,child))
      +b = Laws.enumerate(same,rest,cursor,query,physical)
      +len_a = List.length(&2,Laws.Layout(),a)
      +len_b = List.length(&2,Laws.Layout(),b)
      +p = Raw.branch(blocked,_ => Raw.recurrence(tail,steps,current,query))
      +q = Raw.recurrence(same,rest,cursor,query)
      Equal.trans(Nat,List.length(&2,Laws.Layout(),List.append(&2,Laws.Layout(),a,b)),Nat.add(len_a,len_b),Nat.add(p,q),
        append_length(a,b),Query.sum_exact(len_a,len_b,p,q,
          open_length(blocked,_ => Laws.enumerate(tail,steps,current,query,child),_ => Raw.recurrence(tail,steps,current,query),
            _ => Laws.codec_roof_upper_enumeration_length(tail,steps,current,query,child)),
          Laws.codec_roof_upper_enumeration_length(same,rest,cursor,query,physical)))

def histogram(+query: Raw.Query,+from: Nat,+to: Nat,-table: Array<Nat>,same: {from == to : Nat},
  proof: Raw.Ready(query,from,table)) -> Raw.Ready(query,to,table):
  %same : Raw.Ready(query,_,table)
  proof

def Laws.codec_roof_upper_histogram_word_list(schedule,query,scope):
  +initial = Upper.initial()
  +options = Upper.head_options(schedule)
  +rec = Raw.recurrence(schedule,options,initial,query)
  +layouts = Laws.enumerate(schedule,options,initial,query,[])
  +n = List.length(&2,Laws.Layout(),layouts)
  -table = Raw.run(query,schedule,options,initial,Array.new(Nat,Raw.depth(query),0n))
  histogram(query,rec,n,table,Equal.sym(Nat,n,rec,Laws.codec_roof_upper_enumeration_length(schedule,options,initial,query,[])),
    Raw.codec_roof_raw_histogram_exact(schedule,query,scope))

def Laws.codec_roof_prefix_upper_histogram_word_list(prefix,cap,read,plan,scope):
  match plan:
    case Frontier.Plan{+layers,border}:
      Laws.codec_roof_upper_histogram_word_list(Upper.stages(Upper.columns(Upper.masks(10n,prefix)),layers),
        Raw.Query{Packed.slot_depth(Upper.spectrum_slots(cap)),read,cap,border},scope)
