import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepTrace.bend as TraceProof
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Laws

def checked_include(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+word: Word(1n+n),+prior: +List<Word(1n+n)>,
  +result: Maybe<&2,History.Partial<n>>,+tail: +List<Trace.Trace<n>>,
  check: {Laws.replay(n,context,Con{word,prior},at) == result : Maybe<&2,History.Partial<n>>},
  sized: {List.length(&2,Word(1n+n),prior) == depth : Nat},rest: Laws.Verified(n,context,at,1n+depth,tail)) ->
  Laws.Verified(n,context,at,1n+depth,Trace.include(n,word,prior,result,tail)):
  match result:
    case None{}: rest
    case Some{_}:
      ((check,Equal.cong(Nat,Nat,k => 1n+k,List.length(&2,Word(1n+n),prior),depth,sized)),rest)

def check_choice(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+cap: Nat,+modulus_tail: Nat,
  +r: Free.Row,+cells: Word(n),+fill: Bool,+allowed: Bool,+prior: +List<Word(1n+n)>,+partial: History.Partial<n>,
  +tail: +List<Trace.Trace<n>>,
  ready: Laws.Valid(n,context,1n+at,depth,Trace.Trace{prior,partial}),
  channel: {Trace.row(context,at) == r : Free.Row},enable: {Laws.allowed(r,fill) == allowed : Bool},
  step: {Laws.place(n,context,r,cells,fill,Some{partial}) ==
    History.place(n,cap,modulus_tail,partial,cells,fill,r,Laws.allowed(r,fill)) : Maybe<&2,History.Partial<n>>},
  rest: Laws.Verified(n,context,at,1n+depth,tail)) ->
  Laws.Verified(n,context,at,1n+depth,Trace.include(n,WCon{fill,cells},prior,
    History.place(n,cap,modulus_tail,partial,cells,fill,r,allowed),tail)):
  (replayed,sized) = ready
  +word : Word(1n+n) = WCon{fill,cells}
  +row = Trace.row(context,at)
  +previous = Laws.replay(n,context,prior,1n+at)
  +replay = Laws.place(n,context,row,cells,fill,previous)
  +with_prior = Laws.place(n,context,row,cells,fill,Some{partial})
  +with_row = Laws.place(n,context,r,cells,fill,Some{partial})
  +with_gate = History.place(n,cap,modulus_tail,partial,cells,fill,r,Laws.allowed(r,fill))
  +result = History.place(n,cap,modulus_tail,partial,cells,fill,r,allowed)
  checked_include(n,context,at,depth,word,prior,result,tail,
    Equal.trans(Maybe<&2,History.Partial<n>>,replay,with_prior,result,
      Equal.cong(Maybe<&2,History.Partial<n>>,Maybe<&2,History.Partial<n>>,x => Laws.place(n,context,row,cells,fill,x),previous,Some{partial},replayed),
      Equal.trans(Maybe<&2,History.Partial<n>>,with_prior,with_row,result,
        Equal.cong(Free.Row,Maybe<&2,History.Partial<n>>,x => Laws.place(n,context,x,cells,fill,Some{partial}),row,r,channel),
        Equal.trans(Maybe<&2,History.Partial<n>>,with_row,with_gate,result,step,
          Equal.cong(Bool,Maybe<&2,History.Partial<n>>,x => History.place(n,cap,modulus_tail,partial,cells,fill,r,x),
            Laws.allowed(r,fill),allowed,enable)))),
    sized,rest)

def extensions(+n: Nat,context: Trace.Context,+r: Free.Row,prior: +List<Word(1n+n)>,
  partial: History.Partial<n>,words: +List<Words.Bits()>) -> +List<Trace.Trace<n>>:
  match context r:
    case Trace.Context{cap,modulus_tail,_,_,_,_} Free.Row{+zero,+one,_,_,_}:
      Trace.extend(n,cap,modulus_tail,r,zero,one,prior,partial,words)

def verify_extension(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+r: Free.Row,
  +prior: +List<Word(1n+n)>,+partial: History.Partial<n>,+words: +List<Words.Bits()>,
  +ready: Laws.Valid(n,context,1n+at,depth,Trace.Trace{prior,partial}),
  +channel: {Trace.row(context,at) == r : Free.Row}) ->
  Laws.Verified(n,context,at,1n+depth,extensions(n,context,r,prior,partial,words)):
  match context r words:
    case _ _ Nil{}: Unit{}
    case Trace.Context{+cap,+modulus_tail,_,_,_,_} Free.Row{+zero,+one,_,_,_} Con{head,+tail}:
      +cells = Words.read(n,head)
      +second = History.place(n,cap,modulus_tail,partial,cells,True{},r,one)
      +later = Trace.extend(n,cap,modulus_tail,r,zero,one,prior,partial,tail)
      check_choice(n,context,at,depth,cap,modulus_tail,r,cells,False{},zero,prior,partial,
        Trace.include(n,WCon{True{},cells},prior,second,later),ready,channel,{==},{==},
        check_choice(n,context,at,depth,cap,modulus_tail,r,cells,True{},one,prior,partial,later,
          ready,channel,{==},{==},verify_extension(n,context,at,depth,r,prior,partial,tail,ready,channel)))

def successors(+n: Nat,context: Trace.Context,r: Free.Row,head: Trace.Trace<n>) -> +List<Trace.Trace<n>>:
  Trace.Context{cap,modulus_tail,_,_,_,_} = context
  Trace.successors(n,cap,modulus_tail,r,head)

def successor_replay(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+r: Free.Row,+head: Trace.Trace<n>,
  ready: Laws.Valid(n,context,1n+at,depth,head),channel: {Trace.row(context,at) == r : Free.Row}) ->
  Laws.Verified(n,context,at,1n+depth,successors(n,context,r,head)):
  match context r head:
    case Trace.Context{_,_,_,_,_,_} Free.Row{_,_,_,_,_} Trace.Trace{prior,partial}:
      verify_extension(n,context,at,depth,r,prior,partial,Words.words(n),ready,channel)

def append_verified(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+a: +List<Trace.Trace<n>>,+b: +List<Trace.Trace<n>>,
  first: Laws.Verified(n,context,at,depth,a),rest: Laws.Verified(n,context,at,depth,b)) ->
  Laws.Verified(n,context,at,depth,List.append(&2,Trace.Trace<n>,a,b)):
  match a:
    case Nil{}: rest
    case Con{_,+tail}:
      (one,later) = first
      (one,append_verified(n,context,at,depth,tail,b,later,rest))

def next_replays(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+entries: +List<Trace.Trace<n>>,
  verified: Laws.Verified(n,context,1n+at,depth,entries)) ->
  Laws.Verified(n,context,at,1n+depth,Trace.advance_at(n,context,at,entries)):
  match context entries:
    case Trace.Context{_,_,_,_,_,_} Nil{}: Unit{}
    case Trace.Context{+cap,+modulus_tail,_,_,_,_} Con{+head,+tail}:
      (first,rest) = verified
      +row = Trace.row(context,at)
      append_verified(n,context,at,1n+depth,Trace.successors(n,cap,modulus_tail,row,head),Trace.advance_at(n,context,at,tail),
        successor_replay(n,context,at,depth,row,head,first,{==}),next_replays(n,context,at,depth,tail,rest))

def run_replay(+left: Nat,+n: Nat,+context: Trace.Context,+depth: Nat,+entries: +List<Trace.Trace<n>>,
  verified: Laws.Verified(n,context,left,depth,entries)) ->
  Laws.Verified(n,context,0n,Nat.add(depth,left),Trace.run(left,n,context,entries)):
  match left:
    case 0n:
      %Equal.sym(Nat,Nat.add(depth,0n),depth,A.add_zero(depth)) : Laws.Verified(n,context,0n,_,entries)
      verified
    case 1n++k:
      %Equal.sym(Nat,Nat.add(depth,1n+k),1n+Nat.add(depth,k),A.add_succ(depth,k)) :
        Laws.Verified(n,context,0n,_,Trace.run(k,n,context,Trace.advance_at(n,context,k,entries)))
      run_replay(k,n,context,1n+depth,Trace.advance_at(n,context,k,entries),next_replays(n,context,k,depth,entries,verified))

def Laws.codec_row_sweep_seeded_traces_replay(n,rows,context):
  run_replay(rows,n,context,0n,Trace.initial(n),(({==},{==}),Unit{}))
