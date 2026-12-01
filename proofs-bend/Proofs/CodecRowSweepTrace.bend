import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepAcceptance.bend as AcceptanceProof
import ./CodecRowSweepAcceptanceLaws.bend as Accept
import ./CodecRowSweepProjectionLaws.bend as Projection
import ./CodecRowSweepTraceLaws.bend as Laws

def strip_include(-n: Nat,+word: Word(1n+n),+prior: +List<Word(1n+n)>,+next: Maybe<&2,History.Partial<n>>,
  +tail: +List<Laws.Trace<n>>) ->
  {Laws.strip(n,Laws.include(n,word,prior,next,tail)) == History.push(n,next,Laws.strip(n,tail)) : +List<History.Partial<n>>}:
  match next:
    case None{}: {==}
    case Some{_}: {==}

def strip_extend(+n: Nat,+cap: Nat,+modulus_tail: Nat,+r: Free.Row,+zero: Bool,+one: Bool,
  +prior: +List<Word(1n+n)>,+partial: History.Partial<n>,+words: +List<Words.Bits()>) ->
  {Laws.strip(n,Laws.extend(n,cap,modulus_tail,r,zero,one,prior,partial,words)) ==
    History.extend(n,cap,modulus_tail,r,partial,zero,one,words) : +List<History.Partial<n>>}:
  match words:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +cells = Words.read(n,head)
      +empty : Word(1n+n) = WCon{False{},cells}
      +filled : Word(1n+n) = WCon{True{},cells}
      +a = History.place(n,cap,modulus_tail,partial,cells,False{},r,zero)
      +b = History.place(n,cap,modulus_tail,partial,cells,True{},r,one)
      +later = Laws.extend(n,cap,modulus_tail,r,zero,one,prior,partial,tail)
      +second = Laws.include(n,filled,prior,b,later)
      +first = Laws.include(n,empty,prior,a,second)
      +without = Laws.strip(n,later)
      +more = History.extend(n,cap,modulus_tail,r,partial,zero,one,tail)
      +staged = History.push(n,a,Laws.strip(n,second))
      +projected = History.push(n,a,History.push(n,b,without))
      Equal.trans(+List<History.Partial<n>>,Laws.strip(n,first),staged,History.push(n,a,History.push(n,b,more)),
        strip_include(n,empty,prior,a,second),
        Equal.trans(+List<History.Partial<n>>,staged,projected,History.push(n,a,History.push(n,b,more)),
          Equal.cong(+List<History.Partial<n>>,+List<History.Partial<n>>,xs => History.push(n,a,xs),
            Laws.strip(n,second),History.push(n,b,without),strip_include(n,filled,prior,b,later)),
          Equal.cong(+List<History.Partial<n>>,+List<History.Partial<n>>,xs => History.push(n,a,History.push(n,b,xs)),
            without,more,strip_extend(n,cap,modulus_tail,r,zero,one,prior,partial,tail))))

def strip_successors(+n: Nat,+cap: Nat,+modulus_tail: Nat,+r: Free.Row,+trace: Laws.Trace<n>) ->
  {Laws.strip(n,Laws.successors(n,cap,modulus_tail,r,trace)) ==
    History.successors(n,cap,modulus_tail,r,Laws.state(n,trace)) : +List<History.Partial<n>>}:
  match r trace:
    case Free.Row{+zero,+one,_,_,_} Laws.Trace{prior,partial}:
      strip_extend(n,cap,modulus_tail,r,zero,one,prior,partial,Words.words(n))

def strip_append(+n: Nat,+left: +List<Laws.Trace<n>>,+right: +List<Laws.Trace<n>>) ->
  {Laws.strip(n,List.append(&2,Laws.Trace<n>,left,right)) ==
    List.append(&2,History.Partial<n>,Laws.strip(n,left),Laws.strip(n,right)) : +List<History.Partial<n>>}:
  match left:
    case Nil{}: {==}
    case Con{head,+tail}:
      +partial = Laws.state(n,head)
      Equal.cong(+List<History.Partial<n>>,+List<History.Partial<n>>,xs => Con{partial,xs},
        Laws.strip(n,List.append(&2,Laws.Trace<n>,tail,right)),List.append(&2,History.Partial<n>,Laws.strip(n,tail),Laws.strip(n,right)),
        strip_append(n,tail,right))

def strip_advance(+n: Nat,+cap: Nat,+modulus_tail: Nat,+r: Free.Row,+traces: +List<Laws.Trace<n>>) ->
  {Laws.strip(n,Laws.advance(n,cap,modulus_tail,r,traces)) ==
    History.advance(n,cap,modulus_tail,r,Laws.strip(n,traces)) : +List<History.Partial<n>>}:
  match traces:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +first = Laws.successors(n,cap,modulus_tail,r,head)
      +later = Laws.advance(n,cap,modulus_tail,r,tail)
      +source = Laws.strip(n,first)
      +rest = Laws.strip(n,later)
      +a = History.successors(n,cap,modulus_tail,r,Laws.state(n,head))
      +b = History.advance(n,cap,modulus_tail,r,Laws.strip(n,tail))
      Equal.trans(+List<History.Partial<n>>,Laws.strip(n,List.append(&2,Laws.Trace<n>,first,later)),
        List.append(&2,History.Partial<n>,source,rest),List.append(&2,History.Partial<n>,a,b),strip_append(n,first,later),
        Equal.trans(+List<History.Partial<n>>,List.append(&2,History.Partial<n>,source,rest),
          List.append(&2,History.Partial<n>,a,rest),List.append(&2,History.Partial<n>,a,b),
          Equal.cong(+List<History.Partial<n>>,+List<History.Partial<n>>,xs => List.append(&2,History.Partial<n>,xs,rest),
            source,a,strip_successors(n,cap,modulus_tail,r,head)),
          Equal.cong(+List<History.Partial<n>>,+List<History.Partial<n>>,xs => List.append(&2,History.Partial<n>,a,xs),
            rest,b,strip_advance(n,cap,modulus_tail,r,tail))))

def zero(+n: Nat,context: Laws.Context,items: +List<History.Partial<n>>) -> {Laws.bare(0n,n,context,items) == items : +List<History.Partial<n>>}:
  match context:
    case Laws.Context{_,_,_,_,_,_}: {==}

def bare_step(+left: Nat,+n: Nat,+context: Laws.Context,+traces: +List<Laws.Trace<n>>) ->
  {Laws.bare(left,n,context,Laws.strip(n,Laws.advance_at(n,context,left,traces))) ==
    Laws.bare(1n+left,n,context,Laws.strip(n,traces)) : +List<History.Partial<n>>}:
  match context:
    case Laws.Context{+cap,+modulus_tail,_,_,_,_}:
      +r = Laws.row(context,left)
      Equal.cong(+List<History.Partial<n>>,+List<History.Partial<n>>,xs => Laws.bare(left,n,context,xs),
        Laws.strip(n,Laws.advance(n,cap,modulus_tail,r,traces)),History.advance(n,cap,modulus_tail,r,Laws.strip(n,traces)),
        strip_advance(n,cap,modulus_tail,r,traces))

def Laws.codec_row_sweep_trace_projection(left,n,context,traces):
  match left:
    case 0n:
      +bare = Laws.strip(n,traces)
      Equal.sym(+List<History.Partial<n>>,Laws.bare(0n,n,context,bare),bare,zero(n,context,bare))
    case 1n++k:
      +next = Laws.advance_at(n,context,k,traces)
      Equal.trans(+List<History.Partial<n>>,Laws.strip(n,Laws.run(k,n,context,next)),
        Laws.bare(k,n,context,Laws.strip(n,next)),Laws.bare(1n+k,n,context,Laws.strip(n,traces)),
        Laws.codec_row_sweep_trace_projection(k,n,context,next),bare_step(k,n,context,traces))

def accepted_strip(+n: Nat,+need: Nat,+traces: +List<Laws.Trace<n>>) ->
  {Accept.accepted(n,need,Laws.strip(n,traces)) == Laws.accepted(n,need,traces) : Nat}:
  match traces:
    case Nil{}: {==}
    case Con{Laws.Trace{_,partial},+tail}:
      +value = Free.flag(Nat.is_eq(Accept.residue(n,partial),need))
      Equal.cong(Nat,Nat,k => Nat.add(value,k),Accept.accepted(n,need,Laws.strip(n,tail)),Laws.accepted(n,need,tail),accepted_strip(n,need,tail))

def Laws.codec_row_sweep_trace_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,need_ok):
  +context : Laws.Context = Laws.Context{cap,modulus_tail,ones,zeros,common,occupied}
  +traces = Laws.run(rows,n,context,Laws.initial(n))
  +bare = History.run(rows,n,cap,modulus_tail,ones,zeros,common,occupied,History.seed(n))
  +erased = Laws.strip(n,traces)
  +physical = Projection.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied)
  +final = Laws.accepted(n,need,traces)
  Equal.trans(Nat,physical,Accept.accepted(n,need,bare),final,
    Accept.codec_row_sweep_residue_acceptance(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,need_ok),
    Equal.trans(Nat,Accept.accepted(n,need,bare),Accept.accepted(n,need,erased),final,
      Equal.cong(+List<History.Partial<n>>,Nat,xs => Accept.accepted(n,need,xs),bare,erased,
        Equal.sym(+List<History.Partial<n>>,erased,bare,Laws.codec_row_sweep_trace_projection(rows,n,context,Laws.initial(n)))),
      accepted_strip(n,need,traces)))
