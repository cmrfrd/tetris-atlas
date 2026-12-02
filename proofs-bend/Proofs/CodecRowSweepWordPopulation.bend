import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as ResidualTable
import ./Arithmetic.bend as A
import ./CodecConvolution.bend as Conv
import ./CodecFactorOrder.bend as Factor
import ./CodecHistogramIndex.bend as Match
import ./CodecQuery.bend as Sum
import ./CodecResidual.bend as Residual
import ./CodecWordPopulation.bend as WordsProof
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepProjectionLaws.bend as Projection
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepOccurrence.bend as OccursProof
import ./CodecRowSweepOccurrenceLaws.bend as Occurs
import ./CodecRowSweepWords.bend as LayoutProof
import ./CodecRowSweepWordsLaws.bend as Layout
import ./CodecWide.bend as Math
import ./CodecRowSweepWordPopulationLaws.bend as Laws

def same_word(+n: Nat,+a: Word(n),+b: Word(n)) ->
  {Words.agrees(n,a,b) == Occurs.same_word(n,a,b) : Bool}:
  match n a b:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},x} WCon{False{},y}: same_word(k,x,y)
    case 1n+k WCon{True{},x} WCon{True{},y}: same_word(k,x,y)
    case 1n+k WCon{False{},_} WCon{True{},y}:
      Equal.sym(Bool,Codec.accepted(k,ResidualTable.rejected(k),y),False{},Residual.reject_language(k,y))
    case 1n+k WCon{True{},_} WCon{False{},y}:
      Equal.sym(Bool,Codec.accepted(k,ResidualTable.rejected(k),y),False{},Residual.reject_language(k,y))

def self_word(+n: Nat,+a: Word(n)) -> {Occurs.same_word(n,a,a) == True{} : Bool}:
  match n a:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: self_word(k,tail)
    case 1n+k WCon{True{},tail}: self_word(k,tail)

def self_rows(+n: Nat,rows: +List<Word(1n+n)>) -> {Occurs.same_rows(n,rows,rows) == True{} : Bool}:
  match rows:
    case Nil{}: {==}
    case Con{+head,+tail}:
      %Equal.sym(Bool,Occurs.same_word(1n+n,head,head),True{},self_word(1n+n,head)) : {Bool.and(_,Occurs.same_rows(n,tail,tail)) == True{} : Bool}
      self_rows(n,tail)

def forward(+rows: Nat,+n: Nat,+word: Word(Nat.mul(1n+n,rows)),+reverse: +List<Word(1n+n)>,
  sized: {List.length(&2,Word(1n+n),reverse) == rows : Nat},
  yes: {Words.agrees(Nat.mul(1n+n,rows),word,Layout.encode(rows,1n+n,reverse)) == True{} : Bool}) ->
  {Occurs.same_rows(n,Layout.decode(rows,1n+n,word),reverse) == True{} : Bool}:
  +width = Nat.mul(1n+n,rows)
  +encoded = Layout.encode(rows,1n+n,reverse)
  +same = Equal.trans(Bool,Occurs.same_word(width,word,encoded),Words.agrees(width,word,encoded),True{},
    Equal.sym(Bool,Words.agrees(width,word,encoded),Occurs.same_word(width,word,encoded),same_word(width,word,encoded)),yes)
  +original = Layout.decode(rows,1n+n,word)
  +view = Layout.decode(rows,1n+n,encoded)
  +exact = Equal.trans(+List<Word(1n+n)>,original,view,reverse,
    Equal.cong(Word(width),+List<Word(1n+n)>,w => Layout.decode(rows,1n+n,w),word,encoded,OccursProof.word_sound(width,word,encoded,same)),
    Layout.codec_row_sweep_decode_encode(rows,1n+n,reverse,sized))
  Equal.trans(Bool,Occurs.same_rows(n,original,reverse),Occurs.same_rows(n,reverse,reverse),True{},
    Equal.cong(+List<Word(1n+n)>,Bool,x => Occurs.same_rows(n,x,reverse),original,reverse,exact),self_rows(n,reverse))

def backward(+rows: Nat,+n: Nat,+word: Word(Nat.mul(1n+n,rows)),+reverse: +List<Word(1n+n)>,
  yes: {Occurs.same_rows(n,Layout.decode(rows,1n+n,word),reverse) == True{} : Bool}) ->
  {Words.agrees(Nat.mul(1n+n,rows),word,Layout.encode(rows,1n+n,reverse)) == True{} : Bool}:
  +width = Nat.mul(1n+n,rows)
  +encoded = Layout.encode(rows,1n+n,reverse)
  +decoded = Layout.decode(rows,1n+n,word)
  +round = Layout.encode(rows,1n+n,decoded)
  +exact = Equal.trans(Word(width),word,round,encoded,
    Equal.sym(Word(width),round,word,Layout.codec_row_sweep_encode_decode(rows,1n+n,word)),
    Equal.cong(+List<Word(1n+n)>,Word(width),xs => Layout.encode(rows,1n+n,xs),decoded,reverse,
      OccursProof.rows_sound(n,decoded,reverse,yes)))
  Equal.trans(Bool,Words.agrees(width,word,encoded),Occurs.same_word(width,word,encoded),True{},same_word(width,word,encoded),
    Equal.trans(Bool,Occurs.same_word(width,word,encoded),Occurs.same_word(width,word,word),True{},
      Equal.cong(Word(width),Bool,w => Occurs.same_word(width,word,w),encoded,word,Equal.sym(Word(width),word,encoded,exact)),self_word(width,word)))

def compared(+rows: Nat,+n: Nat,+word: Word(Nat.mul(1n+n,rows)),+reverse: +List<Word(1n+n)>,
  sized: {List.length(&2,Word(1n+n),reverse) == rows : Nat}) ->
  {Words.agrees(Nat.mul(1n+n,rows),word,Layout.encode(rows,1n+n,reverse)) == Occurs.same_rows(n,Layout.decode(rows,1n+n,word),reverse) : Bool}:
  Match.agrees_both(Words.agrees(Nat.mul(1n+n,rows),word,Layout.encode(rows,1n+n,reverse)),Occurs.same_rows(n,Layout.decode(rows,1n+n,word),reverse),
    hit => forward(rows,n,word,reverse,sized,hit),hit => backward(rows,n,word,reverse,hit))

def size_flag(b: Bool) -> {Codec.size(b) == Free.flag(b) : Nat}:
  match b:
    case False{}: {==}
    case True{}: {==}

def filtered(+width: Nat,+target: Word(width),+emitted: Word(width),sound: Bool,+tail: +List<Word(width)>) ->
  {Words.copies(width,target,Laws.keep(width,emitted,sound,tail)) ==
    Nat.add(Nat.mul(Free.flag(sound),Free.flag(Words.agrees(width,target,emitted))),Words.copies(width,target,tail)) : Nat}:
  match sound:
    case False{}: {==}
    case True{}:
      +hit = Words.agrees(width,target,emitted)
      +count = Words.copies(width,target,tail)
      Equal.cong(Nat,Nat,k => Nat.add(k,count),Codec.size(hit),Nat.add(Free.flag(hit),0n),
        Equal.trans(Nat,Codec.size(hit),Free.flag(hit),Nat.add(Free.flag(hit),0n),size_flag(hit),
          Equal.sym(Nat,Nat.add(Free.flag(hit),0n),Free.flag(hit),A.add_zero(Free.flag(hit)))))

def selected_hit(+n: Nat,+need: Nat,+context: Trace.Context,+wanted: +List<Word(1n+n)>,+reverse: +List<Word(1n+n)>,
  +partial: History.Partial<n>,+hit: Bool,
  replayed: {Replay.replay(n,context,reverse,0n) == Some{partial} : Maybe<&2,History.Partial<n>>},
  matched: {Occurs.same_rows(n,wanted,reverse) == hit : Bool}) ->
  {Nat.mul(Free.flag(Laws.admits(n,need,Some{partial})),Free.flag(hit)) ==
    Nat.mul(Free.flag(Laws.admits(n,need,Replay.replay(n,context,wanted,0n))),Free.flag(hit)) : Nat}:
  match hit:
    case False{}: OccursProof.zero_products(Free.flag(Laws.admits(n,need,Some{partial})),
      Free.flag(Laws.admits(n,need,Replay.replay(n,context,wanted,0n))))
    case True{}:
      +real = Replay.replay(n,context,reverse,0n)
      +expected = Replay.replay(n,context,wanted,0n)
      +same = Equal.trans(Maybe<&2,History.Partial<n>>,expected,real,Some{partial},
        Equal.cong(+List<Word(1n+n)>,Maybe<&2,History.Partial<n>>,xs => Replay.replay(n,context,xs,0n),wanted,reverse,
          OccursProof.rows_sound(n,wanted,reverse,matched)),replayed)
      Equal.cong(Maybe<&2,History.Partial<n>>,Nat,r => Nat.mul(Free.flag(Laws.admits(n,need,r)),1n),Some{partial},expected,
        Equal.sym(Maybe<&2,History.Partial<n>>,expected,Some{partial},same))

def count_exact(+rows: Nat,+n: Nat,+need: Nat,+context: Trace.Context,+word: Word(Nat.mul(1n+n,rows)),
  +population: +List<Trace.Trace<n>>,valid: Replay.Verified(n,context,0n,rows,population)) ->
  {Words.copies(Nat.mul(1n+n,rows),word,Laws.encoded(rows,n,need,population)) ==
    Nat.mul(Free.flag(Laws.accepted(rows,n,context,need,word)),Occurs.copies(n,Layout.decode(rows,1n+n,word),population)) : Nat}:
  match population:
    case Nil{}: Equal.sym(Nat,Nat.mul(Free.flag(Laws.accepted(rows,n,context,need,word)),0n),0n,
      Conv.mul_zero(Free.flag(Laws.accepted(rows,n,context,need,word))))
    case Con{Trace.Trace{+reverse,+partial},+rest}:
      ((replay,height),later) = valid
      +width = Nat.mul(1n+n,rows)
      +wanted = Layout.decode(rows,1n+n,word)
      +encoded = Layout.encode(rows,1n+n,reverse)
      +tail = Laws.encoded(rows,n,need,rest)
      +saved = Laws.admits(n,need,Some{partial})
      +allowed = Free.flag(Laws.accepted(rows,n,context,need,word))
      +seen = Words.agrees(width,word,encoded)
      +hit = Occurs.same_rows(n,wanted,reverse)
      +score = Nat.mul(Free.flag(saved),Free.flag(seen))
      +head = Nat.mul(allowed,Free.flag(hit))
      +old = Words.copies(width,word,tail)
      +new = Nat.mul(allowed,Occurs.copies(n,wanted,rest))
      +full = Nat.mul(allowed,Occurs.copies(n,wanted,population))
      Equal.trans(Nat,Words.copies(width,word,Laws.encoded(rows,n,need,population)),Nat.add(score,old),full,
        filtered(width,word,encoded,saved,tail),
        Equal.trans(Nat,Nat.add(score,old),Nat.add(head,new),full,
          Sum.sum_exact(score,old,head,new,
            Equal.trans(Nat,score,Nat.mul(Free.flag(saved),Free.flag(hit)),head,
              Equal.cong(Bool,Nat,b => Nat.mul(Free.flag(saved),Free.flag(b)),seen,hit,compared(rows,n,word,reverse,height)),
              selected_hit(n,need,context,wanted,reverse,partial,hit,replay,{==})),
            count_exact(rows,n,need,context,word,rest,later)),
          Equal.sym(Nat,full,Nat.add(head,new),Math.mul_right_sum(allowed,Free.flag(hit),Occurs.copies(n,wanted,rest)))))

def accepted_success(+n: Nat,+need: Nat,result: Maybe<&2,History.Partial<n>>) ->
  {Nat.mul(Free.flag(Laws.admits(n,need,result)),Occurs.success(n,result)) == Free.flag(Laws.admits(n,need,result)) : Nat}:
  match result:
    case None{}: {==}
    case Some{_}: Factor.mul_one(Free.flag(Laws.admits(n,need,result)))

def Laws.codec_row_sweep_encoded_occurrences(rows,n,context,need,word):
  +width = Nat.mul(1n+n,rows)
  +wanted = Layout.decode(rows,1n+n,word)
  +population = Trace.run(rows,n,context,Trace.initial(n))
  +count = Occurs.copies(n,wanted,population)
  +result = Replay.replay(n,context,wanted,0n)
  +allowed = Free.flag(Laws.admits(n,need,result))
  Equal.trans(Nat,Words.copies(width,word,Laws.encoded(rows,n,need,population)),Nat.mul(allowed,count),allowed,
    count_exact(rows,n,need,context,word,population,Replay.codec_row_sweep_seeded_traces_replay(n,rows,context)),
    Equal.trans(Nat,Nat.mul(allowed,count),Nat.mul(allowed,Occurs.success(n,result)),allowed,
      Equal.cong(Nat,Nat,k => Nat.mul(allowed,k),count,Occurs.success(n,result),
        Occurs.codec_row_sweep_replay_occurrences(n,rows,context,wanted,Layout.codec_row_sweep_decoded_height(rows,1n+n,word))),
      accepted_success(n,need,result)))

def length_keep(+width: Nat,+word: Word(width),head: Bool,+tail: +List<Word(width)>) ->
  {List.length(&2,Word(width),Laws.keep(width,word,head,tail)) ==
    Nat.add(Free.flag(head),List.length(&2,Word(width),tail)) : Nat}:
  match head:
    case False{}: {==}
    case True{}: {==}

def length_exact(+rows: Nat,+n: Nat,+need: Nat,population: +List<Trace.Trace<n>>) ->
  {List.length(&2,Word(Nat.mul(1n+n,rows)),Laws.encoded(rows,n,need,population)) ==
    Trace.accepted(n,need,population) : Nat}:
  match population:
    case Nil{}: {==}
    case Con{Trace.Trace{reverse,+partial},+tail}:
      +width = Nat.mul(1n+n,rows)
      +word = Layout.encode(rows,1n+n,reverse)
      +more = Laws.encoded(rows,n,need,tail)
      +head = Free.flag(Laws.admits(n,need,Some{partial}))
      +length = List.length(&2,Word(width),more)
      +expected = Trace.accepted(n,need,tail)
      Equal.trans(Nat,List.length(&2,Word(width),Laws.keep(width,word,Laws.admits(n,need,Some{partial}),more)),
        Nat.add(head,length),Nat.add(head,expected),length_keep(width,word,Laws.admits(n,need,Some{partial}),more),
        Equal.cong(Nat,Nat,k => Nat.add(head,k),length,expected,length_exact(rows,n,need,tail)))

def Laws.codec_row_sweep_encoded_length(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,need_ok):
  +population = Trace.run(rows,n,Trace.Context{cap,modulus_tail,ones,zeros,common,occupied},Trace.initial(n))
  +word_count = List.length(&2,Word(Nat.mul(1n+n,rows)),Laws.encoded(rows,n,need,population))
  Equal.trans(Nat,Projection.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied),Trace.accepted(n,need,population),word_count,
    Trace.codec_row_sweep_trace_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied,need_ok),
    Equal.sym(Nat,word_count,Trace.accepted(n,need,population),length_exact(rows,n,need,population)))
