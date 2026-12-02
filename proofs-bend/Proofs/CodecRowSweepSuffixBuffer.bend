import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecPrefix.bend as Join
import ./CodecMaskLayout.bend as MaskProof
import ./CodecMaskLayoutLaws.bend as Mask
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepRestored.bend as RestoredProof
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepSuffixBufferLaws.bend as Laws
import ./CodecWordPopulationLaws.bend as Ref

def reversed_join(prefix: +List<Bool>,+tail: +List<Bool>,+acc: +List<Bool>) ->
  {List.reverse.go(&2,Bool,List.append(&2,Bool,prefix,tail),acc) ==
    List.reverse.go(&2,Bool,tail,List.reverse.go(&2,Bool,prefix,acc)) : +List<Bool>}:
  match prefix:
    case Nil{}: {==}
    case Con{head,rest}: reversed_join(rest,tail,Con{head,acc})

def collect_prefix(n: Nat,word: Word(n),+acc: +List<Bool>) ->
  {Codec.collect(n,acc,word) == List.reverse.go(&2,Bool,Columns.bits(n,word),acc) : +List<Bool>}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{bit,tail}: collect_prefix(k,tail,Con{bit,acc})

def pending_buffer(+seen: Nat,+open: Nat,+suffix: Nat,+upper: Word(seen),+lower: Word(open),
  +rest: Word(Nat.mul(suffix,Nat.add(seen,open))),+acc: +List<Bool>) ->
  {Codec.collect(Nat.mul(1n+suffix,Nat.add(seen,open)),acc,Restored.word(seen,open,suffix,upper,lower,rest)) ==
    Codec.collect(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open))),List.reverse.go(&2,Bool,Columns.bits(seen,upper),acc),
      Join.join(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest)) : +List<Bool>}:
  +rows = Nat.add(seen,open)
  +remaining = Nat.mul(suffix,rows)
  +column = Join.join(seen,open,upper,lower)
  +saved = Codec.collect(seen,acc,upper)
  +prefix = List.reverse.go(&2,Bool,Columns.bits(seen,upper),acc)
  +tail = Join.join(open,remaining,lower,rest)
  +a = Codec.collect(remaining,Codec.collect(rows,acc,column),rest)
  +b = Codec.collect(remaining,Codec.collect(open,saved,lower),rest)
  +target = Codec.collect(Nat.add(open,remaining),prefix,tail)
  Equal.trans(+List<Bool>,Codec.collect(Nat.mul(1n+suffix,rows),acc,Restored.word(seen,open,suffix,upper,lower,rest)),a,target,
    Mask.codec_collect_join_exact(rows,remaining,acc,column,rest),
    Equal.trans(+List<Bool>,a,b,target,
      Equal.cong(+List<Bool>,+List<Bool>,p => Codec.collect(remaining,p,rest),Codec.collect(rows,acc,column),Codec.collect(open,saved,lower),
        Mask.codec_collect_join_exact(seen,open,acc,upper,lower)),
      Equal.trans(+List<Bool>,b,Codec.collect(Nat.add(open,remaining),saved,tail),target,
        Equal.sym(+List<Bool>,Codec.collect(Nat.add(open,remaining),saved,tail),b,Mask.codec_collect_join_exact(open,remaining,saved,lower,rest)),
        Equal.cong(+List<Bool>,+List<Bool>,p => Codec.collect(Nat.add(open,remaining),p,tail),saved,prefix,collect_prefix(seen,upper,acc)))))

def restored_buffer(+seen: Nat,+open: Nat,+suffix: Nat,done: +List<Word(Nat.add(seen,open))>,
  +upper: Word(seen),+lower: Word(open),+rest: Word(Nat.mul(suffix,Nat.add(seen,open))),+acc: +List<Bool>) ->
  {Codec.collect(Nat.mul(Live.columns(Nat.add(seen,open),suffix,done),Nat.add(seen,open)),acc,
    Live.prepend_columns(Nat.add(seen,open),suffix,done,Restored.word(seen,open,suffix,upper,lower,rest))) ==
    Codec.collect(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open))),
      List.reverse.go(&2,Bool,Live.prefix_bits(Nat.add(seen,open),seen,done,upper),acc),
      Join.join(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest)) : +List<Bool>}:
  match done:
    case Nil{}: pending_buffer(seen,open,suffix,upper,lower,rest,acc)
    case Con{+head,+tail}:
      +rows = Nat.add(seen,open)
      +left = Nat.mul(suffix,rows)
      +n = Nat.mul(Live.columns(rows,suffix,tail),rows)
      +word = Live.prepend_columns(rows,suffix,tail,Restored.word(seen,open,suffix,upper,lower,rest))
      +unread = Join.join(open,left,lower,rest)
      +saved = Codec.collect(rows,acc,head)
      +head_bits = Columns.bits(rows,head)
      +past = Live.prefix_bits(rows,seen,tail,upper)
      +reverse = List.reverse.go(&2,Bool,head_bits,acc)
      +collected = Codec.collect(n,saved,word)
      +middle = Codec.collect(Nat.add(open,left),List.reverse.go(&2,Bool,past,saved),unread)
      +target = Codec.collect(Nat.add(open,left),List.reverse.go(&2,Bool,List.append(&2,Bool,head_bits,past),acc),unread)
      Equal.trans(+List<Bool>,Codec.collect(Nat.add(rows,n),acc,Join.join(rows,n,head,word)),collected,target,
        Mask.codec_collect_join_exact(rows,n,acc,head,word),
        Equal.trans(+List<Bool>,collected,middle,target,restored_buffer(seen,open,suffix,tail,upper,lower,rest,saved),
          Equal.cong(+List<Bool>,+List<Bool>,p => Codec.collect(Nat.add(open,left),p,unread),
            List.reverse.go(&2,Bool,past,saved),List.reverse.go(&2,Bool,List.append(&2,Bool,head_bits,past),acc),
            Equal.trans(+List<Bool>,List.reverse.go(&2,Bool,past,saved),List.reverse.go(&2,Bool,past,reverse),
              List.reverse.go(&2,Bool,List.append(&2,Bool,head_bits,past),acc),
              Equal.cong(+List<Bool>,+List<Bool>,p => List.reverse.go(&2,Bool,past,p),saved,reverse,collect_prefix(rows,head,acc)),
              Equal.sym(+List<Bool>,List.reverse.go(&2,Bool,List.append(&2,Bool,head_bits,past),acc),
                List.reverse.go(&2,Bool,past,reverse),reversed_join(head_bits,past,acc))))))

def saved_prefix(bits: +List<Bool>,+route: Ref.Route) ->
  {Ref.seen(Route.grow(bits,route)) == List.reverse.go(&2,Bool,bits,Ref.seen(route)) : +List<Bool>}:
  match bits:
    case Nil{}: {==}
    case Con{head,tail}: saved_prefix(tail,Ref.Branch{head,route})

def Laws.codec_row_sweep_restored_leaf_buffer(seen,open,suffix,done,upper,lower,rest):
  +rows = Nat.add(seen,open)
  +left = Nat.mul(suffix,rows)
  +width = Nat.mul(Live.columns(rows,suffix,done),rows)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  +saved = Ref.seen(Route.grow(prefix,Ref.Root{}))
  +reverse = List.reverse(&2,Bool,prefix)
  +whole = Live.prepend_columns(rows,suffix,done,Restored.word(seen,open,suffix,upper,lower,rest))
  +new = Join.join(open,left,lower,rest)
  Equal.trans(+List<Bool>,Codec.collect(width,[],whole),Codec.collect(Nat.add(open,left),reverse,new),Codec.collect(Nat.add(open,left),saved,new),
    restored_buffer(seen,open,suffix,done,upper,lower,rest,[]),
    Equal.cong(+List<Bool>,+List<Bool>,old => Codec.collect(Nat.add(open,left),old,new),reverse,saved,
      Equal.sym(+List<Bool>,saved,reverse,saved_prefix(prefix,Ref.Root{}))))
