import Base
import ./Arithmetic.bend as A
import ./CodecResidualColumns.bend as Parse
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecRowSweepLiveColumnsLaws.bend as Live

import ./CodecPrefixFrameLaws.bend as Laws

def complete_length(+rows: Nat,+word: Word(rows),+tail: +List<Bool>) ->
  {Laws.length(List.append(&2,Bool,Columns.bits(rows,word),tail)) == Nat.add(rows,Laws.length(tail)) : Nat}:
  +head = Columns.bits(rows,word)
  Equal.trans(Nat,Laws.length(List.append(&2,Bool,head,tail)),Nat.add(Laws.length(head),Laws.length(tail)),Nat.add(rows,Laws.length(tail)),
    LiveProof.append_width(head,tail),
    Equal.cong(Nat,Nat,n => Nat.add(n,Laws.length(tail)),Laws.length(head),rows,LiveProof.bits_width(rows,word)))

def complete_fits(+rows: Nat,+suffix: Nat,+remaining: Nat,+word: Word(rows),+tail: +List<Bool>,+prefix: +List<Bool>,
  read: {List.append(&2,Bool,Columns.bits(rows,word),tail) == prefix : +List<Bool>},
  fits: {Nat.add(Laws.length(prefix),remaining) == Nat.mul(1n+suffix,rows) : Nat}) ->
  {Nat.add(Laws.length(tail),remaining) == Nat.mul(suffix,rows) : Nat}:
  +bits = List.append(&2,Bool,Columns.bits(rows,word),tail)
  +p = Nat.add(Laws.length(prefix),remaining)
  +full = Nat.add(Laws.length(bits),remaining)
  +middle = Nat.add(Nat.add(rows,Laws.length(tail)),remaining)
  +left = Nat.add(Laws.length(tail),remaining)
  +right = Nat.mul(suffix,rows)
  +target = Nat.add(rows,right)
  A.cancel_left(rows,left,right,
    Equal.trans(Nat,Nat.add(rows,left),middle,target,Equal.sym(Nat,middle,Nat.add(rows,left),A.add_assoc(rows,Laws.length(tail),remaining)),
      Equal.trans(Nat,middle,full,target,
        Equal.cong(Nat,Nat,n => Nat.add(n,remaining),Nat.add(rows,Laws.length(tail)),Laws.length(bits),
          Equal.sym(Nat,Laws.length(bits),Nat.add(rows,Laws.length(tail)),complete_length(rows,word,tail))),
        Equal.trans(Nat,full,p,target,Equal.cong(+List<Bool>,Nat,b => Nat.add(Laws.length(b),remaining),bits,prefix,read),fits))))

def remaining_at_partial(+rows: Nat,+suffix: Nat,+remaining: Nat,+seen: Nat,+bottom: Nat,+word: Word(seen),+prefix: +List<Bool>,
  span: {Nat.add(seen,1n+bottom) == rows : Nat},
  read: {Columns.bits(seen,word) == prefix : +List<Bool>},
  fits: {Nat.add(Laws.length(prefix),remaining) == Nat.mul(1n+suffix,rows) : Nat}) ->
  {Nat.add(1n+bottom,Nat.mul(suffix,rows)) == remaining : Nat}:
  +bits = Columns.bits(seen,word)
  +used = Laws.length(bits)
  +rest = Nat.mul(suffix,rows)
  +predicted = Nat.add(1n+bottom,Nat.mul(suffix,rows))
  +build = Nat.add(Nat.add(seen,1n+bottom),rest)
  +extended = Nat.add(rows,rest)
  +with_bits = Nat.add(used,remaining)
  +actual = Nat.add(seen,remaining)
  A.cancel_left(seen,predicted,remaining,
    Equal.trans(Nat,Nat.add(seen,predicted),build,actual,Equal.sym(Nat,build,Nat.add(seen,predicted),A.add_assoc(seen,1n+bottom,rest)),
      Equal.trans(Nat,build,extended,actual,Equal.cong(Nat,Nat,n => Nat.add(n,rest),Nat.add(seen,1n+bottom),rows,span),
        Equal.trans(Nat,extended,Nat.add(Laws.length(prefix),remaining),actual,
          Equal.sym(Nat,Nat.add(Laws.length(prefix),remaining),extended,fits),
          Equal.trans(Nat,Nat.add(Laws.length(prefix),remaining),with_bits,actual,
            Equal.cong(+List<Bool>,Nat,b => Nat.add(Laws.length(b),remaining),prefix,bits,Equal.sym(+List<Bool>,bits,prefix,read)),
            Equal.cong(Nat,Nat,n => Nat.add(n,remaining),used,seen,LiveProof.bits_width(seen,word)))))))

def prepend(+rows: Nat,+cols: Nat,+remaining: Nat,+word: Word(rows),+tail: +List<Bool>,+prefix: +List<Bool>,
  read: {List.append(&2,Bool,Columns.bits(rows,word),tail) == prefix : +List<Bool>},
  frame: Laws.Frame<rows,cols,remaining,tail>) -> Laws.Frame<rows,1n+cols,remaining,prefix>:
  Laws.Frame{+seen,bottom,+suffix,+upper,span,Laws.Columns{+done,width,left,view}} = frame
  +bits = Columns.bits(rows,word)
  +partial = Live.prefix_bits(rows,seen,done,upper)
  +actual = List.append(&2,Bool,bits,partial)
  +expected = List.append(&2,Bool,bits,tail)
  Laws.Frame{seen,bottom,suffix,upper,span,
    Laws.Columns{Con{word,done},
      Equal.cong(Nat,Nat,n => 1n+n,Live.columns(rows,suffix,done),cols,width),left,
      Equal.trans(+List<Bool>,actual,expected,prefix,
        Equal.cong(+List<Bool>,+List<Bool>,b => List.append(&2,Bool,bits,b),partial,tail,view),read)}}

def use_cut(+rows: Nat,+cols: Nat,+remaining: Nat,+prefix: +List<Bool>,cut: Columns.Cut<rows>,
  +read: {Columns.restore(rows,cut) == prefix : +List<Bool>},
  fits: {Nat.add(Laws.length(prefix),remaining) == Nat.mul(1n+cols,rows) : Nat},
  next: @+tail: +List<Bool> -> {Nat.add(Laws.length(tail),remaining) == Nat.mul(cols,rows) : Nat} -> Laws.Frame<rows,cols,remaining,tail>) ->
  Laws.Frame<rows,1n+cols,remaining,prefix>:
  match cut:
    case Columns.Partial{+seen,+bottom,+word,+span}:
      Laws.Frame{seen,bottom,cols,word,span,
        Laws.Columns{[],{==},remaining_at_partial(rows,cols,remaining,seen,bottom,word,prefix,span,read,fits),read}}
    case Columns.Complete{+word,+tail}:
      prepend(rows,cols,remaining,word,tail,prefix,read,next(tail,complete_fits(rows,cols,remaining,word,tail,prefix,read,fits)))

def empty_conflict(+used: Nat,+left: Nat, bad: {Nat.add(used,1n+left) == 0n : Nat}) -> Empty:
  +value = Nat.add(used,left)
  +positive : Nat = 1n+value
  +size = Nat.add(used,1n+left)
  A.false_true(Equal.cong(Nat,Bool,n => Nat.is_eq(n,0n),positive,0n,
    Equal.trans(Nat,positive,size,0n,Equal.sym(Nat,size,positive,A.add_succ(used,left)),bad)))

def Laws.codec_prefix_frame(columns,rows,left,prefix,fits):
  match columns:
    case 0n: Empty.absurd(Laws.Frame<rows,0n,1n+left,prefix>,empty_conflict(Laws.length(prefix),left,fits))
    case 1n++cols:
      use_cut(rows,cols,1n+left,prefix,Columns.take(rows,prefix),Parse.restore_take(rows,prefix),fits,
        +tail => read => Laws.codec_prefix_frame(cols,rows,left,tail,read))
