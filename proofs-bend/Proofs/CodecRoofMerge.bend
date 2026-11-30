import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecDigits.bend as DigitProofs
import ./CodecDigitsLaws.bend as Numbers
import ./CodecRoofBandDecision.bend as Band
import ./CodecRoofMergeLaws.bend as Laws
import ./CodecWide.bend as Wide
import ./Equality.bend as Eq

# The state discriminator has four distinct literal codes.
def run_sound(+a: Frontier.RunState, +b: Frontier.RunState,
  same: {U32.is_eq(Merge.run_code(a), Merge.run_code(b)) == True{} : Bool}) -> {a == b : Frontier.RunState}:
  match a b:
    case Frontier.Leading{} Frontier.Leading{}: {==}
    case Frontier.Leading{} Frontier.FirstRun{}: Empty.absurd({Frontier.Leading{} == Frontier.FirstRun{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Leading{} Frontier.Gap{}: Empty.absurd({Frontier.Leading{} == Frontier.Gap{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Leading{} Frontier.Separated{}: Empty.absurd({Frontier.Leading{} == Frontier.Separated{} : Frontier.RunState}, A.false_true(same))
    case Frontier.FirstRun{} Frontier.Leading{}: Empty.absurd({Frontier.FirstRun{} == Frontier.Leading{} : Frontier.RunState}, A.false_true(same))
    case Frontier.FirstRun{} Frontier.FirstRun{}: {==}
    case Frontier.FirstRun{} Frontier.Gap{}: Empty.absurd({Frontier.FirstRun{} == Frontier.Gap{} : Frontier.RunState}, A.false_true(same))
    case Frontier.FirstRun{} Frontier.Separated{}: Empty.absurd({Frontier.FirstRun{} == Frontier.Separated{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Gap{} Frontier.Leading{}: Empty.absurd({Frontier.Gap{} == Frontier.Leading{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Gap{} Frontier.FirstRun{}: Empty.absurd({Frontier.Gap{} == Frontier.FirstRun{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Gap{} Frontier.Gap{}: {==}
    case Frontier.Gap{} Frontier.Separated{}: Empty.absurd({Frontier.Gap{} == Frontier.Separated{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Separated{} Frontier.Leading{}: Empty.absurd({Frontier.Separated{} == Frontier.Leading{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Separated{} Frontier.FirstRun{}: Empty.absurd({Frontier.Separated{} == Frontier.FirstRun{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Separated{} Frontier.Gap{}: Empty.absurd({Frontier.Separated{} == Frontier.Gap{} : Frontier.RunState}, A.false_true(same))
    case Frontier.Separated{} Frontier.Separated{}: {==}

def tail_sound(+a: Upper.Tail, +b: Upper.Tail, +same: {Merge.tail_same(a, b) == True{} : Bool}) -> {a == b : Upper.Tail}:
  match a b:
    case Upper.Tail{+x,+y,+z} Upper.Tail{+p,+q,+r}:
      +left = U32.is_eq(x,p)
      +center = U32.is_eq(y,q)
      +right = U32.is_eq(z,r)
      +rest = Eq.and_right(left, Bool.and(center, right), same)
      %Eq.column_sound(x,p,Eq.and_left(left, Bool.and(center, right), same)) : {Upper.Tail{x,y,z} == Upper.Tail{_,q,r} : Upper.Tail}
      %Eq.column_sound(y,q,Eq.and_left(center, right, rest)) : {Upper.Tail{x,y,z} == Upper.Tail{x,_,r} : Upper.Tail}
      %Eq.column_sound(z,r,Eq.and_right(center, right, rest)) : {Upper.Tail{x,y,z} == Upper.Tail{x,y,_} : Upper.Tail}
      {==}

def Laws.codec_roof_merge_same_sound(left, right, yes):
  match left right:
    case Upper.Cursor{+a,+p,+x,+y,+h,+c} Upper.Cursor{+b,+q,+u,+v,+i,+d}:
      +tail = Merge.tail_same(a,b)
      +run = U32.is_eq(Merge.run_code(p), Merge.run_code(q))
      +full = U32.is_eq(x,u)
      +covered = U32.is_eq(y,v)
      +holes = Nat.is_eq(h,i)
      +parity = Nat.is_eq(c,d)
      +budget = Bool.and(holes, parity)
      +cover = Bool.and(covered, budget)
      +rows = Bool.and(full, cover)
      +rest = Bool.and(run, rows)
      +without_tail = Eq.and_right(tail, rest, yes)
      +without_run = Eq.and_right(run, rows, without_tail)
      +without_full = Eq.and_right(full, cover, without_run)
      +without_cover = Eq.and_right(covered, budget, without_full)
      %tail_sound(a,b,Eq.and_left(tail, rest, yes)) : {Upper.Cursor{a,p,x,y,h,c} == Upper.Cursor{_,q,u,v,i,d} : Upper.Cursor}
      %run_sound(p,q,Eq.and_left(run, rows, without_tail)) : {Upper.Cursor{a,p,x,y,h,c} == Upper.Cursor{a,_,u,v,i,d} : Upper.Cursor}
      %Eq.column_sound(x,u,Eq.and_left(full, cover, without_run)) : {Upper.Cursor{a,p,x,y,h,c} == Upper.Cursor{a,p,_,v,i,d} : Upper.Cursor}
      %Eq.column_sound(y,v,Eq.and_left(covered, budget, without_full)) : {Upper.Cursor{a,p,x,y,h,c} == Upper.Cursor{a,p,x,_,i,d} : Upper.Cursor}
      %Band.eq_nat_sound(h,i,Eq.and_left(holes, parity, without_cover)) : {Upper.Cursor{a,p,x,y,h,c} == Upper.Cursor{a,p,x,y,_,d} : Upper.Cursor}
      %Band.eq_nat_sound(c,d,Eq.and_right(holes, parity, without_cover)) : {Upper.Cursor{a,p,x,y,h,c} == Upper.Cursor{a,p,x,y,h,_} : Upper.Cursor}
      {==}

def selected(+raw: U32, +candidate: U32, flag: Bool, +agrees: {Merge.same_band(raw, candidate) == flag : Bool}) ->
  Laws.SameBand(raw, Merge.select_band(flag, raw, candidate)):
  match flag:
    case False{}: ({==}, {==})
    case True{}:
      +height = Game.height(raw)
      +other = Game.height(candidate)
      +cut = Nat.sub(height, 5n)
      +top = U32.shrn(raw, cut)
      +rest = U32.shrn(candidate, cut)
      +h = Nat.is_eq(height, other)
      +bits = U32.is_eq(top, rest)
      (Band.eq_nat_sound(height, other, Eq.and_left(h, bits, agrees)), Eq.column_sound(top, rest, Eq.and_right(h, bits, agrees)))

def Laws.codec_roof_merge_representative_exact(raw):
  +candidate = Merge.crop(raw)
  selected(raw, candidate, Merge.same_band(raw, candidate), {==})

def Laws.codec_roof_merge_weight_exact(quota, cursor, left, right, suffixes):
  +base : Nat = 1n+quota
  +taken = Numbers.value(base, Digits.add_at(base, left, right))
  +a = Numbers.value(base, left)
  +b = Numbers.value(base, right)
  Equal.trans(Nat, Nat.mul(taken, suffixes), Nat.mul(Nat.add(a,b), suffixes),
    Nat.add(Nat.mul(a,suffixes), Nat.mul(b,suffixes)),
    Equal.cong(Nat, Nat, n => Nat.mul(n, suffixes), taken, Nat.add(a,b), Numbers.codec_digits_add_exact(quota, left, right)),
    Wide.mul_left_sum(a,b,suffixes))
