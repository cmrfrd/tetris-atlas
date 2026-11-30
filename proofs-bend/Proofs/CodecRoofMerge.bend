import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofBandDecision.bend as Band
import ./CodecRoofUpper.bend as UpperProofs
import ./CodecRoofMergeLaws.bend as Laws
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
    case Merge.Geometry{+a,+p,+x,+y} Merge.Geometry{+b,+q,+u,+v}:
      +tail = Merge.tail_same(a,b)
      +run = U32.is_eq(Merge.run_code(p), Merge.run_code(q))
      +full = U32.is_eq(x,u)
      +covered = U32.is_eq(y,v)
      +rows = Bool.and(full, covered)
      +rest = Bool.and(run, rows)
      +without_tail = Eq.and_right(tail, rest, yes)
      +without_run = Eq.and_right(run, rows, without_tail)
      %tail_sound(a,b,Eq.and_left(tail, rest, yes)) : {Merge.Geometry{a,p,x,y} == Merge.Geometry{_,q,u,v} : Merge.Key}
      %run_sound(p,q,Eq.and_left(run, rows, without_tail)) : {Merge.Geometry{a,p,x,y} == Merge.Geometry{a,_,u,v} : Merge.Key}
      %Eq.column_sound(x,u,Eq.and_left(full, covered, without_run)) : {Merge.Geometry{a,p,x,y} == Merge.Geometry{a,p,_,v} : Merge.Key}
      %Eq.column_sound(y,v,Eq.and_right(full, covered, without_run)) : {Merge.Geometry{a,p,x,y} == Merge.Geometry{a,p,x,_} : Merge.Key}
      {==}

def Laws.codec_roof_merge_window_exact(before, column):
  Upper.Cursor{Upper.Tail{_, _, _}, _, _, _, _, _} = before
  {==}

def Laws.codec_roof_merge_column_exact(before, column, byte):
  Upper.Cursor{Upper.Tail{_, _, _}, _, _, _, _, _} = before
  Upper.Byte{_, _, _} = byte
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


def zero_fits(+cap: Nat) -> {Nat.is_le(0n,cap) == True{} : Bool}:
  match cap:
    case 0n: {==}
    case 1n+_: {==}

def Laws.codec_roof_merge_terminal_exact(before, holes, cells, cap, border, fits):
  Upper.Cursor{+tail, +runs, +common, +occupied, _, _} = before
  +rows = Bool.and(U32.is_zero(common), U32.is_eq(occupied, 255))
  +geometry = Bool.and(Frontier.separated(runs), Bool.not(Upper.at_wall(tail, border)))
  Equal.cong(Bool,Bool, allow => Bool.and(rows,Bool.and(allow,geometry)),
    Nat.is_le(0n,cap), Nat.is_le(holes,cap),
    Equal.trans(Bool,Nat.is_le(0n,cap),True{},Nat.is_le(holes,cap),zero_fits(cap),
      Equal.sym(Bool,Nat.is_le(holes,cap),True{},fits)))

def xor_zero(+odd: Bool) -> {odd == Bool.xor(odd,False{}) : Bool}:
  match odd:
    case False{}: {==}
    case True{}: {==}

def parity(+n: Nat) -> Bool:
  Nat.is_eq(Nat.mod(n,2n),1n)

def parity_pair(+n: Nat) -> {parity(2n+n) == parity(n) : Bool}:
  Equal.cong(Nat,Bool, cells => Nat.is_eq(cells,1n), Nat.mod(2n+n,2n), Nat.mod(n,2n), UpperProofs.parity_pair(n))

def flip_parity(+added: Nat) -> {parity(1n+added) == Bool.xor(parity(added),True{}) : Bool}:
  match added:
    case 0n: {==}
    case 1n: {==}
    case 2n+n:
      +previous = Bool.xor(parity(n),True{})
      Equal.trans(Bool, parity(3n+n), parity(1n+n), Bool.xor(parity(2n+n),True{}), parity_pair(1n+n),
        Equal.trans(Bool, parity(1n+n), previous, Bool.xor(parity(2n+n),True{}), flip_parity(n),
          Equal.cong(Bool,Bool, bit => Bool.xor(bit,True{}), parity(n), parity(2n+n),
            Equal.sym(Bool,parity(2n+n),parity(n),parity_pair(n)))))

def Laws.codec_roof_merge_parity_exact(added, odd):
  match odd:
    case False{}: xor_zero(parity(added))
    case True{}: flip_parity(added)
