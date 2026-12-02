import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFactors.bend as Factors
import ./CodecPrefixChargeLaws.bend as Charge
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofWordLaws.bend as Physical
import ./CodecRowSweepCompleted.bend as Completed
import ./CodecRowSweepFixedMasksLaws.bend as Laws
import ./Collapse.bend as Collapse
import ./WordEquality.bend as W

def shift_zero(n: Nat) -> {Word.shl.put(n,False{},Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++k: W.cons(k,False{},Word.shl.put(k,False{},Word.zero(k)),Word.zero(k),shift_zero(k))

def fit_empty(n: Nat) -> {Grid.fit(n,0n,WNil{}) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def fit_put(dst: Nat,src: Nat,+head: Bool,word: Word(src)) ->
  {Word.shl.put(dst,head,Grid.fit(dst,src,word)) == Grid.fit(dst,1n+src,WCon{head,word}) : Word(dst)}:
  match dst src word:
    case 0n _ _: {==}
    case 1n++k 0n WNil{}:
      W.cons(k,head,Word.shl.put(k,False{},Word.zero(k)),Grid.fit(k,0n,WNil{}),
        Equal.trans(Word(k),Word.shl.put(k,False{},Word.zero(k)),Word.zero(k),Grid.fit(k,0n,WNil{}),
          shift_zero(k),Equal.sym(Word(k),Grid.fit(k,0n,WNil{}),Word.zero(k),fit_empty(k))))
    case 1n++k 1n++j WCon{+bit,+tail}:
      W.cons(k,head,Word.shl.put(k,bit,Grid.fit(k,j,tail)),Grid.fit(k,1n+j,WCon{bit,tail}),fit_put(k,j,bit,tail))

def shift_fit(src: Nat,word: Word(src)) ->
  {U32.shl(U32{Grid.fit(32n,src,word)}) == U32{Grid.fit(32n,1n+src,WCon{False{},word})} : U32}:
  match src word:
    case 0n WNil{}:
      W.u32(WCon{False{},Word.shl.put(31n,False{},Word.zero(31n))},Word.zero(32n),
        W.cons(31n,False{},Word.shl.put(31n,False{},Word.zero(31n)),Word.zero(31n),shift_zero(31n)))
    case 1n++k WCon{+head,+tail}:
      +a = Word.shl.put(31n,head,Grid.fit(31n,k,tail))
      +b = Grid.fit(31n,1n+k,WCon{head,tail})
      W.u32(WCon{False{},a},WCon{False{},b},W.cons(31n,False{},a,b,fit_put(31n,k,head,tail)))

def shift_low_pad(open: Nat,+seen: Nat,+upper: Word(seen)) ->
  {U32.shln(U32{Grid.fit(32n,seen,upper)},open) == Laws.packed(open,seen,upper) : U32}:
  match open:
    case 0n: {==}
    case 1n++k:
      +src : U32 = U32{Grid.fit(32n,seen,upper)}
      +shifted = U32.shln(src,k)
      +pad = Laws.packed(k,seen,upper)
      Equal.trans(U32,U32.shl(shifted),U32.shl(pad),Laws.packed(1n+k,seen,upper),
        Equal.cong(U32,U32,U32.shl,shifted,pad,shift_low_pad(k,seen,upper)),
        shift_fit(Nat.add(k,seen),Laws.low_pad(k,seen,upper)))

def forbidden_word(+width: Nat,+open: Nat,+seen: Nat,upper: Word(seen)) -> Word(width):
  +full = Cells.low_mask(width,Nat.add(open,seen))
  +free = Cells.low_mask(width,open)
  +ones = Grid.fit(width,Nat.add(open,seen),Laws.low_pad(open,seen,upper))
  Word.and(width,Word.xor(width,full,free),Word.not(width,ones))

def empty_forbidden(n: Nat) ->
  {Word.and(n,Word.xor(n,Word.zero(n),Word.zero(n)),Word.not(n,Word.zero(n))) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++k: W.cons(k,False{},Word.and(k,Word.xor(k,Word.zero(k),Word.zero(k)),Word.not(k,Word.zero(k))),
      Word.zero(k),empty_forbidden(k))

def zero_window(n: Nat) -> {Cells.low_mask(n,0n) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def forbid_low_pad(width: Nat,open: Nat,+seen: Nat,+upper: Word(seen)) ->
  {forbidden_word(width,open,seen,upper) == Grid.fit(width,Nat.add(open,seen),Laws.low_pad(open,seen,Word.not(seen,upper))) : Word(width)}:
  match width open seen upper:
    case 0n _ _ _: {==}
    case 1n++k 1n++p +q _:
      +left = forbidden_word(k,p,q,upper)
      +right = Grid.fit(k,Nat.add(p,q),Laws.low_pad(p,q,Word.not(q,upper)))
      W.cons(k,False{},left,right,forbid_low_pad(k,p,q,upper))
    case 1n++k 0n 0n WNil{}: empty_forbidden(1n+k)
    case 1n++k 0n 1n++j WCon{+bit,+tail}:
      +right = Grid.fit(k,j,Word.not(j,tail))
      +left = forbidden_word(k,0n,j,tail)
      +typed = Word.and(k,Word.xor(k,Cells.low_mask(k,j),Word.zero(k)),Word.not(k,Grid.fit(k,j,tail)))
      W.cons(k,Bool.not(bit),typed,right,Equal.trans(Word(k),typed,left,right,
        Equal.cong(Word(k),Word(k),z => Word.and(k,Word.xor(k,Cells.low_mask(k,j),z),Word.not(k,Grid.fit(k,j,tail))),
          Word.zero(k),Cells.low_mask(k,0n),Equal.sym(Word(k),Cells.low_mask(k,0n),Word.zero(k),zero_window(k))),
        forbid_low_pad(k,0n,j,tail)))

def forbidden_native(+open: Nat,+seen: Nat,+upper: Word(seen)) ->
  {U32.and(U32.xor(Factors.window(Nat.add(open,seen)),Factors.window(open)),U32.not(Laws.packed(open,seen,upper))) ==
    Laws.packed(open,seen,Word.not(seen,upper)) : U32}:
  +rows = Nat.add(open,seen)
  +all : U32 = U32{Cells.low_mask(32n,rows)}
  +free : U32 = U32{Cells.low_mask(32n,open)}
  +not_one = U32.not(Laws.packed(open,seen,upper))
  +target = Laws.packed(open,seen,Word.not(seen,upper))
  %Equal.sym(U32,Factors.window(rows),all,Collapse.mask_exact(rows)) :
    {U32.and(U32.xor(_,Factors.window(open)),not_one) == target : U32}
  %Equal.sym(U32,Factors.window(open),free,Collapse.mask_exact(open)) :
    {U32.and(U32.xor(all,_),not_one) == target : U32}
  W.u32(forbidden_word(32n,open,seen,upper),Grid.fit(32n,rows,Laws.low_pad(open,seen,Word.not(seen,upper))),
    forbid_low_pad(32n,open,seen,upper))

def Laws.codec_row_sweep_native_fixed_masks(open,seen,upper,modulus,suffix,common,occupied,left,residue):
  +physical = Physical.flip(seen,upper)
  +current = Charge.pack_prefix(seen,0,upper)
  +column : U32 = U32{Grid.fit(32n,seen,physical)}
  +actual = U32.shln(current,open)
  +wanted = Laws.packed(open,seen,physical)
  +band = U32.xor(Factors.window(Nat.add(open,seen)),Factors.window(open))
  +same = Equal.trans(U32,actual,U32.shln(column,open),wanted,
    Equal.cong(U32,U32,b => U32.shln(b,open),current,column,Completed.physical_column(seen,upper)),
    shift_low_pad(open,seen,physical))
  %Equal.sym(U32,actual,wanted,same) :
    {Laws.Masks{_,U32.and(band,U32.not(_))} == Laws.physical(open,seen,upper) : Laws.Masks}
  Equal.cong(U32,Laws.Masks,x => Laws.Masks{wanted,x},U32.and(band,U32.not(wanted)),Laws.packed(open,seen,Word.not(seen,physical)),
    forbidden_native(open,seen,physical))
