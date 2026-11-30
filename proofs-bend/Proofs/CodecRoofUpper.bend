import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofUpperLaws.bend as Laws
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecHistogram.bend as HistProofs
import ./CodecHistogramLaws.bend as Hist
import ./CodecPacked.bend as Pack
import ../Tetris/Game.bend as Game
import ./CodecCapBound.bend as Sum
import ./CodecWide.bend as W
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Order
import ./CodecRowSweep.bend as Range
import ./Bits.bend as Bits
import ./Equality.bend as Logic

def Laws.codec_roof_upper_choices_split(domain, shapes, suffix, first, second, cursor, cap, border, counts):
  match first:
    case Nil{}: {==}
    case Con{head, tail}:
      Laws.codec_roof_upper_choices_split(domain, shapes, suffix, tail, second, cursor, cap, border,
        Upper.continue_if(Frontier.possible(Upper.window(cursor, head), shapes), counts,
          table => Upper.count_words(suffix, Upper.head_options(suffix), Upper.join(cursor, head), cap, border, table)))

# The remainder accumulator does not depend on the already-completed quotient.
def same_remainder(+n: Nat, +room: Nat, +first: Nat, +second: Nat, +r: Nat) ->
  {Nat.mod.go(Nat.divmod.go(n, room, first, r)) == Nat.mod.go(Nat.divmod.go(n, room, second, r)) : Nat}:
  match n room:
    case 0n _: {==}
    case 1n+k 0n: same_remainder(k, r, 1n+first, 1n+second, 0n)
    case 1n+k 1n+p: same_remainder(k, p, first, second, 1n+r)

def parity_pair(n: Nat) -> {Nat.mod(2n+n, 2n) == Nat.mod(n, 2n) : Nat}:
  same_remainder(n, 1n, 1n, 0n, 0n)

def Laws.codec_roof_upper_parity_step(prior, added):
  match prior:
    case 0n: {==}
    case 1n: {==}
    case 2n+k:
      +reduced = Nat.mod(Nat.add(Nat.mod(k, 2n), added), 2n)
      +same = Nat.mod(Nat.add(k, added), 2n)
      Equal.trans(Nat, Nat.mod(Nat.add(Nat.mod(2n+k, 2n), added), 2n), reduced, Nat.mod(2n+Nat.add(k, added), 2n),
        Equal.cong(Nat, Nat, cells => Nat.mod(Nat.add(cells, added), 2n), Nat.mod(2n+k, 2n), Nat.mod(k, 2n), parity_pair(k)),
        Equal.trans(Nat, reduced, same, Nat.mod(2n+Nat.add(k, added), 2n), Laws.codec_roof_upper_parity_step(k, added),
          Equal.sym(Nat, Nat.mod(2n+Nat.add(k, added), 2n), same, parity_pair(Nat.add(k, added)))))

def holes(+bits: U32) -> Nat:
  Nat.sub(Game.height(bits),U32.popcount(bits))

def checked(left: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n++k: Bool.and(Nat.is_le(holes(U32.from_nat(16n+k)),7n),checked(k))

def include(fits: Bool, +bits: U32, +tail: +List<Upper.Byte>,
  +head_ok: {Nat.is_le(holes(bits),7n) == True{} : Bool}, tail_ok: {Laws.bounded(tail) == True{} : Bool}) ->
  {Laws.bounded(Upper.keep_byte(fits,bits,tail)) == True{} : Bool}:
  match fits:
    case False{}: tail_ok
    case True{}:
      +head = Nat.is_le(holes(bits),7n)
      Equal.trans(Bool,Bool.and(head,Laws.bounded(tail)),Laws.bounded(tail),True{},
        Equal.cong(Bool,Bool,ok => Bool.and(ok,Laws.bounded(tail)),head,True{},head_ok),tail_ok)

def options(+left: Nat, +yes: U32, +no: U32, +all_ok: {checked(left) == True{} : Bool}) ->
  {Laws.bounded(Upper.options(left,yes,no)) == True{} : Bool}:
  match left:
    case 0n: {==}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      +ok = Nat.is_le(holes(bits),7n)
      include(Upper.matches(bits,yes,no),bits,Upper.options(k,yes,no),
        Logic.and_left(ok,checked(k),all_ok),options(k,yes,no,Logic.and_right(ok,checked(k),all_ok)))

def Laws.codec_roof_upper_options_bounded(yes,no):
  options(240n,yes,no,{==})

def with_column_spent(+cursor: Upper.Cursor, representative: U32, +byte: Upper.Byte) ->
  {Laws.spent(Upper.with_column(cursor,representative,byte)) == Nat.add(Laws.spent(cursor),Laws.byte_cost(byte)) : Nat}:
  match cursor byte:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} Upper.Byte{_,_,_}: {==}

def next_bound(+cursor: Upper.Cursor, +head: Upper.Byte, +rest: +List<Upper.Byte>,
  head_ok: {Nat.is_le(Laws.byte_cost(head),7n) == True{} : Bool},
  tail_ok: {Nat.is_le(Laws.spent(Laws.append_word(rest,Upper.join(cursor,head))),Nat.add(Laws.spent(Upper.join(cursor,head)),Laws.cost_limit(rest))) == True{} : Bool}) ->
  {Nat.is_le(Laws.spent(Laws.append_word(Con{head,rest},cursor)),Nat.add(Laws.spent(cursor),Laws.cost_limit(Con{head,rest}))) == True{} : Bool}:
  +start = Laws.spent(cursor)
  +added = Laws.byte_cost(head)
  +tail = Laws.cost_limit(rest)
  +current = Laws.spent(Laws.append_word(rest,Upper.join(cursor,head)))
  +middle = Nat.add(Nat.add(start,added),tail)
  +first = Equal.cong(Nat,Nat,used => Nat.add(used,tail),Laws.spent(Upper.join(cursor,head)),Nat.add(start,added),
    with_column_spent(cursor,Upper.physical(head),head))
  +second = A.le_trans(middle,Nat.add(start,Nat.add(added,tail)),Nat.add(start,Nat.add(7n,tail)),
    A.le_right(middle,middle,Nat.add(start,Nat.add(added,tail)),A.add_assoc(start,added,tail),A.le_refl(middle)),
    Sum.plus_le(start,Nat.add(added,tail),start,Nat.add(7n,tail),A.le_refl(start),
      Sum.plus_le(added,tail,7n,tail,head_ok,A.le_refl(tail))))
  A.le_trans(current,middle,Nat.add(start,Nat.add(7n,tail)),A.le_right(current,Nat.add(Laws.spent(Upper.join(cursor,head)),tail),middle,first,tail_ok),second)

def Laws.codec_roof_upper_cursor_bounded(word,cursor,fits):
  match word:
    case Nil{}: A.le_right(Laws.spent(cursor),Laws.spent(cursor),Nat.add(Laws.spent(cursor),0n),
      Equal.sym(Nat,Nat.add(Laws.spent(cursor),0n),Laws.spent(cursor),A.add_zero(Laws.spent(cursor))),A.le_refl(Laws.spent(cursor)))
    case Con{+head,+tail}:
      +head_ok = Nat.is_le(Laws.byte_cost(head),7n)
      +rest_ok = Laws.bounded(tail)
      next_bound(cursor,head,tail,Logic.and_left(head_ok,rest_ok,fits),Laws.codec_roof_upper_cursor_bounded(tail,Upper.join(cursor,head),Logic.and_right(head_ok,rest_ok,fits)))

def twice(+n: Nat) -> {Nat.mul(2n,1n+n) == 2n+Nat.mul(n,2n) : Nat}:
  Equal.trans(Nat,Nat.mul(2n,1n+n),Nat.mul(1n+n,2n),2n+Nat.mul(n,2n),
    Order.mul_comm(2n,1n+n),{==})

def address_le(+cap: Nat,+holes: Nat,+residue: Nat,
  limit: {Nat.is_le(holes,Nat.min(70n,cap)) == True{} : Bool},
  bit: {Nat.is_le(residue,1n) == True{} : Bool}) ->
  {Nat.is_le(1n+Nat.add(Nat.mul(holes,2n),residue),Upper.spectrum_slots(cap)) == True{} : Bool}:
  +maximum = Nat.min(70n,cap)
  +mass = Nat.mul(maximum,2n)
  +offset = Nat.add(Nat.mul(holes,2n),residue)
  +joined = Nat.add(mass,1n)
  +before = Sum.plus_le(Nat.mul(holes,2n),residue,mass,1n,Pack.mul_right(holes,maximum,2n,limit),bit)
  +moved = A.le_right(offset,joined,1n+mass,A.add_comm(mass,1n),before)
  A.le_right(1n+offset,2n+mass,Upper.spectrum_slots(cap),
    Equal.sym(Nat,Upper.spectrum_slots(cap),2n+mass,twice(maximum)),moved)

def small(+cap: Nat) -> {Nat.is_le(Upper.spectrum_slots(cap),Bits.word_range(8n)) == True{} : Bool}:
  +maximum = Nat.min(70n,cap)
  A.le_trans(Upper.spectrum_slots(cap),142n,Bits.word_range(8n),
    W.mul_fixed(2n,1n+maximum,71n,A.min_le_l(70n,cap)),{==})

def Laws.codec_roof_upper_bucket_exact(cap,holes,cells,capped,geometric):
  +slot = Upper.bucket(holes,cells)
  +size = Upper.spectrum_slots(cap)
  +within = address_le(cap,holes,Nat.mod(cells,2n),A.min_lower(holes,70n,cap,geometric,capped),W.division_remainder_fits(1n,cells))
  (within,Bits.u32_from_nat_exact(slot,Range.bounded_native_slot(8n,24n,32n,slot,size,{==},within,small(cap))))

def terminal_within(+cursor: Upper.Cursor, +cap: Nat, +border: Frontier.Border,
  accepted: {Upper.terminal(cursor,cap,border) == True{} : Bool}) ->
  {Nat.is_le(Laws.spent(cursor),cap) == True{} : Bool}:
  match cursor:
    case Upper.Cursor{+tail,+runs,+common,+occupied,+used,_}:
      +rows = Bool.and(U32.is_zero(common),U32.is_eq(occupied,255))
      +holes = Nat.is_le(used,cap)
      +rest = Bool.and(Frontier.separated(runs),Bool.not(Upper.at_wall(tail,border)))
      Logic.and_left(holes,rest,Logic.and_right(rows,Bool.and(holes,rest),accepted))

def bounded_native(+cap: Nat,+used: Nat,+cells: Nat,
  step: {Nat.is_le(1n+Upper.bucket(used,cells),Upper.spectrum_slots(cap)) == True{} : Bool} &
    {U32.to_nat(U32.from_nat(Upper.bucket(used,cells))) == Upper.bucket(used,cells) : Nat}) ->
  {Nat.is_le(1n+U32.to_nat(U32.from_nat(Upper.bucket(used,cells))),Upper.spectrum_slots(cap)) == True{} : Bool} &
  {U32.to_nat(U32.from_nat(Upper.bucket(used,cells))) == Upper.bucket(used,cells) : Nat}:
  (fits,+exact) = step
  +index = Upper.bucket(used,cells)
  +actual = U32.to_nat(U32.from_nat(index))
  (A.le_left(1n+index,1n+actual,Upper.spectrum_slots(cap),
    Equal.cong(Nat,Nat,a => 1n+a,index,actual,Equal.sym(Nat,actual,index,exact)),fits),exact)

def bucket_at(+cursor: Upper.Cursor, +cap: Nat,
  capped: {Nat.is_le(Laws.spent(cursor),cap) == True{} : Bool},
  geometric: {Nat.is_le(Laws.spent(cursor),70n) == True{} : Bool}) ->
  {Nat.is_le(1n+U32.to_nat(Upper.bucket_of(cursor)),Upper.spectrum_slots(cap)) == True{} : Bool} &
  {U32.to_nat(Upper.bucket_of(cursor)) == Upper.bucket(Laws.spent(cursor),Laws.parity(cursor)) : Nat}:
  match cursor:
    case Upper.Cursor{_,_,_,_,+used,+cells}:
      bounded_native(cap,used,cells,Laws.codec_roof_upper_bucket_exact(cap,used,cells,capped,geometric))

def ten_columns(+word: +List<Upper.Byte>, limit: {Nat.is_le(List.length(&2,Upper.Byte,word),10n) == True{} : Bool},
  allowed: {Laws.bounded(word) == True{} : Bool}) -> {Nat.is_le(Laws.spent(Laws.append_word(word,Upper.initial())),70n) == True{} : Bool}:
  A.le_trans(Laws.spent(Laws.append_word(word,Upper.initial())),Laws.cost_limit(word),70n,
    Laws.codec_roof_upper_cursor_bounded(word,Upper.initial(),allowed),Pack.mul_right(List.length(&2,Upper.Byte,word),10n,7n,limit))

def accepted_deposit(+cursor: Upper.Cursor,+cap: Nat,+border: Frontier.Border,-table: Array<Nat>,
  accepted: {Upper.terminal(cursor,cap,border) == True{} : Bool}, step: Hist.Deposit(~Nat,~Laws.increment,table,Upper.bucket_of(cursor),1n)) ->
  Laws.TerminalDeposit(cursor,cap,border,table):
  (written,(+old,(+read,deposit,model))) = step
  +index = Upper.bucket_of(cursor)
  +same = Equal.cong(Array<Nat> & Nat,Array<Nat>,entry => Upper.revise(index,entry),
    Array.get(Nat,table,index),(table,old),read)
  +scalar = Equal.cong(Array<Nat> & Nat,Array<Nat>,entry => Sweep.sum_at(~Nat,~Laws.increment,index,1n,entry),
    Array.get(Nat,table,index),(table,old),read)
  (written,(Equal.trans(Array<Nat>,Upper.complete(cursor,cap,border,table),Upper.add_if(True{},index,table),written,
    Equal.cong(Bool,Array<Nat>,valid => Upper.add_if(valid,index,table),Upper.terminal(cursor,cap,border),True{},accepted),
    Equal.trans(Array<Nat>,Upper.add_if(True{},index,table),Array.set(Nat,table,index,1n+old),written,same,
      Equal.trans(Array<Nat>,Array.set(Nat,table,index,1n+old),Sweep.add_mass(~Nat,~Laws.increment,index,1n,table),written,
        Equal.sym(Array<Nat>,Sweep.add_mass(~Nat,~Laws.increment,index,1n,table),Array.set(Nat,table,index,1n+old),scalar),deposit))),model))

def finish_terminal(+cursor: Upper.Cursor,+cap: Nat,+border: Frontier.Border,
  route: {Nat.is_le(1n+U32.to_nat(Upper.bucket_of(cursor)),Upper.spectrum_slots(cap)) == True{} : Bool} &
    {U32.to_nat(Upper.bucket_of(cursor)) == Upper.bucket(Laws.spent(cursor),Laws.parity(cursor)) : Nat},
  -table: Array<Nat>, proof: Laws.TerminalDeposit(cursor,cap,border,table)) ->
  {Nat.is_le(1n+U32.to_nat(Upper.bucket_of(cursor)),Upper.spectrum_slots(cap)) == True{} : Bool} &
  Laws.TerminalDeposit(cursor,cap,border,table):
  (fits,exact) = route
  (fits,proof)

def Laws.codec_roof_upper_terminal_deposit(word,cap,border,length_ok,all_bounded,accepted,table):
  +cursor = Laws.append_word(word,Upper.initial())
  finish_terminal(cursor,cap,border,bucket_at(cursor,cap,terminal_within(cursor,cap,border,accepted),ten_columns(word,length_ok,all_bounded)),
    table,accepted_deposit(cursor,cap,border,table,accepted,Hist.codec_histogram_deposit_exact(~Nat,~Laws.increment,Upper.bucket_of(cursor),1n,table)))
