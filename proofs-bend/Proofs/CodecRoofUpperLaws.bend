import Base
import ./CodecHistogramLaws.bend as Hist
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game

# 98. Partitioning upper-word enumeration

# Guarantees: two consecutive disjoint groups of choices can thread their counts through the same array as a single joined group.
# Why it matters: prefix branches and independent shards can split the bounded enumeration without skipping a choice or changing its contribution.
law codec_roof_upper_choices_split:
  for +domain: +List<Upper.Byte>
  for +shapes: +List<Game.Shape>
  for +suffix: +List<Upper.Stage>
  for +first: +List<Upper.Byte>
  for +second: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +cap: Nat
  for +border: Frontier.Border
  for counts: Array<Nat>
  {Upper.count_words(Con{Upper.Stage{domain, shapes}, suffix}, List.append(&2, Upper.Byte, first, second), cursor, cap, border, counts) ==
    Upper.count_words(Con{Upper.Stage{domain, shapes}, suffix}, second, cursor, cap, border, Upper.count_words(Con{Upper.Stage{domain, shapes}, suffix}, first, cursor, cap, border, counts)) : Array<Nat>}

# Guarantees: storing only the accumulated occupied-cell parity preserves the exact residue after every appended column.
# Why it matters: the rolling state and the lower-row query can use one bit for the upper occupancy total.
law codec_roof_upper_parity_step:
  for +prior: Nat
  for +added: Nat
  {Nat.mod(Nat.add(Nat.mod(prior, 2n), added), 2n) == Nat.mod(Nat.add(prior, added), 2n) : Nat}

# 113. Bounded upper histogram deposits

def byte_cost(byte: Upper.Byte) -> Nat:
  Upper.Byte{_,holes,_} = byte
  holes

def bounded(choices: +List<Upper.Byte>) -> Bool:
  match choices:
    case Nil{}: True{}
    case Con{head,tail}: Bool.and(Nat.is_le(byte_cost(head),7n),bounded(tail))

def spent(cursor: Upper.Cursor) -> Nat:
  Upper.Cursor{_,_,_,_,used,_} = cursor
  used

def append_word(word: +List<Upper.Byte>, cursor: Upper.Cursor) -> Upper.Cursor:
  match word:
    case Nil{}: cursor
    case Con{head,tail}: append_word(tail,Upper.join(cursor,head))

def cost_limit(word: +List<Upper.Byte>) -> Nat:
  Nat.mul(List.length(&2,Upper.Byte,word),7n)

def parity(cursor: Upper.Cursor) -> Nat:
  Upper.Cursor{_,_,_,_,_,cells} = cursor
  cells

def increment(saved: Nat, _: Nat) -> Nat:
  1n+saved

def TerminalDeposit(+cursor: Upper.Cursor,+cap: Nat,+border: Frontier.Border,-table: Array<Nat>) -> Type:
  Sigma<&1,&1,Array<Nat>,written =>
    {Upper.complete(cursor,cap,border,table) == written : Array<Nat>} &
    {Hist.edit(~Nat,~increment,Upper.bucket_of(cursor),1n,table) == written : Array<Nat>}>

# Guarantees: every upper byte selected by any required and forbidden masks has at most seven holes.
# Why it matters: the theorem covers the complete native 16–255 byte domain, including row-correction masks.
law codec_roof_upper_options_bounded:
  for +yes: U32
  for +no: U32
  {bounded(Upper.options(240n,yes,no)) == True{} : Bool}

# Guarantees: advancing the actual upper cursor through bounded bytes spends at most seven holes per appended column.
# Why it matters: a ten-column word therefore fits the geometric cap of 70 upper holes.
law codec_roof_upper_cursor_bounded:
  for +word: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +fits: {bounded(word) == True{} : Bool}
  {Nat.is_le(spent(append_word(word,cursor)),Nat.add(spent(cursor),cost_limit(word))) == True{} : Bool}

# Guarantees: a count within both the hole cap and the 70-hole geometric bound has a reserved bucket, and its native address conversion is exact.
# Why it matters: occupied-cell parity uses the two adjacent entries of each logical hole bucket.
law codec_roof_upper_bucket_exact:
  for +cap: Nat
  for +holes: Nat
  for +cells: Nat
  for capped: {Nat.is_le(holes,cap) == True{} : Bool}
  for geometric: {Nat.is_le(holes,70n) == True{} : Bool}
  {Nat.is_le(1n+Upper.bucket(holes,cells),Upper.spectrum_slots(cap)) == True{} : Bool} &
  {U32.to_nat(U32.from_nat(Upper.bucket(holes,cells))) == Upper.bucket(holes,cells) : Nat}

# Guarantees: an accepted word of up to ten bounded upper bytes has an in-range logical bucket and increments the leaf selected by the table's address mask.
# Why it matters: the direct upper enumeration contributes one unit for each accepted completion.
law codec_roof_upper_terminal_deposit:
  for +word: +List<Upper.Byte>
  for +cap: Nat
  for +border: Frontier.Border
  for length_ok: {Nat.is_le(List.length(&2,Upper.Byte,word),10n) == True{} : Bool}
  for all_bounded: {bounded(word) == True{} : Bool}
  for +accepted: {Upper.terminal(append_word(word,Upper.initial()),cap,border) == True{} : Bool}
  for table: Array<Nat>
  {Nat.is_le(1n+U32.to_nat(Upper.bucket_of(append_word(word,Upper.initial()))),Upper.spectrum_slots(cap)) == True{} : Bool} &
  TerminalDeposit(append_word(word,Upper.initial()),cap,border,table)
