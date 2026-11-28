import Base
import ./BoardCodecLaws.bend as Rank
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecHoleFree.bend as H

# 23. Hole-free column compiler

def NoWord(+n: Nat, table: C.Table<n>) -> Data:
  match n table:
    case 0n C.Table{total, accepted}: {accepted == False{} : Bool}
    case 1n+k C.Table{total, C.Fork{zero, one}}:
      Sigma<&2, &2, NoWord(k, zero), _ => NoWord(k, one)>

def ForcedChecked(+n: Nat, pair: H.Forced<n>) -> Data:
  H.Forced{+good, +dead} = pair
  Sigma<&2, &2, Rank.Counted(n, good), _ => Rank.Counted(n, dead)>

def LayerChecked(+n: Nat, layer: H.Layer<n>) -> Data:
  H.Layer{+dead, +even, +odd, +need_even, +need_odd} = layer
  Sigma<&2, &2, Rank.Counted(n, dead), _ =>
    Sigma<&2, &2, NoWord(n, dead), _ =>
      Sigma<&2, &2, Rank.Counted(n, even), _ =>
        Sigma<&2, &2, Rank.Counted(n, odd), _ =>
          Sigma<&2, &2, Rank.Counted(n, need_even), _ => Rank.Counted(n, need_odd)>>>>>

# Each physical column in the word is an initial run of zeros followed by
# a run of ones. Read it independently of the compiler's table layout.
def take_ones(+rows: Nat, -n: Nat, word: Word(Nat.add(rows, n))) -> Maybe<&2, Word(n)>:
  match rows word:
    case 0n rest: Some{rest}
    case 1n+r WCon{False{}, tail}: None{}
    case 1n+r WCon{True{}, tail}: take_ones(r, n, tail)

type Parsed<-n: Nat> is Data:
  Column{odd: Bool, empty: Bool, rest: Word(n)}

def positive(-n: Nat, odd: Bool, taken: Maybe<&2, Word(n)>) -> Maybe<&2, Parsed<n>>:
  match taken:
    case None{}: None{}
    case Some{tail}: Some{Column{odd, False{}, tail}}

def parse(+rows: Nat, -n: Nat, odd_height: Bool, word: Word(Nat.add(rows, n))) -> Maybe<&2, Parsed<n>>:
  match rows word:
    case 0n rest: Some{Column{False{}, True{}, rest}}
    case 1n+r WCon{False{}, tail}: parse(r, n, Bool.not(odd_height), tail)
    case 1n+r WCon{True{}, tail}: positive(n, odd_height, take_ones(r, n, tail))

def remaining_need(need: Bool, empty: Bool) -> Bool:
  match empty:
    case False{}: need
    case True{}: False{}

def check_parsed(-n: Nat, parsed: Maybe<&2, Parsed<n>>, odd: Bool, need: Bool, next: Bool -> Bool -> Word(n) -> Bool) -> Bool:
  match parsed:
    case None{}: False{}
    case Some{Column{column_odd, empty, tail}}: next(H.flip(odd, column_odd), remaining_need(need, empty), tail)

def spec(+columns: Nat, +rows: Nat, odd: Bool, need: Bool,
  word: Word(Nat.mul(columns, rows))) -> Bool:
  match columns:
    case 0n: Bool.and(Bool.not(odd), Bool.not(need))
    case 1n+c:
      check_parsed(Nat.mul(c, rows), parse(rows, Nat.mul(c, rows), H.parity(rows), word), odd, need,
        parity => unseen => tail => spec(c, rows, parity, unseen, tail))

# Guarantees: every column suffix state built by the shared compiler has recursively exact counts, and its dead state accepts nothing.
# Why it matters: reusable suffix tables can use the generic dense rank and select proofs.
law codec_holefree_layers_counted:
  for +columns: Nat
  for +rows: Nat
  LayerChecked(Nat.mul(columns, rows), H.layers(columns, rows))

# Guarantees: a compiled suffix accepts exactly the fixed-length words with solid columns, the requested parity, and an empty column when required.
# Why it matters: the compiler cannot obtain smaller tables by changing the represented board language.
law codec_holefree_language_exact:
  for +columns: Nat
  for +rows: Nat
  for +odd: Bool
  for +need_empty: Bool
  for +word: Word(Nat.mul(columns, rows))
  {C.accepted(Nat.mul(columns, rows), H.choose(Nat.mul(columns, rows), H.layers(columns, rows), odd, need_empty), word) ==
    spec(columns, rows, odd, need_empty, word) : Bool}

# Guarantees: the shared zero-hole root has recursively exact completion counts.
# Why it matters: both inverse laws and the minimum ID capacity apply to the actual reusable root.
law codec_holefree_root_counted:
  for +columns: Nat
  for +rows: Nat
  Rank.Counted(Nat.mul(columns, rows), H.build(columns, rows))

# Guarantees: on the actual hole-free root, exact ranking rejects nonmembers, and every accepted word has an in-range ID that decodes to that word.
# Why it matters: the shared builder can replace the exhaustive construction without changing the dense codec contract.
law codec_holefree_rank_exact:
  for +columns: Nat
  for +rows: Nat
  for +word: Word(Nat.mul(columns, rows))
  Rank.Encoding(Nat.mul(columns, rows), H.build(columns, rows), word,
    C.rank(Nat.mul(columns, rows), H.build(columns, rows), word))

# Guarantees: the shared root decodes exactly its dense ID interval and every decoded word ranks back to its original ID.
# Why it matters: no admitted height combination creates an unused or aliased integer.
law codec_holefree_select_exact:
  for +columns: Nat
  for +rows: Nat
  for +id: Nat
  Rank.Decoding(Nat.mul(columns, rows), H.build(columns, rows), id,
    C.select(Nat.mul(columns, rows), H.build(columns, rows), id))
