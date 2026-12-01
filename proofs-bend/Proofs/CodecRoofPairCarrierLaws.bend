import Base
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofLowerCarrierLaws.bend as Lower

# 232. Whole-board reconstruction of materialized roof pairs

def pack(+rows: Nat,+width: Nat,bands: Bands.Bands<width,rows,8n>) -> Pairs.BandPair:
  Bands.Bands{lower,upper} = bands
  Pairs.BandPair{Lower.erase(rows,width,lower),Grid.native_columns(width,8n,upper)}

def project(+rows: Nat,+width: Nat,board: Grid.Grid(width,Nat.add(rows,8n))) -> Pairs.BandPair:
  pack(rows,width,Bands.split(width,rows,8n,board))

def upper_grid(width: Nat,raw: +List<U32>) -> Grid.Grid(width,8n):
  match width raw:
    case 0n _: Unit{}
    case 1n+k Nil{}: Grid.Line{Word.zero(8n),upper_grid(k,[])}
    case 1n+k Con{U32{column},tail}: Grid.Line{Grid.fit(8n,32n,column),upper_grid(k,tail)}

def unpack(+rows: Nat,+width: Nat,raw: Pairs.BandPair) -> Bands.Bands<width,rows,8n>:
  Pairs.BandPair{lower,upper} = raw
  Bands.Bands{Lower.restore(rows,width,lower),upper_grid(width,upper)}

def reconstruct(+rows: Nat,+width: Nat,raw: Pairs.BandPair) -> Grid.Grid(width,Nat.add(rows,8n)):
  Bands.join(width,rows,8n,unpack(rows,width,raw))

# Guarantees: reconstructing the pair projected from any grid recovers every cell and the original dimensions.
# Why it matters: the full-board projection is injective on physical boards, so one raw pair identifies at most one full board.
law codec_roof_pair_board_roundtrip:
  for +rows: Nat
  for +width: Nat
  for +board: Grid.Grid(width,Nat.add(rows,8n))
  {reconstruct(rows,width,project(rows,width,board)) == board : Grid.Grid(width,Nat.add(rows,8n))}

def Reconstructed(+size: Lower.Size,+raw: Pairs.BandPair) -> Data:
  Lower.Size{rows,width} = size
  Sigma<&2,&2,Grid.Grid(width,Nat.add(rows,8n)),board => {project(rows,width,board) == raw : Pairs.BandPair}>

# Guarantees: the deterministic reconstruction of a represented pair projects to exactly the same raw pair.
# Why it matters: the list's reconstruction witnesses certify the same inverse used for every pair, enabling cardinality transport.
law codec_roof_pair_raw_roundtrip:
  for +rows: Nat
  for +width: Nat
  for +raw: Pairs.BandPair
  for represented: Reconstructed(Lower.Size{rows,width},raw)
  {project(rows,width,reconstruct(rows,width,raw)) == raw : Pairs.BandPair}

# Guarantees: every pair in the actual ten-column prefix enumeration reconstructs a rectangular full board whose projected pair is the same raw pair.
# Why it matters: the reference prefix count measures recoverable cell assignments, with no loss of bits during the band join.
law codec_roof_full_pair_carriers:
  for +prefix: +List<Bool>
  for +rows: Nat
  for +cap: Nat
  Lower.All(~Lower.Size,~Pairs.BandPair,~Reconstructed,Lower.Size{rows,10n},
    Pairs.all_pairs(prefix,rows,10n,cap,Upper.masks(10n,prefix)))
