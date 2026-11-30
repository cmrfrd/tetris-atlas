import Base
import ./CodecRoofForwardModel.bend as Model
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./CodecRoofForwardCountLaws.bend as Forward
import ./CodecRoofRawCountLaws.bend as Raw
import ./CodecRoofRepresentativeLaws.bend as Rep

# 152. Representative geometry through the forward word count

def project(+count: Nat,states: +List<Upper.Cursor>) -> +List<Upper.Cursor>:
  match states:
    case Nil{}: []
    case Con{head,tail}: Con{Rep.reduce(count,head),project(count,tail)}

def stages(+options: +List<+List<Upper.Byte>>,+catalog: +List<Game.Piece>) -> +List<Upper.Stage>:
  Upper.stages(options,Rep.checks(Frontier.assemble(catalog)))

def query(+depth: Nat,+read: U32,+cap: Nat,+catalog: +List<Game.Piece>) -> Raw.Query:
  Raw.Query{depth,read,cap,Rep.border(Frontier.assemble(catalog))}

def prefix_bytes(prefix: +List<Bool>) -> +List<+List<Upper.Byte>>:
  Upper.columns(Upper.masks(10n,prefix))

def prefix_stages(prefix: +List<Bool>) -> +List<Upper.Stage>:
  stages(prefix_bytes(prefix),Game.pieces())

# Guarantees: the representative forward schedule has exactly the mapped raw frontier, including multiplicity.
# Why it matters: the native program may store geometry representatives while still counting every original word.
law codec_roof_forward_representatives_exact:
  for +largest: Nat
  for +options: +List<+List<Upper.Byte>>
  for +catalog: +List<Game.Piece>
  for +states: +List<Upper.Cursor>
  for +cap: Nat
  for +enough: {Nat.is_le(32n,largest) == True{} : Bool}
  {project(1n+largest,Model.forward(Model.Physical{},stages(options,catalog),states,cap)) ==
    Model.forward(Model.Representatives{1n+largest},stages(options,catalog),project(1n+largest,states),cap) : +List<Upper.Cursor>}

# Guarantees: the direct raw histogram equals the forward terminal sum using the compiled placement representatives.
# Why it matters: the remaining merge proof can work with the grouped geometry and its original hole and parity labels.
law codec_roof_representative_histogram_exact:
  for +largest: Nat
  for +options: +List<+List<Upper.Byte>>
  for +catalog: +List<Game.Piece>
  for +cap: Nat
  for +depth: Nat
  for +read: U32
  for +enough: {Nat.is_le(32n,largest) == True{} : Bool}
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Raw.Ready(query(depth,read,cap,catalog),
    Forward.amount([],Model.forward(Model.Representatives{1n+largest},stages(options,catalog),[Upper.initial()],cap),
      query(depth,read,cap,catalog)),
    Raw.run(query(depth,read,cap,catalog),stages(options,catalog),Upper.head_options(stages(options,catalog)),
      Upper.initial(),Array.new(Nat,depth,0n)))

# Guarantees: the exact histogram correspondence holds for the production prefix masks, piece catalog and 33-shift representatives.
# Why it matters: this is the raw histogram to compare with the weighted native count for a codec prefix.
law codec_roof_prefix_representative_histogram:
  for +prefix: +List<Bool>
  for +cap: Nat
  for +depth: Nat
  for +read: U32
  for +scope: {Nat.is_le(depth,31n) == True{} : Bool}
  Raw.Ready(query(depth,read,cap,Game.pieces()),
    Forward.amount([],Model.forward(Model.Representatives{33n},prefix_stages(prefix),[Upper.initial()],cap),
      query(depth,read,cap,Game.pieces())),
    Raw.run(query(depth,read,cap,Game.pieces()),prefix_stages(prefix),Upper.head_options(prefix_stages(prefix)),
      Upper.initial(),Array.new(Nat,depth,0n)))
