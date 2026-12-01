import Base
import ../Tetris/BoardCodec.bend as Codec
import ./CodecRoofWordPrefixLaws.bend as Prefix
import ./CodecWordPopulationLaws.bend as Words

# 283. Exact capacity from prefix-observed words

# Accumulate the physical prefix in visit order.
def forward(route: Words.Route,rest: +List<Bool>) -> +List<Bool>:
  match route:
    case Words.Root{}: rest
    case Words.Branch{bit,parent}: forward(parent,Con{bit,rest})

def AllObserved(+route: Words.Route,+left: Nat,items: +List<Word(Words.full_size(route,left))>) -> Type:
  match items:
    case Nil{}: Unit
    case Con{head,tail}: {Prefix.observe(Words.full_size(route,left),head,forward(route,[])) == True{} : Bool} & AllObserved(route,left,tail)

# Guarantees: if every source word observes the selected prefix, the exact reference interval count equals the original population length.
# Why it matters: removal counts made with physical prefix masks can be used as prefix interval weights.
law codec_roof_word_interval_count:
  for ~D: Data
  for ~width: Nat
  for ~rule: D -> +List<Bool> -> Bool
  for ~boards: Words.Boards(~D)
  for ~known: Words.Known(~D,~width,~Words.read_word(~D,~rule),~boards)
  for +left: Nat
  for +route: Words.Route
  for +context: D
  for at_width: {Words.full_size(route,left) == width : Nat}
  for observed: AllObserved(route,left,boards(Words.full_size(route,left),context))
  {List.length(&2,Word(Words.full_size(route,left)),boards(Words.full_size(route,left),context)) ==
    Codec.count(left,Codec.build(~D,~rule,left,context,Words.seen(route))) : Nat}
