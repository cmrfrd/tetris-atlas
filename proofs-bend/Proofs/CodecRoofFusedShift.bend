import Base
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./CodecRoofFusedShiftLaws.bend as Laws

def step(fits: Bool,ways: Nat,odd: Bool,holes: Nat,even: Digits.Number,uneven: Digits.Number,tail: +List<Weights.Bin>) ->
  {Weights.prepend_if(fits,Weights.shift_one(odd,holes,Digits.scale_weight(ways,even),Digits.scale_weight(ways,uneven)),tail) ==
    Weights.scaled_bin(fits,ways,odd,holes,even,uneven,tail) : +List<Weights.Bin>}:
  match fits:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_scaled_shift_exact(ways,bins,extra,odd,cap):
  match bins:
    case Nil{}: {==}
    case Con{Weights.Bin{+holes,+even,+uneven},+rest}:
      +new = Nat.add(holes,extra)
      +fits = Nat.is_le(new,cap)
      %Laws.codec_roof_scaled_shift_exact(ways,rest,extra,odd,cap) :
        {Weights.shift(Weights.scale_list(~Digits.scale_weight,ways,bins),extra,odd,cap) ==
          Weights.scaled_bin(fits,ways,odd,new,even,uneven,_) : +List<Weights.Bin>}
      step(fits,ways,odd,new,even,uneven,Weights.shift(Weights.scale_list(~Digits.scale_weight,ways,rest),extra,odd,cap))

def terminal(accept: Bool,+ways: Nat,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+cap: Nat,-histogram: Array<Digits.Number>) ->
  {Merge.terminal(~Digits.add,accept,Weights.scale_list(~Digits.scale_weight,ways,bins),holes,odd,cap,histogram) ==
    Merge.terminal_scaled(accept,ways,bins,holes,odd,cap,histogram) : Array<Digits.Number>}:
  match accept:
    case False{}: {==}
    case True{}:
      %Laws.codec_roof_scaled_shift_exact(ways,bins,holes,odd,cap) :
        {Merge.terminal(~Digits.add,True{},Weights.scale_list(~Digits.scale_weight,ways,bins),holes,odd,cap,histogram) ==
          Weights.emit_with(~Digits.add,_,histogram) : Array<Digits.Number>}
      {==}

def intermediate(+ways: Nat,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+cap: Nat,+remaining: Nat,
  +plan: Merge.Layout,+key: Merge.Key,-layer: Merge.Layer) ->
  {Merge.offer_shifted(~Weights.add,Weights.shift(Weights.scale_list(~Digits.scale_weight,ways,bins),holes,odd,cap),remaining,plan,key,layer) ==
    Merge.offer_shifted(~Weights.add,Weights.shift_scaled(ways,bins,holes,odd,cap),remaining,plan,key,layer) : Merge.Metered}:
  %Laws.codec_roof_scaled_shift_exact(ways,bins,holes,odd,cap) :
    {Merge.offer_shifted(~Weights.add,Weights.shift(Weights.scale_list(~Digits.scale_weight,ways,bins),holes,odd,cap),remaining,plan,key,layer) ==
      Merge.offer_shifted(~Weights.add,_,remaining,plan,key,layer) : Merge.Metered}
  {==}

def last(+ways: Nat,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+cap: Nat,+remaining: Nat,
  +accept: Bool,-histogram: Array<Digits.Number>) ->
  {Merge.Running{remaining,Merge.Last{Merge.terminal(~Digits.add,accept,Weights.scale_list(~Digits.scale_weight,ways,bins),holes,odd,cap,histogram)}} ==
    Merge.Running{remaining,Merge.Last{Merge.terminal_scaled(accept,ways,bins,holes,odd,cap,histogram)}} : Merge.Metered}:
  %terminal(accept,ways,bins,holes,odd,cap,histogram) :
    {Merge.Running{remaining,Merge.Last{Merge.terminal(~Digits.add,accept,Weights.scale_list(~Digits.scale_weight,ways,bins),holes,odd,cap,histogram)}} ==
      Merge.Running{remaining,Merge.Last{_}} : Merge.Metered}
  {==}

def more(+ways: Nat,+plan: Merge.Layout,+shapes: +List<Game.Shape>,
  +cap: Nat,+border: Frontier.Border,+key: Merge.Key,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+remaining: Nat,
  -layer: Merge.Layer) ->
  {Merge.emit(~Weights.add,Merge.More{layer},Merge.Step{plan,shapes,cap,border},key,
    Weights.scale_bins(~Digits.scale_weight,ways,bins),holes,odd,remaining) ==
    Merge.emit_scaled(ways,Merge.More{layer},Merge.Step{plan,shapes,cap,border},key,bins,holes,odd,remaining) : Merge.Metered}:
  match ways:
    case 1n: {==}
    case 0n: intermediate(0n,bins,holes,odd,cap,remaining,plan,key,layer)
    case 2n+k: intermediate(2n+k,bins,holes,odd,cap,remaining,plan,key,layer)

def final(+ways: Nat,+plan: Merge.Layout,+shapes: +List<Game.Shape>,
  +cap: Nat,+border: Frontier.Border,+key: Merge.Key,+bins: +List<Weights.Bin>,+holes: Nat,+odd: Bool,+remaining: Nat,
  -histogram: Array<Digits.Number>) ->
  {Merge.emit(~Weights.add,Merge.Last{histogram},Merge.Step{plan,shapes,cap,border},key,
    Weights.scale_bins(~Digits.scale_weight,ways,bins),holes,odd,remaining) ==
    Merge.emit_scaled(ways,Merge.Last{histogram},Merge.Step{plan,shapes,cap,border},key,bins,holes,odd,remaining) : Merge.Metered}:
  match ways:
    case 1n: {==}
    case 0n: last(0n,bins,holes,odd,cap,remaining,Upper.terminal(Merge.cursor(key),cap,border),histogram)
    case 2n+k: last(2n+k,bins,holes,odd,cap,remaining,Upper.terminal(Merge.cursor(key),cap,border),histogram)

def Laws.codec_roof_fused_emit_exact(ways,target,step,key,bins,holes,odd,remaining):
  match target step:
    case Merge.More{layer} Merge.Step{plan,shapes,cap,border}:
      more(ways,plan,shapes,cap,border,key,bins,holes,odd,remaining,layer)
    case Merge.Last{histogram} Merge.Step{plan,shapes,cap,border}:
      final(ways,plan,shapes,cap,border,key,bins,holes,odd,remaining,histogram)
