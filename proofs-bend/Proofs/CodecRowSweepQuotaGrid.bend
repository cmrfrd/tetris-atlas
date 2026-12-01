import Base
import ./Arithmetic.bend as A
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecQuotaRange.bend as RangeProof
import ./CodecQuotaRangeLaws.bend as Range
import ./CodecQuery.bend as Sum
import ./CodecRowSweepQuotaGridLaws.bend as Laws

def gated_sum(gate: Bool,+a: Nat,+b: Nat) ->
  {Nat.add(Bool.pick(Nat,gate,a,0n),Bool.pick(Nat,gate,b,0n)) == Bool.pick(Nat,gate,Nat.add(a,b),0n) : Nat}:
  match gate:
    case False{}: {==}
    case True{}: {==}

def nested_gate(gate: Bool,+other: Bool,+value: Nat) ->
  {Bool.pick(Nat,Bool.and(gate,other),value,0n) == Bool.pick(Nat,gate,Bool.pick(Nat,other,value,0n),0n) : Nat}:
  match gate:
    case False{}: {==}
    case True{}: {==}

def open_select(+left: Nat,+first: Nat,+dropped: Nat,+needle_drop: Nat,+needle_open: Nat,+value: Nat) ->
  {Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.open_range(left,first,dropped),Laws.Target{needle_drop,needle_open,value}) ==
    Bool.pick(Nat,Nat.is_eq(dropped,needle_drop),Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(left,first),Range.Target{needle_open,value}),0n) : Nat}:
  match left:
    case 0n:
      +gate = Nat.is_eq(dropped,needle_drop)
      +hit = Nat.is_eq(first,needle_open)
      +single = Bool.pick(Nat,Bool.and(gate,hit),value,0n)
      +open_value = Bool.pick(Nat,hit,value,0n)
      Equal.trans(Nat,Nat.add(single,0n),single,Bool.pick(Nat,gate,Nat.add(open_value,0n),0n),A.add_zero(single),
        Equal.trans(Nat,single,Bool.pick(Nat,gate,open_value,0n),Bool.pick(Nat,gate,Nat.add(open_value,0n),0n),
          nested_gate(gate,hit,value),
          Equal.cong(Nat,Nat,n => Bool.pick(Nat,gate,n,0n),open_value,Nat.add(open_value,0n),
            Equal.sym(Nat,Nat.add(open_value,0n),open_value,A.add_zero(open_value)))))
    case 1n++k:
      +gate = Nat.is_eq(dropped,needle_drop)
      +hit = Nat.is_eq(first,needle_open)
      +one = Bool.pick(Nat,hit,value,0n)
      +more = Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(k,1n+first),Range.Target{needle_open,value})
      +head = Bool.pick(Nat,Bool.and(gate,hit),value,0n)
      +tail = Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.open_range(k,1n+first,dropped),Laws.Target{needle_drop,needle_open,value})
      +x = Bool.pick(Nat,gate,one,0n)
      +y = Bool.pick(Nat,gate,more,0n)
      Equal.trans(Nat,Nat.add(head,tail),Nat.add(x,y),Bool.pick(Nat,gate,Nat.add(one,more),0n),
        Sum.sum_exact(head,tail,x,y,nested_gate(gate,hit,value),open_select(k,1n+first,dropped,needle_drop,needle_open,value)),
        gated_sum(gate,one,more))

def open_zero(+left: Nat,+dropped: Nat,+needle_drop: Nat,+needle_open: Nat,+value: Nat) ->
  {Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.open_range(left,0n,dropped),Laws.Target{needle_drop,needle_open,value}) ==
    Range.select(Range.Target{needle_drop,Bool.pick(Nat,Nat.is_le(needle_open,left),value,0n)},dropped) : Nat}:
  +gate = Nat.is_eq(dropped,needle_drop)
  +actual = Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.open_range(left,0n,dropped),Laws.Target{needle_drop,needle_open,value})
  +inner = Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(left,0n),Range.Target{needle_open,value})
  +expected = Bool.pick(Nat,Nat.is_le(needle_open,left),value,0n)
  Equal.trans(Nat,actual,Bool.pick(Nat,gate,inner,0n),Bool.pick(Nat,gate,expected,0n),
    open_select(left,0n,dropped,needle_drop,needle_open,value),
    Equal.cong(Nat,Nat,n => Bool.pick(Nat,gate,n,0n),inner,expected,Range.codec_quota_range_select(left,0n,needle_open,value)))

def rectangle_select(+left: Nat,+first: Nat,+max_open: Nat,+dropped: Nat,+opened: Nat,+value: Nat) ->
  {Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.rectangle(left,first,max_open),Laws.Target{dropped,opened,value}) ==
    Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(left,first),
      Range.Target{dropped,Bool.pick(Nat,Nat.is_le(opened,max_open),value,0n)}) : Nat}:
  match left:
    case 0n:
      +scale = Bool.pick(Nat,Nat.is_le(opened,max_open),value,0n)
      +head = Range.select(Range.Target{dropped,scale},first)
      +actual = Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.open_range(max_open,0n,first),Laws.Target{dropped,opened,value})
      Equal.trans(Nat,actual,head,Nat.add(head,0n),open_zero(max_open,first,dropped,opened,value),
        Equal.sym(Nat,Nat.add(head,0n),head,A.add_zero(head)))
    case 1n++k:
      +ctx : Laws.Target = Laws.Target{dropped,opened,value}
      +scale = Bool.pick(Nat,Nat.is_le(opened,max_open),value,0n)
      +want : Range.Target = Range.Target{dropped,scale}
      +before = Laws.open_range(max_open,0n,first)
      +after = Laws.rectangle(k,1n+first,max_open)
      +head = Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,before,ctx)
      +tail = Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,after,ctx)
      +x = Range.select(want,first)
      +y = Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(k,1n+first),want)
      Equal.trans(Nat,Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,List.append(&2,Laws.Quota,before,after),ctx),Nat.add(head,tail),Nat.add(x,y),
        Finite.codec_finite_sum_append(~Laws.Quota,~Laws.Target,~Laws.select,before,after,ctx),
        Sum.sum_exact(head,tail,x,y,open_zero(max_open,first,dropped,opened,value),rectangle_select(k,1n+first,max_open,dropped,opened,value)))

def Laws.codec_row_sweep_quota_grid_select(max_drop,max_open,dropped,opened,value):
  +d = Nat.is_le(dropped,max_drop)
  +o = Nat.is_le(opened,max_open)
  +chosen_open = Bool.pick(Nat,o,value,0n)
  +actual = Finite.sum(~Laws.Quota,~Laws.Target,~Laws.select,Laws.rectangle(max_drop,0n,max_open),Laws.Target{dropped,opened,value})
  +selected = Finite.sum(~Nat,~Range.Target,~Range.select,Range.inclusive(max_drop,0n),Range.Target{dropped,chosen_open})
  +wanted = Bool.pick(Nat,Bool.and(d,o),value,0n)
  +nested = Bool.pick(Nat,d,chosen_open,0n)
  Equal.trans(Nat,actual,selected,wanted,rectangle_select(max_drop,0n,max_open,dropped,opened,value),
    Equal.trans(Nat,selected,nested,wanted,Range.codec_quota_range_select(max_drop,0n,dropped,chosen_open),
      Equal.sym(Nat,wanted,nested,nested_gate(d,o,value))))
