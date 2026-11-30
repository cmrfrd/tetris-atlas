import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ./CodecRoofLayerObservationLaws.bend as Observe
import ./CodecRoofGroupMass.bend as Proof
import ./CodecRoofGroups.bend as Grouping
import ./CodecRoofGroupsLaws.bend as G
import ./CodecRoofChoiceMassLaws.bend as Laws

def sum_head(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  denied: Bool,+view: Laws.View<C>,+column: U32,+byte: Upper.Byte,+rest: +List<Upper.Byte>) ->
  {Nat.add(Bool.pick(Nat,denied,0n,Laws.shifted(~C,~measure,~project,view,column,byte)),Laws.choice(~C,~measure,~project,denied,view,column,rest)) ==
   Laws.choice(~C,~measure,~project,denied,view,column,Con{byte,rest}) : Nat}:
  match denied view:
    case True{} Laws.View{Laws.Source{_,_,_,_},_}: {==}
    case False{} Laws.View{Laws.Source{_,_,_,_},_}: {==}

def choice_empty(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  denied: Bool,+view: Laws.View<C>,+column: U32) -> {0n == Laws.choice(~C,~measure,~project,denied,view,column,[]) : Nat}:
  match denied view:
    case True{} Laws.View{Laws.Source{_,_,_,_},_}: {==}
    case False{} Laws.View{Laws.Source{_,_,_,_},_}: {==}

def byte_sum(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +denied: Bool,+view: Laws.View<C>,+column: U32,+raw: +List<Upper.Byte>,+known: {Laws.denied(~C,view,column) == denied : Bool}) ->
  {G.byte_sum(~Laws.View<C>,~Laws.guarded(~C,~measure,~project),view,column,raw) == Laws.choice(~C,~measure,~project,denied,view,column,raw) : Nat}:
  match raw:
    case Nil{}: choice_empty(~C,~measure,~project,denied,view,column)
    case Con{+byte,+rest}:
      +original = Laws.guarded(~C,~measure,~project,view,column,byte)
      +expected = Bool.pick(Nat,denied,0n,Laws.shifted(~C,~measure,~project,view,column,byte))
      +tail = G.byte_sum(~Laws.View<C>,~Laws.guarded(~C,~measure,~project),view,column,rest)
      +target = Laws.choice(~C,~measure,~project,denied,view,column,rest)
      Equal.trans(Nat,Nat.add(original,tail),Nat.add(expected,tail),Laws.choice(~C,~measure,~project,denied,view,column,raw),
        Equal.cong(Bool,Nat,allow => Nat.add(Bool.pick(Nat,allow,0n,Laws.shifted(~C,~measure,~project,view,column,byte)),tail),Laws.denied(~C,view,column),denied,known),
        Equal.trans(Nat,Nat.add(expected,tail),Nat.add(expected,target),Laws.choice(~C,~measure,~project,denied,view,column,raw),
          Equal.cong(Nat,Nat,more => Nat.add(expected,more),tail,target,byte_sum(~C,~measure,~project,denied,view,column,rest,known)),
          sum_head(~C,~measure,~project,denied,view,column,byte,rest)))

def same_groups(~C: Data,~measure: Observe.Measure(~C),~project: Upper.Cursor -> Merge.Key,
  +view: Laws.View<C>,+options: +List<Groups.Choice>) ->
  {G.grouped(~Laws.View<C>,~Laws.guarded(~C,~measure,~project),view,options) == Laws.grouped(~C,~measure,~project,view,options) : Nat}:
  match view options:
    case Laws.View{Laws.Source{_,_,_,_},_} Nil{}: {==}
    case Laws.View{Laws.Source{+context,+cap,+cursor,+shapes},+bins} Con{Groups.Choice{+column,_,+raw},+rest}:
      +before = G.byte_sum(~Laws.View<C>,~Laws.guarded(~C,~measure,~project),view,column,raw)
      +head = Laws.choice(~C,~measure,~project,Laws.denied(~C,view,column),view,column,raw)
      +tail = G.grouped(~Laws.View<C>,~Laws.guarded(~C,~measure,~project),view,rest)
      +expected = Laws.grouped(~C,~measure,~project,view,rest)
      Equal.trans(Nat,Nat.add(before,tail),Nat.add(head,tail),Nat.add(head,expected),
        Equal.cong(Nat,Nat,n => Nat.add(n,tail),before,head,byte_sum(~C,~measure,~project,Laws.denied(~C,view,column),view,column,raw,{==})),
        Equal.cong(Nat,Nat,n => Nat.add(head,n),tail,expected,same_groups(~C,~measure,~project,view,rest)))

def Laws.codec_roof_group_amount_from_bytes(C,measure,project,column,view,raw):
  +grouped = Groups.choices(~column,raw)
  +left = Laws.grouped(~C,~measure,~project,view,grouped)
  +middle = G.grouped(~Laws.View<C>,~Laws.guarded(~C,~measure,~project),view,grouped)
  +right = G.original(~Laws.View<C>,~column,~Laws.guarded(~C,~measure,~project),view,raw)
  Equal.trans(Nat,left,middle,right,Equal.sym(Nat,middle,left,same_groups(~C,~measure,~project,view,grouped)),
    G.codec_roof_groups_exact(~Laws.View<C>,~column,~Laws.guarded(~C,~measure,~project),view,raw))
