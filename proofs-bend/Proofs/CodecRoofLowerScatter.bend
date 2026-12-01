import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecArrayAddress.bend as AddressProof
import ./CodecArrayAddressLaws.bend as Address
import ./CodecArrayUpdate.bend as View
import ./CodecHistogramMasked.bend as MaskProof
import ./CodecHistogramMaskedLaws.bend as Mask
import ./CodecRoofLowerScatterLaws.bend as Laws

def change_count(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,+prior: Nat,+target: Nat,-table: Array<Digits.Number>,
  same: {prior == target : Nat},known: Laws.Ready(~mass,depth,at,prior,table)) ->
  Laws.Ready(~mass,depth,at,target,table):
  %same : Laws.Ready(~mass,depth,at,_,table)
  known

def unchanged(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,+prior: Nat,-table: Array<Digits.Number>,
  known: Laws.Ready(~mass,depth,at,prior,table)) -> Laws.Ready(~mass,depth,at,Nat.add(prior,0n),table):
  change_count(~mass,depth,at,prior,Nat.add(prior,0n),table,Equal.sym(Nat,Nat.add(prior,0n),prior,A.add_zero(prior)),known)

def known_read(~mass: Digits.Number -> Nat,+at: U32,-table: Array<Digits.Number>,+value: Digits.Number,
  exact: {Array.get(Digits.Number,table,at) == (table,value) : Array<Digits.Number> & Digits.Number}) ->
  {Laws.read(~mass,at,table) == mass(value) : Nat}:
  Equal.cong(Array<Digits.Number> & Digits.Number,Nat,Laws.measure(~mass),Array.get(Digits.Number,table,at),(table,value),exact)

def guarded(~mass: Digits.Number -> Nat,~add: Digits.Number -> Digits.Number -> Digits.Number,~sum: Laws.Additive(~mass,~add),hit: Bool,+old: Digits.Number,+increment: Digits.Number,+wanted: Nat,
  exact: {mass(increment) == wanted : Nat}) ->
  {mass(Bool.pick(Digits.Number,hit,add(old,increment),old)) ==
    Nat.add(mass(old),Bool.pick(Nat,hit,wanted,0n)) : Nat}:
  match hit:
    case False{}: Equal.sym(Nat,Nat.add(mass(old),0n),mass(old),A.add_zero(mass(old)))
    case True{}:
      Equal.trans(Nat,mass(add(old,increment)),Nat.add(mass(old),mass(increment)),Nat.add(mass(old),wanted),sum(old,increment),
        Equal.cong(Nat,Nat,n => Nat.add(mass(old),n),mass(increment),wanted,exact))

def read_after(~mass: Digits.Number -> Nat,~add: Digits.Number -> Digits.Number -> Digits.Number,~sum: Laws.Additive(~mass,~add),+depth: Nat,+at: U32,+write: U32,
  +prior: Nat,+increment: Digits.Number,+amount: Nat,-table: Array<Digits.Number>,-after: Array<Digits.Number>,
  exact: {mass(increment) == amount : Nat},known: {Laws.read(~mass,at,table) == prior : Nat},
  receipt: Mask.MaskedEffect(~Digits.Number,~add,depth,table,after,write,at,increment)) ->
  {Laws.read(~mass,at,after) == Nat.add(prior,Bool.pick(Nat,Mask.same_address(depth,write,at),amount,0n)) : Nat}:
  (+old,(original,updated)) = receipt
  +hit = Mask.same_address(depth,write,at)
  +value = Bool.pick(Digits.Number,hit,add(old,increment),old)
  +delta = Bool.pick(Nat,hit,amount,0n)
  +was = Equal.trans(Nat,mass(old),Laws.read(~mass,at,table),prior,
    Equal.sym(Nat,Laws.read(~mass,at,table),mass(old),known_read(~mass,at,table,old,original)),known)
  Equal.trans(Nat,Laws.read(~mass,at,after),mass(value),Nat.add(prior,delta),known_read(~mass,at,after,value,updated),
    Equal.trans(Nat,mass(value),Nat.add(mass(old),delta),Nat.add(prior,delta),guarded(~mass,~add,~sum,hit,old,increment,amount,exact),
      Equal.cong(Nat,Nat,n => Nat.add(n,delta),mass(old),prior,was)))

def transport(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,+value: Nat,-copy: Array<Digits.Number>,-table: Array<Digits.Number>,
  same: {copy == table : Array<Digits.Number>},known: Laws.Ready(~mass,depth,at,value,table)) ->
  Laws.Ready(~mass,depth,at,value,copy):
  %Equal.sym(Array<Digits.Number>,copy,table,same) : Laws.Ready(~mass,depth,at,value,_)
  known

def deposit_on_tree(~mass: Digits.Number -> Nat,~add: Digits.Number -> Digits.Number -> Digits.Number,~sum: Laws.Additive(~mass,~add),+depth: Nat,+at: U32,+write: U32,
  +prior: Nat,+increment: Digits.Number,+amount: Nat,+tree: View.Tree<Digits.Number>,
  +scope: {Nat.is_le(depth,31n) == True{} : Bool},exact: {mass(increment) == amount : Nat},
  known: Laws.Ready(~mass,depth,at,prior,View.build(Digits.Number,tree))) ->
  Laws.Ready(~mass,depth,at,Nat.add(prior,Bool.pick(Nat,Mask.same_address(depth,write,at),amount,0n)),
    Sweep.add_mass(~Digits.Number,~add,write,increment,View.build(Digits.Number,tree))):
  (+shape,observed) = known
  -table = View.build(Digits.Number,tree)
  -after = Sweep.add_mass(~Digits.Number,~add,write,increment,table)
  (Address.codec_array_deposit_preserves_depth(~Digits.Number,~add,depth,View.build(Digits.Number,tree),write,increment,shape),
    read_after(~mass,~add,~sum,depth,at,write,prior,increment,amount,table,after,exact,observed,
      Mask.codec_histogram_deposit_at_masked_address(~Digits.Number,~add,View.build(Digits.Number,tree),depth,write,at,increment,scope,shape)))

def zero_choice(hit: Bool) -> {Bool.pick(Nat,hit,0n,0n) == 0n : Nat}:
  match hit:
    case False{}: {==}
    case True{}: {==}

def zero_term(~mass: Digits.Number -> Nat,+depth: Nat,+at: U32,+index: Nat,+cells: Nat,+amount: Nat,
  +rest: +List<Count.Term>,+initial: Nat,-after: Array<Digits.Number>,
  known: Laws.Ready(~mass,depth,at,Nat.add(initial,Laws.count(depth,at,index,amount,rest)),after)) ->
  Laws.Ready(~mass,depth,at,Nat.add(initial,Laws.count(depth,at,index,amount,Con{Count.Term{cells,0n},rest})),after):
  +tail = Laws.count(depth,at,index,amount,rest)
  +head = Laws.contribution(depth,at,index,cells,0n,amount)
  change_count(~mass,depth,at,Nat.add(initial,tail),Nat.add(initial,Nat.add(head,tail)),after,
    Equal.cong(Nat,Nat,n => Nat.add(initial,Nat.add(n,tail)),0n,head,
      Equal.sym(Nat,head,0n,zero_choice(Mask.same_address(depth,U32.from_nat(Nat.add(index,cells)),at)))),known)

def apply_term(~mass: Digits.Number -> Nat,~add: Digits.Number -> Digits.Number -> Digits.Number,~sum: Laws.Additive(~mass,~add),~scaled: Nat -> Digits.Number -> Digits.Number,~scale: Laws.Scaled(~mass,~scaled),
  +rest: +List<Count.Term>,+index: Nat,+amount: Digits.Number,-table: Array<Digits.Number>,
  +depth: Nat,+at: U32,+initial: Nat,+cells: Nat,+weight: Nat,+scope: {Nat.is_le(depth,31n) == True{} : Bool},
  known: Laws.Ready(~mass,depth,at,initial,table),view: View.Snapshot(Digits.Number,table),
  resume: @target: Array<Digits.Number> -> @+next: Nat -> Laws.Ready(~mass,depth,at,next,target) ->
    Laws.Ready(~mass,depth,at,Nat.add(next,Laws.count(depth,at,index,mass(amount),rest)),Count.scatter_with(~add,~scaled,rest,index,amount,target))) ->
  Laws.Ready(~mass,depth,at,Nat.add(initial,Nat.add(Laws.contribution(depth,at,index,cells,weight,mass(amount)),
    Laws.count(depth,at,index,mass(amount),rest))),
    Count.scatter_with(~add,~scaled,rest,index,amount,Sweep.add_mass(~Digits.Number,~add,U32.from_nat(Nat.add(index,cells)),scaled(weight,amount),table))):
  (+tree,+same) = view
  +write = U32.from_nat(Nat.add(index,cells))
  +increment = scaled(weight,amount)
  +weighted = Nat.mul(weight,mass(amount))
  +head = Laws.contribution(depth,at,index,cells,weight,mass(amount))
  +tail = Laws.count(depth,at,index,mass(amount),rest)
  -copy = View.build(Digits.Number,tree)
  %same : Laws.Ready(~mass,depth,at,Nat.add(initial,Nat.add(head,tail)),
    Count.scatter_with(~add,~scaled,rest,index,amount,Sweep.add_mass(~Digits.Number,~add,write,increment,_)))
  next = Sweep.add_mass(~Digits.Number,~add,write,increment,View.build(Digits.Number,tree))
  change_count(~mass,depth,at,Nat.add(Nat.add(initial,head),tail),Nat.add(initial,Nat.add(head,tail)),
    Count.scatter_with(~add,~scaled,rest,index,amount,Sweep.add_mass(~Digits.Number,~add,write,increment,copy)),
    A.add_assoc(initial,head,tail),resume(next,Nat.add(initial,head),
      deposit_on_tree(~mass,~add,~sum,depth,at,write,initial,increment,weighted,tree,scope,scale(weight,amount),
        transport(~mass,depth,at,initial,copy,table,same,known))))

def Laws.codec_roof_lower_scatter_with_exact(add,scaled,mass,sum,scale,terms,index,amount,table,depth,at,initial,scope,known):
  match terms:
    case Nil{}: unchanged(~mass,depth,at,initial,table,known)
    case Con{Count.Term{cells,0n},rest}:
      zero_term(~mass,depth,at,index,cells,mass(amount),rest,initial,Count.scatter_with(~add,~scaled,rest,index,amount,table),
        Laws.codec_roof_lower_scatter_with_exact(~add,~scaled,~mass,~sum,~scale,rest,index,amount,table,depth,at,initial,scope,known))
    case Con{Count.Term{+cells,1n++w},+rest}:
      apply_term(~mass,~add,~sum,~scaled,~scale,rest,index,amount,table,depth,at,initial,cells,1n+w,scope,known,View.snapshot(Digits.Number,table),
        target => next => ready => Laws.codec_roof_lower_scatter_with_exact(~add,~scaled,~mass,~sum,~scale,rest,index,amount,target,depth,at,next,scope,ready))


def Laws.codec_roof_lower_scatter_exact(mass,sum,scale,terms,index,amount,table,depth,at,initial,scope,known):
  Laws.codec_roof_lower_scatter_with_exact(~Digits.add,~Digits.scale_weight,~mass,~sum,~scale,terms,index,amount,table,depth,at,initial,scope,known)
