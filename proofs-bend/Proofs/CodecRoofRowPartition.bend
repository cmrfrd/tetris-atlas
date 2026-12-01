import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecQuery.bend as EqNat
import ./CodecRoofPrefix.bend as Prefix
import ./CodecRoofPrefixLaws.bend as Observed
import ./CodecRoofRecursiveCorrection.bend as RecursiveProof
import ./CodecRoofRowPartitionLaws.bend as Laws
import ./CodecRoofUnion.bend as Union
import ./CodecRoofUnionLaws.bend as Weight

def Laws.codec_roof_layout_mask_intersection(layout,ones,zeros,more_ones,more_zeros):
  match layout:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +left = Upper.matches(head,ones,zeros)
      +extra = Upper.matches(head,more_ones,more_zeros)
      +other = Laws.fits(tail,ones,zeros)
      +rest = Laws.fits(tail,more_ones,more_zeros)
      +before = Upper.matches(head,U32.or(ones,more_ones),U32.or(zeros,more_zeros))
      +after = Laws.fits(tail,U32.or(ones,more_ones),U32.or(zeros,more_zeros))
      Equal.trans(Bool,Bool.and(before,after),Bool.and(Bool.and(left,extra),Bool.and(other,rest)),
        Bool.and(Bool.and(left,other),Bool.and(extra,rest)),
        Union.and_eq(before,after,Bool.and(left,extra),Bool.and(other,rest),
          Weight.codec_roof_mask_intersection(head,ones,zeros,more_ones,more_zeros),
          Laws.codec_roof_layout_mask_intersection(tail,ones,zeros,more_ones,more_zeros)),
        Union.exchange_checks(left,extra,other,rest))

def mask_ones(mask: Count.Fixed) -> U32:
  Count.Fixed{ones,_} = mask
  ones

def mask_zeros(mask: Count.Fixed) -> U32:
  Count.Fixed{_,zeros} = mask
  zeros

def observe(+bits: U32,mask: Count.Fixed) ->
  {Upper.matches(bits,mask_ones(mask),mask_zeros(mask)) == Observed.fits(bits,mask) : Bool}:
  match mask:
    case Count.Fixed{_,_}: {==}

def row_mask(layout: +List<U32>,+row: Nat,+filled: Bool,+within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.fits(layout,mask_ones(Prefix.position_mask(filled,U32.shln(1,row))),mask_zeros(Prefix.position_mask(filled,U32.shln(1,row)))) ==
    Laws.uniform(layout,row,filled) : Bool}:
  match layout:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +mask = Prefix.position_mask(filled,U32.shln(1,row))
      +left = Upper.matches(head,mask_ones(mask),mask_zeros(mask))
      +right = Laws.fits(tail,mask_ones(mask),mask_zeros(mask))
      Union.and_eq(left,right,Observed.agrees(filled,Cells.cell(head,row)),Laws.uniform(tail,row,filled),
        Equal.trans(Bool,left,Observed.fits(head,mask),Observed.agrees(filled,Cells.cell(head,row)),
          observe(head,mask),Prefix.position(head,row,filled,within)),
        row_mask(tail,row,filled,within))

def mask_push(+layout: +List<U32>,+row: Nat,+ones: U32,+zeros: U32,+filled: Bool,
  +within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.fits(layout,U32.or(ones,mask_ones(Prefix.position_mask(filled,U32.shln(1,row)))),
      U32.or(zeros,mask_zeros(Prefix.position_mask(filled,U32.shln(1,row))))) ==
    Bool.and(Laws.fits(layout,ones,zeros),Laws.uniform(layout,row,filled)) : Bool}:
  +mask = Prefix.position_mask(filled,U32.shln(1,row))
  +yes = mask_ones(mask)
  +no = mask_zeros(mask)
  +old = Laws.fits(layout,ones,zeros)
  +checked = Laws.fits(layout,yes,no)
  Equal.trans(Bool,Laws.fits(layout,U32.or(ones,yes),U32.or(zeros,no)),Bool.and(old,checked),
    Bool.and(old,Laws.uniform(layout,row,filled)),Laws.codec_roof_layout_mask_intersection(layout,ones,zeros,yes,no),
    Equal.cong(Bool,Bool,test => Bool.and(old,test),checked,Laws.uniform(layout,row,filled),row_mask(layout,row,filled,within)))

def push_empty(+layout: +List<U32>,+row: Nat,+ones: U32,+zeros: U32,within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.fits(layout,ones,U32.or(zeros,U32.shln(1,row))) == Bool.and(Laws.fits(layout,ones,zeros),Laws.uniform(layout,row,False{})) : Bool}:
  %Prefix.or_zero(ones) : {Laws.fits(layout,_,U32.or(zeros,U32.shln(1,row))) ==
    Bool.and(Laws.fits(layout,ones,zeros),Laws.uniform(layout,row,False{})) : Bool}
  mask_push(layout,row,ones,zeros,False{},within)

def push_full(+layout: +List<U32>,+row: Nat,+ones: U32,+zeros: U32,within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.fits(layout,U32.or(ones,U32.shln(1,row)),zeros) == Bool.and(Laws.fits(layout,ones,zeros),Laws.uniform(layout,row,True{})) : Bool}:
  %Prefix.or_zero(zeros) : {Laws.fits(layout,U32.or(ones,U32.shln(1,row)),_) ==
    Bool.and(Laws.fits(layout,ones,zeros),Laws.uniform(layout,row,True{})) : Bool}
  mask_push(layout,row,ones,zeros,True{},within)

def row_disjoint(bit: Bool,+empty: Bool,+full: Bool) ->
  {Bool.and(Bool.and(Bool.not(bit),empty),Bool.and(bit,full)) == False{} : Bool}:
  match bit empty:
    case True{} _: {==}
    case False{} False{}: {==}
    case False{} True{}: {==}

def keep_order(prior: Bool,mixed: Bool,mask: Bool) ->
  {Bool.and(Bool.and(prior,mixed),mask) == Bool.and(Bool.and(prior,mask),mixed) : Bool}:
  match prior mixed mask:
    case False{} _ _: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def split_weight(eligible: Bool,empty: Bool,full: Bool,+weight: Nat,separate: {Bool.and(empty,full) == False{} : Bool}) ->
  {Weight.charge(eligible,weight) == Nat.add(
    Weight.charge(Bool.and(eligible,Bool.and(Bool.not(empty),Bool.not(full))),weight),
    Nat.add(Weight.charge(Bool.and(eligible,empty),weight),Weight.charge(Bool.and(eligible,full),weight))) : Nat}:
  match eligible empty full:
    case False{} _ _: {==}
    case True{} False{} False{}: Equal.sym(Nat,Nat.add(weight,0n),weight,A.add_zero(weight))
    case True{} True{} False{}: Equal.sym(Nat,Nat.add(weight,0n),weight,A.add_zero(weight))
    case True{} False{} True{}: {==}
    case True{} True{} True{}:
      Empty.absurd({weight == Nat.add(weight,weight) : Nat},A.false_true(Equal.sym(Bool,True{},False{},separate)))

def point(+row: Nat,+ones: U32,+zeros: U32,entry: Laws.Entry,+inside: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.contribution(row,ones,zeros,entry) == Nat.add(Laws.contribution(1n+row,ones,zeros,entry),
    Nat.add(Laws.contribution(row,ones,U32.or(zeros,U32.shln(1,row)),entry),
      Laws.contribution(row,U32.or(ones,U32.shln(1,row)),zeros,entry))) : Nat}:
  Laws.Entry{+first,+rest,+weight} = entry
  +layout : +List<U32> = Con{first,rest}
  +prior = Laws.mixed(row,layout)
  +mask = Laws.fits(layout,ones,zeros)
  +eligible = Bool.and(prior,mask)
  +empty = Laws.uniform(layout,row,False{})
  +full = Laws.uniform(layout,row,True{})
  +mixed = Laws.mixed_row(layout,row)
  +kept = Weight.charge(Bool.and(eligible,mixed),weight)
  +miss = Weight.charge(Bool.and(eligible,empty),weight)
  +fill = Weight.charge(Bool.and(eligible,full),weight)
  +bit = U32.shln(1,row)
  +selected = Laws.contribution(1n+row,ones,zeros,entry)
  +lost_empty = Laws.contribution(row,ones,U32.or(zeros,bit),entry)
  +lost_full = Laws.contribution(row,U32.or(ones,bit),zeros,entry)
  +disjoint = row_disjoint(Cells.cell(first,row),Laws.uniform(rest,row,False{}),Laws.uniform(rest,row,True{}))
  Equal.trans(Nat,Laws.contribution(row,ones,zeros,entry),Nat.add(kept,Nat.add(miss,fill)),
    Nat.add(selected,Nat.add(lost_empty,lost_full)),split_weight(eligible,empty,full,weight,disjoint),
    EqNat.sum_exact(kept,Nat.add(miss,fill),selected,Nat.add(lost_empty,lost_full),
      Equal.cong(Bool,Nat,flag => Weight.charge(flag,weight),Bool.and(eligible,mixed),Bool.and(Bool.and(prior,mixed),mask),
        Equal.sym(Bool,Bool.and(Bool.and(prior,mixed),mask),Bool.and(eligible,mixed),keep_order(prior,mixed,mask))),
      EqNat.sum_exact(miss,fill,lost_empty,lost_full,
        Equal.trans(Nat,miss,Weight.charge(Bool.and(prior,Bool.and(mask,empty)),weight),lost_empty,
          Equal.cong(Bool,Nat,flag => Weight.charge(flag,weight),Bool.and(eligible,empty),Bool.and(prior,Bool.and(mask,empty)),
            Equal.sym(Bool,Bool.and(prior,Bool.and(mask,empty)),Bool.and(eligible,empty),Prefix.and_assoc(prior,mask,empty))),
          Equal.cong(Bool,Nat,flag => Weight.charge(Bool.and(prior,flag),weight),Bool.and(mask,empty),Laws.fits(layout,ones,U32.or(zeros,bit)),
            Equal.sym(Bool,Laws.fits(layout,ones,U32.or(zeros,bit)),Bool.and(mask,empty),push_empty(layout,row,ones,zeros,inside)))),
        Equal.trans(Nat,fill,Weight.charge(Bool.and(prior,Bool.and(mask,full)),weight),lost_full,
          Equal.cong(Bool,Nat,flag => Weight.charge(flag,weight),Bool.and(eligible,full),Bool.and(prior,Bool.and(mask,full)),
            Equal.sym(Bool,Bool.and(prior,Bool.and(mask,full)),Bool.and(eligible,full),Prefix.and_assoc(prior,mask,full))),
          Equal.cong(Bool,Nat,flag => Weight.charge(Bool.and(prior,flag),weight),Bool.and(mask,full),Laws.fits(layout,U32.or(ones,bit),zeros),
            Equal.sym(Bool,Laws.fits(layout,U32.or(ones,bit),zeros),Bool.and(mask,full),push_full(layout,row,ones,zeros,inside)))))))

def split_population(+row: Nat,+ones: U32,+zeros: U32,items: +List<Laws.Entry>,+inside: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.count(row,ones,zeros,items) == Nat.add(Laws.count(1n+row,ones,zeros,items),
    Nat.add(Laws.count(row,ones,U32.or(zeros,U32.shln(1,row)),items),Laws.count(row,U32.or(ones,U32.shln(1,row)),zeros,items))) : Nat}:
  match items:
    case Nil{}: {==}
    case Con{+head,+rest}:
      +y = U32.or(ones,U32.shln(1,row))
      +n = U32.or(zeros,U32.shln(1,row))
      +a = Laws.contribution(1n+row,ones,zeros,head)
      +b = Laws.contribution(row,ones,n,head)
      +c = Laws.contribution(row,y,zeros,head)
      +x = Laws.count(1n+row,ones,zeros,rest)
      +v = Laws.count(row,ones,n,rest)
      +z = Laws.count(row,y,zeros,rest)
      +left = Nat.add(a,Nat.add(b,c))
      +right = Nat.add(x,Nat.add(v,z))
      Equal.trans(Nat,Laws.count(row,ones,zeros,items),Nat.add(left,right),
        Nat.add(Nat.add(a,x),Nat.add(Nat.add(b,v),Nat.add(c,z))),
        EqNat.sum_exact(Laws.contribution(row,ones,zeros,head),Laws.count(row,ones,zeros,rest),left,right,
          point(row,ones,zeros,head,inside),split_population(row,ones,zeros,rest,inside)),
        Union.regroup_three(a,b,c,x,v,z))

def Laws.codec_roof_physical_row_partition(D,items):
  context => row => ones => zeros => within =>
    split_population(row,ones,zeros,items(context),A.le_lt(row,31n,A.le_trans(row,6n,31n,within,{==})))
