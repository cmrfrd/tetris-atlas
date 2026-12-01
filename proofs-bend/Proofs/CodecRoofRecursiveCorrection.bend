import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofCorrection.bend as StepProof
import ./CodecRoofCorrectionLaws.bend as Step
import ./CodecRoofRecursiveCorrectionLaws.bend as Laws

def sound_result(+base: Nat,+kept: Nat,-result: Upper.Receipt,+receipt: Upper.Receipt,
  same: {result == receipt : Upper.Receipt},checked: Step.Sound(base,kept,receipt)) ->
  Step.Sound(base,kept,result):
  %Equal.sym(Upper.Receipt,result,receipt,same) : Step.Sound(base,kept,_)
  checked

def exact_result(+base: Nat,+kept: Nat,-result: Upper.Receipt,
  checked: Sigma<&1,&1,Digits.Number,n => {result == Upper.Exact{n} : Upper.Receipt} & Step.Sound(base,kept,Upper.Exact{n})>) ->
  Step.Sound(base,kept,result):
  (n,(same,proof)) = checked
  sound_result(base,kept,result,Upper.Exact{n},same,proof)

def sound_step(+base: Nat,+kept: Nat,whole: Upper.Receipt,empty: Upper.Receipt,full: Upper.Receipt,-result: Upper.Receipt,
  checked: Step.Corrected(base,kept,whole,empty,full,result)) -> Step.Sound(base,kept,result):
  match whole empty full:
    case Upper.Deferred{} _ _: sound_result(base,kept,result,Upper.Deferred{},checked,Unit{})
    case Upper.Unsupported{} _ _: sound_result(base,kept,result,Upper.Unsupported{},checked,Unit{})
    case Upper.Exact{_} Upper.Deferred{} _: sound_result(base,kept,result,Upper.Deferred{},checked,Unit{})
    case Upper.Exact{_} Upper.Unsupported{} _: sound_result(base,kept,result,Upper.Unsupported{},checked,Unit{})
    case Upper.Exact{_} Upper.Exact{_} Upper.Deferred{}: sound_result(base,kept,result,Upper.Deferred{},checked,Unit{})
    case Upper.Exact{_} Upper.Exact{_} Upper.Unsupported{}: sound_result(base,kept,result,Upper.Unsupported{},checked,Unit{})
    case Upper.Exact{_} Upper.Exact{_} Upper.Exact{_}: exact_result(base,kept,result,checked)

def sound_uniform(+base: Nat,+count: Nat,open: Bool,-next: Unit -> Upper.Receipt,
  absent: {open == False{} : Bool} -> {count == 0n : Nat},certified: @_: Unit -> Step.Sound(base,count,next(Unit{}))) ->
  Step.Sound(base,count,Bound.uniform(open,next)):
  match open:
    case False{}: (Equal.sym(Nat,count,0n,absent({==})),{==})
    case True{}: certified(Unit{})

def row_step(~D: Data,~leaf: Bound.RowLeaf(~D),+context: D,+base: Nat,+row: Nat,known: Bound.Restriction,
  +ones: U32,+zeros: U32,+fixed: Nat) ->
  {Bound.correct_rows(~D,~leaf,context,base,1n+row,known,ones,zeros,fixed) ==
    Bound.correct_at(base,Bound.correct_rows(~D,~leaf,context,base,row,known,ones,zeros,fixed),
      _ => Bound.uniform(Bound.row_open(Laws.seen_ones(known),row),
        _ => Bound.correct_rows(~D,~leaf,context,base,row,known,ones,U32.or(zeros,U32.shln(1,row)),1n+fixed)),
      _ => Bound.uniform(Bound.row_open(Laws.seen_zeros(known),row),
        _ => Bound.correct_rows(~D,~leaf,context,base,row,known,U32.or(ones,U32.shln(1,row)),zeros,1n+fixed))) : Upper.Receipt}:
  Bound.Restriction{_,_} = known
  {==}

def Laws.codec_roof_recursive_correction_sound(D,leaf,count,known,partition,empty_zero,full_zero,quota,leaf_sound,
  context,rows,ones,zeros,fixed,enough,within):
  match rows:
    case 0n: leaf_sound(context,ones,zeros,fixed)
    case 1n++k:
      +base : Nat = 1n+quota
      +known_rows = known(context)
      +bit = U32.shln(1,k)
      +empty_bits = U32.or(zeros,bit)
      +full_bits = U32.or(ones,bit)
      +empty_open = Bound.row_open(Laws.seen_ones(known_rows),k)
      +full_open = Bound.row_open(Laws.seen_zeros(known_rows),k)
      +whole = Bound.correct_rows(~D,~leaf,context,base,k,known_rows,ones,zeros,fixed)
      +empty = Bound.uniform(empty_open,_ => Bound.correct_rows(~D,~leaf,context,base,k,known_rows,ones,empty_bits,1n+fixed))
      +full = Bound.uniform(full_open,_ => Bound.correct_rows(~D,~leaf,context,base,k,known_rows,full_bits,zeros,1n+fixed))
      +kept = count(context,1n+k,ones,zeros)
      +miss = count(context,k,ones,empty_bits)
      +fill = count(context,k,full_bits,zeros)
      +total = count(context,k,ones,zeros)
      +next = A.le_step(k,6n,within)
      +expanded = Bound.correct_at(base,whole,_ => empty,_ => full)
      sound_result(base,kept,Bound.correct_rows(~D,~leaf,context,base,1n+k,known_rows,ones,zeros,fixed),expanded,
        row_step(~D,~leaf,context,base,k,known_rows,ones,zeros,fixed),
        sound_step(base,kept,whole,empty,full,expanded,Step.codec_roof_partitioned_correction(quota,kept,miss,fill,total,whole,empty,full,enough,partition(context,k,ones,zeros,within),
          Laws.codec_roof_recursive_correction_sound(~D,~leaf,~count,~known,~partition,~empty_zero,~full_zero,~quota,~leaf_sound,
            context,k,ones,zeros,fixed,enough,next),
          sound_uniform(base,miss,empty_open,_ => Bound.correct_rows(~D,~leaf,context,base,k,known_rows,ones,empty_bits,1n+fixed),
            closed => empty_zero(context,k,ones,zeros,within,closed),
            _ => Laws.codec_roof_recursive_correction_sound(~D,~leaf,~count,~known,~partition,~empty_zero,~full_zero,~quota,~leaf_sound,
              context,k,ones,empty_bits,1n+fixed,enough,next)),
          sound_uniform(base,fill,full_open,_ => Bound.correct_rows(~D,~leaf,context,base,k,known_rows,full_bits,zeros,1n+fixed),
            closed => full_zero(context,k,ones,zeros,within,closed),
            _ => Laws.codec_roof_recursive_correction_sound(~D,~leaf,~count,~known,~partition,~empty_zero,~full_zero,~quota,~leaf_sound,
              context,k,full_bits,zeros,1n+fixed,enough,next)))))


def Laws.codec_roof_correction_radix(upper,lower):
  {==}

def Laws.codec_roof_corrected_fixed_sound(count,partition,empty_zero,full_zero,quota,leaf_sound,key,fixed,cap,fuel,enough):
  +context : Bound.RowQuery = Bound.RowQuery{key,fixed,cap,fuel}
  Laws.codec_roof_recursive_correction_sound(~Bound.RowQuery,~Bound.row_leaf,~count,~Bound.row_known,
    ~partition,~empty_zero,~full_zero,~quota,~leaf_sound,context,7n,0,0,0n,enough,{==})
