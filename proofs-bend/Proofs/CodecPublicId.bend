import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigits.bend as ValueProof
import ./CodecDigitsLaws.bend as Values
import ./CodecPublicIdLaws.bend as Laws
import ./CodecWideSelect.bend as WideProof
import ./CodecWideSelectLaws.bend as Wide

def compare(+quota: Nat,+id: Digits.Number,+capacity: Digits.Number,+count: Nat,
  size: Wide.Weight(1n+quota,11n,capacity,count),
  accepted: {Digits.valid_through_at(1n+quota,11n,id) == True{} : Bool}) ->
  {Digits.lt(id,capacity) == Nat.is_lt(Values.value(1n+quota,id),count) : Bool}:
  (exact,canonical) = size
  +base = {1n+quota : Nat}
  +index = Values.value(base,id)
  +limit = Values.value(base,capacity)
  Equal.trans(Bool,Digits.lt(id,capacity),Nat.is_lt(index,limit),Nat.is_lt(index,count),
    Equal.cong(Cmp,Bool,Cmp.is_lt,Digits.cmp(id,capacity),Nat.cmp(index,limit),
      Values.codec_digits_compare_exact(quota,11n,id,capacity,accepted,canonical)),
    Equal.cong(Nat,Bool,Nat.is_lt(index),limit,count,exact))

def dispatch(+passed: Bool,+quota: Nat,+id: Digits.Number,+capacity: Digits.Number,+count: Nat,
  read: {Digits.valid_through_at(1n+quota,11n,id) == passed : Bool},
  size: Wide.Weight(1n+quota,11n,capacity,count)) ->
  {Bool.and(passed,Digits.lt(id,capacity)) ==
    Bool.and(passed,Nat.is_lt(Values.value(1n+quota,id),count)) : Bool}:
  match passed:
    case False{}: {==}
    case True{}: compare(quota,id,capacity,count,size,read)

def Laws.codec_public_id_guard_exact(quota,id,capacity,count,size):
  dispatch(Digits.valid_through_at(1n+quota,11n,id),quota,id,capacity,count,{==},size)
