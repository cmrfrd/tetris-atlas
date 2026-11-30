import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecWideSelectLaws.bend as Wide

# 105. Wide retained intervals for the roof codec

# Guarantees: a canonical structural count partitioned into retained and removed boards yields the exact canonical retained count.
# Why it matters: a wide prefix can skip an excluded block even when its count spans more than two native digits.
law codec_roof_dense_kept_exact:
  for +quota: Nat
  for +all: Digits.Number
  for +loss: Digits.Number
  for +retained: Nat
  for +removed: Nat
  for +all_ok: Wide.Weight(1n+quota,11n,all,Nat.add(retained,removed))
  for +loss_ok: Wide.Weight(1n+quota,11n,loss,removed)
  Wide.Weight(1n+quota,11n,Dense.kept(1n+quota,Dense.Mass{all,loss}),retained)

# Guarantees: given an exact prefix partition and an exact zero-child receipt, the actual branch code accepts and reconstructs both right-child counts with canonical digits.
# Why it matters: the codec asks the exclusion counter only about the zero child, then passes the right counts to the next branch without another query.
law codec_roof_dense_split_exact:
  for +quota: Nat
  for +all: Digits.Number
  for +loss: Digits.Number
  for +left: Digits.Number
  for +zero_loss: Digits.Number
  for +zero_kept: Nat
  for +zero_removed: Nat
  for +one_kept: Nat
  for +one_removed: Nat
  for +all_ok: Wide.Weight(1n+quota,11n,all,Nat.add(Nat.add(zero_kept,zero_removed),Nat.add(one_kept,one_removed)))
  for +loss_ok: Wide.Weight(1n+quota,11n,loss,Nat.add(zero_removed,one_removed))
  for +left_ok: Wide.Weight(1n+quota,11n,left,Nat.add(zero_kept,zero_removed))
  for +zero_loss_ok: Wide.Weight(1n+quota,11n,zero_loss,zero_removed)
  {Dense.split_at(1n+quota,Dense.Mass{all,loss},left,Upper.Exact{zero_loss}) ==
    Dense.Found{Dense.Fork{Dense.Mass{left,zero_loss},
      Dense.Mass{Digits.subtract_at(1n+quota,all,left,0n),Digits.subtract_at(1n+quota,loss,zero_loss,0n)}}} : Dense.Outcome<Dense.Fork>}
  & (Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,all,left,0n),Nat.add(one_kept,one_removed))
    & Wide.Weight(1n+quota,11n,Digits.subtract_at(1n+quota,loss,zero_loss,0n),one_removed))
