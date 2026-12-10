import Base
import ../Training/Features.bend as Features
import ../Training/Train.bend as Train

# 19. Learned value features

# Guarantees: Removing a feature segment leaves every following feature intact.
# Why it matters: Board columns and piece features cannot consume the following bag bits.
law training_feature_segment_tail:
  for +n: Nat
  for -m: Nat
  for +mask: U32
  for +tail: Word(m)
  {Features.drop_bits(n,m,Features.mask_bits(n,m,mask,tail)) == tail : Word(m)}

# Guarantees: Accumulating consecutive microbatches equals accumulating their concatenation.
# Why it matters: Chunk boundaries cannot change the sum, sample count, or floating-point operation order.
law training_batch_partition:
  for +left: +List<Train.Sample>
  for +right: +List<Train.Sample>
  for -state: Train.Batch
  {Train.batch(List.append(&2,Train.Sample,left,right),state) ==
    Train.batch(right,Train.batch(left,state)) : Train.Batch}

# Guarantees: An entirely empty effective batch returns the original Adam state with zero loss.
# Why it matters: A worker round without samples cannot advance the optimizer clock.
law training_empty_update:
  for lr: F32
  for state: Train.Learner
  {Train.finish(lr,Train.begin(state)) == Train.Step{state,0.0} : Train.Step}
