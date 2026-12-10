import Base
import ./TrainingFeaturesLaws.bend as Laws
import ../Training/Train.bend as Train

# 19. Learned value features

def Laws.training_feature_segment_tail(n,m,mask,tail):
  match n:
    case 0n: {==}
    case 1n+p: Laws.training_feature_segment_tail(p,m,U32.shr(mask),tail)

def Laws.training_batch_partition(left,right,state):
  match left:
    case Nil{}: {==}
    case Con{sample,rest}:
      Laws.training_batch_partition(rest,right,Train.add_sample(sample,state))

def Laws.training_empty_update(lr,state):
  Train.Learner{model,first,second,step,beta1,beta2} = state
  {==}
