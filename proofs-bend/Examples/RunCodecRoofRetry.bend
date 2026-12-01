import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRetry.bend as Retry
import ./CodecReachability.bend as Bits
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofDense.bend as Bench
import ./RunCodecRoofUpper.bend as Fixture

def round_trip(+plan: Dense.Plan<40n>,+word: Word(40n),rank: Dense.Outcome<Digits.Number>) -> IO(Unit):
  match rank:
    case Dense.Found{+id}:
      do IO<Unit>:
        Check.check("retry_rank",Digits.show(id),"31239388450")
        Check.check("retry_decode",Nat.show(Bench.matches(40n,word,Dense.decode_with(~Retry.exact(6n),40n,plan,id))),"1")
    case _: IO.die(Unit,1,"retry backend did not encode")

def verify(plan: Dense.Outcome<Dense.Plan<40n>>, +word: Word(40n)) -> IO(Unit):
  match plan:
    case Dense.Found{+ready}: round_trip(ready,word,Dense.encode_with(~Retry.exact(6n),40n,ready,word))
    case _: IO.die(Unit,1,"retry backend did not prepare")

def main() -> IO(Unit):
  +key = Fixture.key()
  +prefix = Fixture.front(8n,89983)
  +word = Bits.prepend_column(20n,20n,392811,Bits.prepend_column(20n,0n,3,WNil{}))
  do IO<Unit>:
    Check.check("normal_count",Fixture.show(Bound.exact(key,prefix,8000n)),"45325991820")
    Check.check("retry_depth_zero",Fixture.show(Retry.exact(0n,key,prefix,1000n)),"deferred")
    Check.check("retry_count",Fixture.show(Retry.exact(6n,key,prefix,1000n)),"45325991820")
    Check.check("retry_long_prefix",Fixture.show(Retry.exact(6n,key,List.append(&2,Bool,Fixture.front(10n,89983),[True{}]),1000n)),"unsupported")
    verify(Dense.focus_with(~Retry.exact(6n),40n,key,prefix,1000n),word)
