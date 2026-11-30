import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofLeading.bend as Lead
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofDense.bend as DenseCheck
import ./RunCodecRoofUpper.bend as Fixture

def status(result: Dense.Outcome<Word(200n)>) -> String:
  match result:
    case Dense.Found{_}: "found"
    case Dense.Missing{}: "missing"
    case Dense.Deferred{}: "deferred"
    case Dense.Unsupported{}: "unsupported"

def inspect(+plan: Lead.Plan, +id: Digits.Number, board: Dense.Outcome<Word(200n)>, wide: Maybe<&2,Word(200n)>) -> IO(Unit):
  match board wide:
    case Dense.Found{+word} Some{reference}:
      do IO<Unit>:
        Check.check("same_word",Bool.show(Cmp.is_eq(Word.cmp(200n,word,reference))),"True")
        Check.check("same_id",DenseCheck.show_rank(Lead.encode(plan,word)),Digits.show(id))
    case _ _: IO.die(Unit,1,"Leading roof interval failed to match the structural codec")

def at(+plan: Lead.Plan, wide: Wide.Codec<Fixture.key()>, +id: Digits.Number) -> IO(Unit):
  inspect(plan,id,Lead.decode(plan,id),Wide.decode(Fixture.key(),wide,id))

def unsupported(plan: Dense.Outcome<Lead.Plan>) -> String:
  match plan:
    case Dense.Unsupported{}: "unsupported"
    case _: "unexpected"

def zero_fallback() -> Dense.Outcome<Word(200n)>:
  Dense.bind(Word(196n),Word(200n),Lead.recover_zero(Dense.Missing{},_ => Dense.Deferred{}),
    +word => Dense.Found{Lead.attach(word)})

def check(+plan: Lead.Plan, wide: Maybe<&2,Wide.Codec<Fixture.key()>>) -> IO(Unit):
  match wide:
    case Some{+reference}:
      +cut = Lead.leading_capacity(plan)
      +zero : Digits.Number = Digits.NumberZero{}
      +last = Digits.subtract(cut,Digits.single(1n),0n)
      do IO<Unit>:
        Check.check("leading_capacity",Digits.show(cut),"17427044071890826197191968374771144264731758767316696919140")
        Check.check("whole_capacity",DenseCheck.show_rank(Lead.capacity(plan)),"deferred")
        Check.check("at_cut",status(Lead.decode(plan,cut)),"deferred")
        Check.check("bad_digits",status(Lead.decode(plan,Digits.NumberDigit{0n,zero})),"missing")
        Check.check("zero_fallback",status(zero_fallback()),"deferred")
        Check.check("outside_word",DenseCheck.show_rank(Lead.encode(plan,WCon{True{},Word.zero(199n)})),"deferred")
        Check.check("wrong_dimensions",unsupported(Lead.open(Catalog.CodecKey{Catalog.Dimensions{9n,20n},20n,85n},0n)),"unsupported")
        at(plan,reference,zero)
        at(plan,reference,last)
    case None{}: IO.die(Unit,1,"Structural roof reference could not compile")

def prepared(start: Nat, result: Dense.Outcome<Lead.Plan>) -> IO(Unit):
  match result:
    case Dense.Found{plan}:
      do IO<Unit>:
        now : Nat <- IO.now()
        IO.print(String.concat(["open_ms=",Nat.show(Nat.sub(now,start))]))
        check(plan,Wide.compile(Fixture.key()))
    case _: IO.die(Unit,1,"Leading roof interval could not open")

def main() -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    prepared(start,Lead.open(Fixture.key(),0n))
