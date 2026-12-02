import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofUpper.bend as Upper
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofUpper.bend as Roof

def requests() -> +List<+List<Bool>>:
  +stem = List.take(&2,Bool,Roof.front(4n,89983),68n)
  [List.append(&2,Bool,stem,[False{}]),List.append(&2,Bool,stem,[True{}]),
    List.append(&2,Bool,stem,[True{},False{}])]

def independent(+key: Catalog.Key,+fuel: Nat,batches: +List<+List<Bool>>) -> +List<Upper.Receipt>:
  match batches:
    case Nil{}: []
    case Con{bits,other}:
      Con{Bound.corrected_charged(key,bits,fuel),independent(key,fuel,other)}

def reused(+plan: Spectrum.Plan,batches: +List<+List<Bool>>) -> +List<Upper.Receipt>:
  match batches:
    case Nil{}: []
    case Con{bits,other}: Con{Spectrum.read(plan,bits),reused(plan,other)}

def exact(receipt: Upper.Receipt) -> Bool:
  match receipt:
    case Upper.Exact{_}: True{}
    case _: False{}

def show(receipts: +List<Upper.Receipt>) -> +List<String>:
  match receipts:
    case Nil{}: []
    case Con{head,tail}: Con{Roof.show(head),Con{",",show(tail)}}

def timed(+start: Nat,+opened: Nat,+counts: +List<Upper.Receipt>) -> IO(Unit):
  do IO<Unit>:
    stop : Nat <- IO.now()
    Check.check("exact_counts",Bool.show(List.all(&2,Upper.Receipt,exact,counts)),"True")
    IO.print(String.concat(["counts=",String.concat(show(counts))]))
    IO.print(String.concat(["setup_ms=",Nat.show(Nat.sub(opened,start))," count_ms=",Nat.show(Nat.sub(stop,opened))]))

def reuse(start: Nat,prepared: Maybe<&2,Spectrum.Plan>,batches: +List<+List<Bool>>) -> IO(Unit):
  match prepared:
    case None{}: IO.die(Unit,1,"plan unavailable")
    case Some{plan}:
      do IO<Unit>:
        ready : Nat <- IO.now()
        timed(start,ready,reused(plan,batches))

def guards(+key: Catalog.Key,+target: +List<Bool>,prepared: Maybe<&2,Spectrum.Plan>) -> IO(Unit):
  match prepared:
    case None{}: IO.die(Unit,1,"control plan unavailable")
    case Some{+plan}:
      do IO<Unit>:
        Check.check("upper_mismatch",Roof.show(Spectrum.read(plan,[])),"unsupported")
        Check.check("cutoff",Roof.show(Spectrum.read(plan,target)),Roof.show(Bound.corrected_charged(key,target,0n)))

def compare(mode: Bool,+batches: +List<+List<Bool>>) -> IO(Unit):
  match mode batches:
    case False{} _:
      do IO<Unit>:
        +start : Nat <- IO.now()
        timed(start,start,independent(Roof.key(),1000000000n,batches))
    case True{} Con{first,_}:
      do IO<Unit>:
        start : Nat <- IO.now()
        reuse(start,Spectrum.open(Roof.key(),first,1000000000n),batches)
    case True{} Nil{}: IO.die(Unit,1,"no prefixes")

def controls(batches: +List<+List<Bool>>) -> IO(Unit):
  match batches:
    case Con{first,Con{target,_}}: guards(Roof.key(),target,Spectrum.open(Roof.key(),first,0n))
    case _: IO.die(Unit,1,"no control prefixes")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_,Con{"controls",_}}: controls(requests())
    case Con{_,Con{"reused",_}}: compare(True{},requests())
    case _: compare(False{},requests())

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),dispatch)
