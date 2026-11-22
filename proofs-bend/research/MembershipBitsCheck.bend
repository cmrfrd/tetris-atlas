# Streaming finite runtime audit, not a proof term. Records are ten bytes each.
import Base
import ./MembershipBits.bend as B
import ./MembershipBitsIO.bend as L

type Totals is Data:
  Totals{rows: U32, missed: U32, fingerprint: U32, malformed: Bool}

def scanned(pair: Array<U32> & Bool, next: Array<U32> -> Bool -> Array<U32> & Totals) -> Array<U32> & Totals:
  (bits, yes) = pair
  next(bits, yes)

def scan(bytes: List<&2, U32>, bits: Array<U32>, totals: Totals) -> Array<U32> & Totals:
  match bytes:
    case Nil{}: (bits, totals)
    case Con{a, Con{b, Con{c, Con{d, Con{e, Con{f, Con{g, Con{h, Con{i, Con{j, tail}}}}}}}}}}:
      Totals{n, m, checksum, bad} = totals
      scanned(B.contains(bits, [a, b, c, d, e, f, g, h, i, j]), array => +yes =>
        scan(tail, array, Totals{U32.add(n, 1), U32.add(m, Bool.to_u32(Bool.not(yes))),
          U32.mul(U32.xor(checksum, Bool.to_u32(yes)), 16777619), bad}))
    case _:
      Totals{n, m, checksum, bad} = totals
      (bits, Totals{n, m, checksum, True{}})

def summary(totals: Totals) -> String:
  Totals{n, m, checksum, bad} = totals
  "{\"rows\":" ++ U32.show(n) ++ ",\"missed\":" ++ U32.show(m) ++
    ",\"fingerprint\":" ++ U32.show(checksum) ++ ",\"malformed\":" ++ U32.show(Bool.to_u32(bad)) ++ "}"

def read.scanned(pair: Array<U32> & Totals, file: File,
  next: File -> Array<U32> -> Totals -> IO(Unit)) -> IO(Unit):
  (bits, totals) = pair
  next(file, bits, totals)

def read.result(pair: File & Result<&1, &1, U32 & String, List<&2, U32>>, bits: Array<U32>, totals: Totals,
  next: File -> Array<U32> -> Totals -> IO(Unit)) -> IO(Unit):
  match pair:
    case (file, Fail{(code, message)}):
      do IO<Unit>:
        File.close(file)
        IO.die(Unit, code, message)
    case (file, Done{Nil{}}):
      do IO<Unit>:
        File.close(file)
        IO.print(summary(totals))
    case (file, Done{bytes}): read.scanned(scan(bytes, bits, totals), file, next)

def read(left: Nat, file: File, bits: Array<U32>, totals: Totals) -> IO(Unit):
  match left:
    case 0n:
      do IO<Unit>:
        File.close(file)
        IO.die(Unit, 1, "Membership audit exceeds bounded input")
    case 1n+p:
      do IO<Unit>:
        bytes : File & Result<&1, &1, U32 & String, List<&2, U32>> <- File.read_bytes(file, 8190)
        read.result(bytes, bits, totals, handle => array => counts => read(p, handle, array, counts))

def execute(filter: String, keys: String) -> IO(Unit):
  do IO<Unit>:
    bits : Array<U32> <- L.load(filter)
    file : File <- IO.try(File, File.open(keys, "r"))
    read(2048n, file, bits, Totals{0, 0, 2166136261, False{}})

def arguments(args: List<String>) -> IO(Unit):
  match args:
    case [program, filter, keys]: execute(filter, keys)
    case _: IO.die(Unit, 2, "Expected filter and ten-byte-record file")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    arguments(args)
