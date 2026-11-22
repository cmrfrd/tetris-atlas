# Fixed 2 MiB bitset, loaded in 8 KiB chunks. IO stays outside proof closures.
import Base
import ./MembershipBits.bend as B

def chunk.valid(ok: Bool, file: File, bits: Array<U32>, next: File -> Array<U32> -> IO(Array<U32>)) -> IO(Array<U32>):
  match ok:
    case True{}: next(file, bits)
    case False{}:
      do IO<Array<U32>>:
        File.close(file)
        IO.die(Array<U32>, 1, "Short or malformed membership-filter chunk")

def chunk.decoded(pair: Array<U32> & U32, expected: U32, file: File,
  next: File -> Array<U32> -> IO(Array<U32>)) -> IO(Array<U32>):
  (bits, end) = pair
  chunk.valid(U32.is_eq(end, expected), file, bits, next)

def chunk.read(pair: File & Result<&1, &1, U32 & String, List<&2, U32>>, bits: Array<U32>, +index: U32,
  next: File -> Array<U32> -> IO(Array<U32>)) -> IO(Array<U32>):
  (file, result) = pair
  do IO<Array<U32>>:
    bytes : List<&2, U32> <- IO.try(List<&2, U32>, IO.pure(Result<&1, &1, U32 & String, List<&2, U32>>, result))
    chunk.decoded(B.decode(bytes, bits, index), U32.add(index, 2048), file, next)

def load.chunks(left: Nat, file: File, bits: Array<U32>, +index: U32) -> IO(Array<U32>):
  match left:
    case 0n:
      do IO<Array<U32>>:
        File.close(file)
        return bits
    case 1n+p:
      do IO<Array<U32>>:
        read : File & Result<&1, &1, U32 & String, List<&2, U32>> <- File.read_bytes(file, 8192)
        chunk.read(read, bits, index, handle => array => load.chunks(p, handle, array, U32.add(index, 2048)))

def load.valid(ok: Bool, file: File) -> IO(Array<U32>):
  match ok:
    case True{}: load.chunks(256n, file, [0 : U32^19n], 0)
    case False{}:
      do IO<Array<U32>>:
        File.close(file)
        IO.die(Array<U32>, 1, "Membership filter must contain exactly 2097152 bytes")

def load.sized(pair: File & Result<&1, &1, U32 & String, U32>) -> IO(Array<U32>):
  (file, result) = pair
  do IO<Array<U32>>:
    size : U32 <- IO.try(U32, IO.pure(Result<&1, &1, U32 & String, U32>, result))
    load.valid(U32.is_eq(size, 2097152), file)

def load(path: String) -> IO(Array<U32>):
  do IO<Array<U32>>:
    file : File <- IO.try(File, File.open(path, "r"))
    size : File & Result<&1, &1, U32 & String, U32> <- File.size(file)
    load.sized(size)
