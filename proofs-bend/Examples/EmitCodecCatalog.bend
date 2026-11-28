# A small offline build. Keep generated source under artifacts/.
import Base
import ./CodecCatalog.bend as Example
import ../Tetris/CodecSnapshot.bend as Snapshot

def main() -> IO(Unit):
  IO.write(Snapshot.module_source("../../proofs-bend/", Example.catalog()))
