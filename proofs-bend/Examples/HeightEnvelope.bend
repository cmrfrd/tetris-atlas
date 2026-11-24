import Base
import ../Tetris/HeightEnvelope.bend as E

# Guarantees: the two arithmetic envelope functions yield these fourteen constants for start cap four, end cap eight and used+remaining seven.
# Why it matters: the specialized search configuration must match the general bounds; this example supplies no successful history.
law seven_drop_height_envelopes:
  {([E.parent(4n,8n,6n,1n),E.parent(4n,8n,5n,2n),E.parent(4n,8n,4n,3n),E.parent(4n,8n,3n,4n),E.parent(4n,8n,2n,5n),E.parent(4n,8n,1n,6n),E.parent(4n,8n,0n,7n)],
    [E.temporary(4n,8n,6n,1n),E.temporary(4n,8n,5n,2n),E.temporary(4n,8n,4n,3n),E.temporary(4n,8n,3n,4n),E.temporary(4n,8n,2n,5n),E.temporary(4n,8n,1n,6n),E.temporary(4n,8n,0n,7n)]) ==
   ([12n,16n,20n,16n,12n,8n,4n],[12n,16n,20n,20n,16n,12n,8n]) : +List<Nat> & +List<Nat>}

def seven_drop_height_envelopes():
  {==}
