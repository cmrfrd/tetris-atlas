# Current status

Research is **paused**. This is a clean Bend source checkpoint. The previous
JavaScript/Python search pipeline, vendored SQLite layer and ignored research
artifacts were removed. Historical finite search counts are no longer active
inputs or current certificates; they remain in Git history where tracked.

The retained Bend library has ordinary proofs for geometry, hard-drop placement,
clearing, bag accounting, successful histories, and conditional online-policy
and return-certificate soundness. Two literal fixed-stream families and other
finite examples are still in `Examples/`. These claims are scoped to their
statements. The game kernel retains the 20×10, hard-drop-only variant.

**Infinite play remains open.** There is no certified nonempty policy-closed
family covering every legal next piece, and no guaranteed online entry from the
empty initial state. Independent kernel checking and a formal bridge to the
canonical Rust game are also open.

The active check surface is two pure Bend entries plus two Bend negative
controls. The prior 237-mutation host harness and finite integration suite were
removed as part of this reset; the smaller `make test` must not be described as
equivalent coverage. On 2026-11-24, `make test` passed: both entries reported
`ALL PROOFS CHECK` and both negative controls were rejected under the 10 CPU /
60 wall-second limit. An earlier run hit the CPU cap on `PROOF.bend`; a bounded
retry and the full final run passed, so this check remains close to its cap.
The optional kernel verdict and Rust correspondence were not run or established.
