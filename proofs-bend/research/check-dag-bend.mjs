// Optional compiled pure Bend cross-check. This materializes one graph, unlike
// the bounded-buffer host verifier. It is not a formally proved file decoder.
import {readFileSync, writeFileSync, statSync, openSync, closeSync} from "node:fs";
import {createHash} from "node:crypto";
import {pathToFileURL} from "node:url";
import {resolve} from "node:path";
import {decodeRow, rowBytes, GraphVerifier} from "./return-graph.mjs";
import {stateFromWords} from "./return-search.mjs";
const keys = [..."oisztlj"];
const natural = (n,min,max) => Number.isInteger(n) && n >= min && n <= max;
const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");

// All values crossing a typed Nat/U32 boundary are validated before use.
export function typedNode(G, row) {
  if (!Array.isArray(row) || row.length !== 5) throw Error("invalid typed graph row");
  const [id, depth, words, moves, refs] = row;
  if (!natural(id,1,0xffffffff) || !natural(depth,1,70) ||
      !Array.isArray(moves) || moves.length !== 7 || !moves.every(n=>natural(n,-1,39)) ||
      !Array.isArray(refs) || refs.length !== 7 || !refs.every(n=>natural(n,0,id-1)))
    throw Error("invalid typed graph metadata");
  const node = {$:"DagNode",id,depth,state:stateFromWords(G,words)};
  keys.forEach((key,i)=>{node[key]={$:"DagEdge",move:moves[i] < 0 ? 40 : moves[i],child:refs[i]};});
  return node;
}

if (import.meta.main) {
  const [engine,checker,reportFile,output] = process.argv.slice(2).map(p=>resolve(p));
  const pin = readFileSync(new URL("../toolchain.env",import.meta.url),"utf8");
  if (process.versions.bun !== pin.match(/^BUN_VERSION=(.+)$/m)[1]) throw Error("use the pinned Bun runtime");
  if (statSync(reportFile).size > 1024*1024) throw Error("oversized graph report");
  const report = JSON.parse(readFileSync(reportFile,"utf8"));
  if (report.format !== "tetris-dag-report-v1" || report.status !== "WIN" || report.engineSha256 !== hash(engine) ||
      !natural(report.depth,1,70) || !natural(report.height,0,20) ||
      !["boundary","solid"].includes(report.target ?? "boundary") || report.target === null || !["exact","bounded"].includes(report.termination===undefined?"exact":report.termination)) throw Error("invalid typed graph report");
  const size = statSync(report.table.file).size;
  if (!size || size > 64*1024*1024 || size % rowBytes || !natural(report.checked.root,1,size/rowBytes))
    throw Error("typed graph size/root limit");
  const raw = readFileSync(report.table.file);
  if (createHash("sha256").update(raw).digest("hex") !== report.table.sha256) throw Error("graph digest mismatch");
  const {default:G} = await import(pathToFileURL(engine).href), {default:D} = await import(pathToFileURL(checker).href);
  const termination=report.termination===undefined?"exact":report.termination;
  // Detect accidental checker-path substitution. Both libraries expose the same
  // ABI; on this admitted terminal state their rank-two behavior distinguishes them.
  if(D.continuation(2,0,{$:"State",board:G.empty(),remaining:0},{$:"Nil"},{$:"Boundary",height:0})!==(termination==="bounded"))
    throw Error("graph checker duration mismatch");
  const state=stateFromWords(G,report.start), fd=openSync(report.table.file,"r"), verifier=new GraphVerifier(G,fd,report,false);
  let nodes={$:"Nil"},checked;
  try {
    for(let i=0;i<raw.length/rowBytes;i++) {
      const row=decodeRow(raw.subarray(i*rowBytes,(i+1)*rowBytes),i+1);
      verifier.row(row);nodes={$:"Con",head:typedNode(G,row),tail:nodes};
    }
    checked=verifier.finish(report.checked.root);
  } finally {closeSync(fd);}
  const target=report.target ?? "boundary";
  if (D.accepts(nodes,{$:target==="solid"?"SolidBoundary":"Boundary",height:report.height},report.checked.root,state,report.depth)!==true)
    throw Error("pure Bend graph checker rejected");
  const evidence={format:"tetris-dag-bend-acceptance-v1",reportSha256:hash(reportFile),checkerSha256:hash(checker),engineSha256:hash(engine),
    decoderSha256:hash(new URL(import.meta.url)),target,termination,checked,pin,runtime:process.versions.bun,
    scope:"Compiled Bend finite ranked-graph acceptance; no proved decoder/backend or closed safe family."};
  if(output)writeFileSync(output,JSON.stringify(evidence,null,2)+"\n");
  console.log(JSON.stringify(evidence));
}
