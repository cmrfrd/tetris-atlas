import {spawn} from "node:child_process";
import {readFileSync, writeFileSync, mkdirSync, readdirSync, openSync, closeSync, writeSync, statSync, createReadStream} from "node:fs";
import {createHash} from "node:crypto";
import {resolve, join, relative} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {GraphVerifier, rowBytes, decodeRow} from "./return-graph.mjs";
import {stateFromWords} from "./return-search.mjs";
import {checkParallel} from "./parallel-graph.mjs";
const args = process.argv.slice(2), options = {};
for (let i = 0; i < args.length; i += 2) {
  if (!args[i].startsWith("--") || args[i+1] === undefined || options[args[i]] !== undefined) throw Error("use --name value pairs");
  options[args[i]] = args[i+1];
}
const allowed = ["--native","--engine","--out","--start","--depth","--height","--work","--cache","--bytes","--verify","--workers","--target","--termination"];
if (!options["--engine"] || Object.keys(options).some(k => !allowed.includes(k))) throw Error("--engine is required");
const toolchain = readFileSync(new URL("../toolchain.env",import.meta.url),"utf8");
if (process.versions.bun !== toolchain.match(/^BUN_VERSION=(.+)$/m)[1]) throw Error("use the pinned Bun runtime");
const engine = resolve(options["--engine"]), {default:G} = await import(pathToFileURL(engine).href);
const hash = file => createHash("sha256").update(readFileSync(file)).digest("hex");
const streamHash = async file => {
  const digest = createHash("sha256");
  for await (const chunk of createReadStream(file, {highWaterMark: 64 * 1024})) digest.update(chunk);
  return digest.digest("hex");
};
function sourceHashes(entry, sources = {}) {
  const key = relative(fileURLToPath(new URL("../", import.meta.url)), fileURLToPath(entry));
  if (sources[key]) return sources;
  const text = readFileSync(entry, "utf8");
  sources[key] = createHash("sha256").update(text).digest("hex");
  for (const [, path] of text.matchAll(/^import\s+(\.{1,2}\/\S+\.bend)(?:\s|$)/gm)) sourceHashes(new URL(path, entry), sources);
  return sources;
}
const integer = (name, fallback, min, max) => {
  const n = Number(options[name] ?? fallback);
  if (!Number.isSafeInteger(n) || n < min || n > max) throw Error(`invalid ${name}`);
  return n;
};
if (options["--verify"]) {
  if (Object.keys(options).some(k => !["--engine","--verify","--workers"].includes(k)) || statSync(options["--verify"]).size > 1024*1024) throw Error("invalid verification arguments");
  const workers=integer("--workers",1,1,16);
  const report = JSON.parse(readFileSync(options["--verify"],"utf8"));
  if (report.format !== "tetris-dag-report-v1" || report.status !== "WIN" || report.engineSha256 !== hash(engine) ||
      !Number.isInteger(report.maxBytes) || report.maxBytes < 1024 || report.maxBytes > 256*1024*1024 ||
      statSync(report.table.file).size > report.maxBytes || statSync(report.table.file).size % rowBytes) throw Error("invalid graph report/table");
  const fd = openSync(report.table.file,"r"), verifier = new GraphVerifier(G,fd,report,false), h=createHash("sha256");
  let pending = Buffer.alloc(0), index=0;
  try {
    if (workers>1) {
      const checked=await checkParallel(G,fd,report,statSync(report.table.file).size/rowBytes,workers,engine);
      console.log(JSON.stringify({status:"WIN",...checked,scope:"Finite ranked return only; no safe-family closure."}));
    } else {
      for await (const chunk of createReadStream(report.table.file,{highWaterMark:rowBytes*512})) {
        h.update(chunk); pending=Buffer.concat([pending,chunk]);
        while(pending.length>=rowBytes) { verifier.row(decodeRow(pending.subarray(0,rowBytes),++index)); pending=pending.subarray(rowBytes); }
      }
      if (pending.length || h.digest("hex")!==report.table.sha256) throw Error("graph digest mismatch");
      console.log(JSON.stringify({status:"WIN",...verifier.finish(report.checked.root),scope:"Finite ranked return only; no safe-family closure."}));
    }
  } finally {closeSync(fd);}
} else {
  if(options["--workers"]!==undefined)throw Error("--workers applies to --verify only");
  if (!options["--native"] || !options["--out"]) throw Error("--native and --out are required");
  const termination=options["--termination"]??"exact";
  if(!["exact","bounded"].includes(termination))throw Error("invalid --termination");
  const target=options["--target"]??"boundary";
  if(!["boundary","solid"].includes(target))throw Error("invalid --target");
  const depth=integer("--depth",7,1,70),height=integer("--height",4,0,20),maxWork=integer("--work",2000000,1,0xffffffff),cachePower=integer("--cache",13,0,16);
  const maxBytes=integer("--bytes",64*1024*1024,1024,256*1024*1024),start=JSON.parse(options["--start"]??JSON.stringify(Array(10).fill(0).concat(127)));
  stateFromWords(G,start);
  const native=resolve(options["--native"]),out=resolve(options["--out"]);mkdirSync(out,{recursive:true});if(readdirSync(out).length)throw Error("use a fresh output directory");
  const tableFile=join(out,"nodes.partial"), traceFile=join(out,"producer.jsonl"),fd=openSync(tableFile,"w+"),trace=openSync(traceFile,"w");
  const expected={start,depth,height,maxWork,cachePower,target,termination}, verifier=new GraphVerifier(G,fd,expected),begin=performance.now();
  let pending="",bytes=0,header=false,footer=null,fault=null,stderr="",checked=null;
  const sources=sourceHashes(new URL(termination==="bounded"?"./NativeBoundedDagMain.bend":"./NativeDagMain.bend",import.meta.url));
  const identities={engineSha256:await streamHash(engine),nativeSha256:await streamHash(native),sources,
    driverSha256:hash(new URL(import.meta.url)),verifierSha256:hash(new URL("./return-graph.mjs",import.meta.url)),
    gameAdapterSha256:hash(new URL("./return-search.mjs",import.meta.url)),
    parallelVerifierSha256:hash(new URL("./parallel-graph.mjs",import.meta.url))};
  await new Promise(done=>{
    const child=spawn(native,[cachePower,target==="solid"?"emit-solid":"emit",depth,height,maxWork,start[10],...start.slice(0,10),"+RTS","--threads","1","--gpu","off"].map(String),{stdio:["ignore","pipe","pipe"]});
    child.stdout.on("data",chunk=>{
      if(fault)return;
      try {
        bytes+=chunk.length;if(bytes>maxBytes)throw Error("graph byte budget");
        let offset=0;
        while(offset<chunk.length){const n=writeSync(trace,chunk,offset,chunk.length-offset);if(!n)throw Error("short trace write");offset+=n;}
        if(chunk.some(b=>b>127))throw Error("non-ASCII graph");pending+=chunk.toString("ascii");
        let end;
        while((end=pending.indexOf("\n"))>=0){
          if(end>2048)throw Error("oversized graph row");const row=JSON.parse(pending.slice(0,end));pending=pending.slice(end+1);
          if(!header){if(row.format!=="tetris-return-dag-v1"||JSON.stringify(row.start)!==JSON.stringify(start)||row.depth!==depth||row.height!==height||row.maxWork!==maxWork||row.cachePower!==cachePower||(row.target===undefined?"boundary":row.target)!==target||(row.termination===undefined?"exact":row.termination)!==termination)throw Error("graph header mismatch");header=true;}
          else if(footer)throw Error("extra graph data");
          else if(Array.isArray(row)){if((verifier.rows+1)*rowBytes>maxBytes)throw Error("graph byte budget");verifier.row(row);}
          else {
            if(!["WIN","LOSE","UNKNOWN","ERROR"].includes(row.status)||![row.root,row.left,row.work,row.transitions,row.rows,row.hits].every(n=>Number.isSafeInteger(n)&&n>=0)||row.left+row.work!==maxWork||row.transitions>row.work||row.rows!==verifier.rows||row.rows>row.work)throw Error("invalid graph footer");
            footer=row;
          }
        }
        if(pending.length>2048)throw Error("oversized graph row");
      }catch(error){fault=error.message;child.kill();}
    });
    child.stderr.on("data",chunk=>{stderr=(stderr+chunk.toString()).slice(-4096);});child.on("error",error=>{fault=error.message;});
    child.on("close",code=>{
      try {if(!fault&&(code!==0||!header||!footer||pending.length))throw Error("incomplete native graph");if(!fault&&footer.status==="WIN")checked=verifier.finish(footer.root);}
      catch(error){fault=error.message;}finally{closeSync(fd);closeSync(trace);done();}
    });
  });
  const status=fault?(fault.includes("byte budget")?"UNKNOWN":"ERROR"):footer.status;
  const report={format:"tetris-dag-report-v1",status,...expected,maxBytes,...identities,toolchain,runtime:process.versions.bun,
    checked,producer:footer,bytes,fault,stderr,seconds:(performance.now()-begin)/1000,table:null,scope:"Finite shared return; not a closed safe family."};
  if(checked&&!fault){const final=join(out,"nodes.bin");const{renameSync}=await import("node:fs");renameSync(tableFile,final);report.table={file:final,bytes:statSync(final).size,sha256:await streamHash(final)};}
  writeFileSync(join(out,"report.json"),JSON.stringify(report,null,2)+"\n");console.log(JSON.stringify(report));
}
