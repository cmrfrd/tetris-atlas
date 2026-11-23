// Abstract storage controls only; actual Game/SQL/Bend acceptance is separate.
import assert from 'node:assert/strict';
import {mkdirSync, writeFileSync, readFileSync} from 'node:fs';
import {resolve, join} from 'node:path';
import {BoundedPlans} from './bounded-suffix-plans.mjs';
import {fileSha, PlanLimit} from './disk-suffix-plans.mjs';

const out = resolve(process.argv[2]); mkdirSync(out);
const folder = name => { const path = join(out, name); mkdirSync(path); return path; };
const row = (rank, refs) => [0,0,0,0,0,0,0,0,0,0,1,rank,...Array(7).fill(40),...refs];
function source(name, rows) {
  const bytes = Buffer.alloc(rows.length * 104);
  rows.forEach((words, at) => words.forEach((value, i) => bytes.writeUInt32LE(value, at * 104 + i * 4)));
  const table = join(out, name + '.bin'); writeFileSync(table, bytes, {flag: 'wx'});
  return {rows: rows.length, table, tableSha256: fileSha(table)};
}
const zero = Array(7).fill(0), original = source('source', [row(1, zero), row(2, [1,1,0,0,0,0,0])]);
const p = new BoundedPlans(folder('positive'), [original], 4);
const first = p.import(0, 2, 0); assert.equal(first, 2);
assert.equal(p.import(0, 2, 0), first); assert.equal(p.rows, 2);
const lifted = p.import(0, 2, 7); assert.equal(lifted, 4);
assert.equal(p.import(0, 2, 7), lifted); assert.equal(p.rows, 4);
const projected = p.project(lifted, join(out, 'positive')), bytes = readFileSync(projected.table);
assert.equal(projected.rows, 2); assert.equal(projected.root, 2); assert.equal(projected.provisionalRows, 4);
assert.equal(bytes.readUInt32LE(44), 8); assert.equal(bytes.readUInt32LE(104 + 44), 9);
assert.equal(bytes.readUInt32LE(104 + 76), 1); assert.equal(bytes.readUInt32LE(104 + 80), 1);
p.close(); const before = fileSha(p.file);
assert.throws(() => new BoundedPlans(join(out, 'positive'), [original])); assert.equal(fileSha(p.file), before);

const cap = new BoundedPlans(folder('combined-cap'), [original], 3);
cap.import(0, 2, 0); assert.throws(() => cap.import(0, 2, 7), PlanLimit);
assert.equal(cap.rows, 3); cap.close();
const unused = new BoundedPlans(folder('unused-counts'), [original], 2);
unused.append(Array(10).fill(0).concat(1), 1, Array(7).fill(40), zero);
assert.throws(() => unused.import(0, 2, 7), PlanLimit); assert.equal(unused.rows, 2); unused.close();

const refs = new BoundedPlans(folder('invalid'), [original]);
assert.throws(() => refs.append(Array(11).fill(0), 1, Array(7).fill(40), [1,0,0,0,0,0,0]), /POSTORDER/);
assert.throws(() => refs.import(0, 2, 69)); assert.throws(() => refs.import(0, 3, 0));
assert.throws(() => refs.import(0, 1, -1)); assert.throws(() => refs.import(0, 1, 70));
refs.import(0, 1, 69); assert.equal(refs.rows, 1); refs.close();
const wrong = new BoundedPlans(folder('wrong-hash'), [{...original, tableSha256: '0'.repeat(64)}]);
assert.throws(() => wrong.import(0, 1, 0), /SOURCE_IDENTITY/); wrong.close();
const forward = source('forward', [row(1, [1,0,0,0,0,0,0])]);
const bad = new BoundedPlans(folder('forward-ref'), [forward]);
assert.throws(() => bad.import(0, 1, 0), /SOURCE_POSTORDER/); bad.close();
const ranks = source('wrong-rank', [row(2, zero), row(2, [1,0,0,0,0,0,0])]);
const rank = new BoundedPlans(folder('wrong-child-rank'), [ranks]);
assert.throws(() => rank.import(0, 2, 0), /SOURCE_CHILD_RANK/); rank.close();

const many = new BoundedPlans(folder('fd-cap'), Array(9).fill(original));
for (let i = 0; i < 9; i++) many.import(i, 1, 7);
many.import(0, 1, 8); assert.equal(many.sourceFds.size, 8); assert.equal(many.peakOpenSources, 8);
many.close(); assert.equal(many.sourceFds.size, 0);
const changing = source('changing', [row(1, zero)]), changed = new BoundedPlans(folder('changed-source'), [changing]);
changed.import(0, 1, 0); const altered = readFileSync(changing.table); altered.writeUInt32LE(1, 0);
writeFileSync(changing.table, altered); assert.throws(() => changed.close(), /SOURCE_CHANGED/);

const report = {status: 'PASS_ABSTRACT_BOUNDED_SUFFIX_STORAGE', sourceSha256: fileSha(new URL(import.meta.url)),
  storeSha256: fileSha(new URL('./bounded-suffix-plans.mjs', import.meta.url)), projectedRows: 2,
  rankShift: 7, offsetSpecificIdentity: true, combinedCapIncludesUnusedAndPartialImports: true,
  peakOpenSources: 8, sourceChangeRejected: true,
  scope: 'Abstract storage/rank/reference/identity/cap controls only. No Game legality, target inclusion, universal lifting theorem or hard memory claim.'};
writeFileSync(join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n', {flag: 'wx'});
console.log(JSON.stringify(report));
