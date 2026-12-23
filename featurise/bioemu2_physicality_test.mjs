// Differential CPU test against the unchanged LocalFold checker and featurizer.
// Usage: node --js-float16array bioemu2_physicality_test.mjs LOCALFOLD_CHECKOUT/js CPP_TEST_BINARY
// Node 26+ needs no --js-float16array flag.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const [checkout,binary]=process.argv.slice(2);
if (!checkout || !binary) throw new Error('Supply a LocalFold checkout and compiled bioemu2_physicality_test');
const load=relative=>import(pathToFileURL(path.resolve(checkout,relative)));
const {featuriseBioemu2,bioemu2JobFromAf3Json}=await load('shared/bioemu2/featurise.js');
const {BioEmu2Graph}=await load('shared/bioemu2/graph.js');
const {checkPhysicality}=await load('shared/bioemu2/physicality.js');
const ccd=code=>fs.readFileSync(path.resolve(checkout,`tools/fixtures/ccd/${code}.cif`),'utf8');
const make=(chains,extra={})=>({sequences:chains.map(([id,sequence,kind='protein'])=>({[kind]:{id,sequence}})),...extra});
const jobs={gly:make([['A','GG']]),standard:make([['A','ARNDCEQGHILKMFPSTWYV']]),single:make([['A','A']]),
  multichain:make([['A','ACS'],['B','GYT']]),nucleic:make([['A','ACG','rna']]),mixed:make([['A','AA'],['B','ACG','rna']]),
  unknown:make([['A','AXG']]),disulfide:make([['A','CGC']],{bondedAtomPairs:[[['A',1,'SG'],['A',3,'SG']]]}),
  modified:{sequences:[{protein:{id:'A',sequence:'ASG',modifications:[{ptmType:'SEP',ptmPosition:2}]}}]},
  // a crop: model positions with internal gaps, across which no peptide link is expected or measured
  cropped:make([['A','GASGVLGSAGT'],['B','ACG','dna']],{modelResidueNumbering:{A:[2,3,4,5,10,11,12,13,17,18,19],B:[1,2,5]}})};
let state=17;const random=()=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state/2**32;};
const cases=[];
for(const [name,raw] of Object.entries(jobs)) {
  const job=bioemu2JobFromAf3Json(raw);const f=featuriseBioemu2(job,{ccd});const g=new BioEmu2Graph(f.topology);
  const t=Object.fromEntries(['names','labels','residueIdx','atomAsym','element','modelResidueIdx']
    .filter(k=>f.topology[k]!==undefined).map(k=>[k,Array.from(f.topology[k])]));
  const where=new Map(f.atomKeys.map((k,i)=>[k.join('|'),i]));
  t.bonds=g.bonds;t.declared=(job.bondedAtomPairs??[]).map(p=>p.map(e=>where.get(e.join('|'))));
  const n=t.names.length;
  const template=Array.from(f.features.template_coords).slice(0,n*3);
  const variants=['template','translated','random','collapsed','missing','far','huge','duplicate','missing-bond','ligand-label'];
  if(name==='gly') variants.push('strict-valid');
  for(const variant of variants) {
    const topology=structuredClone(t);let coords=template.slice();
    if(variant==='translated')coords=coords.map((v,i)=>v+(i%3===0?4*t.residueIdx[Math.floor(i/3)]:0));
    if(variant==='random')coords=coords.map(()=>random()*10);
    if(variant==='collapsed')coords.fill(0);
    if(variant==='missing' && coords.length)coords[0]=NaN;
    if(variant==='far' && coords.length)coords[0]=1e6;
    if(variant==='huge')coords.fill(1e100);
    if(variant==='duplicate' && n>1)topology.names[1]=topology.names[0];
    if(variant==='missing-bond')topology.bonds=topology.bonds.slice(1);
    if(variant==='ligand-label' && n)topology.labels=topology.labels.map((l,i)=>topology.residueIdx[i]===topology.residueIdx[0]?'LIG':l);
    if(name==='gly' && ['translated','strict-valid'].includes(variant)) {
      const by={N:[0,0,0],CA:[1.45,0,0],C:[2.8,.5,0],O:[3,1.7,0]};
      const second={N:[3.85,-.1,0],CA:[5.2,.3,0],C:[6.6,0,0],O:[7,.9,0]};
      // Keep the original sub-1 A C-O clash control, plus a valid carbonyl.
      if(variant==='strict-valid') second.O=[7,1.2,0];
      coords=t.names.flatMap((a,i)=>t.residueIdx[i]===t.residueIdx[0]?by[a]:second[a]);
    }
    for(const mode of ['high_quality','no_violations','high_quality_per_residue','no_filter']) {
      const r=checkPhysicality(topology,topology.bonds,[Float64Array.from(coords)],mode,topology.declared)[0];
      const checked=mode!=='no_filter' && Object.keys(r.stats).length>0;
      const expected={status:checked?(r.ok?'passed':'rejected'):'not_checked',reason:r.reason,mode,stats:r.stats};
      cases.push({name:`${name}/${variant}/${mode}`,topology,coordinates:Array.from({length:n},(_,i)=>coords.slice(3*i,3*i+3)),mode,expected});
    }
  }
}
const directory=fs.mkdtempSync(path.join(os.tmpdir(),'bioemu2-physicality-test-'));
try {
  const input=path.join(directory,'cases.json');
  fs.writeFileSync(input,JSON.stringify(cases));
  const actual=JSON.parse(execFileSync(path.resolve(binary),[input],{encoding:'utf8',maxBuffer:16*1024*1024}));
  assert.equal(actual.length,cases.length);
  for (let i=0;i<cases.length;++i) {
    assert.equal(actual[i].name,cases[i].name);
    assert.deepEqual(actual[i].report,cases[i].expected,cases[i].name);
  }
  console.log(`${cases.length} independent JS oracle cases passed`);
} finally { fs.rmSync(directory,{recursive:true,force:true}); }
