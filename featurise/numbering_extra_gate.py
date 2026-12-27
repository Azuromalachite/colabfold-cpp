"""CPU gate for AF2/BioEmu model positions and authored output identities."""
import copy, json, struct, subprocess
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--featuriser-dir', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--ccd', type=Path, required=True)
parser.add_argument('--af2-weights', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
base = dict(name='numbering', modelSeeds=[7], dialect='alphafold3', version=1,
            sequences=[{'protein': {'id': 'Long_A', 'sequence':'AGS', 'unpairedMsa':'', 'pairedMsa':'', 'templates':[]}},
                       {'protein': {'id': 'Long_B', 'sequence':'AG', 'unpairedMsa':'', 'pairedMsa':'', 'templates':[]}}],
            residueNumbering={'Long_A':[1,2,3], 'Long_B':[1,2]},
            modelResidueNumbering={'Long_A':[1,2,3], 'Long_B':[1,2]})
def entries(path):
    binary=(path/'model.bin').read_bytes()
    result={}
    for line in (path/'model.idx').read_text().splitlines():
        kind,name,*v=line.split()
        result[name]=(kind,tuple(v) if kind=='m' else binary[4*int(v[0]):4*(int(v[0])+int(v[1]))])
    return result
def integers(e,key):
    kind,b=e[key]; assert kind=='i'
    return struct.unpack('<'+'i'*(len(b)//4),b)
rows=[]
for port in ['af2','bioemu2']:
    generated={}
    for variant in ['dense','authored','gap']:
        job=copy.deepcopy(base)
        if variant!='dense': job['residueNumbering']={'Long_A':[9,15,21], 'Long_B':[4,7]}
        if variant=='gap': job['modelResidueNumbering']={'Long_A':[1,2,6], 'Long_B':[1,5]}
        if port=='af2':
            for x in job['sequences']:
                x['protein'].pop('unpairedMsa'); x['protein'].pop('pairedMsa')
        path=out/port/variant;path.mkdir(parents=True)
        source=path/'job.json';source.write_text(json.dumps(job))
        cmd=[str(args.featuriser_dir.resolve()/f'{port}-featurise'),str(path),f'--job={source}']
        if port=='af2':cmd += [f'--weights={args.af2_weights.resolve()}','--recycles=1']
        else:cmd += [f'--ccd={args.ccd.resolve()}']
        p=subprocess.run(cmd,text=True,capture_output=True)
        (path/'log.txt').write_text(p.stdout+p.stderr)
        assert p.returncode==0,p.stderr
        generated[variant]=entries(path)
        if port=='bioemu2':
            identity=json.loads((path/'confidence.template.json').read_text())
            expected=job['residueNumbering']['Long_A']+job['residueNumbering']['Long_B']
            assert identity['token_res_ids']==expected, identity
            assert len(identity['atoms'])==sum(line.startswith(('ATOM','HETATM')) for line in (path/'pdb.template').read_text().splitlines())
            assert set(a[1] for a in identity['atoms'])=={'Long_A','Long_B'}
        else:
            assert integers(generated[variant],'output_residue_index')==tuple(n-1 for c in ['Long_A','Long_B'] for n in job['residueNumbering'][c])
    changed=[k for k in generated['dense'] if generated['dense'][k]!=generated['authored'][k]]
    assert changed==(['output_residue_index'] if port=='af2' else []),changed
    gaps=[k for k in generated['authored'] if generated['authored'][k]!=generated['gap'][k]]
    assert gaps==['residue_index'],gaps
    rows.append(dict(port=port,authored_changes=changed,gap_changes=gaps,model_gap_positions=integers(generated['gap'],'residue_index')))
(out/'report.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
