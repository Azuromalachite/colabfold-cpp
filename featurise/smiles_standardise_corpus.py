# The corpus smiles_standardise_test.cpp holds smiles_standardise.h to: each line a SMILES and genuine Boltz-2's
# standardize() of it (boltz.data.parse.schema.standardize, Boltz 2.2.1 over chembl_structure_pipeline and RDKit), or
# "!" and the first line of the error it raises. Three sources:
#   - LocalFold's SMILES corpus (tools/fixtures/smiles-corpus.txt: RDKit's 74 molecules, their re-writings, malformed
#     strings) and smiles_standardise_rules.smi (a case or more for each ChEMBL transform and Uncharger branch);
#   - CCD ligands from Boltz's own ~/.boltz/mols, as written (canonical, two random re-writings);
#   - CCD ligands IONISED as a binder is often given - acids deprotonated, amines and amidines protonated, each site
#     with probability 0.7 - canonical, re-written, and Kekule.
# Run with the python that has boltz installed:
#   python smiles_standardise_corpus.py <localfold>/tools/fixtures/smiles-corpus.txt fixtures/boltz2_standardise.tsv.gz
import gzip, os, pickle, random, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from boltz.data.parse.schema import standardize

corpus, out = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
mols = os.path.expanduser("~/.boltz/mols")
smiles = [l.strip() for l in open(corpus) if l.strip()]
smiles += open(os.path.join(here, "smiles_standardise_rules.smi")).read().split()


def ccd(seed, count, small):
    rng = random.Random(seed)
    names = sorted(os.listdir(mols))
    rng.shuffle(names)
    for n in names:
        if count == 0:
            return
        try:
            m = pickle.load(open(os.path.join(mols, n), "rb"))
            m = Chem.RemoveHs(m, sanitize=False)
            Chem.SanitizeMol(m)
            if m.GetNumAtoms() < small or m.GetNumAtoms() > 120:
                continue
            Chem.AssignStereochemistryFrom3D(m)
        except Exception:
            continue
        r = yield m, rng
        if r:
            count -= 1


def written(seed, count):
    gen = ccd(seed, count, 2)
    try:
        m, rng = next(gen)
        while True:
            smiles.append(Chem.MolToSmiles(m))
            for _ in range(2):
                smiles.append(Chem.MolToSmiles(m, doRandom=True))
            m, rng = gen.send(True)
    except StopIteration:
        pass


acid = Chem.MolFromSmarts("[OX2H1][C,S,P]=O")
amine = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N-[C,S,P]=[O,S,N]);!$(N-a);!$(N#*);!$(N=*);!$([N]-[N,O])]")
amidine = Chem.MolFromSmarts("[NX3H2]C=[NX2H1]")


def ionised(seed, count):
    gen = ccd(seed, count, 3)
    try:
        m, rng = next(gen)
        while True:
            took = False
            try:
                rw = Chem.RWMol(m)
                for (o, *_) in rw.GetSubstructMatches(acid):
                    if rng.random() < 0.7:
                        a = rw.GetAtomWithIdx(o); a.SetFormalCharge(-1); a.SetNumExplicitHs(0); a.SetNoImplicit(True); took = True
                for (n,) in rw.GetSubstructMatches(amine):
                    if rng.random() < 0.7:
                        a = rw.GetAtomWithIdx(n); a.SetFormalCharge(1); a.SetNumExplicitHs(a.GetTotalNumHs() + 1); a.SetNoImplicit(True); took = True
                for (_, _, n) in rw.GetSubstructMatches(amidine):
                    if rng.random() < 0.7:
                        a = rw.GetAtomWithIdx(n); a.SetFormalCharge(1); a.SetNumExplicitHs(2); a.SetNoImplicit(True); took = True
                if took:
                    Chem.SanitizeMol(rw)
                    mm = rw.GetMol()
                    smiles.append(Chem.MolToSmiles(mm))
                    smiles.append(Chem.MolToSmiles(mm, doRandom=True))
                    k = Chem.Mol(mm)
                    Chem.Kekulize(k, clearAromaticFlags=True)
                    smiles.append(Chem.MolToSmiles(k, doRandom=True, kekuleSmiles=True))
            except Exception:
                took = False
            m, rng = gen.send(took)
    except StopIteration:
        pass


written(7, 1500)
ionised(11, 2000)
with gzip.open(out, "wt") as f:
    for s in smiles:
        try:
            f.write(s + "\t" + standardize(s) + "\n")
        except Exception as e:
            f.write(s + "\t!" + str(e).split("\n")[0][:120] + "\n")
print(len(smiles), "strings")
