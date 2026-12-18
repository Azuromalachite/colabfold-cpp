# relax

AlphaFold 2's amber relax (`alphafold.relax.AmberRelaxation` with `run_alphafold.py`'s settings: PDBFixer's cleaning,
amber99sb, heavy-atom restraints, L-BFGS, the violation-driven outer loop) as host C++ shared by the native ports. The
force evaluation and the minimizer's vectors run on a device, which each port supplies as a backend: colabfold-cuda's
is `omm/relax` (NVIDIA), colabfold-metal's `af2/relax.metal` and `af2/relax_backend.h` (Apple). What the relax does, step for step as AlphaFold's, and how it
compares with AlphaFold's own: colabfold-cuda's `omm/relax/README.md`.

| file | what |
|---|---|
| `relax.h` | a structure from PDB, its amber99sb System (from `amber99sb.inc`, which `gen_amber99sb.py` writes by having OpenMM parameterise every amber99sb protein template), and the energy in double on the host - the reference a backend's is held to |
| `cleanup.h` | PDBFixer's cleaning: the C-terminal OXT, hydrogens at pH 7 by Modeller's rules, moved in Modeller's force field |
| `minimize.h` | OpenMM 8.6's CPU-platform `LocalEnergyMinimizer` (constraints as stiffening springs, then SHAKE) |
| `lbfgs_run.h` | liblbfgs's L-BFGS control flow (its line search, its tests) over a backend's device vectors |
| `violations.h` | `find_structural_violations` (tables from `alphafold.common.residue_constants`: `af2_violations.inc`, `gen_af2_violations.py`) |
| `pipeline.h` | the outer loop; `relaxToPdbText`, which a port's `cf-af2 --relax` calls |
| `lbfgs/` | liblbfgs as OpenMM bundles it (MIT), used directly for the OXT's soft step |
| `af2_reference.py`, `af2_terms.py`, `test_ff.cpp` | AlphaFold's own relax on a prediction, for comparison; the force field held to OpenMM's energies |

## A backend

The shared headers `#include "relax_backend.h"`, which a port puts on the include path beside this directory. It
defines, in `namespace omm_relax`:

```c++
struct DeviceSystem {      // a System's energy and forces on the device, the restraints and constraint springs included
    void setup(const System& S, const std::vector<char>& restrain, const std::vector<double>& x0, double kRestraint);
                           //   (restrain: per atom, a spring of kRestraint to its x0; x0, 3n nm, is also the start)
    void setConstraintK(double k);               // the constraint springs' stiffness (0 off)
    double evaluate(const double* x, double* f); // the energy at x (3n, nm), forces into f (kJ/mol/nm)
    void putX(const double* x);                  // the positions the minimizer starts from
    void getX(double* x);                        // the positions it left
};
struct DeviceHydrogens {   // Modeller's hydrogen force field (cleanup.h): 100 / (r / 0.1)^4 within 1 nm of a mobile atom,
                           //   the H-parent bonds and X-O-H angles; only the mobile atoms move
    void setup(const std::vector<char>& mobile, const std::vector<Bond>& b, const std::vector<Angle>& a, const std::vector<double>& x);
    void putX(const double* x); void getX(double* x);
};
struct DeviceLbfgs {       // L-BFGS on either's energy from its current positions, leaving the result there
    explicit DeviceLbfgs(DeviceSystem&); explicit DeviceLbfgs(DeviceHydrogens&);
    int run(double epsilon, int maxIterations, int& evaluations);   // liblbfgs's status
};
std::vector<char> deviceClashes(int residues, const std::vector<float>& x, const std::vector<int>& index);
                           // per residue, whether it clashes with another (violations.h says exactly how)
```

`DeviceLbfgs::run` is `lbfgsRun(*this, ...)` (`lbfgs_run.h`) over the six vector operations that header lists, so every
backend takes the same steps through the same line search.

### Precision: float, with positions as displacements

The contract asks nothing in double of the device, so a GPU without float64 (Apple's) runs the same design as CUDA's:

- the positions on the device are float displacements from a float start x0, fixed for the evaluator's life; the
  difference of two atoms is `(x0_i - x0_j) + (d_i - d_j)`. Stored whole, a float position near 5 nm resolves only
  ~5e-7 nm, which quantises the line search's steps: 5CAJ needed a second relax pass on 4 of 15 seeds that way, and
  on none as displacements.
- every term, force and vector in float; per-group sums in float, added in double (on a device or on the host), and
  the L-BFGS recursion's scalars in double.

Measured on CUDA against the double-precision relax it replaced (cf-af2 predictions, three seeds each, against
AlphaFold's own relax run three times): every target inside AlphaFold's spread and the old relax's, one pass and no
violations left on every run, the same speed. Its forces agree with the host's double energy to a relative RMS of
2e-6 (7e-5 on 5CAJ's unrelaxed prediction, whose clashes put energies at 1e18).
