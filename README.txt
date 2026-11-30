Hi! This repository is an implementation of the EPED Saarelma-Connor Adapted Pedestal Evolution (ESCAPE) model.

This is a model for the tokamak pedestal and involves the Saarelma-Connor model implemented in https://doi.org/10.1088/1741-4326/ad4b3e
and paired with EPEDNN. 

This model physically targets ELMy H-mode plasmas but has been extended to ELM-free regimes.

This code was created by John Anthony Labbate (john.a.labbate@columbia.edu) and Andrew Oak Nelson. Enjoy!

Installation (Python 3.12 recommended)
---------------------------------------
Use Python 3.12. ESCAPE requires Python >= 3.11, but very new
Python releases may not yet be supported by juliacall/PythonCall (used for EPED1).
With conda, create and activate a Python 3.12 environment first:
    conda create -n escape python=3.12
    conda activate escape

Then clone (with submodules) and install:
    git clone --recurse-submodules https://github.com/jlabbate15/ESCAPE.git
    cd ESCAPE
    pip install -e .              # escape + numpy, scipy, matplotlib
    pip install -e ".[eped1]"     # also juliacall + juliapkg, for epednn_model='EPED1'
    pip install -e ".[oft]"       # also OpenFUSIONToolkit, for g-file loading in escape.helpers
    pip install -e ".[eped1,oft]" # both

EPED1 needs no further setup: the first ESCAPE run with epednn_model='EPED1' downloads
Julia (if needed), EPEDNN.jl and its Julia dependencies automatically (a few minutes,
once per environment).

Only editable (-e) installs are supported: ESCAPE finds dependencies/epednn_mit
relative to its source files. Then import with, e.g.:
    from escape.ESCAPE.ESCAPE_solve import ESCAPE_solve

Install separately when needed:
- Firedrake 2026.4.1             - 3D model, or implementation='firedrake'
- tensorflow                     - epednn_model='EPED_SPARC' or 'EPED_SCOPING' (dependencies/epednn_mit;
                                   the scoping model is on its 'scoping_model' branch)
- OpenFUSIONToolkit              - g-file loading in escape.helpers (or use the [oft] extra above;
                                   PyPI wheels exist for macOS arm64/x86_64 and Linux)
- omfit-classes, uncertainties   - profile loading in escape.helpers
