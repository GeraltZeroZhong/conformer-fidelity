"""Single-threaded ETKDGv3 conformer generation with enforced chirality."""
from __future__ import annotations

import time

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from ._common import fixed_slots, input_molecule, validate_request
from .optimization import relax as relax


def generate(smiles, *, count=20, seed=0):
    """Generate one ETKDGv3 pool in a single embedding call."""
    validate_request(count, seed)
    if seed >= 2**31:
        raise ValueError('ETKDG randomSeed must be within signed int32 range')
    started = time.perf_counter()
    molecule = input_molecule(smiles)
    copied = Chem.Mol(molecule)
    copied.RemoveAllConformers()
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    parameters.clearConfs = True
    parameters.enforceChirality = True
    conformer_ids = tuple(int(value) for value in
        AllChem.EmbedMultipleConfs(copied, numConfs=count, params=parameters))
    coordinates = np.stack([np.asarray(copied.GetConformer(value).GetPositions())
        for value in conformer_ids]) if conformer_ids else np.empty((0, copied.GetNumAtoms(), 3))
    result = dict(method='etkdg-v3', smiles=smiles, seed=seed, seed_controlled=True,
        molecule=molecule, coordinates=np.asarray(coordinates, dtype=np.float32), conformer_ids=conformer_ids,
        failure=None, rdkit=rdBase.rdkitVersion, num_threads=1, external_optimization=False,
        external_selection=False, elapsed_seconds=time.perf_counter()-started)
    return fixed_slots(result, count)
