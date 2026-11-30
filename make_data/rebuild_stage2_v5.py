"""Regenerate stage 2 with aligned ChEMBL pairs and original SME traversal.

Reuses the frozen v4 holdouts and its filtered MMP pool. Run with the SME
environment from the repository root. Each phase refuses to overwrite data.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import subprocess
import sys

# Prevent each spawned alignment worker from creating a BLAS thread pool.
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import ijson
from rdkit import RDLogger

import build_stage2_chembl_opt_data as chembl
from rebuild_leakage_free import DATA, ROOT, load_manifest, row_excluded, write_filtered_json


def dump_new(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2 if isinstance(value, dict) else None)


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    previous = DATA / 'leakage_free_v4'
    manifest = output / 'exclusion_manifest.json'
    if not manifest.exists():
        shutil.copyfile(previous / manifest.name, manifest)
    if manifest.read_bytes() != (previous / manifest.name).read_bytes():
        raise ValueError('v5 must use the frozen v4 exclusion manifest')
    for name in ('chembl_mmp_data.pkl', 'mmp_filter_counts.json'):
        path = output / name
        if not path.exists():
            path.symlink_to(previous / name)
    for source in DATA.glob('filtered_*.pickle'):
        path = output / source.name
        if not path.exists():
            path.symlink_to(source)


def build_chembl(output, workers):
    names = ['stage2_chembl_opt' + suffix + '_' + split + '.json'
             for suffix in ('', '_nofrag', '_shufflefrag') for split in ('train', 'test')]
    if any((output / name).exists() for name in names):
        raise FileExistsError('ChEMBL phase has existing output files')
    data, descriptions = chembl.load_data(output / 'chembl_mmp_data.pkl',
                                          DATA / 'chembl_target_descriptions.json')
    # Same filtering/sampling defaults as the v4 builders.
    records, stats = chembl.orient_and_normalize(data, 15, 0.4, num_workers=workers)
    del data
    alignment = Counter(record['alignment_status'] for record in records)
    dump_new(output / 'chembl_alignment_counts.json', dict(alignment))
    dump_new(output / 'chembl_target_normalization.json', stats)
    fields = ('ANSWER_WITH_VALUE', 'ANSWER_NO_VALUE', 'DEMO_PAIR_VALUE', 'DEMO_PAIR_NO_VALUE')
    original = {name: getattr(chembl, name) for name in fields}
    base_order = list(records)
    for variant in ('', '_nofrag', '_shufflefrag'):
        for name, text in original.items():
            setattr(chembl, name, text)
        if variant == '_nofrag':
            chembl.ANSWER_WITH_VALUE = '\nResult: {tgt_smi} (activity: {score})\n'
            chembl.ANSWER_NO_VALUE = '\nResult: {tgt_smi}\n'
            chembl.DEMO_PAIR_VALUE = ('Example {i}: Input: {src_smi} (activity: {src_score}), '
                                      'Result: {tgt_smi} (activity: {score})')
            chembl.DEMO_PAIR_NO_VALUE = ('Example {i}: Input: {src_smi} (activity: {src_score}), '
                                         'Result: {tgt_smi}')
        random.seed(42)
        current = list(base_order)
        if variant == '_shufflefrag':
            from build_stage2_chembl_opt_shufflefrag_data import shuffle_fragment_direction
            current, swapped = shuffle_fragment_direction(current)
            print('Shuffled fragment directions:', swapped, flush=True)
        groups = chembl.group_by_target(current)
        samples = chembl.build_direct_samples(current, descriptions, 100_000, 0.8)
        samples += chembl.build_icl_samples(groups, descriptions, 900_000, 5, 0.8)
        if variant:
            for sample in samples:
                sample['task'] += variant
        random.shuffle(samples)
        split = int(len(samples) * 0.9)
        for part, rows in (('train', samples[:split]), ('test', samples[split:])):
            path = output / f'stage2_chembl_opt{variant}_{part}.json'
            dump_new(path, rows)
            print(f'Saved {path.name}: {len(rows):,}', flush=True)
        del samples, current, groups


def build_sme(output, workers):
    if any(output.glob('verified_*.pickle')) or (output / 'stage2_pmo_sme_opt_train.json').exists():
        raise FileExistsError('SME phase has existing output files')
    def run(script, *args):
        subprocess.run([sys.executable, '-u', str(ROOT / 'make_data' / script),
                        *map(str, args)], cwd=ROOT, check=True)
    run('postprocess_sme_filtered.py', '--sme_data_dir', output, '--num_workers', min(workers, 24))
    for script in ('build_stage2_sme_opt_data.py', 'build_stage2_sme_opt_nofrag_data.py',
                   'build_stage2_sme_opt_shufflefrag_data.py', 'build_sme_multiturn_opt_data.py'):
        run(script, '--sme_data_dir', output, '--output_dir', output, '--seed', 42)


def assemble_verify(output):
    manifest, excluded_ids, keys = load_manifest(output)
    counts = {}
    for suffix in ('', '_nofrag', '_shufflefrag'):
        name = f'stage2{suffix}_clean_train.json'
        counts[name] = write_filtered_json([
            (output / f'stage2_chembl_opt{suffix}_train.json', 1),
            (output / f'stage2_pmo_sme_opt{suffix}_train.json', 2),
        ], output / name, keys)
    name = 'stage2_sme_multiturn_clean_train.json'
    counts[name] = write_filtered_json([(output / 'stage2_sme_multiturn_train.json', 1)],
                                       output / name, keys)
    dump_new(output / 'final_filter_counts.json', counts)
    # Independently check the reused MMP pool and every final training row.
    with (output / 'chembl_mmp_data.pkl').open('rb') as handle:
        pairs = pickle.load(handle)
    bad_ids = bad_structures = 0
    for index, pair in enumerate(pairs, 1):
        bad_ids += pair['tid'] in excluded_ids
        bad_structures += any(chembl_key(smi) in keys for smi in (pair['smi_a'], pair['smi_b']))
        if index % 5_000_000 == 0:
            print(f'Verifying MMP holdouts: {index:,}/{len(pairs):,}', flush=True)
    del pairs
    verification = {'mmp_target_id_hits': bad_ids, 'mmp_exact_hits': bad_structures,
                    'manifest_structure_count': len(keys)}
    for name in counts:
        total = hits = 0
        tasks = Counter()
        with (output / name).open('rb') as handle:
            for row in ijson.items(handle, 'item'):
                total += 1
                hits += row_excluded(row, keys)
                tasks[row.get('task', 'unknown')] += 1
        verification[name] = {'rows': total, 'exact_hits': hits, 'tasks': dict(tasks)}
        print(f'Verified {name}: {total:,} rows, {hits} holdout hits', flush=True)
    dump_new(output / 'verification.json', verification)
    if bad_ids or bad_structures or any(v['exact_hits'] for v in verification.values() if isinstance(v, dict)):
        raise RuntimeError('Leakage verification failed')
    hashes = {}
    for name in counts:
        digest = hashlib.sha256()
        with (output / name).open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    dump_new(output / 'sha256.json', hashes)
    with (output / 'README.md').open('x') as handle:
        handle.write('# Stage 2 leakage-free v5\n\n'
                     'Train with files ending in `_clean_train.json`. Uses the frozen v4 '
                     'target-ID and exact-parent-molecule holdouts. Stage 1 is not rebuilt.\n\n'
                     'ChEMBL: verify both fragment reconstructions ignoring stereo, preserve '
                     'source text, align target traversal while preserving target stereo. '
                     'SME: rebuild verified trajectories using original source/target SMILES.\n\n'
                     'Standard, nofrag and shufflefrag combine ChEMBL once and SME twice. '
                     'Multi-turn SME is separate. Seed 42; builder defaults retained. '
                     'All complete molecules in instructions, answers and demos are filtered.\n\n'
                     'MMP and filtered SME inputs are read-only symlinks to existing pools. '
                     'See logs, final_filter_counts.json, verification.json and sha256.json.\n\n')
        for name in counts:
            handle.write(f'- `{name}`: {verification[name]["rows"]:,} rows\n')


def chembl_key(smiles):
    from rebuild_leakage_free import structure_key
    return structure_key(smiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sme', 'chembl', 'assemble'))
    parser.add_argument('--output', type=Path, default=DATA / 'leakage_free_v5')
    parser.add_argument('--num_workers', type=int, default=64)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == DATA or output == DATA / 'leakage_free_v4':
        parser.error('Use a new output directory')
    RDLogger.DisableLog('rdApp.*')
    prepare(output)
    if args.phase == 'chembl':
        build_chembl(output, args.num_workers)
    elif args.phase == 'sme':
        build_sme(output, args.num_workers)
    else:
        assemble_verify(output)


if __name__ == '__main__':
    main()
