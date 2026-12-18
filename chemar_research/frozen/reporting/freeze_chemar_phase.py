"""Save the evaluated CHEMAR phase surrogate and its experiment inputs as an archive."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from chemar_precision_data import ROOT
from chemar_dataset.storage import atomic_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--archive', type=Path, default=Path('output/chemar_phase_gp_d4_v1.zip'))
    args = parser.parse_args()
    archive = args.archive
    source = args.source
    phase_artifacts = sorted(source.glob('*.csv')) + sorted(source.glob('*.png'))
    phase_artifacts += [source / name for name in ('REPORT.md', 'plan.json', 'phase_model_selection.json',
                                                  'full_model_training.json', 'analysis_done.json')]
    phase_artifacts += sorted((source / 'datasets').glob('D?.npz'))
    phase_artifacts += sorted((source / 'reference_profiles').glob('*.npz'))
    phase_artifacts.append(source / 'models/phase_D4_gp.joblib')
    paths = [Path(name) for name in ('models/chemar_baseline_v1.json', 'build-cpp17/chemar.exe', 'requirements-dataset.txt',
                                     'docs/CHEMAR_PRECISION_PHASE_TIMING.md')]
    paths += [path for path in Path('models/pilot_v1').rglob('*') if path.is_file()]
    paths += list(Path('chemar_dataset').glob('*.py'))
    paths += [Path('scripts', f'{name}.py') for name in (
        'chemar_precision_data', 'chemar_precision_study', 'chemar_precision_report',
        'chemar_independent_reference', 'chemar_independent_evaluate', 'chemar_learning_data',
        'chemar_learning_study', 'pilot_arrhenius_fit', 'pilot_two_stage_fit', 'pilot_dissociation_fit',
        'pilot_heat_release_fit', 'pilot_edge_calibration', 'pilot_edge_correction')]
    paths += phase_artifacts
    paths = sorted(path.resolve().relative_to(Path.cwd()) for path in set(paths))
    manifest = dict(model='CHEMAR frozen baseline with the D4 Gaussian-process phase correction',
                    dependencies={name:version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'joblib',
                                                                  'pyarrow', 'PyYAML', 'matplotlib')},
                    files={path.as_posix():sha256(path) for path in paths})
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix('.tmp')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=5) as bundle:
        for path in paths:
            bundle.write(path, path.as_posix())
        bundle.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    with ZipFile(temporary) as bundle:
        if bundle.testzip() is not None:
            raise ValueError('Could not verify the archived phase surrogate')
    temporary.replace(archive)
    atomic_json(archive.with_suffix('.json'), dict(archive_sha256=sha256(archive), **manifest))
    print(f'Frozen {len(paths)} files in {archive} ({archive.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
