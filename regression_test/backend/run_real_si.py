"""Run real Si fixtures against frozen references; never regenerate references in CI."""
from pathlib import Path
import ast
import struct
import pprint
import tomllib
import argparse
import hashlib
import tarfile
import time
import numpy as np
from compare_outputs import compare_directories, compare_eigenpairs, read_eigenpairs
from run_case import run_bse, screening_to_cache
from si222_symmetry import restore_and_check_symmetry, dielectric_spectrum

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / 'physical_testcases/si222'


def extract_verified(archive_name, destination):
    archive_path = FIXTURE_ROOT / archive_name
    expected = ast.literal_eval((FIXTURE_ROOT / 'archives.txt').read_text())[archive_name]
    with archive_path.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Fixture checksum mismatch: {archive_name}')
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            relative = Path(member.name)
            if relative.is_absolute() or '..' in relative.parts or not member.isfile():
                raise ValueError(f'Invalid archive member: {member.name}')
        archive.extractall(destination, filter='data')


def restore_screening(fixture, directory="screening"):
    for compact_path in (fixture / directory).glob("periodic_gw_*.npz"):
        with np.load(compact_path, allow_pickle=False) as screening_archive:
            screening_entries = screening_archive['entries']
            screening_header = '\n'.join(str(line) for line in screening_archive['header'])
        output_path = compact_path.with_suffix('.dat')
        np.savetxt(output_path, screening_entries,
                   fmt=['%d', '%.17e', '%d', '%d', '%.17e', '%.17e'],
                   header=screening_header, comments='')
        if not np.array_equal(screening_entries, np.loadtxt(output_path)):
            raise ValueError('Screening text/binary roundtrip changed float64 entries')


def options_for(fixture, definition):
    options = {
        'input_dir': str(fixture / 'electronic'), 'input_format': 'fhi_aims',
        'qp_data': str(fixture / 'energy_qp'), 'qp_format': 'energy_qp',
        'screened_dir': str(fixture / 'screening'), 'output_dir': 'libbse.d',
        'nocc': '2', 'nvirt': '2', 'bse_nstates': '-1', 'bse_solver': 'elpa',
        'bse_spin_types': 'singlet', 'bse_tda': 'tda', 'bse_ri_hartree': '1',
        'bse_use_fine_kgrid': '0', 'abs_gauge': 'velocity',
        'wavefunction_gauge': 'native', 'chi0_coulomb_metric': 'full',
        'bse_memory_optimized': 'true', 'bse_ri_batch_blocks': '1',
        'bse_w_boundary_average': 'false', 'bse_plasma_energy_ev': '0',
        'out_bse_eigenvectors': 'true', 'out_screening_matrices': 'true',
        'spectrum_broadening_ev': '0.10', 'spectrum_energy_step_ev': '0.02',
        'spectrum_energy_min_ev': '0', 'spectrum_energy_max_ev': '12',
    }
    options.update(definition['options'])
    return options


def print_eigenstate_matches(title, eigenpair_metrics):
    print(f'\nEigenstate comparison: {title}', flush=True)
    print('Nondegenerate: Match = normalized |<reference|candidate>|^2.', flush=True)
    print('Degenerate: Match = smallest squared singular overlap of the two subspaces;', flush=True)
    print('the same group score is repeated for its members, not individual state overlaps.', flush=True)
    print(f"Degeneracy grouping: {eigenpair_metrics['degeneracy_eV']:.1e} eV; "
          f"energy tolerance: {eigenpair_metrics['energy_atol_eV']:.1e} eV.", flush=True)
    print(' State    E_ref (eV)    E_test (eV)       Delta (eV)       Match (%)    sin(theta)   Group', flush=True)
    for state in eigenpair_metrics['states']:
        group = str(state['group_first']) if state['group_first'] == state['group_last'] else f"{state['group_first']}-{state['group_last']}"
        print(f"{state['state']:6d} {state['reference_energy_eV']:13.8f} "
              f"{state['candidate_energy_eV']:14.8f} {state['energy_difference_eV']:+16.7e} "
              f"{100*state['match_squared']:15.9f} {state['subspace_sine']:13.5e}   {group}", flush=True)
    print(f"Eigenpair check: {'PASS' if eigenpair_metrics['pass'] else 'FAIL'}; "
          f"max |Delta E| = {eigenpair_metrics['max_energy_error_eV']:.7e} eV", flush=True)


def double_spin_basis(source, target):
    """Embed the scalar Si fixture in two orthogonal, complex spin directions."""
    target.mkdir()
    for path in source.iterdir():
        if path.name not in ('band_out', 'KS_eigenvector_0.txt', 'velocity_matrix'):
            (target / path.name).symlink_to(path)

    # Keep only the 18 scalar states through the end of the QP window.
    # Both layouts have 36 spinor states, fewer than the 50 spatial AOs.
    kept = 18

    def duplicate_band(line, stream):
        index, occ, ks, energy = line.split()
        for s in (0, 1):
            print(2 * int(index) - 1 + s, float(occ) / 2, ks, energy, file=stream)

    with (source / 'band_out').open() as src, (target / 'band_out').open('w') as dest:
        nk, ns, nb, nao = (int(next(src)) for _ in range(4))
        print(nk, ns, 2 * kept, 2 * nao, next(src).strip(), sep='\n', file=dest)
        for _ in range(nk):
            dest.write(next(src))
            for i in range(nb):
                line = next(src)
                if i < kept:
                    duplicate_band(line, dest)
    with (target.parent / 'spinor_qp').open('w') as dest:
        for line in (source.parent / 'energy_qp').read_text().splitlines():
            if line.strip() and line.split()[0].isdigit():
                duplicate_band(line, dest)
            else:
                print(line, file=dest)

    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2.)
    name = 'KS_eigenvector_0.txt'
    with (source / name).open() as src, (target / name).open('w') as dest:
        for _ in range(nk):
            dest.write(next(src))
            psi = np.loadtxt(src, max_rows=nao*nb).view(complex).reshape(nao, nb)
            spinors = np.kron(psi[:, :kept], rotation)
            np.savetxt(dest, spinors.reshape(-1).view(float).reshape(-1, 2))

    # The velocity operator is the identity in spin. Preserve the v1 layout.
    with (source / 'velocity_matrix').open('rb') as src, (target / 'velocity_matrix').open('wb') as dest:
        marker, kind, *_ = struct.unpack('<7i', src.read(28))
        dest.write(struct.pack('<7i', marker, kind, nk, ns, 2*kept, 2*nao, 3))
        offsets = [struct.unpack('<iq', src.read(12)) for _ in range(nk)]
        for k, _ in offsets:
            dest.write(struct.pack('<iq', k, 28 + 12*nk + (k-1)*3*(2*kept)**2*16))
        for _, offset in offsets:
            src.seek(offset)
            v = np.fromfile(src, dtype='<c16', count=3*nb*nb).reshape(3, nb, nb)
            np.kron(v[:, :kept, :kept], np.eye(2)).tofile(dest)


def spinor_ao_basis(source, target):
    """Build the equivalent spinor-AO input, with genuinely complex v1 RI blocks."""
    target.mkdir()
    for path in source.iterdir():
        if path.name not in ('basis_out', 'Cs_data_0.txt', 'KS_eigenvector_0.txt'):
            (target / path.name).symlink_to(path)

    # Both Si sites have the same 25 spatial AOs and 109 auxiliary functions.
    (target / 'basis_out').write_text('1 100 218 aims\n1 50 109\n')
    phase = np.exp(0.1j * np.arange(50))
    pair_phase = phase.conj()[:, None] * phase
    name = 'KS_eigenvector_0.txt'
    with (source / name).open() as src, (target / name).open('w') as dest:
        nk, _, nb, width = map(int, (source / 'band_out').read_text().split()[:4])
        for _ in range(nk):
            dest.write(next(src))
            psi = np.loadtxt(src, max_rows=width*nb).view(complex).reshape(width, nb)
            psi *= np.tile(phase.conj(), 2)[:, None]
            np.savetxt(dest, psi.reshape(-1).view(float).reshape(-1, 2))

    # C' = D^H (C x I_spin) D with the inverse AO phase in psi above.
    record = struct.Struct('<5idq')
    name = 'Cs_data_0.txt'
    with (source / name).open('rb') as src, (target / name).open('wb') as dest:
        nat, cells, count = struct.unpack('<3i', src.read(12))
        dest.write(struct.pack('<3i2q', -10267454, nat, cells, count, count))
        table = dest.tell()
        dest.seek(table + record.size * count)
        for i in range(count):
            *key, ni, nj, naux = struct.unpack('<8i', src.read(32))
            c = np.fromfile(src, dtype='<f8', count=ni*nj*naux).reshape(ni, nj, naux)
            block = np.kron(c, np.eye(2)[:, :, None]) * pair_phase[:, :, None]
            offset = dest.tell()
            dest.seek(table + record.size*i)
            dest.write(record.pack(*key, np.abs(block).max(), offset))
            dest.seek(offset)
            block.tofile(dest)


def check_spinor(executable, work):
    """At zero SOC, the complete spinor spectrum contains one singlet and three triplets."""
    fixture = work / 'fixture'
    double_spin_basis(fixture / 'electronic', fixture / 'spinor')
    options = options_for(fixture, {'options': {
        'screened_format': 'fhi_aims_w', 'bse_tda': 'both',
        'bse_spin_types': 'singlet triplet', 'out_screening_matrices': 'false',
        'bse_ri_batch_blocks': '3'}})
    run_bse(executable, work / 'scalar', options, 1)
    options.update(input_dir=str(fixture / 'spinor'), qp_data=str(fixture / 'spinor_qp'),
                   nocc=4, nvirt=4, bse_spin_types='spinor', wavefunction_gauge='auto')
    run_bse(executable, work / 'spinor', options, 2)
    spinor_ao_basis(fixture / 'spinor', fixture / 'spinor_ao')
    options['input_dir'] = str(fixture / 'spinor_ao')
    run_bse(executable, work / 'spinor_ao', options, 1)
    for kind in ('tda', 'full'):
        def strengths(case, channel):
            return np.loadtxt(work / case / 'libbse.d' / f'oscillator_strength_{channel}_{kind}.dat')

        singlet = strengths('scalar', 'singlet')
        triplet = strengths('scalar', 'triplet')
        energies = np.sort(np.r_[singlet[:, 1], np.repeat(triplet[:, 1], 3)])
        spectrum = np.loadtxt(work / 'scalar' / 'libbse.d' / f'spectrum_singlet_{kind}.dat')
        for case in ('spinor', 'spinor_ao'):
            spinor = strengths(case, 'spinor')
            np.testing.assert_allclose(np.sort(spinor[:, 1]), energies, atol=1e-8, rtol=0)
            # Degenerate eigenstates can mix. Compare integrated and broadened strengths.
            np.testing.assert_allclose(spinor[:, 2:5].sum(0), singlet[:, 2:5].sum(0),
                                       rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(
                np.loadtxt(work / case / 'libbse.d' / f'spectrum_spinor_{kind}.dat'),
                spectrum, rtol=1e-9, atol=1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--case', required=True)
    args = parser.parse_args()
    work = (args.work / (args.case + '_' + str(time.time_ns()))).resolve()
    work.mkdir(parents=True)
    extract_verified('inputs.tar.xz', work / 'fixture')
    restore_screening(work / 'fixture')
    if args.case == 'spinor':
        return check_spinor(args.executable.resolve(), work)
    extract_verified('references.tar.gz', work / 'references')
    definition = tomllib.loads((FIXTURE_ROOT / 'cases.toml').read_text())[args.case]
    symmetry_metrics = None
    if definition.get('w_all_symmetry', False):
        extract_verified('w_all_symmetry.tar.xz', work / 'fixture')
        restore_screening(work / 'fixture', 'screening_all')
        symmetry_metrics = restore_and_check_symmetry(work / 'fixture')
    options = options_for(work / 'fixture', definition)
    if symmetry_metrics is not None:
        options['screened_dir'] = str(work / 'fixture/screening_all')
    run_bse(args.executable.resolve(), work / 'candidate', options, definition['ranks'])
    output = work / 'candidate/libbse.d'
    reference = work / 'references' / definition['reference']
    requires_screening = 'chi0' in options['screened_format']
    metrics = compare_directories(reference, output, requires_screening)
    print_eigenstate_matches(args.case + ' vs frozen reference', metrics['eigenpairs'])
    energies, amplitudes = read_eigenpairs(output)
    dimension = 8 * int(options['nocc']) * int(options['nvirt'])
    if len(energies) != dimension or amplitudes.shape != (dimension, dimension):
        raise ValueError('Eigenpair dimensions do not match the selected band window')
    reference_spectrum = np.loadtxt(reference / 'spectrum_singlet_tda.dat')
    candidate_spectrum = np.loadtxt(output / 'spectrum_singlet_tda.dat')
    if reference_spectrum.shape != candidate_spectrum.shape or not np.isfinite(candidate_spectrum).all():
        raise ValueError('Invalid spectrum dimensions or entries')
    if not np.allclose(reference_spectrum[:, 0], candidate_spectrum[:, 0], rtol=0, atol=1e-12):
        raise ValueError('Spectrum energy grid differs')
    spectrum_error = float(np.linalg.norm(candidate_spectrum[:, 1:] - reference_spectrum[:, 1:]) /
                           max(np.linalg.norm(reference_spectrum[:, 1:]), 1e-30))
    metrics['spectrum_relative_error'] = spectrum_error
    metrics['pass'] &= spectrum_error <= 2e-5
    if symmetry_metrics is not None:
        geometry_path = work / 'fixture/provenance/gw/geometry.in'
        # The old archive has eigenpairs and a broadened spectrum, but no per-state
        # momentum strengths. Reuse the full-W input to provide the dielectric reference.
        full_w_options = dict(options)
        full_w_options['screened_dir'] = str(work / 'fixture/screening')
        run_bse(args.executable.resolve(), work / 'full_w', full_w_options, definition['ranks'])
        full_w_output = work / 'full_w/libbse.d'
        full_w_metrics = compare_directories(reference, full_w_output)
        full_w_spectrum = np.loadtxt(full_w_output / 'spectrum_singlet_tda.dat')
        if full_w_spectrum.shape != reference_spectrum.shape or not np.isfinite(full_w_spectrum).all():
            raise ValueError('Invalid full-W reference spectrum')
        if not np.allclose(full_w_spectrum[:, 0], reference_spectrum[:, 0], rtol=0, atol=1e-12):
            raise ValueError('Full-W reference energy grid differs')
        full_w_spectrum_error = float(np.linalg.norm(full_w_spectrum[:, 1:] - reference_spectrum[:, 1:])
                                      / max(np.linalg.norm(reference_spectrum[:, 1:]), 1e-30))
        full_w_metrics['spectrum_relative_error'] = full_w_spectrum_error
        full_w_metrics['pass'] &= full_w_spectrum_error <= 2e-5
        metrics['full_w_reference'] = full_w_metrics
        metrics['pass'] &= full_w_metrics['pass']
        photon_ev, reference_dielectric = dielectric_spectrum(full_w_output, geometry_path)
        _, candidate_dielectric = dielectric_spectrum(output, geometry_path)
        dielectric_norms = np.linalg.norm(reference_dielectric, axis=0)
        if np.any(dielectric_norms <= 0):
            raise ValueError('Zero reference dielectric spectrum')
        dielectric_errors = np.linalg.norm(candidate_dielectric - reference_dielectric, axis=0) / dielectric_norms
        symmetry_metrics['dielectric_relative_error_xyz'] = dielectric_errors.tolist()
        symmetry_metrics['dielectric_relative_tolerance'] = 2e-5
        metrics['w_all_symmetry'] = symmetry_metrics
        metrics['pass'] &= bool(np.all(dielectric_errors <= 2e-5))
        np.savetxt(work / 'dielectric_comparison.dat',
                   np.column_stack((photon_ev, reference_dielectric, candidate_dielectric)),
                   header='energy_eV ref_eps2_x ref_eps2_y ref_eps2_z all_eps2_x all_eps2_y all_eps2_z')
    if requires_screening:
        replay = screening_to_cache(output, work / 'replay_W', float(options['bse_plasma_energy_ev']))
        replay_options = dict(options)
        replay_options.update({'screened_format': replay['format'], 'screened_dir': str(work / 'replay_W'),
                               'bse_plasma_energy_ev': '0', 'out_screening_matrices': 'false'})
        run_bse(args.executable.resolve(), work / 'replay', replay_options, definition['ranks'])
        replay_energies, replay_amplitudes = read_eigenpairs(work / 'replay/libbse.d')
        metrics['W_replay'] = compare_eigenpairs(energies, amplitudes, replay_energies, replay_amplitudes)
        metrics['pass'] &= metrics['W_replay']['pass']
        print_eigenstate_matches('W replay vs chi0/dynamic path', metrics['W_replay'])
    (work / 'comparison.txt').write_text(pprint.pformat(metrics) + '\n')
    summary_metrics = dict(metrics)
    for key in ('eigenpairs', 'W_replay'):
        if key in summary_metrics:
            summary_metrics[key] = {name: value for name, value in metrics[key].items() if name != 'states'}
    print(pprint.pformat({'case': args.case, 'work': str(work), **summary_metrics}))
    return 0 if metrics['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
