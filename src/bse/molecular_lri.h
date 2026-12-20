#pragma once
#include "utils/memory.h"

#include "bse_types.h"
#include "exciton_momentum.h"
#include "lr_2d.h"
#include "lr_3d.h"
#include "molecular_lri_comm.h"

#include <librpa_file_reader.hpp>

#include <RI/physics/LR.h>

#include <fstream>
#include <functional>
#include <map>
#include <vector>

#define LIBBSE_HAS_MOMENTUM_REUSE 1
#define LIBBSE_HAS_SPINOR_KERNELS 1

namespace libbse
{

// Put the fine-grid KS states in the producer-compatible band gauge and
// return p_n(k) for psi_n(k) -> p_n(k) psi_n(k).  The returned phases are
// replicated on every MPI rank in (k, selected-band) order so observables
// built from a separately supplied MO operator can be transformed with the
// same gauge.
std::vector<Complex> apply_wavefunction_gauge(
    librpa_int::Dataset &dataset,
    const InputParameters &options,
    const QuasiparticleBands &qp);

// A class that manages the LibRI LR object for molecular BSE calculations.
class MolecularLri
{
public:
    // A scan needs every electron k on ranks owning a hole pair. Single-Q
    // callers keep the original, smaller local set of shifted wavefunctions.
    enum class MomentumScope { single, all };
    MolecularLri(librpa_int::Dataset &dataset,
                 const InputParameters &options,
                 const QuasiparticleBands &qp,
                 MomentumScope scope = MomentumScope::single);

    // In all-momenta mode, switch the electron permutations without
    // rebuilding the AO-to-MO or interaction data.
    void set_momentum(const KPoint &q);

    const std::vector<int> &local_i_atoms() const { return lr_.list_I; }
    const std::vector<int> &local_j_atoms() const { return lr_.list_J; }

    void prepare_2d_lr(const TensorMap<Complex> &bare_coulomb,
                       TensorMap<Complex> &screened_interaction,
                       bool used_full_v_for_w = false);
    void prepare_3d_lr(const TensorMap<Complex> &bare_coulomb,
                       TensorMap<Complex> &screened_interaction);
    void initialize(TensorMap<Complex> &coefficients,
                    TensorMap<Complex> &bare_coulomb,
                    TensorMap<Complex> &screened_interaction);

    void add_hartree_a(std::vector<Complex> &matrix,
                       const librpa_int::ArrayDesc &descriptor,
                       double coefficient);
    void add_hartree_b(std::vector<Complex> &matrix,
                       const librpa_int::ArrayDesc &descriptor,
                       double coefficient);
    void add_screened_a(std::vector<Complex> &matrix,
                        const librpa_int::ArrayDesc &descriptor,
                        double coefficient);
    void add_screened_b(std::vector<Complex> &matrix,
                        const librpa_int::ArrayDesc &descriptor,
                        double coefficient);

    // Replace only W after the static solve; retain the already transformed
    // RI coefficients and fine-grid wave functions for the effective kernel.
    void replace_screened(TensorMap<Complex> &screened);
    // BvK period of the W(R) tensors when it differs from the SCF k grid (W built
    // on a coarser q grid); used by the even-grid boundary averaging. Call before
    // initialize().
    void set_screened_period(const std::array<int, 3> &screened_period)
    {
        screened_period_ = screened_period;
    }
    void release_interactions();

private:
    // Memory-bounded path (bse_ri_batch_blocks > 0). The interaction V(Q)
    // or W(q) is assembled once per q as a dense rank-local auxiliary matrix,
    // and each returned k-pair block is formed by two threaded BLAS-3 products.
    void add_batched(std::vector<Complex> &matrix,
                     const librpa_int::ArrayDesc &descriptor,
                     double coefficient, bool hartree, bool is_a);
    void add_batched_hartree(std::vector<Complex> &matrix,
                             const librpa_int::ArrayDesc &descriptor,
                             double coefficient, bool is_a);
    void add_batched_screened(std::vector<Complex> &matrix,
                              const librpa_int::ArrayDesc &descriptor,
                              double coefficient, bool is_a);
    void build_exact_q_map();
    void build_wavefunctions();
    void fold_spin_into_ao();

    std::function<void(int, int, const KPoint &, RI::Tensor<Complex> &)> correct_w_;
    void prepare_legacy_screening();

    // Add the boundary correction to w_boundary_pair in place.
    void apply_w_boundary_correction(
        int w_boundary_iatom, int w_boundary_jatom,
        const KPoint &w_boundary_qfrac,
        RI::Tensor<Complex> &w_boundary_pair) const;

    librpa_int::Dataset &dataset_;
    const InputParameters &options_;
    const QuasiparticleBands &qp_;
    TensorMap<Complex> w_boundary_tensors_;
    LongRange2DState lr_2d_;
    LongRange3DState lr_3d_;
    std::array<int, 3> fine_qmesh_{0, 0, 0};
    std::array<int, 3> screened_period_{};
    MomentumScope scope_;
    ExcitonMomentum momentum_;
    int nk_ = 0;
    int pair_dimension_ = 0;
    RI::LR<int, int, 3, Complex> lr_;
    std::ofstream log_;
    std::unique_ptr<MemoryWatch> memory_;
};

} // namespace libbse
