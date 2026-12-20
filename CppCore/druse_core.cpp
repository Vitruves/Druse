// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_core_internal.h"
#include <arm_neon.h>
#include <Eigen/Dense>
#include <GraphMol/MolStandardize/Charge.h>
#include "druse_parallel.h"
#ifdef DRUSE_HAS_OPENMM
#include <openmm/Platform.h>
#endif

#include <cstring>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

using namespace RDKit;

namespace {

constexpr int32_t VINA_XS_C_H = 0;
constexpr int32_t VINA_XS_C_P = 1;
constexpr int32_t VINA_XS_N_P = 2;
constexpr int32_t VINA_XS_N_D = 3;
constexpr int32_t VINA_XS_N_A = 4;
constexpr int32_t VINA_XS_N_DA = 5;
constexpr int32_t VINA_XS_O_P = 6;
constexpr int32_t VINA_XS_O_D = 7;
constexpr int32_t VINA_XS_O_A = 8;
constexpr int32_t VINA_XS_O_DA = 9;
constexpr int32_t VINA_XS_S_P = 10;
constexpr int32_t VINA_XS_P_P = 11;
constexpr int32_t VINA_XS_F_H = 12;
constexpr int32_t VINA_XS_Cl_H = 13;
constexpr int32_t VINA_XS_Br_H = 14;
constexpr int32_t VINA_XS_I_H = 15;
constexpr int32_t VINA_XS_Si = 16;
constexpr int32_t VINA_XS_At = 17;
constexpr int32_t VINA_XS_Met_D = 18;
constexpr int32_t VINA_XS_OTHER = 31;

bool is_metal_atomic_num(unsigned int atomicNum) {
    switch (atomicNum) {
        case 3: case 4: case 11: case 12: case 13: case 19: case 20:
        case 21: case 22: case 23: case 24: case 25: case 26: case 27:
        case 28: case 29: case 30: case 31:
            return true;
        default:
            return false;
    }
}

bool is_hetero_atomic_num(unsigned int atomicNum) {
    return atomicNum != 1 && atomicNum != 6;
}

bool bonded_to_heteroatom(const Atom &atom) {
    const auto &mol = atom.getOwningMol();
    for (const auto *nbr : mol.atomNeighbors(&atom)) {
        if (is_hetero_atomic_num(nbr->getAtomicNum())) {
            return true;
        }
    }
    return false;
}

std::unique_ptr<MolChemicalFeatureFactory> make_vina_feature_factory() {
    static constexpr const char *kBaseFeaturesPath = "/opt/homebrew/opt/rdkit/share/RDKit/Data/BaseFeatures.fdef";
    std::ifstream input(kBaseFeaturesPath);
    if (!input.good()) {
        return nullptr;
    }

    std::stringstream buffer;
    buffer << input.rdbuf();
    return std::unique_ptr<MolChemicalFeatureFactory>(buildFeatureFactory(buffer.str()));
}

} // namespace

const MolChemicalFeatureFactory *vina_feature_factory() {
    static const std::unique_ptr<MolChemicalFeatureFactory> factory = make_vina_feature_factory();
    return factory.get();
}

// AutoDock Vina XS heteroatom typing, self-contained (no fdef dependency).
// O: always an acceptor, donor when it carries an H.
// N: donor when it carries an H; acceptor per AD4 "NA" (as Meeko/Vina assign it):
// not cationic, not 4-connected, not an aromatic N with 3 connections (pyrrole/indole),
// and not a trivalent N conjugated to an aromatic ring (aniline) or bonded to an
// amide/amidine/sulfonamide-like C or S carrying a double bond to N/O/S.
// Neutral imines (=NH, degree 2) and non-conjugated sp3 aliphatic amines (-NH2, -NH-)
// retain a lone pair and become N_DA (donor + acceptor).
static bool is_ad4_nitrogen_acceptor(const ROMol &mol, const Atom &atom) {
    if (atom.getFormalCharge() > 0) return false;
    const unsigned int degree = atom.getTotalDegree();
    if (degree >= 4) return false;
    if (degree < 3) return true;
    if (atom.getIsAromatic()) return false;

    for (const auto *nbr : mol.atomNeighbors(&atom)) {
        if (nbr->getIsAromatic()) return false;
        if (nbr->getAtomicNum() != 6 && nbr->getAtomicNum() != 16) continue;
        for (const auto *bond : mol.atomBonds(nbr)) {
            if (bond->getBondType() != Bond::DOUBLE) continue;
            const unsigned int other = bond->getOtherAtom(nbr)->getAtomicNum();
            if (other == 7 || other == 8 || other == 16) return false;
        }
    }
    return true;
}

void compute_donor_acceptor_flags(
    const ROMol &mol,
    std::vector<bool> &donorFlags,
    std::vector<bool> &acceptorFlags
) {
    donorFlags.assign(mol.getNumAtoms(), false);
    acceptorFlags.assign(mol.getNumAtoms(), false);

    for (const auto *atom : mol.atoms()) {
        const unsigned int idx = atom->getIdx();
        switch (atom->getAtomicNum()) {
            case 7:
                donorFlags[idx] = atom->getTotalNumHs(true) > 0;
                acceptorFlags[idx] = is_ad4_nitrogen_acceptor(mol, *atom);
                break;
            case 8:
                donorFlags[idx] = atom->getTotalNumHs(true) > 0;
                acceptorFlags[idx] = true;
                break;
            default:
                break;
        }
    }
}

int32_t vina_xs_type_for_atom(
    const ROMol &,
    const Atom &atom,
    const std::vector<bool> &donorFlags,
    const std::vector<bool> &acceptorFlags
) {
    const unsigned int idx = atom.getIdx();
    const bool donor = idx < donorFlags.size() ? donorFlags[idx] : false;
    const bool acceptor = idx < acceptorFlags.size() ? acceptorFlags[idx] : false;

    switch (atom.getAtomicNum()) {
        case 6:
            return bonded_to_heteroatom(atom) ? VINA_XS_C_P : VINA_XS_C_H;
        case 7:
            if (acceptor && donor) return VINA_XS_N_DA;
            if (acceptor) return VINA_XS_N_A;
            if (donor) return VINA_XS_N_D;
            return VINA_XS_N_P;
        case 8:
            if (acceptor && donor) return VINA_XS_O_DA;
            if (acceptor) return VINA_XS_O_A;
            if (donor) return VINA_XS_O_D;
            return VINA_XS_O_P;
        case 16:
            return VINA_XS_S_P;
        case 15:
            return VINA_XS_P_P;
        case 9:
            return VINA_XS_F_H;
        case 17:
            return VINA_XS_Cl_H;
        case 35:
            return VINA_XS_Br_H;
        case 53:
            return VINA_XS_I_H;
        case 14:
            return VINA_XS_Si;
        case 85:
            return VINA_XS_At;
        default:
            if (is_metal_atomic_num(atom.getAtomicNum())) {
                return VINA_XS_Met_D;
            }
            return VINA_XS_OTHER;
    }
}

// ============================================================================
// Helpers
// ============================================================================

DruseMoleculeResult* make_error(const char *msg) {
    auto *res = new DruseMoleculeResult();
    memset(res, 0, sizeof(DruseMoleculeResult));
    res->success = false;
    strncpy(res->errorMessage, msg, sizeof(res->errorMessage) - 1);
    return res;
}

bool conformer_is_collapsed(const ROMol &mol, const Conformer &conf) {
    const unsigned n = mol.getNumAtoms();
    const double *topo = MolOps::getDistanceMat(mol);
    const double minSq = kCollapsedHeavyAtomDistance * kCollapsedHeavyAtomDistance;

    // Extract heavy-atom coordinates into compact SoA buffer (stack for n <= 256)
    double stackBuf[256 * 3];
    unsigned stackIdx[256];
    std::vector<double> heapBuf;
    std::vector<unsigned> heapIdx;
    double *hx = stackBuf, *hy = stackBuf + 256, *hz = stackBuf + 512;
    unsigned *hIdx = stackIdx;
    if (n > 256) {
        heapBuf.resize(size_t(n) * 3);
        heapIdx.resize(n);
        hx = heapBuf.data(); hy = hx + n; hz = hx + 2 * n;
        hIdx = heapIdx.data();
    }

    size_t nh = 0;
    for (unsigned a = 0; a < n; a++) {
        const auto &pa = conf.getAtomPos(a);
        if (!std::isfinite(pa.x) || !std::isfinite(pa.y) || !std::isfinite(pa.z)) return true;
        if (mol.getAtomWithIdx(a)->getAtomicNum() <= 1) continue;
        hx[nh] = pa.x; hy[nh] = pa.y; hz[nh] = pa.z;
        hIdx[nh] = a;
        nh++;
    }

    const float64x2_t vMinSq = vdupq_n_f64(minSq);
    for (size_t i = 0; i < nh; ++i) {
        const unsigned a = hIdx[i];
        const double *topoRow = topo + size_t(a) * n;
        const float64x2_t vax = vdupq_n_f64(hx[i]);
        const float64x2_t vay = vdupq_n_f64(hy[i]);
        const float64x2_t vaz = vdupq_n_f64(hz[i]);

        size_t j = i + 1;
        for (; j + 2 <= nh; j += 2) {
            float64x2_t dx = vsubq_f64(vax, vld1q_f64(hx + j));
            float64x2_t dy = vsubq_f64(vay, vld1q_f64(hy + j));
            float64x2_t dz = vsubq_f64(vaz, vld1q_f64(hz + j));
            float64x2_t d2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            uint64x2_t hit = vcltq_f64(d2, vMinSq);
            if ((vgetq_lane_u64(hit, 0) && topoRow[hIdx[j]] >= 3.0) ||
                (vgetq_lane_u64(hit, 1) && topoRow[hIdx[j + 1]] >= 3.0)) {
                return true;
            }
        }
        for (; j < nh; ++j) {
            if (topoRow[hIdx[j]] < 3.0) continue;
            double dx = hx[i] - hx[j], dy = hy[i] - hy[j], dz = hz[i] - hz[j];
            if (dx*dx + dy*dy + dz*dz < minSq) return true;
        }
    }
    return false;
}

/// Position (in conformer iteration order) of the lowest-energy non-collapsed conformer
/// after MMFFOptimizeMoleculeConfs, or -1 when every conformer collapsed.
static int lowest_energy_valid_conformer(const ROMol &mol, const std::vector<std::pair<int, double>> &mmffResults) {
    int best = -1;
    double bestE = std::numeric_limits<double>::quiet_NaN();
    int ci = 0;
    for (auto it = mol.beginConformers(); it != mol.endConformers(); ++it, ++ci) {
        if (conformer_is_collapsed(mol, **it)) continue;
        double e = conformer_mmff_energy(mmffResults, ci);
        if (best < 0 || energy_less_nan_last({ci, e}, {best, bestE})) {
            best = ci;
            bestE = e;
        }
    }
    return best;
}

static const Conformer &conformer_at(const ROMol &mol, int position) {
    auto it = mol.beginConformers();
    std::advance(it, position);
    return **it;
}

static void copy_positions(const Conformer &from, Conformer &to) {
    for (unsigned a = 0; a < from.getNumAtoms(); a++) to.setAtomPos(a, from.getAtomPos(a));
}

void minimize_confs_mmff_or_uff(
    RWMol &mol,
    std::vector<std::pair<int, double>> &results,
    int numThreads,
    int maxIters,
    double nonBondedThreshold
) {
    results.clear();
    auto allFailed = [](const std::vector<std::pair<int, double>> &res) {
        if (res.empty()) return true;
        for (const auto &p : res) {
            if (p.first >= 0 && std::isfinite(p.second)) return false;
        }
        return true;
    };

    // Level 1 GPU acceleration: dispatch multi-conformer MMFF94 minimization directly to Metal.
    if (mol.getNumConformers() >= 2 && mol.getNumConformers() <= 512 &&
        mol.getNumAtoms() >= 2 && mol.getNumAtoms() <= 128) {
        std::vector<std::pair<int, double>> gpuRes;
        int gpuDone = minimize_mmff_metal(mol, gpuRes, std::min(maxIters, 400));
        if (gpuDone >= 0 && !allFailed(gpuRes)) {
            results.swap(gpuRes);
            return;
        }
    }

    if (MMFF::MMFFMolProperties(mol, "MMFF94").isValid()) {
        try {
            MMFF::MMFFOptimizeMoleculeConfs(mol, results, numThreads, maxIters, "MMFF94", nonBondedThreshold);
        } catch (...) {
            results.clear();
        }
    }
    if (allFailed(results) && MMFF::MMFFMolProperties(mol, "MMFF94s").isValid()) {
        results.clear();
        try {
            MMFF::MMFFOptimizeMoleculeConfs(mol, results, numThreads, maxIters, "MMFF94s", nonBondedThreshold);
        } catch (...) {
            results.clear();
        }
    }

    if (allFailed(results)) {
        results.clear();
        try {
            if (UFF::getAtomTypes(mol).second) {
                UFF::UFFOptimizeMoleculeConfs(mol, results, numThreads, maxIters);
            }
        } catch (...) {
            results.clear();
        }
    }
}

double heavy_atom_aligned_rmsd(const ROMol &mol, const Conformer &confA, const Conformer &confB) {
    const unsigned nTot = mol.getNumAtoms();
    double stackBuf[256 * 6];
    std::vector<double> heapBuf;
    size_t cap = (nTot <= 256) ? 256 : size_t(nTot);
    double *px = stackBuf;
    if (nTot > 256) { heapBuf.resize(cap * 6); px = heapBuf.data(); }
    double *py = px + cap, *pz = px + 2 * cap;
    double *qx = px + 3 * cap, *qy = px + 4 * cap, *qz = px + 5 * cap;

    size_t n = 0;
    double mpx = 0, mpy = 0, mpz = 0, mqx = 0, mqy = 0, mqz = 0;
    for (unsigned a = 0; a < nTot; a++) {
        if (mol.getAtomWithIdx(a)->getAtomicNum() <= 1) continue;
        const auto &pa = confA.getAtomPos(a);
        const auto &pb = confB.getAtomPos(a);
        px[n] = pa.x; py[n] = pa.y; pz[n] = pa.z;
        qx[n] = pb.x; qy[n] = pb.y; qz[n] = pb.z;
        mpx += pa.x; mpy += pa.y; mpz += pa.z;
        mqx += pb.x; mqy += pb.y; mqz += pb.z;
        n++;
    }
    if (n <= 1) return 0.0;

    const double invN = 1.0 / static_cast<double>(n);
    mpx *= invN; mpy *= invN; mpz *= invN;
    mqx *= invN; mqy *= invN; mqz *= invN;

    if (n == 2) {
        double p0 = std::sqrt((px[0]-mpx)*(px[0]-mpx) + (py[0]-mpy)*(py[0]-mpy) + (pz[0]-mpz)*(pz[0]-mpz));
        double q0 = std::sqrt((qx[0]-mqx)*(qx[0]-mqx) + (qy[0]-mqy)*(qy[0]-mqy) + (qz[0]-mqz)*(qz[0]-mqz));
        return std::abs(p0 - q0);
    }

    // Center & accumulate 3x3 covariance H = P * Q^T in 2-wide ARM64 NEON f64
    float64x2_t vmpx = vdupq_n_f64(mpx), vmpy = vdupq_n_f64(mpy), vmpz = vdupq_n_f64(mpz);
    float64x2_t vmqx = vdupq_n_f64(mqx), vmqy = vdupq_n_f64(mqy), vmqz = vdupq_n_f64(mqz);
    float64x2_t h00 = vdupq_n_f64(0), h01 = vdupq_n_f64(0), h02 = vdupq_n_f64(0);
    float64x2_t h10 = vdupq_n_f64(0), h11 = vdupq_n_f64(0), h12 = vdupq_n_f64(0);
    float64x2_t h20 = vdupq_n_f64(0), h21 = vdupq_n_f64(0), h22 = vdupq_n_f64(0);
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t vpx = vsubq_f64(vld1q_f64(px + i), vmpx);
        float64x2_t vpy = vsubq_f64(vld1q_f64(py + i), vmpy);
        float64x2_t vpz = vsubq_f64(vld1q_f64(pz + i), vmpz);
        float64x2_t vqx = vsubq_f64(vld1q_f64(qx + i), vmqx);
        float64x2_t vqy = vsubq_f64(vld1q_f64(qy + i), vmqy);
        float64x2_t vqz = vsubq_f64(vld1q_f64(qz + i), vmqz);
        vst1q_f64(px + i, vpx); vst1q_f64(py + i, vpy); vst1q_f64(pz + i, vpz);
        vst1q_f64(qx + i, vqx); vst1q_f64(qy + i, vqy); vst1q_f64(qz + i, vqz);
        h00 = vfmaq_f64(h00, vpx, vqx); h01 = vfmaq_f64(h01, vpx, vqy); h02 = vfmaq_f64(h02, vpx, vqz);
        h10 = vfmaq_f64(h10, vpy, vqx); h11 = vfmaq_f64(h11, vpy, vqy); h12 = vfmaq_f64(h12, vpy, vqz);
        h20 = vfmaq_f64(h20, vpz, vqx); h21 = vfmaq_f64(h21, vpz, vqy); h22 = vfmaq_f64(h22, vpz, vqz);
    }
    Eigen::Matrix3d H;
    H(0,0) = vaddvq_f64(h00); H(0,1) = vaddvq_f64(h01); H(0,2) = vaddvq_f64(h02);
    H(1,0) = vaddvq_f64(h10); H(1,1) = vaddvq_f64(h11); H(1,2) = vaddvq_f64(h12);
    H(2,0) = vaddvq_f64(h20); H(2,1) = vaddvq_f64(h21); H(2,2) = vaddvq_f64(h22);
    for (; i < n; ++i) {
        px[i] -= mpx; py[i] -= mpy; pz[i] -= mpz;
        qx[i] -= mqx; qy[i] -= mqy; qz[i] -= mqz;
        H(0,0) += px[i]*qx[i]; H(0,1) += px[i]*qy[i]; H(0,2) += px[i]*qz[i];
        H(1,0) += py[i]*qx[i]; H(1,1) += py[i]*qy[i]; H(1,2) += py[i]*qz[i];
        H(2,0) += pz[i]*qx[i]; H(2,1) += pz[i]*qy[i]; H(2,2) += pz[i]*qz[i];
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d R = V * U.transpose();
    if (R.determinant() < 0.0) {
        V.col(2) *= -1.0;
        R = V * U.transpose();
    }

    // Compute ||R*P - Q||^2 directly in 2-wide ARM64 NEON f64 (zero heap allocation)
    float64x2_t r00 = vdupq_n_f64(R(0,0)), r01 = vdupq_n_f64(R(0,1)), r02 = vdupq_n_f64(R(0,2));
    float64x2_t r10 = vdupq_n_f64(R(1,0)), r11 = vdupq_n_f64(R(1,1)), r12 = vdupq_n_f64(R(1,2));
    float64x2_t r20 = vdupq_n_f64(R(2,0)), r21 = vdupq_n_f64(R(2,1)), r22 = vdupq_n_f64(R(2,2));
    float64x2_t vSq = vdupq_n_f64(0.0);
    i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t vpx = vld1q_f64(px + i), vpy = vld1q_f64(py + i), vpz = vld1q_f64(pz + i);
        float64x2_t dx = vsubq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(r00, vpx), r01, vpy), r02, vpz), vld1q_f64(qx + i));
        float64x2_t dy = vsubq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(r10, vpx), r11, vpy), r12, vpz), vld1q_f64(qy + i));
        float64x2_t dz = vsubq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(r20, vpx), r21, vpy), r22, vpz), vld1q_f64(qz + i));
        vSq = vfmaq_f64(vfmaq_f64(vfmaq_f64(vSq, dx, dx), dy, dy), dz, dz);
    }
    double sqSum = vaddvq_f64(vSq);
    for (; i < n; ++i) {
        double dx = R(0,0)*px[i] + R(0,1)*py[i] + R(0,2)*pz[i] - qx[i];
        double dy = R(1,0)*px[i] + R(1,1)*py[i] + R(1,2)*pz[i] - qy[i];
        double dz = R(2,0)*px[i] + R(2,1)*py[i] + R(2,2)*pz[i] - qz[i];
        sqSum += dx*dx + dy*dy + dz*dz;
    }
    return std::sqrt(std::max(0.0, sqSum * invN));
}

bool reembed_valid_conformer(RWMol &mol, int confId, double *energy) {
    constexpr int kAttempts = 3;
    constexpr int kTrialConformers = 4;
    for (int attempt = 1; attempt <= kAttempts; attempt++) {
        RWMol trial(mol);
        DGeomHelpers::EmbedParameters params = DGeomHelpers::ETKDGv3;
        params.randomSeed = 42 + 7919 * attempt;
        params.useRandomCoords = true;
        params.numThreads = 1;
        auto cids = DGeomHelpers::EmbedMultipleConfs(trial, kTrialConformers, params);
        if (cids.empty()) continue;
        std::vector<std::pair<int, double>> results;
        minimize_confs_mmff_or_uff(trial, results, 1, 1000);
        int best = lowest_energy_valid_conformer(trial, results);
        if (best < 0) continue;
        copy_positions(conformer_at(trial, best), mol.getConformer(confId));
        if (energy) *energy = conformer_mmff_energy(results, best);
        return true;
    }
    fprintf(stderr, "[druse] every MMFF conformer collapsed (non-bonded heavy atoms < %.1f A) for %s\n",
            kCollapsedHeavyAtomDistance, MolToSmiles(mol).c_str());
    return false;
}

bool mmff_minimize_single(RWMol &mol, int confId, double *energy) {
    std::pair<int, double> res = {-1, std::numeric_limits<double>::quiet_NaN()};
    if (MMFF::MMFFMolProperties(mol, "MMFF94").isValid()) {
        try { res = MMFF::MMFFOptimizeMolecule(mol, 1000, "MMFF94", 10.0, confId); } catch (...) {}
    }
    if (res.first < 0 && MMFF::MMFFMolProperties(mol, "MMFF94s").isValid()) {
        try { res = MMFF::MMFFOptimizeMolecule(mol, 1000, "MMFF94s", 10.0, confId); } catch (...) {}
    }
    if (res.first < 0 && UFF::getAtomTypes(mol).second) {
        try { res = UFF::UFFOptimizeMolecule(mol, 1000, 10.0, confId); } catch (...) {}
    }
    double e = (res.first >= 0 && std::isfinite(res.second))
        ? res.second : std::numeric_limits<double>::quiet_NaN();
    if (conformer_is_collapsed(mol, mol.getConformer(confId))) {
        return reembed_valid_conformer(mol, confId, energy);
    }
    if (energy) *energy = e;
    return true;
}

bool mmff_minimize_confs_pick_best(RWMol &mol) {
    if (mol.getNumConformers() == 0) return false;
    std::vector<std::pair<int, double>> results;
    minimize_confs_mmff_or_uff(mol, results, 1, 1000);
    Conformer &first = **mol.beginConformers();
    int best = lowest_energy_valid_conformer(mol, results);
    if (best < 0) return reembed_valid_conformer(mol, (int)first.getId());
    if (best != 0) copy_positions(conformer_at(mol, best), first);
    return true;
}

int embed_molecule(RWMol &mol) {
    auto metalIds = embed_multiple_metal(mol, 1, 42);
    if (!metalIds.empty()) return metalIds[0];
    DGeomHelpers::EmbedParameters params = DGeomHelpers::ETKDGv3;
    params.randomSeed = 42;
    return DGeomHelpers::EmbedMolecule(mol, params);
}

void populate_pdb_metadata(const RWMol &mol, const Atom &atom, DruseAtom &da) {
    auto populate_from_info = [&](const AtomPDBResidueInfo &info) {
        std::string atomName = info.getName();
        if (!atomName.empty()) strncpy(da.name, atomName.c_str(), sizeof(da.name) - 1);

        std::string residueName = info.getResidueName();
        if (!residueName.empty()) strncpy(da.residueName, residueName.c_str(), sizeof(da.residueName) - 1);

        std::string chainID = info.getChainId();
        if (!chainID.empty()) strncpy(da.chainID, chainID.c_str(), sizeof(da.chainID) - 1);

        std::string altLoc = info.getAltLoc();
        if (!altLoc.empty()) strncpy(da.altLoc, altLoc.c_str(), sizeof(da.altLoc) - 1);

        da.residueSeq = info.getResidueNumber();
        const auto& insertion = info.getInsertionCode();
        if (!insertion.empty() && insertion.front() != ' ') da.insertionCode[0] = insertion.front();
        da.occupancy = (float)info.getOccupancy();
        da.tempFactor = (float)info.getTempFactor();
        da.isHetAtom = info.getIsHeteroAtom();
    };

    if (const auto *info = dynamic_cast<const AtomPDBResidueInfo*>(atom.getMonomerInfo())) {
        populate_from_info(*info);
        return;
    }

    if (atom.getAtomicNum() == 1) {
        for (const auto *nbr : mol.atomNeighbors(&atom)) {
            if (const auto *nbrInfo = dynamic_cast<const AtomPDBResidueInfo*>(nbr->getMonomerInfo())) {
                populate_from_info(*nbrInfo);
                if (!da.name[0]) strncpy(da.name, "H", sizeof(da.name) - 1);
                return;
            }
        }
    }
}

std::vector<int> embed_multiple(RWMol &mol, int numConfs) {
    auto cids = embed_multiple_metal(mol, numConfs, 42);
    if ((int)cids.size() >= numConfs) return cids;
    DGeomHelpers::EmbedParameters params = DGeomHelpers::ETKDGv3;
    params.randomSeed = 42;
    params.clearConfs = cids.empty();
    int remaining = numConfs - (int)cids.size();
    auto extra = DGeomHelpers::EmbedMultipleConfs(mol, remaining, params);
    cids.insert(cids.end(), extra.begin(), extra.end());
    return cids;
}

DruseMoleculeResult* mol_to_result(RWMol &mol, const char *name) {
    auto *res = new DruseMoleculeResult();
    memset(res, 0, sizeof(DruseMoleculeResult));
    res->success = true;

    if (name && name[0])
        strncpy(res->name, name, sizeof(res->name) - 1);

    try {
        std::string smi = MolToSmiles(mol);
        strncpy(res->smiles, smi.c_str(), sizeof(res->smiles) - 1);
    } catch (...) {}

    if (mol.getNumConformers() == 0) {
        // No 3D coords — just return basic info
        res->atomCount = 0;
        res->bondCount = 0;
        res->atoms = nullptr;
        res->bonds = nullptr;
        return res;
    }

    // Use the first available conformer (ID may not be 0 after conformer pruning)
    const auto &conf = *mol.beginConformers()->get();
    int natoms = (int)mol.getNumAtoms();
    res->atomCount = natoms;
    res->atoms = new DruseAtom[natoms];

    for (int i = 0; i < natoms; i++) {
        const auto &pos = conf.getAtomPos(i);
        const auto *atom = mol.getAtomWithIdx(i);
        DruseAtom &da = res->atoms[i];
        memset(&da, 0, sizeof(DruseAtom));
        da.x = (float)pos.x;
        da.y = (float)pos.y;
        da.z = (float)pos.z;
        da.atomicNum = atom->getAtomicNum();
        da.formalCharge = atom->getFormalCharge();

        double gc = 0.0;
        double implicitHydrogenCharge = 0.0;
        atom->getPropIfPresent("_GasteigerCharge", gc);
        atom->getPropIfPresent("_GasteigerHCharge", implicitHydrogenCharge);
        da.charge = static_cast<float>(gc + implicitHydrogenCharge);

        std::string sym = atom->getSymbol();
        strncpy(da.symbol, sym.c_str(), sizeof(da.symbol) - 1);
        populate_pdb_metadata(mol, *atom, da);
        if (!da.name[0]) strncpy(da.name, sym.c_str(), sizeof(da.name) - 1);
    }

    int nbonds = (int)mol.getNumBonds();
    res->bondCount = nbonds;
    res->bonds = new DruseBond[nbonds];

    for (int i = 0; i < nbonds; i++) {
        const auto *bond = mol.getBondWithIdx(i);
        DruseBond &db = res->bonds[i];
        db.atom1 = bond->getBeginAtomIdx();
        db.atom2 = bond->getEndAtomIdx();
        switch (bond->getBondType()) {
            case Bond::SINGLE:   db.order = 1; break;
            case Bond::DOUBLE:   db.order = 2; break;
            case Bond::TRIPLE:   db.order = 3; break;
            case Bond::AROMATIC: db.order = 4; break;
            default:             db.order = 1; break;
        }
    }

    if (mol.getNumHeavyAtoms() <= 200) {
        DruseDescriptors desc = compute_descriptors_for_mol(mol);
        res->descriptors = desc;
        res->hasDescriptors = (desc.heavyAtomCount > 0 && desc.molecularWeight > 0.0f);
        res->molecularWeight = desc.molecularWeight;
        res->logP = desc.logP;
        res->tpsa = desc.tpsa;
        res->hbd = desc.hbd;
        res->hba = desc.hba;
        res->rotatableBonds = desc.rotatableBonds;
    } else {
        res->molecularWeight = (float)Descriptors::calcAMW(mol);
        res->hasDescriptors = false;
    }
    res->numConformers = mol.getNumConformers();

    return res;
}

// ============================================================================
// SMILES → 3D
// ============================================================================

static constexpr const char *kCollapsedConformerError =
    "Conformer generation failed: every MMFF minimum had collapsed geometry";

/// MMFF minimization for the SMILES→3D entry points. An MMFF exception keeps the ETKDG
/// geometry (as before), but that geometry must still pass the collapse check.
static bool minimize_and_pick_valid(RWMol &mol, int numConformers) {
    try {
        return numConformers > 1 ? mmff_minimize_confs_pick_best(mol) : mmff_minimize_single(mol);
    } catch (...) {
        return !conformer_is_collapsed(mol, **mol.beginConformers());
    }
}

DruseMoleculeResult* druse_smiles_to_3d_conformers(
    const char *smiles, const char *name,
    int32_t numConformers, bool mmffMinimize
) {
    if (!smiles || !smiles[0]) return make_error("Empty SMILES string");

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return make_error("Failed to parse SMILES");

        MolOps::addHs(*mol);

        int confId;
        if (numConformers <= 1) {
            confId = embed_molecule(*mol);
        } else {
            auto confIds = embed_multiple(*mol, numConformers);
            if (confIds.empty()) return make_error("Conformer generation failed");
            confId = confIds[0];
        }

        if (confId < 0) return make_error("3D embedding failed");

        if (mmffMinimize && !minimize_and_pick_valid(*mol, numConformers))
            return make_error(kCollapsedConformerError);

        return mol_to_result(*mol, name);
    } catch (const std::exception &e) {
        return make_error(e.what());
    } catch (...) {
        return make_error("Unknown error in SMILES to 3D");
    }
}

// ============================================================================
// Preparation
// ============================================================================

DruseMoleculeResult* druse_prepare_ligand(
    const char *smiles, const char *name,
    int32_t numConformers, bool addHydrogens,
    bool minimize, bool computeCharges
) {
    if (!smiles || !smiles[0]) return make_error("Empty SMILES");
    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return make_error("Failed to parse SMILES");

        MolOps::sanitizeMol(*mol);

        // NOTE: No automatic WASH here. Protonation state enumeration is handled by
        // druse_prepare_ligand_ensemble() which generates all protomers with Boltzmann
        // populations. This allows the user to see and select minority species
        // (e.g. 10% neutral form of a guanidine) that may be biologically relevant.
        // The SMILES is used as-drawn; explicit charges like [NH2+] are preserved.

        if (addHydrogens) MolOps::addHs(*mol);

        if (numConformers <= 1) {
            if (embed_molecule(*mol) < 0) return make_error("Embedding failed");
        } else {
            auto cids = embed_multiple(*mol, numConformers);
            if (cids.empty()) return make_error("Conformer generation failed");
        }

        if (minimize && !minimize_and_pick_valid(*mol, numConformers))
            return make_error(kCollapsedConformerError);

        if (computeCharges) {
            try { computeGasteigerCharges(*mol); } catch (...) {}
        }

        return mol_to_result(*mol, name);
    } catch (const std::exception &e) {
        return make_error(e.what());
    } catch (...) {
        return make_error("Unknown error in ligand preparation");
    }
}

// ============================================================================
// Descriptors
// ============================================================================

DruseDescriptors compute_descriptors_for_mol(const ROMol &mol) {
    DruseDescriptors desc;
    memset(&desc, 0, sizeof(desc));

    try {
        // Descriptors (Crippen logP, HBD/HBA, Ro5, Veber, MW) operate on heavy-atom graph
        // with implicit H, and MW uses the neutral parent so every protonation state of a
        // compound reports the same MW.
        RWMol noHs(mol);
        if (noHs.getNumAtoms() > noHs.getNumHeavyAtoms()) {
            MolOps::RemoveHsParameters rhParams;
            rhParams.removeDegreeZero = false;
            try { MolOps::removeHs(noHs, rhParams, true); } catch (...) {}
        }

        RWMol neutralParent(noHs);
        try { MolStandardize::Uncharger().unchargeInPlace(neutralParent); } catch (...) {}

        desc.molecularWeight = (float)Descriptors::calcAMW(neutralParent);
        desc.exactMW = (float)Descriptors::calcExactMW(neutralParent);
        try { desc.logP = (float)Descriptors::calcClogP(noHs); } catch (...) {}
        desc.tpsa = (float)Descriptors::calcTPSA(noHs);
        desc.hbd = Descriptors::calcNumHBD(noHs);
        desc.hba = Descriptors::calcNumHBA(noHs);
        desc.rotatableBonds = Descriptors::calcNumRotatableBonds(noHs);
        desc.rings = Descriptors::calcNumRings(noHs);
        desc.aromaticRings = Descriptors::calcNumAromaticRings(noHs);
        desc.heavyAtomCount = noHs.getNumHeavyAtoms();
        desc.fractionCSP3 = (float)Descriptors::calcFractionCSP3(noHs);

        desc.lipinski = (desc.molecularWeight <= 500 && desc.logP <= 5.0f &&
                         desc.hbd <= 5 && desc.hba <= 10);
        desc.veber = (desc.rotatableBonds <= 10 && desc.tpsa <= 140.0f);
    } catch (...) {}

    return desc;
}

DruseDescriptors druse_compute_descriptors(const char *smiles) {
    DruseDescriptors desc;
    memset(&desc, 0, sizeof(desc));
    if (!smiles || !smiles[0]) return desc;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return desc;
        desc = compute_descriptors_for_mol(*mol);
    } catch (...) {}

    return desc;
}

// ============================================================================
// Conformer Generation (return all)
// ============================================================================

DruseMoleculeResult* mol_to_result_conf(RWMol &mol, const char *name, int confId) {
    // Like mol_to_result but uses a specific conformer
    auto *res = new DruseMoleculeResult();
    memset(res, 0, sizeof(DruseMoleculeResult));
    res->success = true;
    if (name && name[0]) strncpy(res->name, name, sizeof(res->name) - 1);

    try {
        std::string smi = MolToSmiles(mol);
        strncpy(res->smiles, smi.c_str(), sizeof(res->smiles) - 1);
    } catch (...) {}

    bool hasConformer = false;
    for (auto it = mol.beginConformers(); it != mol.endConformers(); ++it) {
        if ((int)(*it)->getId() == confId) { hasConformer = true; break; }
    }
    if (!hasConformer) {
        res->atomCount = 0;
        res->bondCount = 0;
        return res;
    }

    const auto &conf = mol.getConformer(confId);
    int natoms = (int)mol.getNumAtoms();
    res->atomCount = natoms;
    res->atoms = new DruseAtom[natoms];

    for (int i = 0; i < natoms; i++) {
        const auto &pos = conf.getAtomPos(i);
        const auto *atom = mol.getAtomWithIdx(i);
        DruseAtom &da = res->atoms[i];
        memset(&da, 0, sizeof(DruseAtom));
        da.x = (float)pos.x;
        da.y = (float)pos.y;
        da.z = (float)pos.z;
        da.atomicNum = atom->getAtomicNum();
        da.formalCharge = atom->getFormalCharge();
        double gc = 0.0;
        double implicitHydrogenCharge = 0.0;
        atom->getPropIfPresent("_GasteigerCharge", gc);
        atom->getPropIfPresent("_GasteigerHCharge", implicitHydrogenCharge);
        da.charge = static_cast<float>(gc + implicitHydrogenCharge);
        std::string sym = atom->getSymbol();
        strncpy(da.symbol, sym.c_str(), sizeof(da.symbol) - 1);
        populate_pdb_metadata(mol, *atom, da);
        if (!da.name[0]) strncpy(da.name, sym.c_str(), sizeof(da.name) - 1);
    }

    int nbonds = (int)mol.getNumBonds();
    res->bondCount = nbonds;
    res->bonds = new DruseBond[nbonds];
    for (int i = 0; i < nbonds; i++) {
        const auto *bond = mol.getBondWithIdx(i);
        res->bonds[i].atom1 = bond->getBeginAtomIdx();
        res->bonds[i].atom2 = bond->getEndAtomIdx();
        switch (bond->getBondType()) {
            case Bond::SINGLE:   res->bonds[i].order = 1; break;
            case Bond::DOUBLE:   res->bonds[i].order = 2; break;
            case Bond::TRIPLE:   res->bonds[i].order = 3; break;
            case Bond::AROMATIC: res->bonds[i].order = 4; break;
            default:             res->bonds[i].order = 1; break;
        }
    }

    res->molecularWeight = (float)Descriptors::calcAMW(mol);
    res->numConformers = mol.getNumConformers();
    return res;
}

DruseConformerSet* druse_generate_conformers(
    const char *smiles, const char *name,
    int32_t numConformers, bool minimize
) {
    auto *set = new DruseConformerSet();
    memset(set, 0, sizeof(DruseConformerSet));

    if (!smiles || !smiles[0]) return set;

    try {
        std::unique_ptr<RWMol> mol(SmilesToMol(smiles));
        if (!mol) return set;

        MolOps::addHs(*mol);
        auto cids = embed_multiple(*mol, numConformers);
        if (cids.empty()) return set;

        // MMFF94 / MMFF94s / UFF minimize all conformers
        std::vector<double> energies(cids.size(), std::numeric_limits<double>::quiet_NaN());
        if (minimize) {
            std::vector<std::pair<int, double>> results;
            minimize_confs_mmff_or_uff(*mol, results, 1, 1000);
            for (size_t i = 0; i < results.size() && i < energies.size(); i++) {
                energies[i] = conformer_mmff_energy(results, (int)i);
            }
        }

        // Drop collapsed minima (their MMFF energy is deceptively low), then sort by energy.
        std::vector<int> sorted_indices;
        for (int i = 0; i < (int)cids.size(); i++) {
            if (!conformer_is_collapsed(*mol, mol->getConformer(cids[i]))) sorted_indices.push_back(i);
        }
        if (sorted_indices.empty()) {
            double e = std::numeric_limits<double>::quiet_NaN();
            if (!reembed_valid_conformer(*mol, cids[0], &e)) return set;
            if (minimize) energies[0] = e;
            sorted_indices.push_back(0);
        }
        std::sort(sorted_indices.begin(), sorted_indices.end(),
            [&energies](int a, int b) {
                return energy_less_nan_last({a, energies[a]}, {b, energies[b]});
            });

        // Post-minimization heavy-atom RMSD pruning (0.30 A) to drop duplicate collapsed minima
        constexpr double kPostMinRmsdCutoff = 0.30;
        std::vector<int> pruned_indices;
        pruned_indices.reserve(sorted_indices.size());
        for (int idx : sorted_indices) {
            const auto &candConf = mol->getConformer(cids[idx]);
            bool isDup = false;
            for (int keptIdx : pruned_indices) {
                if (heavy_atom_aligned_rmsd(*mol, candConf, mol->getConformer(cids[keptIdx])) < kPostMinRmsdCutoff) {
                    isDup = true;
                    break;
                }
            }
            if (!isDup) pruned_indices.push_back(idx);
        }
        sorted_indices = std::move(pruned_indices);

        int count = (int)sorted_indices.size();
        set->conformers = new DruseMoleculeResult*[count]();
        set->energies = new double[count]();
        set->count = count;

        try { computeGasteigerCharges(*mol); } catch (...) {}

        for (int i = 0; i < count; i++) {
            int confIdx = sorted_indices[i];
            set->conformers[i] = mol_to_result_conf(*mol, name, cids[confIdx]);
            set->energies[i] = energies[confIdx];
        }
    } catch (...) {}

    return set;
}

void druse_free_conformer_set(DruseConformerSet *set) {
    if (!set) return;
    if (set->conformers) {
        for (int i = 0; i < set->count; i++)
            druse_free_molecule_result(set->conformers[i]);
        delete[] set->conformers;
    }
    delete[] set->energies;
    delete set;
}

// Memory
// ============================================================================

void druse_free_molecule_result(DruseMoleculeResult *result) {
    if (!result) return;
    delete[] result->atoms;
    delete[] result->bonds;
    delete result;
}

void druse_free_batch_results(DruseMoleculeResult **results, int32_t count) {
    if (!results) return;
    for (int32_t i = 0; i < count; i++)
        druse_free_molecule_result(results[i]);
    delete[] results;
}

const char* druse_rdkit_version(void) {
    static std::string ver = RDKit::rdkitVersion;
    return ver.c_str();
}

// ============================================================================
// MARK: - CPU Thread Limit
// ============================================================================

namespace {
std::mutex threadLimitMutex;
}

int32_t druse_set_max_threads(int32_t maxThreads) {
    std::lock_guard<std::mutex> lock(threadLimitMutex);
    druse::set_max_threads(maxThreads);

    // OpenMM's CPU platform runs its own thread pool, sized from OPENMM_CPU_THREADS when the
    // plugin registers and from the platform's "Threads" default for each new Context.
    if (maxThreads > 0) {
        setenv("OPENMM_CPU_THREADS", std::to_string(maxThreads).c_str(), 1);
    } else {
        unsetenv("OPENMM_CPU_THREADS");
    }
#ifdef DRUSE_HAS_OPENMM
    try {
        OpenMM::Platform &cpu = OpenMM::Platform::getPlatformByName("CPU");
        const int32_t threads = maxThreads > 0 ? maxThreads : druse_max_threads();
        cpu.setPropertyDefaultValue("Threads", std::to_string(threads));
    } catch (...) {
        // Plugin not loaded yet: it will read OPENMM_CPU_THREADS when it registers.
    }
#endif
    return druse_max_threads();
}

int32_t druse_max_threads(void) {
    return druse::max_threads();
}
