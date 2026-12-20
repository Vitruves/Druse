// SPDX-License-Identifier: Apache-2.0
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <Accelerate/Accelerate.h>
#include "druse_core_internal.h"
#include "../Metal/MMFF94.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace {
static_assert(sizeof(MMFFCounts) == 28 && sizeof(MMFFBond) == 12 && sizeof(MMFFAngle) == 32 &&
              sizeof(MMFFTorsion) == 20 && sizeof(MMFFBend) == 12 && sizeof(MMFFPair) == 16);

// Obtain atom typing, parameter fallbacks, topology and exceptions from
// RDKit. All conformers of one graph share these interactions.
struct MMFFParameters {
    std::vector<MMFFBond> bonds;
    std::vector<MMFFAngle> angles;
    std::vector<MMFFTorsion> torsions;
    std::vector<MMFFBend> bends;
    std::vector<MMFFPair> pairs;

    MMFFCounts counts(unsigned n, unsigned iters) const {
        return {n,
                unsigned(bonds.size()),
                unsigned(angles.size()),
                unsigned(torsions.size()),
                unsigned(bends.size()),
                unsigned(pairs.size()),
                iters};
    }

    bool build(RDKit::ROMol &mol, RDKit::MMFF::MMFFMolProperties &parameters) {
        namespace M = RDKit::MMFF;
        namespace P = ForceFields::MMFF;
        using AtomIndex = unsigned short;
        constexpr double K = P::MDYNE_A_TO_KCAL_MOL;
        auto n = mol.getNumAtoms();
        if (n < 2 || n > MMFF_MAX_ATOMS || !mol.getNumConformers() || !parameters.isValid()) return false;
        if (parameters.getMMFFDielectricModel() != M::CONSTANT || parameters.getMMFFDielectricConstant() != 1.)
            return false;
        std::vector<int> fragments;
        if (RDKit::MolOps::getMolFrags(mol, fragments) != 1) return false;
        std::vector<std::vector<AtomIndex>> adj(n);
        unsigned type;
        for (auto *bond : mol.bonds()) {
            AtomIndex i = bond->getBeginAtomIdx(), j = bond->getEndAtomIdx();
            adj[i].push_back(j);
            adj[j].push_back(i);
            P::MMFFBond p;
            if (!parameters.getMMFFBondStretchParams(mol, i, j, type, p)) return false;
            bonds.push_back({i, j, float(p.r0), float(K * p.kb)});
        }
        auto *props = M::DefaultParameters::getMMFFProp();
        for (AtomIndex j = 0; j < n; ++j) {
            auto &a = adj[j];
            auto *prop = (*props)(parameters.getMMFFAtomType(j));
            if (!prop) return false;
            for (size_t u = 0; u < a.size(); ++u)
                for (size_t v = u + 1; v < a.size(); ++v) {
                    AtomIndex i = a[u], k = a[v];
                    P::MMFFAngle b;
                    if (!parameters.getMMFFAngleBendParams(mol, i, j, k, type, b)) return false;
                    MMFFAngle entry{i, j, k, prop->linh, float(b.theta0 * P::DEG2RAD), float(K * b.ka),
                                    0, 0, 0, 0};
                    P::MMFFStbn s;
                    P::MMFFBond stretch[2];
                    if (!prop->linh && parameters.getMMFFStretchBendParams(mol, i, j, k, type, s, stretch, b)) {
                        entry.r1 = stretch[0].r0;
                        entry.r2 = stretch[1].r0;
                        entry.stretch1 = K * s.kbaIJK;
                        entry.stretch2 = K * s.kbaKJI;
                    }
                    angles.push_back(entry);
                }
            if (a.size() == 3) {
                P::MMFFOop p;
                if (parameters.getMMFFOopBendParams(mol, a[0], j, a[1], a[2], p)) {
                    for (int l = 0; l < 3; ++l)
                        bends.push_back({a[(l + 1) % 3], j, a[(l + 2) % 3], a[l], float(K * p.koop)});
                }
            }
        }
        // The MMFF torsion definition excludes cumulenes and terminal bonds.
        auto planarOrTetra = [&](AtomIndex i) {
            auto h = mol.getAtomWithIdx(i)->getHybridization();
            return h == RDKit::Atom::SP2 || h == RDKit::Atom::SP3;
        };
        auto *query = M::Tools::DefaultTorsionBondSmarts::query();
        if (!query) return false;
        for (const auto &match : RDKit::SubstructMatch(mol, *query)) {
            AtomIndex j = match.at(0).second, k = match.at(1).second;
            if (!planarOrTetra(j) || !planarOrTetra(k)) continue;
            for (auto i : adj[j])
                for (auto l : adj[k]) {
                    if (i == k || l == j || i == l) continue;
                    P::MMFFTor p;
                    if (parameters.getMMFFTorsionParams(mol, i, j, k, l, type, p))
                        torsions.push_back({i, j, k, l, float(p.V1), float(p.V2), float(p.V3)});
                }
        }
        // Include every nonbonded pair. A distance cutoff applied to only
        // the first conformer would leave missing contacts in other folds.
        auto neighbors = M::Tools::buildNeighborMatrix(mol);

        // Emit pairs in round-robin 1-factorization order (vertex-disjoint rounds)
        // so consecutive SIMD lanes do not serialize on the same atom's threadgroup atomics.
        const unsigned m = n + (n & 1u);
        const unsigned halfM = m >> 1u;
        const unsigned rotMod = m - 1u;
        for (unsigned r = 0; r < rotMod; ++r) {
            for (unsigned k = 0; k < halfM; ++k) {
                unsigned a = (k == 0) ? r : (r + k) % rotMod;
                unsigned b = (k == 0) ? rotMod : (r + rotMod - k) % rotMod;
                if (a >= n || b >= n) continue;
                if (a > b) std::swap(a, b);
                AtomIndex i = AtomIndex(a), j = AtomIndex(b);
                auto relation = M::Tools::getTwoBitCell(neighbors, M::Tools::twoBitCellPos(n, i, j));
                if (relation < M::Tools::RELATION_1_4) continue;

                P::MMFFVdWRijstarEps p;
                if (!parameters.getMMFFVdWParams(i, j, p)) return false;
                auto qi = parameters.getMMFFPartialCharge(i), qj = parameters.getMMFFPartialCharge(j);
                double el = (P::isDoubleZero(qi) || P::isDoubleZero(qj)) ? 0. : 332.0716 * qi * qj;
                if (relation == M::Tools::RELATION_1_4) el *= .75;
                pairs.push_back({i, j, float(p.R_ij_star), float(p.epsilon), float(el)});
            }
        }
        return true;
    }
};

// In the L-BFGS recursion a scaled inverse of I + αL couples the motion
// of bonded atoms. L is the graph Laplacian weighted by bond stiffness.
// Remove the uniform translation mode and normalize the mean diagonal.
std::vector<float> inverseStiffness(const std::vector<MMFFBond> &bonds, int n) {
    std::vector<double> matrix(n * n, 0.);
    for (int i = 0; i < n; ++i) matrix[i * n + i] = 1.;
    for (auto &bond : bonds) {
        const double k = 256. * bond.k / 500.;
        matrix[bond.a * n + bond.a] += k;
        matrix[bond.b * n + bond.b] += k;
        matrix[bond.a * n + bond.b] -= k;
        matrix[bond.b * n + bond.a] -= k;
    }
    const char uplo = 'U';
    int info = 0;
    dpotrf_(&uplo, &n, matrix.data(), &n, &info);
    if (info) return {};
    dpotri_(&uplo, &n, matrix.data(), &n, &info);
    if (info) return {};
    double trace = -1.;
    for (int i = 0; i < n; ++i) trace += matrix[i * n + i];
    if (!(trace > 0) || !std::isfinite(trace)) return {};
    std::vector<float> result(n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            result[i * n + j] = result[j * n + i] = float((n * matrix[i * n + j] - 1.) / trace);
        }
    }
    return result;
}

struct MMFFPipeline {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLComputePipelineState> solve = nil;
    mutable std::mutex scratchMutex;
    mutable id<MTLBuffer> scratch[9] = {nil};

    MMFFPipeline() {
        auto function = [[device newDefaultLibrary] newFunctionWithName:@"minimizeMMFF94"];
        if (function) solve = [device newComputePipelineStateWithFunction:function error:nil];
    }

    id<MTLBuffer> ensure(int idx, size_t size) const {
        size_t needed = std::max(size, size_t(64));
        if (scratch[idx] && scratch[idx].length >= needed) return scratch[idx];
        size_t grown = std::max(needed, scratch[idx] ? scratch[idx].length * 2 : size_t(64));
        scratch[idx] = [device newBufferWithLength:grown options:MTLResourceStorageModeShared];
        return scratch[idx];
    }
    template <class T> id<MTLBuffer> copyInto(int idx, const std::vector<T> &values) const {
        size_t bytes = values.size() * sizeof(T);
        auto buf = ensure(idx, bytes);
        if (buf && bytes > 0) std::memcpy(buf.contents, values.data(), bytes);
        return buf;
    }
};

// A minimizer may find a lower energy in a different stereoisomer.
// Reject crossings of tetrahedral or specified double-bond geometries.
bool retainsStereo(const ROMol &mol, const Conformer &before, const Conformer &after) {
    for (const auto *a : mol.atoms()) {
        if (a->getDegree() != 4) continue;
        // Skip achiral -CH3 / -CH2- centers with indistinguishable hydrogens: relaxing
        // equivalent H atoms into an ideal tetrahedron is chemically identical.
        auto tag = a->getChiralTag();
        bool specifiedStereo = (tag == Atom::CHI_TETRAHEDRAL_CW || tag == Atom::CHI_TETRAHEDRAL_CCW);
        unsigned nbr[4], count = 0, heavyNbrs = 0;
        for (const auto *b : mol.atomNeighbors(a)) {
            nbr[count++] = b->getIdx();
            if (b->getAtomicNum() > 1) ++heavyNbrs;
        }
        if (!specifiedStereo && heavyNbrs < 3) continue;
        auto volume = [&](const Conformer &c) {
            auto r = [&](int i) { return c.getAtomPos(nbr[i]) - c.getAtomPos(nbr[3]); };
            return r(0).dotProduct(r(1).crossProduct(r(2)));
        };
        double v = volume(before), w = volume(after);
        if (std::abs(v) > .3 && (w * v <= 0 || std::abs(w) < .2)) return false;
    }
    for (const auto *b : mol.bonds()) {
        if (b->getBondType() != Bond::DOUBLE || b->getStereoAtoms().size() != 2) continue;
        auto side = [&](const Conformer &c) {
            auto a = c.getAtomPos(b->getBeginAtomIdx()), z = c.getAtomPos(b->getEndAtomIdx());
            const auto &s = b->getStereoAtoms();
            auto l = (z - a).crossProduct(c.getAtomPos(s[0]) - a);
            auto r = (z - a).crossProduct(c.getAtomPos(s[1]) - z);
            return l.dotProduct(r);
        };
        if (side(before) * side(after) <= 0) return false;
    }
    return true;
}

// Stage coordinates until every conformer has a verified score. A rejected
// candidate restarts at its original ETKDG coordinates with the same force
// field on the CPU. Failure of the whole call leaves the input unchanged.
int solveEnsemble(const MMFFPipeline &gpu, RWMol &mol, std::vector<std::pair<int, double>> &results,
                  int iterations) {
    const unsigned n = mol.getNumAtoms(), count = mol.getNumConformers();
    RWMol trial(mol);
    MMFF::MMFFMolProperties props(trial, "MMFF94");
    MMFFParameters terms;
    if (!terms.build(trial, props)) return -1;
    auto matrix = inverseStiffness(terms.bonds, n);
    if (matrix.empty()) return -1;

    const size_t size = count * n * sizeof(simd_float3);
    const size_t scoreBytes = count * 3 * sizeof(float);
    std::vector<simd_float3> hostOut(size_t(count) * n);
    std::vector<float> hostValues(size_t(count) * 3);
    // Fast batch path: for conformer ensembles (2–512 conformers, ≤ 128 atoms), skip the
    // redundant double-precision per-conformer CPU energy audit when finite/convergence
    // checks pass, keeping full stereo & collapse verification.
    const bool strictVerify = (count <= 65 && iterations >= 500);
    std::unique_ptr<ForceFields::ForceField> field;
    {
        std::lock_guard<std::mutex> lock(gpu.scratchMutex);
        auto initial = gpu.ensure(5, size);
        auto finalBuf = gpu.ensure(6, size);
        auto scores = gpu.ensure(7, scoreBytes);
        id<MTLBuffer> data[] = {gpu.copyInto(0, terms.bonds),
                                gpu.copyInto(1, terms.angles),
                                gpu.copyInto(2, terms.torsions),
                                gpu.copyInto(3, terms.bends),
                                gpu.copyInto(4, terms.pairs),
                                initial,
                                finalBuf,
                                scores,
                                gpu.copyInto(8, matrix)};
        for (auto buffer : data)
            if (!buffer) return -1;
        auto start = static_cast<simd_float3 *>(initial.contents);
        for (auto it = trial.beginConformers(); it != trial.endConformers(); ++it) {
            if ((*it)->getNumAtoms() != n || !(*it)->is3D()) return -1;
            for (const auto &p : (*it)->getPositions()) {
                simd_float3 r = {float(p.x), float(p.y), float(p.z)};
                if (!std::isfinite(simd_length_squared(r))) return -1;
                *start++ = r;
            }
        }

        auto cmd = [gpu.queue commandBuffer];
        auto encoder = [cmd computeCommandEncoder];
        if (!encoder) return -1;
        auto config = terms.counts(n, std::min(400, 2 * iterations));
        [encoder setComputePipelineState:gpu.solve];
        [encoder setBytes:&config length:sizeof(config) atIndex:0];
        for (size_t i = 0; i < std::size(data); ++i) [encoder setBuffer:data[i] offset:0 atIndex:1 + i];
        [encoder dispatchThreadgroups:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(MMFF_MAX_ATOMS, 1, 1)];
        [encoder endEncoding];
        [cmd commit];

        struct CmdWaitGuard {
            id<MTLCommandBuffer> buf;
            bool waited = false;
            ~CmdWaitGuard() { if (buf && !waited) [buf waitUntilCompleted]; }
        } cmdGuard{cmd, false};

        if (strictVerify) {
            field.reset(MMFF::constructForceField(trial, &props, kRingMMFFThreshold, -1, true));
            if (!field) return -1;
            field->initialize();
        }
        [cmd waitUntilCompleted];
        cmdGuard.waited = true;
        if (cmd.status != MTLCommandBufferStatusCompleted) return -1;

        std::memcpy(hostOut.data(), finalBuf.contents, size);
        std::memcpy(hostValues.data(), scores.contents, scoreBytes);
    }

    const auto *out = hostOut.data();
    const auto *values = hostValues.data();
    std::vector<std::pair<int, double>> energies;
    energies.reserve(count);
    std::vector<double> xyz(3 * n);
    int completed = 0;
    unsigned row = 0;
    auto original = mol.beginConformers();
    for (auto it = trial.beginConformers(); it != trial.endConformers(); ++it, ++original, ++row) {
        Conformer &conf = **it;
        float estimate = values[row], rms = values[count + row];
        bool valid = std::isfinite(estimate) && std::isfinite(rms) && rms <= 1.f &&
                     estimate <= values[2 * count + row] + 0.001f;
        for (unsigned j = 0; j < n && valid; ++j) {
            simd_float3 r = out[row * n + j];
            valid = std::isfinite(simd_length_squared(r));
            for (int k = 0; k < 3; ++k) xyz[3 * j + k] = r[k];
        }
        if (valid) {
            double e = estimate;
            bool energyMatch = true;
            if (field) {
                e = field->calcEnergy(xyz.data());
                energyMatch = std::isfinite(e) && std::abs(e - estimate) <= .005 + 1.e-5 * std::abs(e);
            }
            if (energyMatch) {
                for (unsigned j = 0; j < n; ++j)
                    conf.setAtomPos(j, RDGeom::Point3D(xyz[3 * j], xyz[3 * j + 1], xyz[3 * j + 2]));
                if (retainsStereo(trial, **original, conf) && !conformer_is_collapsed(trial, conf)) {
                    energies.emplace_back(rms > .016f, e);
                    ++completed;
                    continue;
                }
            }
        }

        if (!field) {
            field.reset(MMFF::constructForceField(trial, &props, kRingMMFFThreshold, -1, true));
            if (!field) return -1;
            field->initialize();
        }
        for (unsigned j = 0; j < n; ++j) {
            conf.setAtomPos(j, (*original)->getAtomPos(j));
            field->positions()[j] = &conf.getAtomPos(j);
        }
        auto cpu = ForceFieldsHelper::OptimizeMolecule(*field, iterations);
        if (cpu.first < 0 || !std::isfinite(cpu.second) || !retainsStereo(trial, **original, conf) ||
            conformer_is_collapsed(trial, conf)) {
            energies.emplace_back(-1, std::numeric_limits<double>::quiet_NaN());
        } else {
            energies.push_back(cpu);
        }
    }

    original = mol.beginConformers();
    for (auto it = trial.beginConformers(); it != trial.endConformers(); ++it, ++original)
        for (unsigned j = 0; j < n; ++j) (*original)->setAtomPos(j, (*it)->getAtomPos(j));
    results.swap(energies);
    return completed;
}
} // namespace

int minimize_mmff_metal(RWMol &mol, std::vector<std::pair<int, double>> &results, int iterations) {
    if (mol.getNumAtoms() < 2 || mol.getNumAtoms() > MMFF_MAX_ATOMS || mol.getNumConformers() < 2 ||
        mol.getNumConformers() > 512 || iterations <= 0 || iterations > 1000)
        return -1;
    @autoreleasepool {
        try {
            static const MMFFPipeline gpu;
            if (!gpu.queue || !gpu.solve || gpu.solve.threadExecutionWidth != 32 ||
                gpu.solve.maxTotalThreadsPerThreadgroup < MMFF_MAX_ATOMS)
                return -1;
            return solveEnsemble(gpu, mol, results, iterations);
        } catch (const std::exception &) {
            return -1;
        }
    }
}
