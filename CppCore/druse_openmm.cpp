// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// druse_openmm.cpp — Native C++ OpenMM pocket refinement
//
// Replaces the Python subprocess in OpenMMPocketRefiner.swift.
// Uses OpenMM C++ API directly:
//   - CustomExternalForce for positional restraints
//   - CustomNonbondedForce for protein-ligand interaction energy
//   - HarmonicBondForce to maintain protein bond geometry
//   - LocalEnergyMinimizer for L-BFGS minimization
// ============================================================================

#ifdef DRUSE_HAS_OPENMM

#include "druse_openmm.h"
#include "druse_bond_constants.h"

// Include only the OpenMM headers we actually need (avoid umbrella OpenMM.h
// which pulls in ConstantPotentialForce with incomplete-type issues on newer clang)
#include "openmm/System.h"
#include "openmm/Context.h"
#include "openmm/State.h"
#include "openmm/Platform.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/LocalEnergyMinimizer.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/PeriodicTorsionForce.h"
#include "openmm/NonbondedForce.h"
#include "openmm/GBSAOBCForce.h"
#include "openmm/CustomBondForce.h"
#include "openmm/CustomExternalForce.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/Vec3.h"

#include <vector>
#include <string>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <cstdlib>
#include <dlfcn.h>
#include <unistd.h>

using namespace OpenMM;

// ============================================================================
// Helpers
// ============================================================================

static bool hasPlatformByName(const char *name) {
    try {
        (void)Platform::getPlatformByName(name);
        return true;
    } catch (...) {
        return false;
    }
}

/// Load OpenMM plugins once per process. Each loadPluginsFromDirectory call
/// re-runs every plugin's registration hook (registering duplicate Platform
/// instances) and mutates OpenMM's global platform list, which is not safe to
/// do concurrently from multiple refinement calls.
///
/// libOpenMM.dylib's compiled default plugin path is /usr/local/openmm/lib/plugins,
/// which does not exist in dev builds (CppCore/build/_deps/openmm-install/lib/plugins)
/// or bundled .app images (Contents/Frameworks/plugins). Resolve the plugins
/// directory relative to the loaded libOpenMM.dylib via dladdr so the
/// multithreaded NEON CPU platform is discovered reliably.
static void ensureOpenMMPluginsLoaded() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::vector<std::string> candidates;
        if (const char *envDir = std::getenv("OPENMM_PLUGIN_DIR"); envDir && envDir[0] != '\0') {
            candidates.emplace_back(envDir);
        }
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&Platform::getDefaultPluginsDirectory), &info) &&
            info.dli_fname && info.dli_fname[0] != '\0') {
            std::string libPath(info.dli_fname);
            const size_t slash = libPath.find_last_of('/');
            if (slash != std::string::npos) {
                candidates.emplace_back(libPath.substr(0, slash) + "/plugins");
            }
        }
        try {
            std::string defDir = Platform::getDefaultPluginsDirectory();
            if (!defDir.empty()) candidates.push_back(std::move(defDir));
        } catch (...) {
        }

        std::set<std::string> tried;
        for (const auto &dir : candidates) {
            if (!tried.insert(dir).second) continue;
            if (access(dir.c_str(), R_OK | X_OK) != 0) continue;
            try {
                Platform::loadPluginsFromDirectory(dir);
                if (hasPlatformByName("CPU")) break;
            } catch (...) {
                // Try next candidate directory; Reference platform remains available.
            }
        }
    });
}

static std::unique_ptr<Context> makeContext(System &system, Integrator &integrator) {
    Platform *platform = nullptr;
    try {
        platform = &Platform::getPlatformByName("CPU");
    } catch (...) {
        try {
            platform = &Platform::getPlatformByName("Reference");
        } catch (...) {
            // Fall through to default
        }
    }
    if (platform) return std::make_unique<Context>(system, integrator, *platform);
    return std::make_unique<Context>(system, integrator);
}

const char* druse_openmm_platform_name(void) {
    ensureOpenMMPluginsLoaded();
    if (hasPlatformByName("CPU")) return "CPU";
    if (hasPlatformByName("Reference")) return "Reference";
    return "Unknown";
}

// ============================================================================
// Main refinement function
// ============================================================================

DruseOpenMMResult* druse_openmm_refine(
    const DruseOpenMMAtom *proteinAtoms,
    int32_t proteinAtomCount,
    const DruseOpenMMBond *proteinBonds,
    int32_t proteinBondCount,
    const DruseOpenMMLigandSite *ligandSites,
    int32_t ligandSiteCount,
    float pocketK,
    float backboneK,
    int32_t maxIterations
) {
    auto *result = new DruseOpenMMResult();
    result->success = false;
    result->interactionEnergyKcal = 0;
    result->refinedPositionsX = nullptr;
    result->refinedPositionsY = nullptr;
    result->refinedPositionsZ = nullptr;
    result->atomCount = 0;
    result->errorMessage[0] = '\0';

    if (!proteinAtoms || proteinAtomCount <= 0 || !ligandSites || ligandSiteCount <= 0) {
        std::strncpy(result->errorMessage, "Invalid input: no protein atoms or ligand sites", 255);
        return result;
    }

    try {
        ensureOpenMMPluginsLoaded();

        // -------------------------------------------------------------------
        // 1. Create System
        // -------------------------------------------------------------------
        System system;

        // Total particles = protein atoms + ligand sites
        int totalParticles = proteinAtomCount + ligandSiteCount;

        // Add protein atoms
        for (int i = 0; i < proteinAtomCount; i++) {
            system.addParticle(proteinAtoms[i].mass);
        }

        // Add ligand sites as massless dummy particles (frozen via restraints)
        for (int i = 0; i < ligandSiteCount; i++) {
            system.addParticle(0.0);  // zero mass → infinite restraint effectively freezes them
        }

        // -------------------------------------------------------------------
        // 2. HarmonicBondForce — maintain protein geometry
        // -------------------------------------------------------------------
        auto bondForce = std::make_unique<HarmonicBondForce>();
        bondForce->setForceGroup(0);

        for (int i = 0; i < proteinBondCount && proteinBonds; i++) {
            int a1 = proteinBonds[i].atom1;
            int a2 = proteinBonds[i].atom2;
            if (a1 < 0 || a1 >= proteinAtomCount || a2 < 0 || a2 >= proteinAtomCount) continue;

            double lengthNm = proteinBonds[i].lengthNm;
            double k = estimateBondForceConstant(
                proteinAtoms[a1].atomicNum,
                proteinAtoms[a2].atomicNum
            );
            bondForce->addBond(a1, a2, lengthNm, k);
        }
        system.addForce(bondForce.release());

        // -------------------------------------------------------------------
        // 3. CustomExternalForce — positional restraints
        // -------------------------------------------------------------------
        auto restraint = std::make_unique<CustomExternalForce>(
            "0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)"
        );
        restraint->addPerParticleParameter("k");
        restraint->addPerParticleParameter("x0");
        restraint->addPerParticleParameter("y0");
        restraint->addPerParticleParameter("z0");
        restraint->setForceGroup(30);

        // Protein atoms: pocket gets pocketK, non-pocket gets backboneK
        for (int i = 0; i < proteinAtomCount; i++) {
            double posNmX = proteinAtoms[i].x / 10.0;
            double posNmY = proteinAtoms[i].y / 10.0;
            double posNmZ = proteinAtoms[i].z / 10.0;
            double k = proteinAtoms[i].isPocket ? pocketK : backboneK;
            std::vector<double> params = {k, posNmX, posNmY, posNmZ};
            restraint->addParticle(i, params);
        }

        // Ligand sites: effectively frozen (very large k since mass=0 already does this,
        // but add restraints as safety)
        for (int i = 0; i < ligandSiteCount; i++) {
            double k = 50000.0;
            std::vector<double> params = {
                k,
                (double)ligandSites[i].x,
                (double)ligandSites[i].y,
                (double)ligandSites[i].z
            };
            restraint->addParticle(proteinAtomCount + i, params);
        }

        system.addForce(restraint.release());

        // -------------------------------------------------------------------
        // 4. CustomNonbondedForce — protein-ligand interaction
        //    Coulomb + Lennard-Jones (arithmetic mean sigma, geometric mean epsilon)
        // -------------------------------------------------------------------
        auto interaction = std::make_unique<CustomNonbondedForce>(
            "138.935456*charge1*charge2/r + "
            "4*sqrt(epsilon1*epsilon2)*(((sigma1+sigma2)/(2*r))^12 - ((sigma1+sigma2)/(2*r))^6)"
        );
        interaction->addPerParticleParameter("charge");
        interaction->addPerParticleParameter("sigma");
        interaction->addPerParticleParameter("epsilon");
        interaction->setNonbondedMethod(CustomNonbondedForce::NoCutoff);
        interaction->setForceGroup(31);

        // Add protein particles
        for (int i = 0; i < proteinAtomCount; i++) {
            std::vector<double> params = {
                (double)proteinAtoms[i].charge,
                (double)proteinAtoms[i].sigmaNm,
                (double)proteinAtoms[i].epsilonKJ
            };
            interaction->addParticle(params);
        }

        // Add ligand site particles
        for (int i = 0; i < ligandSiteCount; i++) {
            std::vector<double> params = {
                (double)ligandSites[i].charge,
                (double)ligandSites[i].sigmaNm,
                (double)ligandSites[i].epsilonKJ
            };
            interaction->addParticle(params);
        }

        // Only evaluate protein-ligand pairs (not protein-protein or ligand-ligand)
        std::set<int> proteinGroup, ligandGroup;
        for (int i = 0; i < proteinAtomCount; i++) proteinGroup.insert(i);
        for (int i = 0; i < ligandSiteCount; i++) ligandGroup.insert(proteinAtomCount + i);
        interaction->addInteractionGroup(proteinGroup, ligandGroup);

        system.addForce(interaction.release());

        // -------------------------------------------------------------------
        // 5. Set up integrator, context, positions
        // -------------------------------------------------------------------
        VerletIntegrator integrator(0.001);  // 1 fs (not used for dynamics, just required)
        auto context = makeContext(system, integrator);

        // Set positions (convert protein from Å to nm; ligand already in nm)
        std::vector<Vec3> positions(totalParticles);
        for (int i = 0; i < proteinAtomCount; i++) {
            positions[i] = Vec3(
                proteinAtoms[i].x / 10.0,
                proteinAtoms[i].y / 10.0,
                proteinAtoms[i].z / 10.0
            );
        }
        for (int i = 0; i < ligandSiteCount; i++) {
            positions[proteinAtomCount + i] = Vec3(
                ligandSites[i].x,
                ligandSites[i].y,
                ligandSites[i].z
            );
        }
        context->setPositions(positions);

        // -------------------------------------------------------------------
        // 6. Minimize
        // -------------------------------------------------------------------
        LocalEnergyMinimizer::minimize(*context, 10.0, maxIterations);

        // -------------------------------------------------------------------
        // 7. Extract results
        // -------------------------------------------------------------------
        // Interaction energy (force group 31 only)
        State interactionState = context->getState(State::Energy, false, 1 << 31);
        double interactionKJ = interactionState.getPotentialEnergy();
        result->interactionEnergyKcal = (float)(interactionKJ * 0.239005736);

        // Refined protein positions (convert nm → Å)
        State posState = context->getState(State::Positions);
        const std::vector<Vec3> &finalPositions = posState.getPositions();

        result->refinedPositionsX = new float[proteinAtomCount];
        result->refinedPositionsY = new float[proteinAtomCount];
        result->refinedPositionsZ = new float[proteinAtomCount];
        result->atomCount = proteinAtomCount;

        for (int i = 0; i < proteinAtomCount; i++) {
            result->refinedPositionsX[i] = (float)(finalPositions[i][0] * 10.0);
            result->refinedPositionsY[i] = (float)(finalPositions[i][1] * 10.0);
            result->refinedPositionsZ[i] = (float)(finalPositions[i][2] * 10.0);
        }

        result->success = true;

    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 255);
        result->errorMessage[255] = '\0';
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown OpenMM error", 255);
    }

    return result;
}

void druse_free_openmm_result(DruseOpenMMResult *result) {
    if (!result) return;
    delete[] result->refinedPositionsX;
    delete[] result->refinedPositionsY;
    delete[] result->refinedPositionsZ;
    delete result;
}

bool druse_openmm_available(void) {
    return true;
}

// ============================================================================
// Loop Refinement
// ============================================================================

DruseOpenMMLoopResult* druse_openmm_refine_loop(
    const DruseOpenMMAtom *atoms,
    int32_t atomCount,
    const DruseOpenMMBond *bonds,
    int32_t bondCount,
    const DruseOpenMMAngle *angles,
    int32_t angleCount,
    const DruseOpenMMTorsion *torsions,
    int32_t torsionCount,
    const bool *isLoopAtom,
    int32_t maxIterations
) {
    auto *result = new DruseOpenMMLoopResult();
    result->success = false;
    result->finalEnergyKcal = 0;
    result->refinedPositionsX = nullptr;
    result->refinedPositionsY = nullptr;
    result->refinedPositionsZ = nullptr;
    result->atomCount = 0;
    result->errorMessage[0] = '\0';

    if (!atoms || atomCount <= 0 || !isLoopAtom) {
        std::strncpy(result->errorMessage, "Invalid input: no atoms or missing isLoopAtom flags", 255);
        return result;
    }

    try {
        ensureOpenMMPluginsLoaded();

        System system;
        for (int i = 0; i < atomCount; i++) {
            system.addParticle(atoms[i].mass);
        }

        // ---------------------------------------------------------------
        // 1. HarmonicBondForce — maintain all bond geometry
        // ---------------------------------------------------------------
        auto *bondForce = new HarmonicBondForce();
        bondForce->setForceGroup(0);
        std::vector<std::pair<int, int>> bondPairs;
        for (int i = 0; i < bondCount && bonds; i++) {
            int a1 = bonds[i].atom1;
            int a2 = bonds[i].atom2;
            if (a1 < 0 || a1 >= atomCount || a2 < 0 || a2 >= atomCount || a1 == a2) continue;
            double lengthNm = bonds[i].lengthNm;
            double k = estimateBondForceConstant(atoms[a1].atomicNum, atoms[a2].atomicNum);
            bondForce->addBond(a1, a2, lengthNm, k);
            bondPairs.emplace_back(a1, a2);
        }
        system.addForce(bondForce);

        // ---------------------------------------------------------------
        // 2. HarmonicAngleForce — backbone angle constraints
        // ---------------------------------------------------------------
        if (angleCount > 0 && angles) {
            auto *angleForce = new HarmonicAngleForce();
            angleForce->setForceGroup(1);
            constexpr double degToRad = 3.14159265358979323846 / 180.0;
            for (int i = 0; i < angleCount; i++) {
                int a1 = angles[i].atom1;
                int a2 = angles[i].atom2;
                int a3 = angles[i].atom3;
                if (a1 < 0 || a1 >= atomCount || a2 < 0 || a2 >= atomCount || a3 < 0 || a3 >= atomCount) continue;
                double angleRad = angles[i].angleDegrees * degToRad;
                double k = angles[i].forceConstant;
                angleForce->addAngle(a1, a2, a3, angleRad, k);
            }
            system.addForce(angleForce);
        }

        // ---------------------------------------------------------------
        // 3. PeriodicTorsionForce — omega and phi/psi constraints
        // ---------------------------------------------------------------
        if (torsionCount > 0 && torsions) {
            auto *torsionForce = new PeriodicTorsionForce();
            torsionForce->setForceGroup(2);
            constexpr double degToRad = 3.14159265358979323846 / 180.0;
            for (int i = 0; i < torsionCount; i++) {
                int a1 = torsions[i].atom1;
                int a2 = torsions[i].atom2;
                int a3 = torsions[i].atom3;
                int a4 = torsions[i].atom4;
                if (a1 < 0 || a1 >= atomCount || a2 < 0 || a2 >= atomCount ||
                    a3 < 0 || a3 >= atomCount || a4 < 0 || a4 >= atomCount) continue;
                double phaseRad = torsions[i].phaseDegrees * degToRad;
                torsionForce->addTorsion(a1, a2, a3, a4,
                                         torsions[i].periodicity, phaseRad, torsions[i].forceConstant);
            }
            system.addForce(torsionForce);
        }

        // ---------------------------------------------------------------
        // 4. CustomExternalForce — positional restraints
        //    Loop atoms: free (k=0), non-loop atoms: frozen (k=10000)
        // ---------------------------------------------------------------
        auto *restraint = new CustomExternalForce(
            "0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)"
        );
        restraint->addPerParticleParameter("k");
        restraint->addPerParticleParameter("x0");
        restraint->addPerParticleParameter("y0");
        restraint->addPerParticleParameter("z0");
        restraint->setForceGroup(3);

        for (int i = 0; i < atomCount; i++) {
            double posNmX = atoms[i].x / 10.0;
            double posNmY = atoms[i].y / 10.0;
            double posNmZ = atoms[i].z / 10.0;
            double k = isLoopAtom[i] ? 0.0 : 10000.0;
            std::vector<double> params = {k, posNmX, posNmY, posNmZ};
            restraint->addParticle(i, params);
        }
        system.addForce(restraint);

        // ---------------------------------------------------------------
        // 5. Steric repulsion — loop vs. non-loop atoms
        // ---------------------------------------------------------------
        std::set<int> loopGroup, nonLoopGroup;
        for (int i = 0; i < atomCount; i++) {
            if (isLoopAtom[i]) {
                loopGroup.insert(i);
            } else {
                nonLoopGroup.insert(i);
            }
        }
        // Without an interaction group a CustomNonbondedForce evaluates every
        // pair, so only add the force when both groups exist.
        if (!loopGroup.empty() && !nonLoopGroup.empty()) {
            auto *steric = new CustomNonbondedForce(
                "4*epsilon*(sigma/r)^12; "
                "sigma=0.5*(sigma1+sigma2); "
                "epsilon=sqrt(epsilon1*epsilon2)"
            );
            steric->addPerParticleParameter("sigma");
            steric->addPerParticleParameter("epsilon");
            steric->setNonbondedMethod(CustomNonbondedForce::NoCutoff);
            steric->setForceGroup(4);
            for (int i = 0; i < atomCount; i++) {
                double sigma = atoms[i].sigmaNm > 0 ? atoms[i].sigmaNm : 0.34;
                double epsilon = atoms[i].epsilonKJ > 0 ? atoms[i].epsilonKJ : 0.36;
                std::vector<double> params = {sigma, epsilon};
                steric->addParticle(params);
            }
            // Loop anchors are covalently bonded to the stems; exclude 1-2, 1-3
            // and 1-4 pairs (as in standard force fields) so the r^-12 wall does
            // not fight the bond/angle/torsion terms across the junction.
            steric->createExclusionsFromBonds(bondPairs, 3);
            steric->addInteractionGroup(loopGroup, nonLoopGroup);
            system.addForce(steric);
        }

        // ---------------------------------------------------------------
        // 6. Context setup + minimize
        // ---------------------------------------------------------------
        VerletIntegrator integrator(0.001);
        auto context = makeContext(system, integrator);

        std::vector<Vec3> positions(atomCount);
        for (int i = 0; i < atomCount; i++) {
            positions[i] = Vec3(atoms[i].x / 10.0, atoms[i].y / 10.0, atoms[i].z / 10.0);
        }
        context->setPositions(positions);

        LocalEnergyMinimizer::minimize(*context, 1.0, maxIterations);

        // ---------------------------------------------------------------
        // 7. Extract results
        // ---------------------------------------------------------------
        State energyState = context->getState(State::Energy);
        result->finalEnergyKcal = (float)(energyState.getPotentialEnergy() * 0.239005736);

        State posState = context->getState(State::Positions);
        const std::vector<Vec3> &finalPositions = posState.getPositions();

        result->refinedPositionsX = new float[atomCount];
        result->refinedPositionsY = new float[atomCount];
        result->refinedPositionsZ = new float[atomCount];
        result->atomCount = atomCount;

        for (int i = 0; i < atomCount; i++) {
            result->refinedPositionsX[i] = (float)(finalPositions[i][0] * 10.0);
            result->refinedPositionsY[i] = (float)(finalPositions[i][1] * 10.0);
            result->refinedPositionsZ[i] = (float)(finalPositions[i][2] * 10.0);
        }

        result->success = true;

    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 255);
        result->errorMessage[255] = '\0';
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown OpenMM loop refinement error", 255);
    }

    return result;
}

void druse_free_openmm_loop_result(DruseOpenMMLoopResult *result) {
    if (!result) return;
    delete[] result->refinedPositionsX;
    delete[] result->refinedPositionsY;
    delete[] result->refinedPositionsZ;
    delete result;
}

// ============================================================================
// Short Stability Mini-MD (Post-Analysis 2F)
// ============================================================================

static void obcRadiusAndScale(int atomicNum, double &radiusNm, double &scale) {
    switch (atomicNum) {
    case 1:  radiusNm = 0.120; scale = 0.85; break;
    case 6:  radiusNm = 0.170; scale = 0.72; break;
    case 7:  radiusNm = 0.155; scale = 0.79; break;
    case 8:  radiusNm = 0.150; scale = 0.85; break;
    case 9:  radiusNm = 0.147; scale = 0.88; break;
    case 15: radiusNm = 0.185; scale = 0.86; break;
    case 16: radiusNm = 0.180; scale = 0.96; break;
    case 17: radiusNm = 0.175; scale = 0.80; break;
    case 35: radiusNm = 0.185; scale = 0.80; break;
    case 53: radiusNm = 0.198; scale = 0.80; break;
    default: radiusNm = 0.170; scale = 0.80; break;
    }
}

DruseOpenMMStabilityResult* druse_openmm_stability_md(
    const DruseOpenMMAtom *proteinAtoms,
    int32_t proteinAtomCount,
    const DruseOpenMMBond *proteinBonds,
    int32_t proteinBondCount,
    const DruseOpenMMAtom *ligandAtoms,
    int32_t ligandAtomCount,
    const DruseOpenMMBond *ligandBonds,
    int32_t ligandBondCount,
    const DruseOpenMMAngle *ligandAngles,
    int32_t ligandAngleCount,
    const DruseOpenMMTorsion *ligandTorsions,
    int32_t ligandTorsionCount,
    float durationPs,
    float temperatureK,
    int32_t numFrames,
    bool useGBSA
) {
    auto *result = new DruseOpenMMStabilityResult();
    std::memset(result, 0, sizeof(DruseOpenMMStabilityResult));
    result->success = false;

    if (!proteinAtoms || proteinAtomCount <= 0 || !ligandAtoms || ligandAtomCount <= 0) {
        std::strncpy(result->errorMessage, "Invalid input: missing protein or ligand atoms", 255);
        return result;
    }

    try {
        ensureOpenMMPluginsLoaded();

        const double durPs = std::max(1.0, std::min(500.0, (double)durationPs));
        const double tempK = std::max(50.0, std::min(600.0, (double)temperatureK));
        const int frames = std::max(5, std::min(200, (int)numFrames));

        // Heavy-atom models (no hydrogens, mass >= 10 Da) are stable at 3 fs with LangevinMiddle;
        // fall back to 2 fs whenever light atoms (e.g. H) are present.
        double minMass = 100.0;
        for (int i = 0; i < proteinAtomCount; ++i) minMass = std::min(minMass, (double)proteinAtoms[i].mass);
        for (int i = 0; i < ligandAtomCount; ++i) minMass = std::min(minMass, (double)ligandAtoms[i].mass);
        const double dtPs = (minMass >= 10.0) ? 0.003 : 0.002;
        const int totalSteps = std::max(frames, (int)std::round(durPs / dtPs));
        const int stepsPerFrame = std::max(1, totalSteps / frames);

        System system;
        const int nProt = proteinAtomCount;
        const int nLig = ligandAtomCount;
        const int nTotal = nProt + nLig;

        for (int i = 0; i < nProt; ++i) {
            system.addParticle(std::max(1.0, (double)proteinAtoms[i].mass));
        }
        for (int i = 0; i < nLig; ++i) {
            system.addParticle(std::max(1.0, (double)ligandAtoms[i].mass));
        }

        // 1. Harmonic bonds (protein + ligand)
        auto bondForce = std::make_unique<HarmonicBondForce>();
        std::vector<std::pair<int, int>> allBonds;
        allBonds.reserve((size_t)proteinBondCount + (size_t)ligandBondCount);

        for (int i = 0; i < proteinBondCount && proteinBonds; ++i) {
            int a1 = proteinBonds[i].atom1;
            int a2 = proteinBonds[i].atom2;
            if (a1 < 0 || a1 >= nProt || a2 < 0 || a2 >= nProt || a1 == a2) continue;
            double k = estimateBondForceConstant(proteinAtoms[a1].atomicNum, proteinAtoms[a2].atomicNum);
            bondForce->addBond(a1, a2, std::max(0.08, (double)proteinBonds[i].lengthNm), k);
            allBonds.emplace_back(a1, a2);
        }
        for (int i = 0; i < ligandBondCount && ligandBonds; ++i) {
            int a1 = ligandBonds[i].atom1;
            int a2 = ligandBonds[i].atom2;
            if (a1 < 0 || a1 >= nLig || a2 < 0 || a2 >= nLig || a1 == a2) continue;
            double k = estimateBondForceConstant(ligandAtoms[a1].atomicNum, ligandAtoms[a2].atomicNum);
            bondForce->addBond(nProt + a1, nProt + a2, std::max(0.08, (double)ligandBonds[i].lengthNm), k);
            allBonds.emplace_back(nProt + a1, nProt + a2);
        }
        system.addForce(bondForce.release());

        // 2. Ligand angles & torsions
        if (ligandAngles && ligandAngleCount > 0) {
            auto angleForce = std::make_unique<HarmonicAngleForce>();
            for (int i = 0; i < ligandAngleCount; ++i) {
                int a1 = ligandAngles[i].atom1, a2 = ligandAngles[i].atom2, a3 = ligandAngles[i].atom3;
                if (a1 < 0 || a1 >= nLig || a2 < 0 || a2 >= nLig || a3 < 0 || a3 >= nLig) continue;
                angleForce->addAngle(nProt + a1, nProt + a2, nProt + a3,
                                     ligandAngles[i].angleDegrees * (3.14159265358979323846 / 180.0),
                                     std::max(10.0, (double)ligandAngles[i].forceConstant));
            }
            system.addForce(angleForce.release());
        }
        if (ligandTorsions && ligandTorsionCount > 0) {
            auto torForce = std::make_unique<PeriodicTorsionForce>();
            for (int i = 0; i < ligandTorsionCount; ++i) {
                int a1 = ligandTorsions[i].atom1, a2 = ligandTorsions[i].atom2;
                int a3 = ligandTorsions[i].atom3, a4 = ligandTorsions[i].atom4;
                if (a1 < 0 || a1 >= nLig || a2 < 0 || a2 >= nLig || a3 < 0 || a3 >= nLig || a4 < 0 || a4 >= nLig) continue;
                torForce->addTorsion(nProt + a1, nProt + a2, nProt + a3, nProt + a4,
                                     std::max(1, (int)ligandTorsions[i].periodicity),
                                     ligandTorsions[i].phaseDegrees * (3.14159265358979323846 / 180.0),
                                     (double)ligandTorsions[i].forceConstant);
            }
            system.addForce(torForce.release());
        }

        // 3. Positional tethers on protein (pocket sidechains softly restrained, backbone/shell firm, ligand free)
        auto restraint = std::make_unique<CustomExternalForce>("0.5*k*((x-x0)^2 + (y-y0)^2 + (z-z0)^2)");
        restraint->addPerParticleParameter("k");
        restraint->addPerParticleParameter("x0");
        restraint->addPerParticleParameter("y0");
        restraint->addPerParticleParameter("z0");
        for (int i = 0; i < nProt; ++i) {
            double k = proteinAtoms[i].isPocket ? 250.0 : 4000.0;
            restraint->addParticle(i, {k, proteinAtoms[i].x / 10.0, proteinAtoms[i].y / 10.0, proteinAtoms[i].z / 10.0});
        }
        system.addForce(restraint.release());

        // 4. Nonbonded (LJ + Coulomb) and optional OBC-II GBSA implicit solvent
        auto nb = std::make_unique<NonbondedForce>();
        nb->setNonbondedMethod(NonbondedForce::CutoffNonPeriodic);
        nb->setCutoffDistance(1.0); // 10 Å cutoff for fast pocket mini-MD
        double qScale = useGBSA ? 1.0 : 0.5; // ε_eff=4 dielectric screening when GBSA is off

        std::unique_ptr<GBSAOBCForce> gbsa = useGBSA ? std::make_unique<GBSAOBCForce>() : nullptr;
        if (gbsa) {
            gbsa->setNonbondedMethod(GBSAOBCForce::CutoffNonPeriodic);
            gbsa->setCutoffDistance(1.0);
            gbsa->setSoluteDielectric(1.0);
            gbsa->setSolventDielectric(78.5);
        }

        for (int i = 0; i < nProt; ++i) {
            double q = (double)proteinAtoms[i].charge * qScale;
            double sig = std::max(0.15, (double)proteinAtoms[i].sigmaNm);
            double eps = std::max(0.01, (double)proteinAtoms[i].epsilonKJ);
            nb->addParticle(q, sig, eps);
            if (gbsa) {
                double rNm = 0.17, sc = 0.72;
                obcRadiusAndScale(proteinAtoms[i].atomicNum, rNm, sc);
                gbsa->addParticle((double)proteinAtoms[i].charge, rNm, sc);
            }
        }
        for (int i = 0; i < nLig; ++i) {
            double q = (double)ligandAtoms[i].charge * qScale;
            double sig = std::max(0.15, (double)ligandAtoms[i].sigmaNm);
            double eps = std::max(0.01, (double)ligandAtoms[i].epsilonKJ);
            nb->addParticle(q, sig, eps);
            if (gbsa) {
                double rNm = 0.17, sc = 0.72;
                obcRadiusAndScale(ligandAtoms[i].atomicNum, rNm, sc);
                gbsa->addParticle((double)ligandAtoms[i].charge, rNm, sc);
            }
        }
        nb->createExceptionsFromBonds(allBonds, 0.833333, 0.5);
        system.addForce(nb.release());
        if (gbsa) system.addForce(gbsa.release());

        // 5. LangevinMiddleIntegrator + short clash-removal minimization + trajectory sampling
        LangevinMiddleIntegrator integrator(tempK, 2.0, dtPs);
        integrator.setRandomNumberSeed(42);
        auto context = makeContext(system, integrator);

        std::vector<Vec3> initPos((size_t)nTotal);
        for (int i = 0; i < nProt; ++i) {
            initPos[i] = Vec3(proteinAtoms[i].x / 10.0, proteinAtoms[i].y / 10.0, proteinAtoms[i].z / 10.0);
        }
        for (int i = 0; i < nLig; ++i) {
            initPos[nProt + i] = Vec3(ligandAtoms[i].x / 10.0, ligandAtoms[i].y / 10.0, ligandAtoms[i].z / 10.0);
        }
        context->setPositions(initPos);
        LocalEnergyMinimizer::minimize(*context, 10.0, 120);
        context->setVelocitiesToTemperature(tempK, 42);

        result->frameCount = frames;
        result->ligandAtomCount = nLig;
        result->frameTimesPs = new float[frames];
        result->frameEnergiesKcal = new float[frames];
        result->ligandTrajectoryXYZ = new float[(size_t)frames * (size_t)nLig * 3];

        for (int f = 0; f < frames; ++f) {
            integrator.step(stepsPerFrame);
            State st = context->getState(State::Positions | State::Energy);
            double eKcal = st.getPotentialEnergy() * 0.239005736;
            if (!std::isfinite(eKcal)) {
                std::strncpy(result->errorMessage, "MD trajectory diverged (non-finite energy)", 255);
                return result;
            }
            result->frameTimesPs[f] = (float)((f + 1) * stepsPerFrame * dtPs);
            result->frameEnergiesKcal[f] = (float)eKcal;
            const auto &pos = st.getPositions();
            float *dst = result->ligandTrajectoryXYZ + (size_t)f * (size_t)nLig * 3;
            for (int i = 0; i < nLig; ++i) {
                dst[3 * i + 0] = (float)(pos[nProt + i][0] * 10.0);
                dst[3 * i + 1] = (float)(pos[nProt + i][1] * 10.0);
                dst[3 * i + 2] = (float)(pos[nProt + i][2] * 10.0);
            }
        }

        result->success = true;
    } catch (const std::exception &e) {
        std::strncpy(result->errorMessage, e.what(), 255);
        result->errorMessage[255] = '\0';
    } catch (...) {
        std::strncpy(result->errorMessage, "Unknown OpenMM stability MD error", 255);
    }

    return result;
}

void druse_free_openmm_stability_result(DruseOpenMMStabilityResult *result) {
    if (!result) return;
    delete[] result->frameTimesPs;
    delete[] result->frameEnergiesKcal;
    delete[] result->ligandTrajectoryXYZ;
    delete result;
}

#else // DRUSE_HAS_OPENMM not defined

#include "druse_openmm.h"
#include <cstring>

DruseOpenMMResult* druse_openmm_refine(
    const DruseOpenMMAtom *, int32_t,
    const DruseOpenMMBond *, int32_t,
    const DruseOpenMMLigandSite *, int32_t,
    float, float, int32_t
) {
    auto *result = new DruseOpenMMResult();
    result->success = false;
    result->interactionEnergyKcal = 0;
    result->refinedPositionsX = nullptr;
    result->refinedPositionsY = nullptr;
    result->refinedPositionsZ = nullptr;
    result->atomCount = 0;
    std::strncpy(result->errorMessage, "OpenMM not available (not compiled with DRUSE_HAS_OPENMM)", 255);
    return result;
}

void druse_free_openmm_result(DruseOpenMMResult *result) {
    if (!result) return;
    delete[] result->refinedPositionsX;
    delete[] result->refinedPositionsY;
    delete[] result->refinedPositionsZ;
    delete result;
}

bool druse_openmm_available(void) {
    return false;
}

const char* druse_openmm_platform_name(void) {
    return "Unavailable";
}

DruseOpenMMLoopResult* druse_openmm_refine_loop(
    const DruseOpenMMAtom *, int32_t,
    const DruseOpenMMBond *, int32_t,
    const DruseOpenMMAngle *, int32_t,
    const DruseOpenMMTorsion *, int32_t,
    const bool *, int32_t
) {
    auto *result = new DruseOpenMMLoopResult();
    result->success = false;
    result->finalEnergyKcal = 0;
    result->refinedPositionsX = nullptr;
    result->refinedPositionsY = nullptr;
    result->refinedPositionsZ = nullptr;
    result->atomCount = 0;
    std::strncpy(result->errorMessage, "OpenMM not available (not compiled with DRUSE_HAS_OPENMM)", 255);
    return result;
}

void druse_free_openmm_loop_result(DruseOpenMMLoopResult *result) {
    if (!result) return;
    delete[] result->refinedPositionsX;
    delete[] result->refinedPositionsY;
    delete[] result->refinedPositionsZ;
    delete result;
}

DruseOpenMMStabilityResult* druse_openmm_stability_md(
    const DruseOpenMMAtom *, int32_t,
    const DruseOpenMMBond *, int32_t,
    const DruseOpenMMAtom *, int32_t,
    const DruseOpenMMBond *, int32_t,
    const DruseOpenMMAngle *, int32_t,
    const DruseOpenMMTorsion *, int32_t,
    float, float, int32_t, bool
) {
    auto *result = new DruseOpenMMStabilityResult();
    std::memset(result, 0, sizeof(DruseOpenMMStabilityResult));
    result->success = false;
    std::strncpy(result->errorMessage, "OpenMM not available (not compiled with DRUSE_HAS_OPENMM)", 255);
    return result;
}

void druse_free_openmm_stability_result(DruseOpenMMStabilityResult *result) {
    if (!result) return;
    delete[] result->frameTimesPs;
    delete[] result->frameEnergiesKcal;
    delete[] result->ligandTrajectoryXYZ;
    delete result;
}

#endif // DRUSE_HAS_OPENMM
