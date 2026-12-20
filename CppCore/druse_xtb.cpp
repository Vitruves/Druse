// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

// ============================================================================
// druse_xtb.cpp — GFN2-xTB Mulliken charge calculator
//
// Self-contained implementation of the GFN2-xTB tight-binding method.
// Computes Mulliken partial charges via self-consistent charge (SCC) iteration.
//
// Theory overview:
//   GFN2-xTB is a semi-empirical tight-binding DFT method. The total energy is:
//     E_total = E_rep + E_elec + E_disp + E_solv
//   where E_elec comes from solving the SCC-DFTB equations iteratively:
//     H(q) * C = S * C * ε
//   The Hamiltonian H depends on Mulliken charges q, which depend on eigenvectors
//   C, creating a self-consistent loop. Convergence is aided by charge mixing.
//
// Uses Apple Accelerate framework for LAPACK (dpotrf_, dsygst_, dsyevd_) and BLAS (dgemm_).
// No Fortran or external xTB library dependencies.
//
// Reference: Bannwarth, Ehlert, Grimme, JCTC 2019, 15, 1652-1671
// Parameters: tblite GFN2-xTB parametrization (gfn2-molmom.toml)
// ============================================================================

#include "druse_xtb.h"
#include "druse_xtb_pairs.h"
#include "druse_neon_math.h"
#include <arm_neon.h>

// Use the new Accelerate LAPACK headers (avoids CLAPACK deprecation warnings).
// ACCELERATE_NEW_LAPACK is defined via CMake target_compile_definitions.
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>

#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include "druse_parallel.h"
#include <mutex>
#include <atomic>

// ============================================================================
// MARK: - GPU Acceleration Context (set by Swift Metal layer)
// ============================================================================

// Written from the Swift/Metal setup thread, read from calculation threads.
static std::atomic<DruseXTBGPUContext *> g_xtb_gpu{nullptr};

extern "C" void druse_xtb_set_gpu_context(DruseXTBGPUContext *ctx) {
    g_xtb_gpu.store(ctx, std::memory_order_release);
}

static DruseXTBGPUContext *xtb_gpu(int natom, int threshold) {
    if (natom < threshold) return nullptr;
    return g_xtb_gpu.load(std::memory_order_acquire);
}

// ============================================================================
// MARK: - Physical Constants
// ============================================================================

static constexpr double BOHR_TO_ANG = 0.529177210903;   // 1 Bohr in Angstrom
static constexpr double ANG_TO_BOHR = 1.0 / BOHR_TO_ANG;
static constexpr double EV_TO_HARTREE = 1.0 / 27.211386245988;
static constexpr double PI = 3.14159265358979323846;

// ============================================================================
// MARK: - GFN2 Element Parameters
// ============================================================================

/// GFN2-xTB parameters for a single element.
/// Extracted from the tblite GFN2 parametrization TOML.
struct GFN2Element {
    int atomicNumber;
    int nShells;                // number of valence shells (1-3)
    int shellAngMom[3];         // angular momentum per shell: 0=s, 1=p, 2=d
    double slaterExp[3];        // Slater orbital exponents (ζ)
    double selfEnergy[3];       // shell self-energy levels (eV)
    double refOcc[3];           // reference occupations
    double gam;                 // chemical hardness / Hubbard U (a.u.)
    double lgam[3];             // shell-resolved hardness multipliers
    double gam3;                // third-order Γ correction
    double zeff;                // effective nuclear charge (for repulsion)
    double arep;                // repulsion exponent prefactor
    double en;                  // electronegativity (Pauling)
    double shpoly[3];           // shell polynomial coefficients (raw, NOT pre-scaled)
    double kcn[3];              // coordination number dependence of levels
    int ngauss[3];              // number of Gaussians for STO expansion (3 or 4)
    double atomicRad;           // covalent/atomic radius in Bohr (for shellPoly distance scaling)
};

// GFN2-xTB Hamiltonian global parameters
static constexpr double GFN2_ENSCALE = 0.02;   // electronegativity scaling

// Shell-pair scaling constants (Hamiltonian)
static constexpr double GFN2_KAB_SS = 1.85;
static constexpr double GFN2_KAB_PP = 2.23;
static constexpr double GFN2_KAB_DD = 2.23;
static constexpr double GFN2_KAB_SD = 2.00;
static constexpr double GFN2_KAB_PD = 2.00;

// Maximum supported atomic number
static constexpr int MAX_ATOMIC_NUM = 86;

// Parameter table — only drug-relevant elements are populated.
// Shell angular momenta encode the shell type:
//   For main-group rows 1-2: s=0, p=1
//   For row 3+: s=0, p=1, d=2
//   For transition metals: d=2 is listed first (matching tblite convention)
static GFN2Element gfn2Params[MAX_ATOMIC_NUM + 1];
static std::once_flag gfn2ParamsOnce;

/// Helper to set up one element's parameters.
/// shpoly: raw values from param file (NOT pre-divided by 100)
/// kcn: pre-scaled by 0.1 (matching read_gfn_param.f90)
/// atomicRad_angstrom: covalent radius in Angstroms (converted to Bohr internally)
static void setElement(int Z, int nShells,
                       const int angMom[], const double slater[],
                       const double levels[], const double refOcc[],
                       double gam, const double lgam[], double gam3,
                       double zeff, double arep, double en,
                       const double shpoly[], const double kcn[],
                       const int ngauss[], double atomicRad_angstrom) {
    auto &e = gfn2Params[Z];
    e.atomicNumber = Z;
    e.nShells = nShells;
    for (int i = 0; i < nShells; i++) {
        e.shellAngMom[i] = angMom[i];
        e.slaterExp[i] = slater[i];
        e.selfEnergy[i] = levels[i];
        e.refOcc[i] = refOcc[i];
        e.lgam[i] = lgam[i];
        e.shpoly[i] = shpoly[i];
        e.kcn[i] = kcn[i];
        e.ngauss[i] = ngauss[i];
    }
    for (int i = nShells; i < 3; i++) {
        e.shellAngMom[i] = -1;
        e.slaterExp[i] = 0;
        e.selfEnergy[i] = 0;
        e.refOcc[i] = 0;
        e.lgam[i] = 0;
        e.shpoly[i] = 0;
        e.kcn[i] = 0;
        e.ngauss[i] = 0;
    }
    e.gam = gam;
    e.gam3 = gam3;
    e.zeff = zeff;
    e.arep = arep;
    e.en = en;
    e.atomicRad = atomicRad_angstrom * ANG_TO_BOHR;
}

/// Initialize the GFN2 parameter table for all supported elements.
/// Values taken directly from tblite gfn2-molmom.toml parametrization.
static void fillGFN2Params() {
    std::memset(gfn2Params, 0, sizeof(gfn2Params));

    // H (Z=1): 1s  — atomicRad=0.32 Å
    {
        int am[] = {0}; double sl[] = {1.23}; double lv[] = {-10.707211};
        double ro[] = {1.0}; double lg[] = {1.0}; double sp[] = {-0.00953618};
        double kc[] = {-0.05}; int ng[] = {3};
        setElement(1, 1, am, sl, lv, ro, 0.405771, lg, 0.08, 1.105388, 2.213717, 2.20, sp, kc, ng, 0.32);
    }
    // He (Z=2): 1s, 2p  — atomicRad=0.37 Å
    {
        int am[] = {0, 1}; double sl[] = {1.669667, 1.5}; double lv[] = {-23.716445, -1.822307};
        double ro[] = {2.0, 0.0}; double lg[] = {1.0, 1.0}; double sp[] = {-0.04386816, 0.00710647};
        double kc[] = {0.2074275, 0.0}; int ng[] = {3, 4};
        setElement(2, 2, am, sl, lv, ro, 0.642029, lg, 0.20, 1.094283, 3.604670, 3.0, sp, kc, ng, 0.37);
    }
    // Li (Z=3): 2s, 2p  — atomicRad=1.30 Å
    {
        int am[] = {0, 1}; double sl[] = {0.75006, 0.557848}; double lv[] = {-4.9, -2.217789};
        double ro[] = {1.0, 0.0}; double lg[] = {1.0, 1.197261}; double sp[] = {-0.04750398, 0.20424920};
        double kc[] = {0.1620836, -0.0623876}; int ng[] = {4, 4};
        setElement(3, 2, am, sl, lv, ro, 0.245006, lg, 0.1303821, 1.289367, 0.475307, 0.98, sp, kc, ng, 1.30);
    }
    // Be (Z=4): 2s, 2p  — atomicRad=0.99 Å
    {
        int am[] = {0, 1}; double sl[] = {1.03472, 0.949332}; double lv[] = {-7.743081, -3.133433};
        double ro[] = {2.0, 0.0}; double lg[] = {1.0, 1.9658467}; double sp[] = {-0.07910394, -0.00476438};
        double kc[] = {0.1187759, 0.0550528}; int ng[] = {4, 4};
        setElement(4, 2, am, sl, lv, ro, 0.684789, lg, 0.0574239, 4.221216, 0.939696, 1.57, sp, kc, ng, 0.99);
    }
    // B (Z=5): 2s, 2p  — atomicRad=0.84 Å
    {
        int am[] = {0, 1}; double sl[] = {1.479444, 1.479805}; double lv[] = {-9.224376, -7.419002};
        double ro[] = {2.0, 1.0}; double lg[] = {1.0, 1.399408}; double sp[] = {-0.0518315, -0.02453322};
        double kc[] = {0.0120462, -0.0141086}; int ng[] = {4, 4};
        setElement(5, 2, am, sl, lv, ro, 0.513556, lg, 0.0946104, 7.192431, 1.373856, 2.04, sp, kc, ng, 0.84);
    }
    // C (Z=6): 2s, 2p  — atomicRad=0.75 Å
    {
        int am[] = {0, 1}; double sl[] = {2.096432, 1.8}; double lv[] = {-13.970922, -10.063292};
        double ro[] = {1.0, 3.0}; double lg[] = {1.0, 1.1056358}; double sp[] = {-0.02294321, -0.00271102};
        double kc[] = {-0.0102144, 0.0161657}; int ng[] = {4, 4};
        setElement(6, 2, am, sl, lv, ro, 0.538015, lg, 0.15, 4.231078, 1.247655, 2.55, sp, kc, ng, 0.75);
    }
    // N (Z=7): 2s, 2p  — atomicRad=0.71 Å
    {
        int am[] = {0, 1}; double sl[] = {2.339881, 2.014332}; double lv[] = {-16.686243, -12.523956};
        double ro[] = {1.5, 3.5}; double lg[] = {1.0, 1.1164892}; double sp[] = {-0.08506003, -0.02504201};
        double kc[] = {-0.1955336, 0.0561076}; int ng[] = {4, 4};
        setElement(7, 2, am, sl, lv, ro, 0.461493, lg, -0.063978, 5.242592, 1.682689, 3.04, sp, kc, ng, 0.71);
    }
    // O (Z=8): 2s, 2p  — atomicRad=0.64 Å
    {
        int am[] = {0, 1}; double sl[] = {2.439742, 2.137023}; double lv[] = {-20.229985, -15.503117};
        double ro[] = {2.0, 4.0}; double lg[] = {1.0, 1.149702}; double sp[] = {-0.14955291, -0.03350819};
        double kc[] = {0.0117826, -0.0145102}; int ng[] = {4, 4};
        setElement(8, 2, am, sl, lv, ro, 0.451896, lg, -0.0517134, 5.784415, 2.165712, 3.44, sp, kc, ng, 0.64);
    }
    // F (Z=9): 2s, 2p  — atomicRad=0.60 Å
    {
        int am[] = {0, 1}; double sl[] = {2.416361, 2.308399}; double lv[] = {-23.458179, -15.746583};
        double ro[] = {2.0, 5.0}; double lg[] = {1.0, 1.1677376}; double sp[] = {-0.13011924, -0.12300828};
        double kc[] = {0.0394362, -0.0538373}; int ng[] = {4, 4};
        setElement(9, 2, am, sl, lv, ro, 0.531518, lg, 0.1426212, 7.021486, 2.421394, 3.98, sp, kc, ng, 0.60);
    }
    // Na (Z=11): 3s, 3p  — atomicRad=1.60 Å
    {
        int am[] = {0, 1}; double sl[] = {0.763787, 0.573553}; double lv[] = {-4.546934, -1.332719};
        double ro[] = {1.0, 0.0}; double lg[] = {1.0, 1.1018894}; double sp[] = {-0.04033495, 0.20873908};
        double kc[] = {-0.0042211, -0.0144323}; int ng[] = {4, 4};
        setElement(11, 2, am, sl, lv, ro, 0.271056, lg, 0.1798727, 5.244917, 0.572728, 0.93, sp, kc, ng, 1.60);
    }
    // Mg (Z=12): 3s, 3p, 3d  — atomicRad=1.40 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {1.184203, 0.717769, 1.3}; double lv[] = {-6.339908, -0.697688, -1.458197};
        double ro[] = {2.0, 0.0, 0.0}; double lg[] = {1.0, 2.4, 0.95}; double sp[] = {-0.11167374, 0.39076962, 0.12691061};
        double kc[] = {0.1164444, -0.0079924, 0.1192409}; int ng[] = {4, 4, 3};
        setElement(12, 3, am, sl, lv, ro, 0.344822, lg, 0.2349164, 18.083164, 0.917975, 1.31, sp, kc, ng, 1.40);
    }
    // P (Z=15): 3s, 3p, 3d  — atomicRad=1.09 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {1.816945, 1.903247, 1.167533}; double lv[] = {-17.518756, -9.842286, -0.444893};
        double ro[] = {1.5, 3.5, 0.0}; double lg[] = {1.0, 0.844194, 0.65}; double sp[] = {-0.19831771, -0.05515577, 0.26397535};
        double kc[] = {0.054761, -0.048993, 0.2429507}; int ng[] = {4, 4, 3};
        setElement(15, 3, am, sl, lv, ro, 0.297739, lg, 0.0711291, 19.683502, 1.143343, 2.19, sp, kc, ng, 1.09);
    }
    // S (Z=16): 3s, 3p, 3d  — atomicRad=1.04 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {1.981333, 2.025643, 1.702555}; double lv[] = {-20.029654, -11.377694, -0.420282};
        double ro[] = {2.0, 4.0, 0.0}; double lg[] = {1.0, 0.8914134, 0.75}; double sp[] = {-0.2585552, -0.08048064, 0.25993857};
        double kc[] = {-0.0256951, -0.0098465, 0.200769}; int ng[] = {4, 4, 3};
        setElement(16, 3, am, sl, lv, ro, 0.339971, lg, -0.0501722, 14.995090, 1.214553, 2.58, sp, kc, ng, 1.04);
    }
    // Cl (Z=17): 3s, 3p, 3d  — atomicRad=1.00 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {2.485265, 2.199650, 2.476089}; double lv[] = {-29.278781, -12.673758, -0.240338};
        double ro[] = {2.0, 5.0, 0.0}; double lg[] = {1.0, 1.49894, 1.5}; double sp[] = {-0.16562004, -0.0698643, 0.38045622};
        double kc[] = {0.0617972, -0.0181618, 0.1672768}; int ng[] = {4, 4, 3};
        setElement(17, 3, am, sl, lv, ro, 0.248514, lg, 0.1495483, 17.353134, 1.577144, 3.16, sp, kc, ng, 1.00);
    }
    // K (Z=19): 4s, 4p  — atomicRad=2.00 Å
    {
        int am[] = {0, 1}; double sl[] = {0.875961, 0.631694}; double lv[] = {-4.510348, -0.934377};
        double ro[] = {1.0, 0.0}; double lg[] = {1.0, 1.3483655}; double sp[] = {-0.0607606, 0.21187329};
        double kc[] = {-0.0339245, 0.0174542}; int ng[] = {4, 4};
        setElement(19, 2, am, sl, lv, ro, 0.247602, lg, 0.2033085, 10.439482, 0.482206, 0.82, sp, kc, ng, 2.00);
    }
    // Ca (Z=20): 4s, 4p, 3d  — atomicRad=1.74 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {1.26713, 0.786247, 1.38}; double lv[] = {-5.056506, -1.150304, -0.776883};
        double ro[] = {2.0, 0.0, 0.0}; double lg[] = {1.0, 2.5, 0.75}; double sp[] = {-0.09718719, 0.31973372, 0.09528649};
        double kc[] = {0.057093, -0.0074926, 0.1013752}; int ng[] = {4, 4, 3};
        setElement(20, 3, am, sl, lv, ro, 0.320378, lg, 0.2006898, 14.786701, 0.683051, 1.0, sp, kc, ng, 1.74);
    }
    // Mn (Z=25): 3d, 4s, 4p  — atomicRad=1.29 Å
    {
        int am[] = {2, 0, 1}; double sl[] = {1.83925, 1.22219, 1.240215}; double lv[] = {-10.120933, -5.617346, -4.198724};
        double ro[] = {5.0, 1.0, 1.0}; double lg[] = {1.0545811, 1.0, 0.4}; double sp[] = {-0.31255885, 0.28519691, 0.26346555};
        double kc[] = {-0.0195827, -0.0275, -0.0015839}; int ng[] = {3, 4, 4};
        setElement(25, 3, am, sl, lv, ro, 0.346651, lg, 0.06, 18.760605, 1.0711, 1.55, sp, kc, ng, 1.29);
    }
    // Fe (Z=26): 3d, 4s, 4p  — atomicRad=1.24 Å
    {
        int am[] = {2, 0, 1}; double sl[] = {1.911049, 1.022393, 1.294467}; double lv[] = {-10.035473, -5.402911, -3.308988};
        double ro[] = {6.0, 1.0, 1.0}; double lg[] = {1.4046615, 1.0, 0.35}; double sp[] = {-0.28614961, 0.11527794, 0.3945989};
        double kc[] = {-0.0274654, -0.4049876, -0.075648}; int ng[] = {3, 4, 4};
        setElement(26, 3, am, sl, lv, ro, 0.271594, lg, -0.05, 20.360089, 1.113422, 1.83, sp, kc, ng, 1.24);
    }
    // Co (Z=27): 3d, 4s, 4p  — atomicRad=1.18 Å
    {
        int am[] = {2, 0, 1}; double sl[] = {2.326507, 1.464221, 1.298678}; double lv[] = {-10.58043, -8.596723, -2.585753};
        double ro[] = {7.0, 1.0, 1.0}; double lg[] = {0.7581507, 1.0, 0.35}; double sp[] = {-0.22355636, 0.0916846, 0.25424719};
        double kc[] = {0.012198, -0.0227872, 0.0076513}; int ng[] = {3, 4, 4};
        setElement(27, 3, am, sl, lv, ro, 0.47776, lg, 0.03, 27.127744, 1.241717, 1.88, sp, kc, ng, 1.18);
    }
    // Ni (Z=28): 3d, 4s, 4p  — atomicRad=1.17 Å
    {
        int am[] = {2, 0, 1}; double sl[] = {2.430756, 1.469945, 1.317046}; double lv[] = {-12.712236, -8.524281, -2.878873};
        double ro[] = {8.0, 1.0, 1.0}; double lg[] = {0.9388812, 1.0, 0.4}; double sp[] = {-0.2538564, 0.2083955, 0.30886445};
        double kc[] = {-0.0066417, 0.0310301, 0.0226796}; int ng[] = {3, 4, 4};
        setElement(28, 3, am, sl, lv, ro, 0.34497, lg, -0.02, 10.533269, 1.077516, 1.91, sp, kc, ng, 1.17);
    }
    // Cu (Z=29): 3d, 4s, 4p  — atomicRad=1.22 Å
    {
        int am[] = {2, 0, 1}; double sl[] = {2.375425, 1.550837, 1.984703}; double lv[] = {-9.506548, -6.922958, -2.267723};
        double ro[] = {10.0, 1.0, 0.0}; double lg[] = {2.3333066, 1.0, 1.07}; double sp[] = {-0.26508943, 0.17798264, 0.14977818};
        double kc[] = {-0.0173684, 0.3349047, -0.2619446}; int ng[] = {3, 4, 4};
        setElement(29, 3, am, sl, lv, ro, 0.202969, lg, 0.05, 9.913846, 0.998768, 1.90, sp, kc, ng, 1.22);
    }
    // Zn (Z=30): 4s, 4p  — atomicRad=1.20 Å
    {
        int am[] = {0, 1}; double sl[] = {1.664847, 1.176434}; double lv[] = {-7.177294, -0.991895};
        double ro[] = {2.0, 0.0}; double lg[] = {1.0, 1.0684343}; double sp[] = {-0.09240315, 0.22271839};
        double kc[] = {0.201191, -0.0055135}; int ng[] = {4, 4};
        setElement(30, 2, am, sl, lv, ro, 0.564152, lg, 0.2312896, 22.099503, 1.160262, 1.65, sp, kc, ng, 1.20);
    }
    // Br (Z=35): 4s, 4p, 4d  — atomicRad=1.17 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {2.077587, 2.26312, 1.845038}; double lv[] = {-23.583718, -12.588824, 0.04798};
        double ro[] = {2.0, 5.0, 0.0}; double lg[] = {1.0, 1.5203002, 1.4}; double sp[] = {-0.25005079, -0.14520078, 0.36614038};
        double kc[] = {0.000615, -0.0058347, 0.225018}; int ng[] = {4, 4, 3};
        setElement(35, 3, am, sl, lv, ro, 0.261253, lg, 0.13, 32.845361, 1.296174, 2.96, sp, kc, ng, 1.17);
    }
    // I (Z=53): 5s, 5p, 5d  — atomicRad=1.36 Å
    {
        int am[] = {0, 1, 2}; double sl[] = {2.1595, 2.308379, 1.691185}; double lv[] = {-20.949407, -12.180159, -0.266596};
        double ro[] = {2.0, 5.0, 0.0}; double lg[] = {1.0, 0.9661265, 1.3}; double sp[] = {-0.26957547, -0.14183312, 0.28211905};
        double kc[] = {-0.050615, 0.0084766, 0.3077127}; int ng[] = {4, 4, 3};
        setElement(53, 3, am, sl, lv, ro, 0.383124, lg, 0.12, 63.319176, 1.017946, 2.66, sp, kc, ng, 1.36);
    }
}

/// Thread-safe one-time initialization: concurrent callers (charge, energy,
/// gradient, optimization run on independent threads) must never observe the
/// table while another thread is memset-ing or filling it.
static void initGFN2Params() {
    std::call_once(gfn2ParamsOnce, fillGFN2Params);
}

/// Number of basis functions for a given angular momentum.
static inline int basisCount(int l) {
    // s=1, p=3, d=5
    return 2 * l + 1;
}

// ============================================================================
// MARK: - Covalent Radii (Bohr)
// ============================================================================

/// D3-type covalent radii used for coordination number calculation.
/// Values in Bohr. Index by atomic number.
static const double covRadBohr[] = {
    0.0,    // dummy
    0.586,  // H
    0.529,  // He
    2.419,  // Li
    1.814,  // Be
    1.559,  // B
    1.436,  // C
    1.351,  // N
    1.247,  // O
    1.163,  // F
    1.098,  // Ne
    2.852,  // Na
    2.608,  // Mg
    2.457,  // Al
    2.213,  // Si
    2.100,  // P
    1.948,  // S
    1.890,  // Cl
    1.814,  // Ar
    3.663,  // K
    3.286,  // Ca
    2.852,  // Sc
    2.665,  // Ti
    2.571,  // V
    2.476,  // Cr
    2.457,  // Mn
    2.438,  // Fe
    2.381,  // Co
    2.343,  // Ni
    2.476,  // Cu
    2.381,  // Zn
    2.343,  // Ga
    2.213,  // Ge
    2.157,  // As
    2.100,  // Se
    2.062,  // Br
    1.986,  // Kr
    3.891,  // Rb
    3.514,  // Sr
    3.192,  // Y
    2.946,  // Zr
    2.814,  // Nb
    2.703,  // Mo
    2.627,  // Tc
    2.571,  // Ru
    2.552,  // Rh
    2.571,  // Pd
    2.703,  // Ag
    2.627,  // Cd
    2.703,  // In
    2.627,  // Sn
    2.571,  // Sb
    2.514,  // Te
    2.476,  // I
    2.438,  // Xe
};
static const int covRadSize = sizeof(covRadBohr) / sizeof(covRadBohr[0]);

static double getCovRad(int Z) {
    if (Z > 0 && Z < covRadSize) return covRadBohr[Z];
    return 2.5; // fallback
}

// ============================================================================
// MARK: - STO-nG Expansion Coefficients
// ============================================================================

// Slater-type orbitals are expanded as a sum of Gaussian primitives.
// We use STO-3G for d orbitals and STO-4G or STO-3G for s/p as specified
// by the ngauss parameter per shell.
//
// The coefficients below are for a unit-exponent STO (ζ=1).
// For STO with exponent ζ, scale Gaussian exponents by ζ².
//
// References:
//   Stewart, JCP 1970, 52, 431
//   Hehre, Stewart, Pople, JCP 1969, 51, 2657

struct STOnGData {
    int n;             // number of Gaussians
    double alpha[6];   // Gaussian exponents (for ζ=1 STO)
    double coeff[6];   // contraction coefficients (normalized)
};

// STO-3G for 1s orbital
static const STOnGData sto3g_1s = {3,
    {2.227660, 0.405771, 0.109818},
    {0.154329, 0.535328, 0.444635}
};

// STO-4G for 1s orbital
static const STOnGData sto4g_1s = {4,
    {5.216844, 0.938523, 0.295862, 0.106538},
    {0.069884, 0.229589, 0.432738, 0.386587}
};

// STO-3G for 2s orbital
static const STOnGData sto3g_2s = {3,
    {2.581579, 0.532101, 0.159737},
    {-0.089967, 0.402425, 0.687075}
};

// STO-4G for 2s orbital
static const STOnGData sto4g_2s = {4,
    {6.164129, 1.097730, 0.359337, 0.133084},
    {-0.038907, 0.148795, 0.463026, 0.501207}
};

// STO-3G for 2p orbital
static const STOnGData sto3g_2p = {3,
    {1.151398, 0.286400, 0.096215},
    {0.155916, 0.607684, 0.391957}
};

// STO-4G for 2p orbital
static const STOnGData sto4g_2p = {4,
    {2.355468, 0.590513, 0.204666, 0.078683},
    {0.065024, 0.261779, 0.469811, 0.339982}
};

// STO-3G for 3s orbital
static const STOnGData sto3g_3s = {3,
    {3.275717, 0.751978, 0.267487},
    {0.027628, -0.184000, 0.793418}
};

// STO-4G for 3s orbital
static const STOnGData sto4g_3s = {4,
    {7.858272, 1.508030, 0.536228, 0.214618},
    {0.013570, -0.072591, 0.311540, 0.696087}
};

// STO-3G for 3p orbital
static const STOnGData sto3g_3p = {3,
    {1.627559, 0.439985, 0.163314},
    {0.061368, 0.383688, 0.659699}
};

// STO-4G for 3p orbital
static const STOnGData sto4g_3p = {4,
    {3.393880, 0.905151, 0.333086, 0.137147},
    {0.024893, 0.145399, 0.437962, 0.501474}
};

// STO-3G for 3d orbital
static const STOnGData sto3g_3d = {3,
    {1.108350, 0.358801, 0.145585},
    {0.136082, 0.517084, 0.467531}
};

// STO-4G for 4s orbital
static const STOnGData sto4g_4s = {4,
    {10.07836, 2.040939, 0.767600, 0.321494},
    {-0.006573, 0.034458, -0.147524, 0.824936}
};

// STO-4G for 4p orbital
static const STOnGData sto4g_4p = {4,
    {4.763754, 1.311499, 0.499453, 0.213043},
    {0.010168, 0.080974, 0.373816, 0.601725}
};

// STO-3G for 4d orbital
static const STOnGData sto3g_4d = {3,
    {1.300990, 0.442205, 0.186977},
    {0.103889, 0.467799, 0.517195}
};

// STO-4G for 5s orbital
static const STOnGData sto4g_5s = {4,
    {12.69627, 2.679300, 1.040640, 0.447637},
    {0.003477, -0.018754, 0.079660, -0.429900}
};

// STO-4G for 5p orbital
static const STOnGData sto4g_5p = {4,
    {6.300430, 1.784596, 0.696580, 0.303178},
    {-0.004169, 0.041169, 0.307389, 0.667401}
};

// STO-3G for 5d orbital
static const STOnGData sto3g_5d = {3,
    {1.488756, 0.523099, 0.228321},
    {0.083588, 0.425447, 0.557553}
};

/// Get the STO-nG expansion for a given shell type.
/// principalQN: principal quantum number (1-5)
/// angMom: angular momentum (0=s, 1=p, 2=d)
/// ngauss: requested number of Gaussians (3 or 4)
static const STOnGData* getSTOnG(int principalQN, int angMom, int ngauss) {
    if (angMom == 0) {
        // s orbitals
        switch (principalQN) {
            case 1: return (ngauss >= 4) ? &sto4g_1s : &sto3g_1s;
            case 2: return (ngauss >= 4) ? &sto4g_2s : &sto3g_2s;
            case 3: return (ngauss >= 4) ? &sto4g_3s : &sto3g_3s;
            case 4: return &sto4g_4s;
            case 5: return &sto4g_5s;
            default: return &sto4g_4s;
        }
    } else if (angMom == 1) {
        // p orbitals
        switch (principalQN) {
            case 2: return (ngauss >= 4) ? &sto4g_2p : &sto3g_2p;
            case 3: return (ngauss >= 4) ? &sto4g_3p : &sto3g_3p;
            case 4: return &sto4g_4p;
            case 5: return &sto4g_5p;
            default: return &sto4g_4p;
        }
    } else {
        // d orbitals
        switch (principalQN) {
            case 3: return &sto3g_3d;
            case 4: return &sto3g_4d;
            case 5: return &sto3g_5d;
            default: return &sto3g_3d;
        }
    }
}

/// Determine principal quantum number from shell label convention.
/// For main-group: row 1 → n=1, row 2 → n=2, row 3 → n=3, row 4 → n=4, row 5 → n=5
/// For transition metals (d shells): n is one less than the row.
static int getPrincipalQN(int Z, int angMom) {
    // Determine the period (row) of the element
    int period;
    if (Z <= 2) period = 1;
    else if (Z <= 10) period = 2;
    else if (Z <= 18) period = 3;
    else if (Z <= 36) period = 4;
    else if (Z <= 54) period = 5;
    else if (Z <= 86) period = 6;
    else period = 7;

    if (angMom == 2) {
        // d orbitals: n = period - 1 for transition metals
        // But for main-group with polarization d: n = period
        if (Z >= 21 && Z <= 30) return 3;   // 3d TM
        if (Z >= 39 && Z <= 48) return 4;   // 4d TM
        if (Z >= 57 && Z <= 80) return 5;   // 5d TM/lanthanides
        // Main group with d polarization
        return period;
    }

    return period;
}

// ============================================================================
// MARK: - Gaussian Overlap Integrals
// ============================================================================

// Obara-Saika recurrence along one Cartesian axis. Build the table once
// per pair of primitives, sharing it across every orbital in the block.
struct OverlapAxis {
    double s[4][3];

    void build(double pa, double pb, double inv2p, int la, int lb) {
        s[0][0] = 1.0;
        for (int i = 0; i < la; ++i) {
            s[i+1][0] = pa*s[i][0];
            if (i) s[i+1][0] += i*inv2p*s[i-1][0];
        }
        for (int j = 0; j < lb; ++j) {
            for (int i = 0; i <= la; ++i) {
                s[i][j+1] = pb*s[i][j];
                if (i) s[i][j+1] += i*inv2p*s[i-1][j];
                if (j) s[i][j+1] += j*inv2p*s[i][j-1];
            }
        }
    }

    // d/dA [(x-A)^i exp(-a(x-A)^2)] = 2a G_(i+1) - i G_(i-1).
    double derivative(double alpha, int i, int j) const {
        return 2*alpha*s[i+1][j] - (i ? i*s[i-1][j] : 0.0);
    }
};

// Orbital order is s, then p=(x,y,z), then d=(xx,xy,xz,yy,yz,zz).
static constexpr int powers[][3] = {
    {0,0,0}, {1,0,0},{0,1,0},{0,0,1},
    {2,0,0},{1,1,0},{1,0,1},{0,2,0},{0,1,1},{0,0,2}
};

// Pre-normalized transformation (assumes Cartesian Gaussians are individually normalized):
// d(0) = d_{z²}: -0.5 * d_{xx} - 0.5 * d_{yy} + 1.0 * d_{zz}  (then renormalize)
// d(+1) = d_{xz}: 1.0 * d_{xz}
// d(-1) = d_{yz}: 1.0 * d_{yz}
// d(+2) = d_{x²-y²}: sqrt(3)/2 * (d_{xx} - d_{yy})
// d(-2) = d_{xy}: 1.0 * d_{xy}
//
// However, for overlap integrals it's simpler to directly compute using
// unnormalized Cartesian Gaussians and build the spherical overlap from those.
// We'll take the approach of computing the full 6x6 Cartesian overlap block
// and transforming to 5x5 spherical.

// Cartesian-to-spherical transformation matrix for d orbitals (5 x 6)
// Rows: spherical d functions (z², xz, yz, x²-y², xy)
// Cols: Cartesian d functions (xx, xy, xz, yy, yz, zz)
// sqrt(3)/2 ≈ 0.866025403784
static constexpr double SQRT3_HALF = 0.86602540378443864676;

static const double cart2sph_d[5][6] = {
    // Cartesian-to-spherical transformation for d orbitals.
    // Rows: spherical d functions (z², xz, yz, x²-y², xy)
    // Cols: Cartesian d functions (xx, xy, xz, yy, yz, zz)
    //
    // For computing overlap S(sph) = T * S(cart) * T^T:
    {-0.5, 0.0, 0.0, -0.5, 0.0, 1.0},         // d_{z²}
    { 0.0, 0.0, 1.0,  0.0, 0.0, 0.0},          // d_{xz}
    { 0.0, 0.0, 0.0,  0.0, 1.0, 0.0},          // d_{yz}
    { SQRT3_HALF, 0.0, 0.0, -SQRT3_HALF, 0.0, 0.0},  // d_{x²-y²}
    { 0.0, 1.0, 0.0,  0.0, 0.0, 0.0},          // d_{xy}
};

// ============================================================================
// MARK: - Coordination Number
// ============================================================================

static inline double pairDistanceSquared(const double *pos, int i, int j) {
    const double x = pos[3*i] - pos[3*j];
    const double y = pos[3*i+1] - pos[3*j+1];
    const double z = pos[3*i+2] - pos[3*j+2];
    return x*x + y*y + z*z;
}

static inline void addPairGradient(const double *pos, int i, int j, double radial, double *gradient) {
    for (int d = 0; d < 3; ++d) {
        const double g = radial * (pos[3*i+d] - pos[3*j+d]);
        gradient[3*i+d] += g;
        gradient[3*j+d] -= g;
    }
}

/// Compute D3-type coordination number for each atom.
/// Uses an exponential counting function:
///   CN_i = Σ_{j≠i} 1 / (1 + exp(-16*(4/3 * (R_cov_i + R_cov_j)/R_ij - 1)))
static void computeCN(const double *pos_bohr, const int *Z, int natom,
                       std::vector<double> &cn) {
    cn.assign(natom, 0.0);

    // GPU path: dispatch to Metal compute if available
    DruseXTBGPUContext *gpu = xtb_gpu(natom, DRUSE_XTB_METAL_CN);
    if (gpu && gpu->gpu_compute_cn) {
        cn[0] = NAN;
        gpu->gpu_compute_cn(gpu->context, pos_bohr,
                                   reinterpret_cast<const int32_t*>(Z),
                                   natom, cn.data());
        if (std::isfinite(cn[0])) return;
        std::fill(cn.begin(), cn.end(), 0.0);
    }

    // CPU path: 2-wide ARM64 NEON (float64x2_t) with SoA coordinates & covalent radii
    std::vector<double> px(natom), py(natom), pz(natom), rcov(natom);
    for (int i = 0; i < natom; ++i) {
        px[i] = pos_bohr[3 * i];
        py[i] = pos_bohr[3 * i + 1];
        pz[i] = pos_bohr[3 * i + 2];
        rcov[i] = getCovRad(Z[i]);
    }
    const float64x2_t vOne   = vdupq_n_f64(1.0);
    const float64x2_t vFour3 = vdupq_n_f64(4.0 / 3.0);
    const float64x2_t v16    = vdupq_n_f64(16.0);
    const float64x2_t vEps2  = vdupq_n_f64(1e-12);
    const float64x2_t vZero  = vdupq_n_f64(0.0);

    if (natom >= 64) {
        druse::parallel_for(0, natom, [&](int i) {
            const float64x2_t vxi = vdupq_n_f64(px[i]);
            const float64x2_t vyi = vdupq_n_f64(py[i]);
            const float64x2_t vzi = vdupq_n_f64(pz[i]);
            const float64x2_t vri = vdupq_n_f64(rcov[i]);
            float64x2_t vAccI = vdupq_n_f64(0.0);
            int j = 0;
            for (; j + 2 <= natom; j += 2) {
                float64x2_t dx = vsubq_f64(vxi, vld1q_f64(&px[j]));
                float64x2_t dy = vsubq_f64(vyi, vld1q_f64(&py[j]));
                float64x2_t dz = vsubq_f64(vzi, vld1q_f64(&pz[j]));
                float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
                uint64x2_t ok = vcgtq_f64(r2, vEps2);
                float64x2_t r = vsqrtq_f64(vmaxq_f64(r2, vEps2));
                float64x2_t rc = vaddq_f64(vri, vld1q_f64(&rcov[j]));
                float64x2_t s = vdivq_f64(vmulq_f64(vFour3, rc), r);
                float64x2_t e = druse_vexpq_f64(vmulq_f64(v16, vsubq_f64(vOne, s)));
                float64x2_t cnt = vbslq_f64(ok, vdivq_f64(vOne, vaddq_f64(vOne, e)), vZero);
                vAccI = vaddq_f64(vAccI, cnt);
            }
            double sum = vaddvq_f64(vAccI);
            for (; j < natom; ++j) {
                if (j == i) continue;
                const double r2 = pairDistanceSquared(pos_bohr, i, j);
                if (r2 <= 1e-12) continue;
                sum += xtb::coordination(std::sqrt(r2), rcov[i] + rcov[j]).value;
            }
            cn[i] = sum;
        });
        return;
    }

    for (int i = 0; i < natom; ++i) {
        const float64x2_t vxi = vdupq_n_f64(px[i]);
        const float64x2_t vyi = vdupq_n_f64(py[i]);
        const float64x2_t vzi = vdupq_n_f64(pz[i]);
        const float64x2_t vri = vdupq_n_f64(rcov[i]);
        float64x2_t vAccI = vdupq_n_f64(0.0);

        int j = 0;
        for (; j + 2 <= i; j += 2) {
            float64x2_t dx = vsubq_f64(vxi, vld1q_f64(&px[j]));
            float64x2_t dy = vsubq_f64(vyi, vld1q_f64(&py[j]));
            float64x2_t dz = vsubq_f64(vzi, vld1q_f64(&pz[j]));
            float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            uint64x2_t ok = vcgtq_f64(r2, vEps2);
            float64x2_t r = vsqrtq_f64(vmaxq_f64(r2, vEps2));
            float64x2_t rc = vaddq_f64(vri, vld1q_f64(&rcov[j]));
            float64x2_t s = vdivq_f64(vmulq_f64(vFour3, rc), r);
            float64x2_t e = druse_vexpq_f64(vmulq_f64(v16, vsubq_f64(vOne, s)));
            float64x2_t cnt = vbslq_f64(ok, vdivq_f64(vOne, vaddq_f64(vOne, e)), vZero);
            vAccI = vaddq_f64(vAccI, cnt);
            vst1q_f64(&cn[j], vaddq_f64(vld1q_f64(&cn[j]), cnt));
        }
        cn[i] += vaddvq_f64(vAccI);
        for (; j < i; ++j) {
            const double r = std::sqrt(pairDistanceSquared(pos_bohr, i, j));
            const double rc = rcov[i] + rcov[j];
            const double count = xtb::coordination(r, rc).value;
            cn[i] += count;
            cn[j] += count;
        }
    }
}

// ============================================================================
// MARK: - Exponential Gamma Function (Coulomb Interaction)
// ============================================================================

/// Ohno-Klopman gamma function for GFN2-xTB Coulomb interaction.
/// gamma(R, gi, gj) = 1 / (R^gExp + gij^(-gExp))^(1/gExp)
/// where gij = 0.5*(gi + gj) (arithmetic average of shell hardnesses)
/// and gExp = 2.0 for GFN2 (alphaj parameter).
/// On-site (R=0): gamma = gij.
static double ohno_gamma(double r_bohr, double gi, double gj) {
    double gij = 0.5 * (gi + gj);
    if (r_bohr < 1e-8) {
        return gij;  // On-site limit
    }
    // gExp = 2.0: gamma = 1/sqrt(R^2 + 1/gij^2)
    double gij_inv2 = 1.0 / (gij * gij);
    return 1.0 / std::sqrt(r_bohr * r_bohr + gij_inv2);
}

// ============================================================================
// MARK: - Repulsion Energy
// ============================================================================

/// Compute the GFN2-xTB repulsion energy.
/// E_rep = Σ_{A>B} Z_eff_A * Z_eff_B / R_AB * exp(-sqrt(α_A * α_B) * R_AB^k_exp)
///
/// This is a simple repulsive potential that keeps atoms apart at short range.
/// Z_eff is the effective nuclear charge, and arep controls the steepness.
static double computeRepulsion(const double *pos_bohr, const int *Z, int natom,
                               double *gradient = nullptr) {
    auto gpu = xtb_gpu(natom, gradient ? DRUSE_XTB_METAL_REPULSION_GRAD : DRUSE_XTB_METAL_REPULSION);
    if (gpu && gpu->gpu_compute_repulsion) {
        const double energy = gpu->gpu_compute_repulsion(gpu->context, pos_bohr, Z, natom, gradient);
        if (std::isfinite(energy)) return energy;
    }

    if (natom >= 64) {
        std::vector<double> atomE(natom, 0.0);
        std::vector<double> atomG(gradient ? 3 * natom : 0, 0.0);
        druse::parallel_for(0, natom, [&](int i) {
            const auto &a = gfn2Params[Z[i]];
            if (a.atomicNumber == 0) return;
            double eLoc = 0.0;
            double gx = 0.0, gy = 0.0, gz = 0.0;
            const double xi = pos_bohr[3 * i], yi = pos_bohr[3 * i + 1], zi = pos_bohr[3 * i + 2];
            for (int j = 0; j < natom; ++j) {
                if (j == i) continue;
                const auto &b = gfn2Params[Z[j]];
                if (b.atomicNumber == 0) continue;
                const double dx = xi - pos_bohr[3 * j];
                const double dy = yi - pos_bohr[3 * j + 1];
                const double dz = zi - pos_bohr[3 * j + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1e-12) continue;
                const auto pair = xtb::repulsion(r2, a.zeff * b.zeff, a.arep * b.arep, Z[i] <= 2 && Z[j] <= 2);
                eLoc += 0.5 * pair.energy;
                if (gradient) {
                    gx += pair.radial * dx;
                    gy += pair.radial * dy;
                    gz += pair.radial * dz;
                }
            }
            atomE[i] = eLoc;
            if (gradient) {
                atomG[3 * i] = gx;
                atomG[3 * i + 1] = gy;
                atomG[3 * i + 2] = gz;
            }
        });
        double energy = 0.0;
        for (int i = 0; i < natom; ++i) energy += atomE[i];
        if (gradient) {
            for (int k = 0; k < 3 * natom; ++k) gradient[k] += atomG[k];
        }
        return energy;
    }

    double energy = 0.0;
    for (int i = 0; i < natom; ++i) {
        const auto &a = gfn2Params[Z[i]];
        if (a.atomicNumber == 0) continue;
        for (int j = 0; j < i; ++j) {
            const auto &b = gfn2Params[Z[j]];
            if (b.atomicNumber == 0) continue;
            const double r2 = pairDistanceSquared(pos_bohr, i, j);
            if (r2 < 1e-12) continue;
            const auto pair = xtb::repulsion(r2, a.zeff*b.zeff, a.arep*b.arep, Z[i]<=2 && Z[j]<=2);
            energy += pair.energy;
            if (gradient) addPairGradient(pos_bohr, i, j, pair.radial, gradient);
        }
    }
    return energy;
}

// ============================================================================
// MARK: - Overlap & Hamiltonian Matrix Construction
// ============================================================================

/// Information about a single shell in the basis set.
struct ShellInfo {
    int atomIdx;        // atom index
    int shellIdx;       // shell index on that atom (0, 1, 2)
    int angMom;         // angular momentum (0=s, 1=p, 2=d)
    int basisStart;     // starting index in the full basis
    int basisCount;     // number of basis functions (1, 3, or 5)
    double slaterExp;   // Slater exponent
    double selfEnergy;  // self-energy level (eV)
    double refOcc;      // reference occupation
    double hubbard;     // effective Hubbard U for this shell
    int principalQN;    // principal quantum number
    int ngauss;         // number of Gaussians in STO expansion
};

// Contract either the scalar overlaps or their three derivatives with
// respect to the first center. Both use the same spherical d transformation.
template<bool derivative, typename Emit>
static void overlapBlock(const ShellInfo &a, const ShellInfo &b, const double *pos, Emit emit) {
    constexpr int components = derivative ? 3 : 1;
    const auto &sa = *getSTOnG(a.principalQN, a.angMom, a.ngauss);
    const auto &sb = *getSTOnG(b.principalQN, b.angMom, b.ngauss);
    const int na = (a.angMom+1)*(a.angMom+2)/2;
    const int nb = (b.angMom+1)*(b.angMom+2)/2;
    const auto ax = powers + a.angMom*a.angMom;
    const auto bx = powers + b.angMom*b.angMom;
    const double r2 = pairDistanceSquared(pos, a.atomIdx, b.atomIdx);
    double cart[6][6][components] = {};
    for (int k = 0; k < sa.n; ++k) {
        const double alpha = sa.alpha[k]*a.slaterExp*a.slaterExp;
        for (int l = 0; l < sb.n; ++l) {
            const double beta = sb.alpha[l]*b.slaterExp*b.slaterExp;
            const double invP = 1.0/(alpha + beta);
            const double exponent = alpha*beta*invP*r2;
            if (exponent > 36.0) continue; // exp(-36) < 2.3e-16: exact double zero
            const double piP = PI*invP;
            const double weight = sa.coeff[k]*sb.coeff[l]*std::exp(-exponent)*piP*std::sqrt(piP);
            OverlapAxis axis[3];
            for (int d = 0; d < 3; ++d) {
                const double r = pos[3*a.atomIdx+d] - pos[3*b.atomIdx+d];
                axis[d].build(-beta*invP*r, alpha*invP*r, 0.5*invP, a.angMom+int(derivative), b.angMom);
            }
            for (int ia = 0; ia < na; ++ia) {
                for (int ib = 0; ib < nb; ++ib) {
                    const auto u = ax[ia], v = bx[ib];
                    const double x = axis[0].s[u[0]][v[0]];
                    const double y = axis[1].s[u[1]][v[1]];
                    const double z = axis[2].s[u[2]][v[2]];
                    if constexpr (derivative) {
                        cart[ia][ib][0] += weight*axis[0].derivative(alpha,u[0],v[0])*y*z;
                        cart[ia][ib][1] += weight*x*axis[1].derivative(alpha,u[1],v[1])*z;
                        cart[ia][ib][2] += weight*x*y*axis[2].derivative(alpha,u[2],v[2]);
                    } else {
                        cart[ia][ib][0] += weight*x*y*z;
                    }
                }
            }
        }
    }
    for (int i = 0; i < a.basisCount; ++i) {
        for (int j = 0; j < b.basisCount; ++j) {
            const int row = a.basisStart+i, col = b.basisStart+j;
            if (a.angMom < 2 && b.angMom < 2) {
                emit(row, col, cart[i][j]);
                continue;
            }
            double value[components] = {};
            for (int ca = 0; ca < na; ++ca) {
                const double wa = a.angMom == 2 ? cart2sph_d[i][ca] : double(i == ca);
                if (wa == 0) continue;
                for (int cb = 0; cb < nb; ++cb) {
                    const double wb = b.angMom == 2 ? cart2sph_d[j][cb] : double(j == cb);
                    if (wb == 0) continue;
                    for (int d = 0; d < components; ++d) value[d] += wa*wb*cart[ca][cb][d];
                }
            }
            emit(row, col, value);
        }
    }
}

static void buildOverlapMatrix(const std::vector<ShellInfo> &shells,
                               const double *pos_bohr, int nbasis,
                               std::vector<double> &S) {
    S.resize(size_t(nbasis)*nbasis);
    druse::parallel_for(size_t(0), shells.size(), [&](size_t i) {
        for (size_t j = i; j < shells.size(); ++j) {
            overlapBlock<false>(shells[i], shells[j], pos_bohr, [&](int row, int col, const double *value) {
                S[row*nbasis+col] = value[0];
                if (i != j) S[col*nbasis+row] = value[0];
            });
        }
    });
}

/// Get the shell-pair scaling factor K_{l_i, l_j} from the Hamiltonian parameters.
static double getShellPairK(int li, int lj) {
    int lmin = std::min(li, lj);
    int lmax = std::max(li, lj);
    if (lmin == 0 && lmax == 0) return GFN2_KAB_SS;
    if (lmin == 0 && lmax == 1) return 0.5 * (GFN2_KAB_SS + GFN2_KAB_PP);
    if (lmin == 1 && lmax == 1) return GFN2_KAB_PP;
    if (lmin == 0 && lmax == 2) return GFN2_KAB_SD;
    if (lmin == 1 && lmax == 2) return GFN2_KAB_PD;
    if (lmin == 2 && lmax == 2) return GFN2_KAB_DD;
    return GFN2_KAB_PP; // fallback
}

struct ShellCoupling {
    double value;       // H0 / S
    double dLevel;      // derivative w.r.t. either shell level
    double radial;      // radial derivative of value divided by distance
};

static ShellCoupling shellCoupling(const ShellInfo &a, const ShellInfo &b,
                                    const GFN2Element &pa, const GFN2Element &pb,
                                    double r, double levels) {
    const double en = pa.en - pb.en;
    const double radii = pa.atomicRad + pb.atomicRad;
    const double u = radii > 1e-8 ? std::sqrt(r/radii) : 0.0;
    const double sa = pa.shpoly[a.shellIdx], sb = pb.shpoly[b.shellIdx];
    const double fa = 1 + sa*u, fb = 1 + sb*u;
    const double za = a.slaterExp, zb = b.slaterExp;
    const double zeta = std::sqrt(2*std::sqrt(za*zb)/(za+zb));
    const double scale = 0.5*getShellPairK(a.angMom,b.angMom)*zeta*(1 + GFN2_ENSCALE*en*en);
    const double dLevel = scale*fa*fb;
    const double radial = r > 1e-8 ? scale*levels*(sa*fb + sb*fa)*u/(2*r*r) : 0.0;
    return {dLevel*levels, dLevel, radial};
}

/// Build the zero-th order Hamiltonian H0.
/// In GFN2-xTB, the off-diagonal elements are:
///   H0_{μν} = K_{l_μ, l_ν} * S_{μν} * (h_μ + h_ν) / 2
/// where h_μ is the CN-dependent self-energy of shell μ, and
/// K is a shell-pair scaling factor.
///
/// The diagonal elements are the self-energies themselves:
///   H0_{μμ} = h_μ
///
/// The self-energies are modified by:
///   1. Coordination number dependence: h(CN) = h0 - kcn * CN
///   2. Shell polynomial in the square root of the normalized distance
///   3. Electronegativity scaling between different atoms
static void buildH0(const std::vector<ShellInfo> &shells,
                    const double *pos_bohr, const int *Z, [[maybe_unused]] int natom,
                    int nbasis,
                    const std::vector<double> &S,
                    const std::vector<double> &cn,
                    std::vector<double> &H0) {
    H0.assign(nbasis * nbasis, 0.0);

    // Compute effective shell levels including CN dependence
    // Reference: hamiltonian.F90 getSelfEnergyFlat
    //   selfEnergy = base - kCN * CN  (sign is MINUS)
    std::vector<double> shellLevels(shells.size());
    for (size_t si = 0; si < shells.size(); si++) {
        const auto &sh = shells[si];
        int ai = sh.atomIdx;
        const auto &par = gfn2Params[Z[ai]];

        // Base self-energy in eV → convert to Hartree
        double h0 = sh.selfEnergy * EV_TO_HARTREE;

        // CN-dependent shift: h0 = h0 - kCN * CN (reference sign convention)
        double kcn_val = par.kcn[sh.shellIdx] * EV_TO_HARTREE;
        h0 -= kcn_val * cn[ai];

        shellLevels[si] = h0;
    }

    // Fill H0 diagonal blocks (serial — small and fast)
    for (size_t si = 0; si < shells.size(); si++) {
        const auto &shA = shells[si];
        for (int ia = 0; ia < shA.basisCount; ia++) {
            int ii = shA.basisStart + ia;
            H0[ii * nbasis + ii] = shellLevels[si];
        }
    }

    // Fill H0 off-diagonal blocks — parallelized over shell pairs
    struct ShellPair { size_t si, sj; };
    std::vector<ShellPair> offdiagPairs;
    for (size_t si = 0; si < shells.size(); si++)
        for (size_t sj = si + 1; sj < shells.size(); sj++)
            if (shells[si].atomIdx != shells[sj].atomIdx)
                offdiagPairs.push_back({si, sj});

    druse::parallel_for(druse::BlockedRange<size_t>(0, offdiagPairs.size(), /*grain=*/4),
    [&](const druse::BlockedRange<size_t> &range) {
      for (size_t idx = range.begin(); idx < range.end(); idx++) {
        size_t si = offdiagPairs[idx].si;
        size_t sj = offdiagPairs[idx].sj;
        const auto &shA = shells[si];
        const auto &shB = shells[sj];
        int atomA = shA.atomIdx;
        int atomB = shB.atomIdx;

        const double r = std::sqrt(pairDistanceSquared(pos_bohr, atomA, atomB));
        const double hAvg = shellCoupling(shA, shB, gfn2Params[Z[atomA]], gfn2Params[Z[atomB]],
                                          r, shellLevels[si]+shellLevels[sj]).value;
        for (int ia = 0; ia < shA.basisCount; ia++) {
            for (int ib = 0; ib < shB.basisCount; ib++) {
                int ii = shA.basisStart + ia;
                int jj = shB.basisStart + ib;
                double val = hAvg * S[ii * nbasis + jj];
                H0[ii * nbasis + jj] = val;
                H0[jj * nbasis + ii] = val;
            }
        }
      }
    }); // end parallel_for
}

// ============================================================================
// MARK: - Generalized Eigenvalue Problem Solver
// ============================================================================

/// Symmetric generalized problem H C = S C epsilon. S is fixed during
/// self-consistency: factor it just once and reuse LAPACK workspace.
/// Symmetric input can be interpreted as column-major. After DSYEVD
/// each contiguous column is one orbital. Only occupied columns are used.
class SCCEigenSolver {
    int n;
    std::vector<double> factor, work;
    std::vector<int> iwork;

public:
    explicit SCCEigenSolver(int size)
        : n(size), work(1 + 6*n + 2*n*n), iwork(3 + 5*n) {}

    bool prepare(const std::vector<double> &overlap) {
        factor = overlap;
        char upper = 'U';
        int info;
        dpotrf_(&upper, &n, factor.data(), &n, &info);
        return info == 0;
    }

    bool solve(std::vector<double> &matrix, int occupied, std::vector<double> &values) {
        char job = 'V', upper = 'U';
        int type = 1, info, lwork = int(work.size()), liwork = int(iwork.size());
        values.resize(n);
        dsygst_(&type, &upper, &n, matrix.data(), &n, factor.data(), &n, &info);
        if (info) return false;
        dsyevd_(&job, &upper, &n, matrix.data(), &n, values.data(),
                work.data(), &lwork, iwork.data(), &liwork, &info);
        if (info) return false;
        if (occupied)
            cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                        n, occupied, 1.0, factor.data(), n, matrix.data(), n);
        return true;
    }
};

// ============================================================================
// MARK: - Mulliken Population Analysis
// ============================================================================

/// Compute Mulliken charges from density matrix P and overlap matrix S.
///
/// The Mulliken population on atom A is:
///   q_A = Z_A - Σ_{μ∈A} Σ_ν (P*S)_{μν}
/// where the sum over μ runs over basis functions centered on atom A.
///
/// Shell population excess (positive = gained electrons, for SCC convergence):
///   Δpop_shell = Σ_{μ∈shell} (PS)_{μμ} - n_ref_shell
static void mullikenCharges(const std::vector<double> &P,
                            const std::vector<double> &S,
                            const std::vector<ShellInfo> &shells,
                            int nbasis, int natom,
                            std::vector<double> &shellCharges,
                            std::vector<double> &atomCharges) {
    // Compute PS product diagonal: (P*S)_{μμ} = Σ_ν P_{μν} * S_{νμ}
    // Actually for Mulliken we need: gross population = Σ_ν P_{μν} * S_{μν}
    // (element-wise product summed over one index)

    shellCharges.resize(shells.size(), 0.0);
    atomCharges.assign(natom, 0.0);

    for (size_t si = 0; si < shells.size(); si++) {
        const auto &sh = shells[si];
        double pop = 0.0;
        // Use BLAS ddot for each basis function row: pop += dot(P_row, S_row)
        for (int ia = 0; ia < sh.basisCount; ia++) {
            int mu = sh.basisStart + ia;
            pop += cblas_ddot(nbasis, &P[mu * nbasis], 1, &S[mu * nbasis], 1);
        }
        shellCharges[si] = pop - sh.refOcc;
        atomCharges[sh.atomIdx] += shellCharges[si];
    }
}

/// Constrain mixed SCC charges to the molecule's electron count and rebuild
/// atom charges from shell charges.
///
/// Internal charges are population excess (pop - refOcc), so for a molecule of
/// net charge Q they must sum to -Q (the density matrix itself always holds
/// Σ refOcc - Q electrons). The per-atom correction is split over that atom's
/// shells in proportion to their reference occupation, so atom charges remain
/// the exact sum of their shell charges.
static void enforceElectronCount(const std::vector<ShellInfo> &shells,
                                 int natom, int totalCharge,
                                 std::vector<double> &shellCharges,
                                 std::vector<double> &atomCharges) {
    atomCharges.assign(natom, 0.0);
    std::vector<double> atomRefOcc(natom, 0.0);
    std::vector<int> atomShellCount(natom, 0);
    for (size_t si = 0; si < shells.size(); si++) {
        int a = shells[si].atomIdx;
        atomCharges[a] += shellCharges[si];
        atomRefOcc[a] += shells[si].refOcc;
        atomShellCount[a]++;
    }

    double qsum = std::accumulate(atomCharges.begin(), atomCharges.end(), 0.0);
    double shift = (-(double)totalCharge - qsum) / natom;
    for (int a = 0; a < natom; a++) atomCharges[a] += shift;
    for (size_t si = 0; si < shells.size(); si++) {
        int a = shells[si].atomIdx;
        double weight = atomRefOcc[a] > 0.0
            ? shells[si].refOcc / atomRefOcc[a]
            : 1.0 / std::max(1, atomShellCount[a]);
        shellCharges[si] += shift * weight;
    }
}

// ============================================================================
// MARK: - Main SCC-DFTB Driver
// ============================================================================

// Forward declaration: D4 dispersion (defined in Part 2, used in compute_charges for total energy)
static double computeD4Dispersion(const double *pos_bohr, const int *Z, int natom,
                                   const std::vector<double> &cn,
                                   double *gradient = nullptr);
// Remove default from actual definition below (only one default allowed)

/// Allocate a zeroed xTB result carrying an error message. Used when inputs are
/// invalid or an exception (e.g. std::bad_alloc for huge systems) would
/// otherwise escape across the extern "C" boundary into Swift.
template <typename Result>
static Result *xtbErrorResult(int32_t atomCount, const char *message) {
    auto *result = new Result();
    std::memset(result, 0, sizeof(Result));
    result->atomCount = atomCount;
    result->success = false;
    std::snprintf(result->errorMessage, sizeof(result->errorMessage), "%s", message);
    return result;
}

static bool solventValid(const DruseXTBSolvationConfig &config) {
    if (config.model == DRUSE_XTB_SOLV_NONE) return true;
    // The offset must leave even hydrogen (the smallest Bondi radius)
    // with a positive descreening radius.
    return (config.model == DRUSE_XTB_SOLV_ALPB || config.model == DRUSE_XTB_SOLV_GBSA) &&
        std::isfinite(config.dielectricConstant) && config.dielectricConstant >= 1 &&
        std::isfinite(config.probeRadius) && config.probeRadius >= 0 &&
        std::isfinite(config.surfaceTension) &&
        config.bornOffset >= 0 && config.bornOffset*ANG_TO_BOHR < 2.268 &&
        std::isfinite(config.bornScale) && config.bornScale > 0;
}

static bool xtbInputsValid(const float *positions, const int32_t *atomicNumbers, int32_t atomCount) {
    if (!positions || !atomicNumbers || atomCount <= 0 || atomCount > INT32_MAX / 3) return false;
    for (int i = 0; i < atomCount; ++i) {
        if (atomicNumbers[i] < 1 || atomicNumbers[i] > 118) return false;
        for (int d = 0; d < 3; ++d)
            if (!std::isfinite(positions[3*i+d])) return false;
    }
    return true;
}

// ============================================================================
// MARK: - Internal: Shared SCC Workspace
// ============================================================================

/// All intermediate data from an SCC calculation, needed for gradient computation.
struct SCCWorkspace {
    int natom;
    int nbasis;
    int nshells;
    int nValElectrons;
    int nOccupied;
    bool openShell;

    std::vector<int> Z;
    std::vector<double> pos_bohr;       // 3*natom
    std::vector<ShellInfo> shells;
    std::vector<double> cn;             // coordination numbers

    // Matrices
    std::vector<double> S;              // overlap (nbasis x nbasis)
    std::vector<double> H0;             // core Hamiltonian
    std::vector<double> P;              // density matrix
    std::vector<double> W;              // energy-weighted density matrix
    std::vector<double> gamma;          // shell interaction matrix
    std::vector<double> shellPotential; // charge shift acting on each shell
    std::vector<double> normFactor;     // basis normalization factors

    // Converged SCC data
    std::vector<double> shellCharges;
    std::vector<double> atomCharges;
    std::vector<double> eigenvalues;
    std::vector<double> eigenvectors;

    // Energy components
    double Eelec;
    double Erep;

    int scfIterations;
    bool converged;
};

/// Evaluate the shell interaction matrix once per geometry (2-wide ARM64 NEON f64).
static void buildShellInteractions(SCCWorkspace &ws) {
    const int count = ws.nshells;
    ws.gamma.resize(size_t(count) * count);
    std::vector<double> sx(count), sy(count), sz(count), sh(count);
    for (int i = 0; i < count; ++i) {
        const int a = ws.shells[i].atomIdx;
        sx[i] = ws.pos_bohr[3 * a];
        sy[i] = ws.pos_bohr[3 * a + 1];
        sz[i] = ws.pos_bohr[3 * a + 2];
        sh[i] = ws.shells[i].hubbard;
    }

    const float64x2_t vHalf = vdupq_n_f64(0.5);
    const float64x2_t vOne  = vdupq_n_f64(1.0);
    const float64x2_t vEps2 = vdupq_n_f64(1e-16);

    for (int i = 0; i < count; ++i) {
        const float64x2_t vxi = vdupq_n_f64(sx[i]);
        const float64x2_t vyi = vdupq_n_f64(sy[i]);
        const float64x2_t vzi = vdupq_n_f64(sz[i]);
        const float64x2_t vhi = vdupq_n_f64(sh[i]);
        double *rowI = ws.gamma.data() + size_t(i) * count;

        int j = 0;
        for (; j + 2 <= i; j += 2) {
            float64x2_t dx = vsubq_f64(vxi, vld1q_f64(&sx[j]));
            float64x2_t dy = vsubq_f64(vyi, vld1q_f64(&sy[j]));
            float64x2_t dz = vsubq_f64(vzi, vld1q_f64(&sz[j]));
            float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            float64x2_t gij = vmulq_f64(vHalf, vaddq_f64(vhi, vld1q_f64(&sh[j])));
            float64x2_t invG2 = vdivq_f64(vOne, vmulq_f64(gij, gij));
            float64x2_t offSite = vdivq_f64(vOne, vsqrtq_f64(vaddq_f64(r2, invG2)));
            float64x2_t val = vbslq_f64(vcltq_f64(r2, vEps2), gij, offSite);
            vst1q_f64(rowI + j, val);
            ws.gamma[size_t(j) * count + i]     = vgetq_lane_f64(val, 0);
            ws.gamma[size_t(j + 1) * count + i] = vgetq_lane_f64(val, 1);
        }
        for (; j <= i; ++j) {
            const double dx = sx[i] - sx[j], dy = sy[i] - sy[j], dz = sz[i] - sz[j];
            const double r = std::sqrt(dx*dx + dy*dy + dz*dz);
            rowI[j] = ws.gamma[size_t(j) * count + i] = ohno_gamma(r, sh[i], sh[j]);
        }
    }
}

static void shellPotential(SCCWorkspace &ws) {
    const int count = ws.nshells;
    ws.shellPotential.resize(count);
    cblas_dgemv(CblasRowMajor, CblasNoTrans, count, count, 1.0, ws.gamma.data(), count,
                ws.shellCharges.data(), 1, 0.0, ws.shellPotential.data(), 1);
    // E3 = 1/3 sum_A gamma3_A * q_A^3. Each shell on the same center
    // has unit derivative with respect to the atomic Mulliken population.
    for (int i = 0; i < count; ++i) {
        const int a = ws.shells[i].atomIdx;
        ws.shellPotential[i] += gfn2Params[ws.Z[a]].gam3*ws.atomCharges[a]*ws.atomCharges[a];
    }
}

/// H_ij = H0_ij + S_ij * (V_i + V_j) / 2. Assemble straight into
/// the LAPACK output buffer using 2-wide ARM64 NEON f64 FMA.
static void buildHamiltonian(SCCWorkspace &ws, std::vector<double> &potential) {
    shellPotential(ws);
    for (int i = 0; i < ws.nshells; ++i) {
        const auto &shell = ws.shells[i];
        std::fill_n(potential.begin()+shell.basisStart, shell.basisCount, ws.shellPotential[i]);
    }
    const int n = ws.nbasis;
    const double *pot = potential.data();
    const float64x2_t vHalf = vdupq_n_f64(0.5);
    for (int i = 0; i < n; ++i) {
        const double vi = pot[i];
        const float64x2_t vVi = vdupq_n_f64(vi);
        const double *h0Row = ws.H0.data() + size_t(i) * n;
        const double *sRow  = ws.S.data()  + size_t(i) * n;
        double *eRow        = ws.eigenvectors.data() + size_t(i) * n;
        int j = 0;
        for (; j + 4 <= i + 1; j += 4) {
            float64x2_t vsum0 = vmulq_f64(vHalf, vaddq_f64(vVi, vld1q_f64(pot + j)));
            float64x2_t vsum1 = vmulq_f64(vHalf, vaddq_f64(vVi, vld1q_f64(pot + j + 2)));
            vst1q_f64(eRow + j,     vfmaq_f64(vld1q_f64(h0Row + j),     vld1q_f64(sRow + j),     vsum0));
            vst1q_f64(eRow + j + 2, vfmaq_f64(vld1q_f64(h0Row + j + 2), vld1q_f64(sRow + j + 2), vsum1));
        }
        for (; j + 2 <= i + 1; j += 2) {
            float64x2_t vsum = vmulq_f64(vHalf, vaddq_f64(vVi, vld1q_f64(pot + j)));
            vst1q_f64(eRow + j, vfmaq_f64(vld1q_f64(h0Row + j), vld1q_f64(sRow + j), vsum));
        }
        for (; j <= i; ++j) {
            eRow[j] = h0Row[j] + 0.5 * sRow[j] * (vi + pot[j]);
        }
    }
}

static double electronicEnergy(SCCWorkspace &ws) {
    // q dot V includes 2 E2 + 3 E3. Subtract the excess half E3.
    shellPotential(ws);
    double energy = 0.5*cblas_ddot(ws.nshells, ws.shellCharges.data(), 1, ws.shellPotential.data(), 1);
    for (int i = 0; i < ws.natom; ++i) {
        const double q = ws.atomCharges[i];
        energy -= gfn2Params[ws.Z[i]].gam3*q*q*q/6;
    }
    return energy + cblas_ddot(ws.nbasis*ws.nbasis, ws.P.data(), 1, ws.H0.data(), 1);
}

/// Anderson mixing of shell population residuals. The short, regularized
/// least-squares problem uses differences of consecutive iterates. Fall back
/// to linear mixing if the history is ill-conditioned or the step grows.
class SCCMixer {
    static constexpr int memory = 5;
    static constexpr double damping = 0.3;
    int count = 0;
    std::vector<double> last, lastResidual;
    std::vector<double> dx[memory], dr[memory];

public:
    void update(std::vector<double> &x, const std::vector<double> &residual) {
        const int n = int(x.size());
        if (!last.empty()) {
            const int slot = count++ % memory;
            dx[slot].resize(n);
            dr[slot].resize(n);
            for (int j = 0; j < n; ++j) {
                dx[slot][j] = x[j] - last[j];
                dr[slot][j] = residual[j] - lastResidual[j];
            }
        }
        last = x;
        lastResidual = residual;
        for (int j = 0; j < n; ++j) x[j] += damping*residual[j];
        int m = std::min(count, memory);
        if (!m) return;

        double gram[memory*memory], rhs[memory];
        for (int i = 0; i < m; ++i) {
            rhs[i] = cblas_ddot(n, dr[i].data(), 1, residual.data(), 1);
            for (int j = 0; j <= i; ++j)
                gram[i*m+j] = cblas_ddot(n, dr[i].data(), 1, dr[j].data(), 1);
            gram[i*m+i] += 1e-12;
        }
        char upper = 'U';
        int nrhs = 1, info = 0;
        dposv_(&upper, &m, &nrhs, gram, &m, rhs, &m, &info);
        if (info) return;
        std::vector<double> next(x);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < n; ++j) next[j] -= rhs[i]*(dx[i][j] + damping*dr[i][j]);
        }
        for (int j = 0; j < n; ++j) {
            if (!std::isfinite(next[j]) || std::abs(next[j]-last[j]) > 1.0) {
                count = 0;
                return;
            }
        }
        x.swap(next);
    }
};

/// Run one SCC calculation. Only gradient consumers need the weighted density matrix.
static bool runSCC(const float *positions, const int32_t *atomicNumbers,
                   int32_t atomCount, int32_t totalCharge, int32_t maxIterations,
                   SCCWorkspace &ws, bool needGradient = true,
                   const std::vector<double> *initialCharges = nullptr) {
    if (maxIterations <= 0 || atomCount > 32766) return false;
    initGFN2Params();

    ws.natom = atomCount;
    ws.Z.resize(atomCount);
    for (int i = 0; i < atomCount; i++) ws.Z[i] = atomicNumbers[i];

    // Validate
    for (int i = 0; i < atomCount; i++) {
        int z = ws.Z[i];
        if (z <= 0 || z > MAX_ATOMIC_NUM || gfn2Params[z].atomicNumber == 0)
            return false;
    }

    // Positions: Angstrom → Bohr
    ws.pos_bohr.resize(3 * atomCount);
    for (int i = 0; i < 3 * atomCount; i++)
        ws.pos_bohr[i] = positions[i] * ANG_TO_BOHR;

    // Build basis
    ws.shells.clear();
    ws.nbasis = 0;
    for (int a = 0; a < atomCount; a++) {
        const auto &par = gfn2Params[ws.Z[a]];
        for (int s = 0; s < par.nShells; s++) {
            ShellInfo sh;
            sh.atomIdx = a;
            sh.shellIdx = s;
            sh.angMom = par.shellAngMom[s];
            sh.basisStart = ws.nbasis;
            sh.basisCount = basisCount(sh.angMom);
            sh.slaterExp = par.slaterExp[s];
            sh.selfEnergy = par.selfEnergy[s];
            sh.refOcc = par.refOcc[s];
            sh.hubbard = par.gam * par.lgam[s];
            sh.principalQN = getPrincipalQN(ws.Z[a], sh.angMom);
            sh.ngauss = par.ngauss[s];
            ws.nbasis += sh.basisCount;
            ws.shells.push_back(sh);
        }
    }
    ws.nshells = (int)ws.shells.size();
    // LAPACK accepts 32-bit workspace sizes. 32766 is the largest
    // dimension for which 1 + 6*n + 2*n*n fits.
    if (ws.nbasis <= 0 || ws.nbasis > 32766) return false;

    // N and P have fractional reference occupations (1.5 + 3.5).
    // Rounding each shell adds one spurious electron to each such atom.
    double referenceElectrons = 0;
    for (const auto &sh : ws.shells) referenceElectrons += sh.refOcc;
    const int64_t electrons = std::llround(referenceElectrons) - int64_t(totalCharge);
    if (electrons < 0 || electrons > 2*ws.nbasis) return false;
    ws.nValElectrons = int(electrons);

    ws.nOccupied = ws.nValElectrons / 2;
    ws.openShell = (ws.nValElectrons % 2 != 0);

    // CN
    computeCN(ws.pos_bohr.data(), ws.Z.data(), atomCount, ws.cn);

    // Overlap
    buildOverlapMatrix(ws.shells, ws.pos_bohr.data(), ws.nbasis, ws.S);
    ws.normFactor.resize(ws.nbasis);
    for (int i = 0; i < ws.nbasis; ++i) {
        const double diagonal = ws.S[i*(ws.nbasis+1)];
        if (!std::isfinite(diagonal) || diagonal <= 0) return false;
        ws.normFactor[i] = 1.0/std::sqrt(diagonal);
    }
    for (int i = 0; i < ws.nbasis; ++i) {
        const float64x2_t vni = vdupq_n_f64(ws.normFactor[i]);
        double *row = ws.S.data() + size_t(i) * ws.nbasis;
        const double *nf = ws.normFactor.data();
        int j = 0;
        for (; j + 4 <= ws.nbasis; j += 4) {
            vst1q_f64(row + j,     vmulq_f64(vld1q_f64(row + j),     vmulq_f64(vni, vld1q_f64(nf + j))));
            vst1q_f64(row + j + 2, vmulq_f64(vld1q_f64(row + j + 2), vmulq_f64(vni, vld1q_f64(nf + j + 2))));
        }
        for (; j < ws.nbasis; ++j) row[j] *= ws.normFactor[i] * nf[j];
    }
    SCCEigenSolver solver(ws.nbasis);
    if (!solver.prepare(ws.S)) {
        // Preserve the single diagonal-regularization retry for dependent bases.
        for (int i = 0; i < ws.nbasis; ++i) ws.S[i*(ws.nbasis+1)] += 1e-6;
        if (!solver.prepare(ws.S)) return false;
    }
    buildShellInteractions(ws);

    // H0
    buildH0(ws.shells, ws.pos_bohr.data(), ws.Z.data(), atomCount,
            ws.nbasis, ws.S, ws.cn, ws.H0);

    // Repulsion
    ws.Erep = computeRepulsion(ws.pos_bohr.data(), ws.Z.data(), atomCount);

    // SCC iteration
    ws.shellCharges.assign(ws.nshells, 0.0);
    ws.atomCharges.assign(atomCount, 0.0);
    if (initialCharges && initialCharges->size() == ws.shells.size()) {
        ws.shellCharges = *initialCharges;
        enforceElectronCount(ws.shells, atomCount, totalCharge, ws.shellCharges, ws.atomCharges);
    }

    double convergenceThreshold = 1e-6;
    SCCMixer mixer;
    ws.converged = false;
    ws.scfIterations = 0;
    ws.Eelec = 0.0;

    const int n = ws.nbasis;
    const int occupied = ws.nOccupied + int(ws.openShell);
    ws.eigenvectors.resize(n*n);
    ws.P.resize(n*n);
    std::vector<double> scaled(n*occupied), potential(n), residual(ws.nshells);
    std::vector<double> newShellCharges, newAtomCharges;
    for (int iter = 0; iter < maxIterations; ++iter) {
        buildHamiltonian(ws, potential);
        if (!solver.solve(ws.eigenvectors, occupied, ws.eigenvalues)) return false;
        if (occupied) {
            for (int k = 0; k < occupied; ++k) {
                const double factor = k < ws.nOccupied ? 2 : 1;
                for (int mu = 0; mu < n; ++mu)
                    scaled[k*n+mu] = factor*ws.eigenvectors[k*n+mu];
            }
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, occupied, 1.0,
                        scaled.data(), n, ws.eigenvectors.data(), n, 0.0, ws.P.data(), n);
        } else {
            std::fill(ws.P.begin(), ws.P.end(), 0.0);
        }
        mullikenCharges(ws.P, ws.S, ws.shells, n, atomCount, newShellCharges, newAtomCharges);
        double maxDelta = 0.0;
        for (int i = 0; i < ws.nshells; ++i) {
            if (!std::isfinite(newShellCharges[i])) return false;
            residual[i] = newShellCharges[i] - ws.shellCharges[i];
            maxDelta = std::max(maxDelta, std::abs(residual[i]));
        }
        ws.scfIterations = iter+1;
        ws.converged = maxDelta < convergenceThreshold && iter > 0;
        if (ws.converged || ws.scfIterations == maxIterations) {
            // Report the populations of the actual final density rather than
            // a mixed guess for an iteration that will never be run.
            ws.shellCharges.swap(newShellCharges);
            ws.atomCharges.swap(newAtomCharges);
            break;
        }
        mixer.update(ws.shellCharges, residual);
        enforceElectronCount(ws.shells, atomCount, totalCharge, ws.shellCharges, ws.atomCharges);
    }
    ws.Eelec = electronicEnergy(ws);
    if (!std::isfinite(ws.Eelec) || !std::isfinite(ws.Erep)) return false;

    if (needGradient) {
        // W = C^T diag(occupation * eigenvalue) C. Use the same row-major
        // orbital ordering as the density matrix above.
        ws.W.assign(n*n, 0.0);
        if (occupied) {
            for (int k = 0; k < occupied; ++k) {
                const double factor = (k < ws.nOccupied ? 2 : 1)*ws.eigenvalues[k];
                for (int i = 0; i < n; ++i) scaled[k*n+i] = factor*ws.eigenvectors[k*n+i];
            }
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, occupied, 1.0,
                        scaled.data(), n, ws.eigenvectors.data(), n, 0.0, ws.W.data(), n);
        }
    }
    return true;
}

// ============================================================================
// MARK: - D4 Dispersion Energy and Gradient
// ============================================================================

// D4 reference C6 coefficients for common elements (Hartree·Bohr⁶)
// Simplified: single reference per element from Grimme's D4 reference set.
// For drug molecules this is accurate to ~5% vs full multi-reference D4.
static const double d4RefC6[] = {
    0.0,      // dummy
    3.61,     // H
    1.46,     // He
    1380.0,   // Li
    214.0,    // Be
    99.5,     // B
    46.6,     // C
    24.2,     // N
    15.6,     // O
    9.52,     // F
    6.38,     // Ne
    1470.0,   // Na
    626.0,    // Mg
    528.0,    // Al
    305.0,    // Si
    185.0,    // P
    134.0,    // S
    94.6,     // Cl
    64.3,     // Ar
    3880.0,   // K
    2180.0,   // Ca
    0,0,0,0,  // Sc-Cr (sparse)
    552.0,    // Mn (25)
    482.0,    // Fe (26)
    408.0,    // Co (27)
    373.0,    // Ni (28)
    253.0,    // Cu (29)
    284.0,    // Zn (30)
    0,0,0,0,  // Ga-Se
    162.0,    // Br (35)
};
static const int d4RefC6Size = sizeof(d4RefC6) / sizeof(d4RefC6[0]);

static double getC6(int Z) {
    if (Z > 0 && Z < d4RefC6Size && d4RefC6[Z] > 0.0) return d4RefC6[Z];
    // Fallback: empirical scaling C6 ~ Z^(1.5)
    return 25.0 * std::pow((double)Z / 6.0, 1.5);
}

static double referenceCN(int z) {
    return z <= 2 ? 1.0 : (z <= 10 ? 3.0 : 4.0);
}

/// Compute D4 dispersion energy (and optionally gradient).
/// Reference: Caldeweyher et al., JCP 2019, 150, 154122
static double computeD4Dispersion(const double *pos_bohr, const int *Z, int natom,
                                   const std::vector<double> &cn,
                                   double *gradient) {
    // GPU path
    DruseXTBGPUContext *gpu = xtb_gpu(natom, gradient ? DRUSE_XTB_METAL_D4_GRAD : DRUSE_XTB_METAL_D4);
    if (gpu && gpu->gpu_compute_d4) {
        if (gradient) std::memset(gradient, 0, 3 * natom * sizeof(double));
        double energy = gpu->gpu_compute_d4(gpu->context, pos_bohr,
                                             reinterpret_cast<const int32_t*>(Z), natom, cn.data(), gradient);
        if (std::isfinite(energy)) return energy;
    }

    // Factor the single-reference CN weights once per atom into SoA for 2-wide ARM64 NEON f64.
    std::vector<double> px(natom), py(natom), pz(natom);
    std::vector<double> cnDelta(natom), wC6Root(natom), dipole(natom), dEdCN(natom, 0.0);
    for (int i = 0; i < natom; ++i) {
        px[i] = pos_bohr[3 * i]; py[i] = pos_bohr[3 * i + 1]; pz[i] = pos_bohr[3 * i + 2];
        cnDelta[i] = cn[i] - referenceCN(Z[i]);
        const double root = std::sqrt(getC6(Z[i]));
        wC6Root[i] = root * std::exp(-0.5 * cnDelta[i] * cnDelta[i]);
        dipole[i] = 2.5 * root;
    }

    double energy = 0.0;
    if (gradient) std::fill_n(gradient, 3 * natom, 0.0);

    const float64x2_t vOne   = vdupq_n_f64(1.0);
    const float64x2_t vThree = vdupq_n_f64(3.0);
    const float64x2_t vA1    = vdupq_n_f64(0.52);
    const float64x2_t vA2    = vdupq_n_f64(5.0);
    const float64x2_t vNegS8 = vdupq_n_f64(-2.7);
    const float64x2_t vNeg6  = vdupq_n_f64(-6.0);
    const float64x2_t vNeg8  = vdupq_n_f64(-8.0);
    const float64x2_t vEps2  = vdupq_n_f64(1e-12);
    const float64x2_t vZero  = vdupq_n_f64(0.0);

    for (int i = 0; i < natom; ++i) {
        const float64x2_t vxi = vdupq_n_f64(px[i]), vyi = vdupq_n_f64(py[i]), vzi = vdupq_n_f64(pz[i]);
        const float64x2_t vc6i = vdupq_n_f64(wC6Root[i]);
        const float64x2_t vdipi = vdupq_n_f64(dipole[i]);
        const float64x2_t vcni = vdupq_n_f64(cnDelta[i]);
        float64x2_t vEAcc = vdupq_n_f64(0.0);
        float64x2_t vDCNi = vdupq_n_f64(0.0);
        double gxI = 0.0, gyI = 0.0, gzI = 0.0;

        int j = 0;
        for (; j + 2 <= i; j += 2) {
            float64x2_t dx = vsubq_f64(vxi, vld1q_f64(&px[j]));
            float64x2_t dy = vsubq_f64(vyi, vld1q_f64(&py[j]));
            float64x2_t dz = vsubq_f64(vzi, vld1q_f64(&pz[j]));
            float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            uint64x2_t ok = vcgeq_f64(r2, vEps2);
            float64x2_t r2Safe = vmaxq_f64(r2, vEps2);

            float64x2_t c6 = vmulq_f64(vc6i, vld1q_f64(&wC6Root[j]));
            float64x2_t dipProd = vmulq_f64(vdipi, vld1q_f64(&dipole[j]));
            float64x2_t ratio = vmulq_f64(vThree, vsqrtq_f64(dipProd));
            float64x2_t r0 = vfmaq_f64(vA2, vA1, vsqrtq_f64(ratio));
            float64x2_t r02 = vmulq_f64(r0, r0);
            float64x2_t r06 = vmulq_f64(vmulq_f64(r02, r02), r02);
            float64x2_t r4 = vmulq_f64(r2Safe, r2Safe);
            float64x2_t r6 = vmulq_f64(r4, r2Safe);

            float64x2_t f6 = vdivq_f64(vOne, vaddq_f64(r6, r06));
            float64x2_t f8 = vdivq_f64(vOne, vaddq_f64(vmulq_f64(r6, r2Safe), vmulq_f64(r06, r02)));
            float64x2_t e6 = vnegq_f64(vmulq_f64(c6, f6));
            float64x2_t e8 = vmulq_f64(vmulq_f64(vNegS8, c6), vmulq_f64(ratio, f8));
            float64x2_t ePair = vbslq_f64(ok, vaddq_f64(e6, e8), vZero);
            vEAcc = vaddq_f64(vEAcc, ePair);

            if (gradient) {
                float64x2_t rad = vbslq_f64(ok,
                    vfmaq_f64(vmulq_f64(vmulq_f64(vNeg6, e6), vmulq_f64(f6, r4)),
                              vmulq_f64(vNeg8, e8), vmulq_f64(f8, r6)),
                    vZero);
                float64x2_t fx = vmulq_f64(rad, dx);
                float64x2_t fy = vmulq_f64(rad, dy);
                float64x2_t fz = vmulq_f64(rad, dz);
                gxI += vaddvq_f64(fx);
                gyI += vaddvq_f64(fy);
                gzI += vaddvq_f64(fz);
                gradient[3 * j]     -= vgetq_lane_f64(fx, 0);
                gradient[3 * j + 1] -= vgetq_lane_f64(fy, 0);
                gradient[3 * j + 2] -= vgetq_lane_f64(fz, 0);
                gradient[3 * (j + 1)]     -= vgetq_lane_f64(fx, 1);
                gradient[3 * (j + 1) + 1] -= vgetq_lane_f64(fy, 1);
                gradient[3 * (j + 1) + 2] -= vgetq_lane_f64(fz, 1);

                vDCNi = vfmsq_f64(vDCNi, vcni, ePair);
                vst1q_f64(&dEdCN[j], vfmsq_f64(vld1q_f64(&dEdCN[j]), vld1q_f64(&cnDelta[j]), ePair));
            }
        }
        energy += vaddvq_f64(vEAcc);
        if (gradient) {
            gradient[3 * i]     += gxI;
            gradient[3 * i + 1] += gyI;
            gradient[3 * i + 2] += gzI;
            dEdCN[i] += vaddvq_f64(vDCNi);
        }
        for (; j < i; ++j) {
            const double r2 = pairDistanceSquared(pos_bohr, i, j);
            if (r2 < 1e-12) continue;
            const double c6 = wC6Root[i] * wC6Root[j];
            const auto pair = xtb::dispersion(r2, c6, dipole[i] * dipole[j]);
            energy += pair.energy;
            if (gradient) {
                addPairGradient(pos_bohr, i, j, pair.radial, gradient);
                dEdCN[i] -= cnDelta[i] * pair.energy;
                dEdCN[j] -= cnDelta[j] * pair.energy;
            }
        }
    }
    if (gradient) {
        // Propagate dE/dCN via coordination numbers
        std::vector<double> rcov(natom);
        for (int i = 0; i < natom; ++i) rcov[i] = getCovRad(Z[i]);
        for (int i = 0; i < natom; ++i) {
            for (int j = 0; j < i; ++j) {
                const double r = std::sqrt(pairDistanceSquared(pos_bohr, i, j));
                if (r < 1e-6) continue;
                const double radii = rcov[i] + rcov[j];
                const double dCN = xtb::coordination(r, radii).derivative;
                addPairGradient(pos_bohr, i, j, (dEdCN[i] + dEdCN[j]) * dCN / r, gradient);
            }
        }
    }
    return energy;
}

// ============================================================================
// MARK: - GBSA / ALPB Implicit Solvation
// ============================================================================

// Van der Waals radii for Born radii computation (Bondi radii, in Bohr)
static const double vdwRadiiBohr[] = {
    0.0,      // dummy
    2.268,    // H   (1.20 Å)
    2.646,    // He  (1.40 Å)
    3.438,    // Li  (1.82 Å)
    2.873,    // Be  (1.52 Å — estimated)
    3.627,    // B   (1.92 Å)
    3.213,    // C   (1.70 Å)
    2.929,    // N   (1.55 Å)
    2.873,    // O   (1.52 Å)
    2.797,    // F   (1.48 Å — adjusted to Bondi)
    2.910,    // Ne  (1.54 Å)
    4.290,    // Na  (2.27 Å)
    3.250,    // Mg  (1.72 Å)
    3.495,    // Al  (1.85 Å — estimated)
    3.968,    // Si  (2.10 Å)
    3.402,    // P   (1.80 Å)
    3.402,    // S   (1.80 Å)
    3.307,    // Cl  (1.75 Å)
    3.553,    // Ar  (1.88 Å)
    5.197,    // K   (2.75 Å)
    4.214,    // Ca  (2.23 Å — estimated)
    0,0,0,0,  // Sc-Cr
    3.78,     // Mn (25)
    3.78,     // Fe (26)
    3.78,     // Co (27)
    3.08,     // Ni (28)
    2.65,     // Cu (29)
    2.59,     // Zn (30)
    0,0,0,0,  // Ga-Se
    3.495,    // Br (35)
};
static const int vdwRadiiSize = sizeof(vdwRadiiBohr) / sizeof(vdwRadiiBohr[0]);

static double getVdwRad(int Z) {
    if (Z > 0 && Z < vdwRadiiSize && vdwRadiiBohr[Z] > 0.0) return vdwRadiiBohr[Z];
    return 3.4; // fallback (~1.80 Å)
}

extern "C" DruseXTBPairParameters druse_xtb_pair_parameters(int32_t z) {
    if (z <= 0 || z > 118) return {};
    initGFN2Params();
    const double c6 = getC6(z);
    const auto &atom = gfn2Params[z <= MAX_ATOMIC_NUM ? z : 0];
    return {float(getCovRad(z)), float(getVdwRad(z)), float(c6),
            float(referenceCN(z)), float(std::sqrt(c6) * 2.5),
            float(atom.zeff), float(atom.arep)};
}

/// OBC-II Born radii, polar Still energy and non-polar Gaussian SASA.
/// Three quadratic passes, with just one adjoint per Born radius. Charges
/// are fixed here, as in the original numerical solvation derivative.
static double bornEnergy(const double *pos, const int *Z, int n,
                         const std::vector<double> &q, double probe, double offset,
                         double scale, double keps, double gamma, double *gradient) {
    auto gpu = xtb_gpu(n, gradient ? DRUSE_XTB_METAL_SOLVATION_GRAD : DRUSE_XTB_METAL_SOLVATION);
    if (gpu && gpu->gpu_compute_solvation) {
        const double energy = gpu->gpu_compute_solvation(
            gpu->context, pos, Z, n, q.data(), probe, offset, scale, keps, gamma, gradient);
        if (std::isfinite(energy)) return energy;
    }

    struct Atom {
        double rho, sum, burial, b, dB, area, dEdB;
    };
    std::vector<Atom> atoms(n);
    for (int i = 0; i < n; ++i) {
        auto &a = atoms[i];
        a.rho = getVdwRad(Z[i]);
        for (int j = 0; j < i; ++j) {
            auto &b = atoms[j];
            const double r = std::sqrt(pairDistanceSquared(pos, i, j));
            a.sum += xtb::descreen(r, a.rho-offset, (b.rho-offset)*scale).value;
            b.sum += xtb::descreen(r, b.rho-offset, (a.rho-offset)*scale).value;
            const double overlap = std::max(0.0, 1.0 - r / (a.rho + b.rho + 2*probe));
            a.burial += overlap;
            b.burial += overlap;
        }
    }

    double energy = 0.0;
    for (int i = 0; i < n; ++i) {
        auto &a = atoms[i];
        const auto radius = xtb::born(a.rho, offset, a.sum);
        a.b = radius.value;
        a.dB = radius.derivative;
        a.area = 4*PI*(a.rho+probe)*(a.rho+probe)*std::exp(-0.5*a.burial);
        const double self = -0.5*keps*q[i]*q[i]/a.b;
        energy += self + gamma*a.area;
        a.dEdB = -self/a.b;
        for (int j = 0; j < i; ++j) {
            auto &b = atoms[j];
            const auto pair = xtb::still(pairDistanceSquared(pos, i, j), a.b*b.b, keps*q[i]*q[j]);
            energy += pair.energy;
            if (gradient) {
                a.dEdB += pair.dProduct*b.b;
                b.dEdB += pair.dProduct*a.b;
                addPairGradient(pos, i, j, pair.radial, gradient);
            }
        }
    }

    if (gradient) {
        for (int i = 0; i < n; ++i) {
            const auto &a = atoms[i];
            for (int j = 0; j < i; ++j) {
                const auto &b = atoms[j];
                const double r = std::sqrt(pairDistanceSquared(pos, i, j));
                if (r < 1e-8) continue;
                const double limit = a.rho + b.rho + 2*probe;
                double dE = a.dEdB*a.dB*xtb::descreen(r, a.rho-offset, (b.rho-offset)*scale).derivative
                          + b.dEdB*b.dB*xtb::descreen(r, b.rho-offset, (a.rho-offset)*scale).derivative;
                if (r < limit) dE += 0.5*gamma*(a.area + b.area)/limit;
                addPairGradient(pos, i, j, dE/r, gradient);
            }
        }
    }
    return energy;
}

/// ALPB electrostatic size A_det (Sigalov, Fenley, Onufriev, J. Chem. Phys. 2006,
/// 124, 124902; Ehlert et al., JCTC 2021, 17, 4250), as in tblite get_adet:
/// the molecule is modelled as a set of uniform spheres of radius ρ_i centred on
/// their ρ³-weighted centroid; with the inertia-like tensor
///   I = Σ_i ρ_i³ ((|v_i|² + 2/5 ρ_i²) 1 - v_i ⊗ v_i),  v_i = R_i - centroid,
/// A_det = sqrt(det(I)^(1/3) / (2/5 Σ_i ρ_i³)), which equals ρ for a single sphere.
/// Radii are the same Bondi radii used for the Born radii.
static double alpbShapeEnergy(const double *pos_bohr, const int *Z, int natom,
                              double prefactor, double *gradient) {
    static constexpr double tof = 2.0 / 5.0;
    double vol = 0.0;
    double center[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < natom; i++) {
        double r = getVdwRad(Z[i]);
        double r3 = r * r * r;
        vol += r3;
        for (int d = 0; d < 3; d++) center[d] += r3 * pos_bohr[3*i + d];
    }
    for (int d = 0; d < 3; d++) center[d] /= vol;

    double inertia[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    for (int i = 0; i < natom; i++) {
        double r = getVdwRad(Z[i]);
        double r2 = r * r;
        double r3 = r2 * r;
        double v[3] = {pos_bohr[3*i] - center[0],
                       pos_bohr[3*i+1] - center[1],
                       pos_bohr[3*i+2] - center[2]};
        double diag = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + tof * r2;
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                inertia[a][b] += r3 * ((a == b ? diag : 0.0) - v[a] * v[b]);
            }
        }
    }
    double det = inertia[0][0] * (inertia[1][1]*inertia[2][2] - inertia[1][2]*inertia[2][1])
               - inertia[0][1] * (inertia[1][0]*inertia[2][2] - inertia[1][2]*inertia[2][0])
               + inertia[0][2] * (inertia[1][0]*inertia[2][1] - inertia[1][1]*inertia[2][0]);
    const double size = std::sqrt(std::cbrt(det) / (tof * vol));
    const double energy = prefactor / size;
    if (gradient) {
        // d log(size) = trace(I^-1 dI) / 6. The centroid derivative
        // cancels because the weighted displacements sum to zero.
        double inverse[3][3];
        double trace = 0.0;
        for (int a = 0; a < 3; ++a) {
            const int a1 = (a+1)%3, a2 = (a+2)%3;
            for (int b = 0; b < 3; ++b) {
                const int b1 = (b+1)%3, b2 = (b+2)%3;
                inverse[a][b] = (inertia[b1][a1]*inertia[b2][a2]
                               - inertia[b1][a2]*inertia[b2][a1]) / det;
            }
            trace += inverse[a][a];
        }
        for (int i = 0; i < natom; ++i) {
            const double r = getVdwRad(Z[i]);
            const double factor = -energy*r*r*r/3.0;
            for (int a = 0; a < 3; ++a) {
                double d = trace*(pos_bohr[3*i+a] - center[a]);
                for (int b = 0; b < 3; ++b)
                    d -= inverse[a][b]*(pos_bohr[3*i+b] - center[b]);
                gradient[3*i+a] += factor*d;
            }
        }
    }
    return energy;
}

/// Solvation free energy (Hartree) at one geometry: polar GB/ALPB + SASA non-polar.
///
/// GBSA:  E_pol = -1/2 (1 - 1/ε) Σ_ij q_i q_j / f_GB(r_ij)
/// ALPB (Ehlert et al., JCTC 2021, 17, 4250; tblite alpb.f90), with ε_in = 1:
///   E_pol = -1/2 (1 - 1/ε)/(1 + αβ) Σ_ij q_i q_j (1/f_GB(r_ij) + αβ/A_det)
///   αβ = α/ε, α = 0.571412,
/// i.e. a GB term scaled by 1/(1+αβ) plus a shape term ∝ Q_total² / A_det.
/// Deviations from xtb/tblite: the Still f_GB kernel and the Bondi radii /
/// Gaussian SASA used throughout this file are kept (xtb's ALPB uses the P16
/// kernel and its own fitted radii and surface tensions).
static double computeSolvation(const double *pos_bohr, const int *Z, int natom,
                                const std::vector<double> &atomCharges,
                                DruseXTBSolvationConfig solv, double *gradient = nullptr) {
    if (solv.model == DRUSE_XTB_SOLV_NONE) return 0.0;
    const double eps = solv.dielectricConstant;
    const double alpbet = solv.model == DRUSE_XTB_SOLV_ALPB ? 0.571412/eps : 0.0;
    const double keps = (1.0 - 1.0/eps) / (1.0 + alpbet);
    const double gamma = solv.surfaceTension * 6.4232e-7; // dyn/cm to Hartree/Bohr²
    double energy = bornEnergy(pos_bohr, Z, natom, atomCharges, solv.probeRadius*ANG_TO_BOHR,
                               solv.bornOffset*ANG_TO_BOHR, solv.bornScale, keps, gamma, gradient);
    if (alpbet > 0.0) {
        const double total = std::accumulate(atomCharges.begin(), atomCharges.end(), 0.0);
        if (total != 0.0) {
            energy += alpbShapeEnergy(pos_bohr, Z, natom, -0.5*keps*alpbet*total*total, gradient);
        }
    }
    return energy;
}

// ============================================================================
// MARK: - Analytical Nuclear Gradient (Coulomb / SCC)
// ============================================================================

static void computeCoulombGradient(const SCCWorkspace &ws, double *gradient) {
    if (ws.nshells >= 64) {
        std::vector<double> shellG(3 * ws.nshells, 0.0);
        const double *pos = ws.pos_bohr.data();
        druse::parallel_for(0, ws.nshells, [&](int i) {
            const int a = ws.shells[i].atomIdx;
            const double qi = ws.shellCharges[i];
            const double xa = pos[3 * a], ya = pos[3 * a + 1], za = pos[3 * a + 2];
            double gx = 0.0, gy = 0.0, gz = 0.0;
            for (int j = 0; j < ws.nshells; ++j) {
                const int b = ws.shells[j].atomIdx;
                if (a == b) continue;
                const double g = ws.gamma[i * ws.nshells + j];
                const double scale = -qi * ws.shellCharges[j] * g * g * g;
                gx += scale * (xa - pos[3 * b]);
                gy += scale * (ya - pos[3 * b + 1]);
                gz += scale * (za - pos[3 * b + 2]);
            }
            shellG[3 * i] = gx;
            shellG[3 * i + 1] = gy;
            shellG[3 * i + 2] = gz;
        });
        for (int i = 0; i < ws.nshells; ++i) {
            const int a = ws.shells[i].atomIdx;
            gradient[3 * a]     += shellG[3 * i];
            gradient[3 * a + 1] += shellG[3 * i + 1];
            gradient[3 * a + 2] += shellG[3 * i + 2];
        }
        return;
    }
    for (int i = 0; i < ws.nshells; ++i) {
        const int a = ws.shells[i].atomIdx;
        for (int j = 0; j < i; ++j) {
            const int b = ws.shells[j].atomIdx;
            if (a == b) continue;
            const double g = ws.gamma[i*ws.nshells+j];
            // (d gamma / dr) / r = -gamma^3 for Ohno-Klopman.
            const double scale = -ws.shellCharges[i]*ws.shellCharges[j]*g*g*g;
            addPairGradient(ws.pos_bohr.data(), a, b, scale, gradient);
        }
    }
}

// ============================================================================
// MARK: - Analytical Nuclear Gradient (Electronic: Pulay + Hellmann-Feynman)
// ============================================================================

/// For a stationary density, the overlap coefficient is
/// P_ij * (H0_ij / S_ij + (V_i + V_j)/2) - W_ij. The charge-shift
/// contribution comes from the explicit S in the Mulliken populations.
/// The CN dependence of both diagonal levels and interatomic couplings
/// is reduced to one dE/dCN per atom before propagation to neighbors.
static void computeElectronicGradient(const SCCWorkspace &ws, double *gradient) {
    const int n = ws.nbasis;
    const auto pos = ws.pos_bohr.data();
    const auto &shells = ws.shells;
    std::vector<double> dEdCN(ws.natom, 0.0);
    struct Row {
        double g[3] = {};
        double level = 0;
    };
    // Each shell row owns a private accumulation. A deterministic final
    // reduction avoids atomics even if several shells share an atom.
    std::vector<std::vector<Row>> rows(shells.size());
    druse::parallel_for(size_t(0), shells.size(), [&](size_t i) {
        const auto &a = shells[i];
        auto &row = rows[i];
        row.resize(shells.size()-i);
        const auto &pa = gfn2Params[ws.Z[a.atomIdx]];
        const double levelA = ws.H0[a.basisStart*(n+1)];
        for (int k = 0; k < a.basisCount; ++k) row[0].level += ws.P[(a.basisStart+k)*(n+1)];
        for (size_t j = i+1; j < shells.size(); ++j) {
            const auto &b = shells[j];
            if (a.atomIdx == b.atomIdx) continue;
            const auto &pb = gfn2Params[ws.Z[b.atomIdx]];
            const double levelB = ws.H0[b.basisStart*(n+1)];
            const double r = std::sqrt(pairDistanceSquared(pos, a.atomIdx, b.atomIdx));
            const auto coupling = shellCoupling(a, b, pa, pb, r, levelA+levelB);
            const double v = 0.5*(ws.shellPotential[i] + ws.shellPotential[j]);
            auto &pair = row[j-i];
            double dEdH = 0;
            overlapBlock<true>(a, b, pos, [&](int mu, int nu, const double *dS) {
                const int ix = mu*n+nu;
                const double p = 2*ws.P[ix];
                dEdH += p*ws.S[ix];
                const double k = (p*(coupling.value + v) - 2*ws.W[ix]) * ws.normFactor[mu]*ws.normFactor[nu];
                for (int d = 0; d < 3; ++d) pair.g[d] += k*dS[d];
            });
            pair.level = dEdH*coupling.dLevel;
            row[0].level += pair.level;
            for (int d = 0; d < 3; ++d) {
                pair.g[d] += dEdH*coupling.radial*(pos[3*a.atomIdx+d]-pos[3*b.atomIdx+d]);
                row[0].g[d] += pair.g[d];
            }
        }
    });

    for (size_t i = 0; i < shells.size(); ++i) {
        for (size_t j = i; j < shells.size(); ++j) {
            const auto &b = shells[j];
            const auto &pair = rows[i][j-i];
            const auto &pb = gfn2Params[ws.Z[b.atomIdx]];
            dEdCN[b.atomIdx] -= pair.level*pb.kcn[b.shellIdx]*EV_TO_HARTREE;
            for (int d = 0; d < 3; ++d) gradient[3*b.atomIdx+d] += i == j ? pair.g[d] : -pair.g[d];
        }
    }
    if (ws.natom >= 64) {
        std::vector<double> cnG(3 * ws.natom, 0.0);
        druse::parallel_for(0, ws.natom, [&](int i) {
            const double ri = getCovRad(ws.Z[i]);
            const double dEi = dEdCN[i];
            const double xi = pos[3 * i], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
            double gx = 0.0, gy = 0.0, gz = 0.0;
            for (int j = 0; j < ws.natom; ++j) {
                if (j == i) continue;
                const double dx = xi - pos[3 * j];
                const double dy = yi - pos[3 * j + 1];
                const double dz = zi - pos[3 * j + 2];
                const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (r < 1e-6) continue;
                const double dCN = xtb::coordination(r, ri + getCovRad(ws.Z[j])).derivative;
                const double scale = (dEi + dEdCN[j]) * dCN / r;
                gx += scale * dx;
                gy += scale * dy;
                gz += scale * dz;
            }
            cnG[3 * i] = gx;
            cnG[3 * i + 1] = gy;
            cnG[3 * i + 2] = gz;
        });
        for (int k = 0; k < 3 * ws.natom; ++k) gradient[k] += cnG[k];
    } else {
        for (int i = 0; i < ws.natom; ++i) {
            for (int j = 0; j < i; ++j) {
                const double r = std::sqrt(pairDistanceSquared(pos, i, j));
                if (r < 1e-6) continue;
                const double radii = getCovRad(ws.Z[i]) + getCovRad(ws.Z[j]);
                const double dCN = xtb::coordination(r, radii).derivative;
                addPairGradient(pos, i, j, (dEdCN[i] + dEdCN[j])*dCN/r, gradient);
            }
        }
    }
}

// ============================================================================
// MARK: - Full Gradient Assembly
// ============================================================================

/// Compute total GFN2-xTB gradient: repulsion + electronic + Coulomb + D4 + solvation.
/// All gradient contributions accumulated in Hartree/Bohr.
static void computeTotalGradient(const SCCWorkspace &ws,
                                  DruseXTBSolvationConfig solv,
                                  std::vector<double> &totalGrad,
                                  double &Edisp, double &Esolv) {
    int natom = ws.natom;
    totalGrad.assign(3 * natom, 0.0);

    // 1. Repulsion gradient (analytical)
    computeRepulsion(ws.pos_bohr.data(), ws.Z.data(), natom, totalGrad.data());

    // 2. Coulomb gradient (analytical)
    computeCoulombGradient(ws, totalGrad.data());

    // 3. Electronic gradient (analytic overlap, charge shift and H0)
    computeElectronicGradient(ws, totalGrad.data());

    // 4. D4 dispersion (analytical gradient)
    std::vector<double> dispGrad(3 * natom, 0.0);
    Edisp = computeD4Dispersion(ws.pos_bohr.data(), ws.Z.data(), natom,
                                 ws.cn, dispGrad.data());
    for (int i = 0; i < 3 * natom; i++) totalGrad[i] += dispGrad[i];

    // 5. Solvation gradient (fixed charges)
    Esolv = computeSolvation(ws.pos_bohr.data(), ws.Z.data(), natom,
                              ws.atomCharges, solv, totalGrad.data());
}

// ============================================================================
// MARK: - L-BFGS Geometry Optimizer
// ============================================================================

static constexpr int LBFGS_MEMORY = 20;

struct LBFGSState {
    int n;                      // number of variables (3*natom for unfrozen)
    int memory;
    int iter;
    std::vector<double> s_hist; // displacement history: memory × n
    std::vector<double> y_hist; // gradient diff history: memory × n
    std::vector<double> rho;    // 1/(s·y) history
    std::vector<double> alpha;  // workspace

    void init(int nvars) {
        n = nvars;
        memory = LBFGS_MEMORY;
        iter = 0;
        s_hist.resize(memory * n, 0.0);
        y_hist.resize(memory * n, 0.0);
        rho.resize(memory, 0.0);
        alpha.resize(memory, 0.0);
    }

    /// L-BFGS two-loop recursion: compute search direction from gradient.
    /// Returns the search direction (negated, i.e., -H*g).
    void computeDirection(const double *grad, const double *prev_grad,
                          const double *displacement,
                          std::vector<double> &direction) {
        direction.resize(n);

        if (iter > 0) {
            // Store latest s and y
            int idx = (iter - 1) % memory;
            double sy = 0.0;
            for (int i = 0; i < n; i++) {
                s_hist[idx * n + i] = displacement[i];
                y_hist[idx * n + i] = grad[i] - prev_grad[i];
                sy += s_hist[idx * n + i] * y_hist[idx * n + i];
            }
            rho[idx] = (sy > 1e-16) ? 1.0 / sy : 0.0;
        }

        // Two-loop recursion (Nocedal & Wright, Algorithm 7.4)
        std::copy(grad, grad + n, direction.data());

        int bound = std::min(iter, memory);

        // First loop: backward (BLAS Accelerate)
        for (int m = iter - 1; m >= std::max(0, iter - bound); m--) {
            int idx = m % memory;
            double dot = cblas_ddot(n, &s_hist[idx * n], 1, direction.data(), 1);
            alpha[idx] = rho[idx] * dot;
            cblas_daxpy(n, -alpha[idx], &y_hist[idx * n], 1, direction.data(), 1);
        }

        // Initial Hessian approximation (diagonal: gamma * I)
        double gamma = 1.0;
        if (iter > 0) {
            int idx = (iter - 1) % memory;
            double yy = cblas_ddot(n, &y_hist[idx * n], 1, &y_hist[idx * n], 1);
            double sy2 = cblas_ddot(n, &s_hist[idx * n], 1, &y_hist[idx * n], 1);
            if (yy > 1e-16 && sy2 > 1e-16) gamma = sy2 / yy;
        }
        cblas_dscal(n, gamma, direction.data(), 1);

        // Second loop: forward (BLAS Accelerate)
        for (int m = std::max(0, iter - bound); m < iter; m++) {
            int idx = m % memory;
            double dot = cblas_ddot(n, &y_hist[idx * n], 1, direction.data(), 1);
            double beta = rho[idx] * dot;
            cblas_daxpy(n, alpha[idx] - beta, &s_hist[idx * n], 1, direction.data(), 1);
        }

        // Negate: direction = -H * g
        cblas_dscal(n, -1.0, direction.data(), 1);

        // A non-descent or numerically unstable history must not be used.
        double slope = cblas_ddot(n, grad, 1, direction.data(), 1);
        if (!std::isfinite(slope) || slope >= 0) {
            iter = 0;
            for (int i = 0; i < n; ++i) direction[i] = -grad[i];
        }
        iter++;
    }
};

// ============================================================================
// MARK: - C API: Full Energy (extern "C")
// ============================================================================

static DruseXTBEnergyResult* computeEnergyImpl(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    int32_t maxIterations,
    DruseXTBSolvationConfig solvation)
{
    auto *result = new DruseXTBEnergyResult();
    std::memset(result, 0, sizeof(DruseXTBEnergyResult));
    result->atomCount = atomCount;

    SCCWorkspace ws;
    if (!runSCC(positions, atomicNumbers, atomCount, totalCharge, maxIterations, ws, false)) {
        result->success = false;
        std::snprintf(result->errorMessage, 512, "SCC calculation failed");
        return result;
    }

    // D4 dispersion
    double Edisp = computeD4Dispersion(ws.pos_bohr.data(), ws.Z.data(), atomCount, ws.cn);

    // Solvation
    double Esolv = computeSolvation(ws.pos_bohr.data(), ws.Z.data(), atomCount,
                                     ws.atomCharges, solvation);

    result->electronicEnergy = (float)ws.Eelec;
    result->repulsionEnergy = (float)ws.Erep;
    result->dispersionEnergy = (float)Edisp;
    result->solvationEnergy = (float)Esolv;
    result->totalEnergy = (float)(ws.Eelec + ws.Erep + Edisp + Esolv);
    if (!std::isfinite(result->totalEnergy)) {
        std::snprintf(result->errorMessage, 512, "Non-finite xTB energy");
        return result;
    }

    result->charges = new float[atomCount];
    for (int i = 0; i < atomCount; i++)
        result->charges[i] = -(float)ws.atomCharges[i];

    result->scfIterations = ws.scfIterations;
    result->converged = ws.converged;
    result->success = true;

    return result;
}

// ============================================================================
// MARK: - C API: Charges
// ============================================================================

// The charge-only API is a projection of the same gas-phase SCC result.
// Transfer ownership of the charge array to the caller's result.
static DruseXTBChargeResult* computeChargesImpl(
    const float *positions, const int32_t *atomicNumbers, int32_t atomCount,
    int32_t totalCharge, int32_t maxIterations) {
    auto *energy = computeEnergyImpl(positions, atomicNumbers, atomCount, totalCharge,
                                     maxIterations, druse_xtb_solvent_none());
    auto *result = new DruseXTBChargeResult{};
    result->atomCount = atomCount;
    result->success = energy->success;
    result->converged = energy->converged;
    result->scfIterations = energy->scfIterations;
    result->repulsionEnergy = energy->repulsionEnergy;
    result->electronicEnergy = energy->electronicEnergy;
    result->totalEnergy = energy->totalEnergy;
    result->charges = energy->charges;
    if (!energy->success) std::snprintf(result->errorMessage, 512, "%s", energy->errorMessage);
    else if (!energy->converged)
        std::snprintf(result->errorMessage, 512, "SCC did not converge within %d iterations", maxIterations);
    delete energy;
    return result;
}

extern "C" {

DruseXTBChargeResult* druse_xtb_compute_charges(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    int32_t maxIterations)
{
    if (!xtbInputsValid(positions, atomicNumbers, atomCount))
        return xtbErrorResult<DruseXTBChargeResult>(atomCount, "Invalid xTB atom count, element or coordinates");
    try {
        return computeChargesImpl(positions, atomicNumbers, atomCount, totalCharge, maxIterations);
    } catch (const std::exception &e) {
        return xtbErrorResult<DruseXTBChargeResult>(atomCount, e.what());
    } catch (...) {
        return xtbErrorResult<DruseXTBChargeResult>(atomCount, "Unknown error in xTB charge calculation");
    }
}

void druse_xtb_free_result(DruseXTBChargeResult *result) {
    if (result) {
        delete[] result->charges;
        delete result;
    }
}

bool druse_xtb_available(void) {
    return true;
}

} // extern "C"

// MARK: - C API: Gradient

static DruseXTBGradientResult* computeGradientImpl(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    int32_t maxIterations,
    DruseXTBSolvationConfig solvation)
{
    auto *result = new DruseXTBGradientResult();
    std::memset(result, 0, sizeof(DruseXTBGradientResult));
    result->atomCount = atomCount;

    SCCWorkspace ws;
    if (!runSCC(positions, atomicNumbers, atomCount, totalCharge, maxIterations, ws)) {
        result->success = false;
        std::snprintf(result->errorMessage, 512, "SCC calculation failed");
        return result;
    }

    double Edisp = 0.0, Esolv = 0.0;
    std::vector<double> totalGrad;
    computeTotalGradient(ws, solvation, totalGrad, Edisp, Esolv);

    result->electronicEnergy = (float)ws.Eelec;
    result->repulsionEnergy = (float)ws.Erep;
    result->dispersionEnergy = (float)Edisp;
    result->solvationEnergy = (float)Esolv;
    result->totalEnergy = (float)(ws.Eelec + ws.Erep + Edisp + Esolv);
    if (!std::isfinite(result->totalEnergy)) {
        std::snprintf(result->errorMessage, 512, "Non-finite xTB energy");
        return result;
    }

    for (double value : totalGrad) {
        if (!std::isfinite(float(value))) {
            std::snprintf(result->errorMessage, 512, "Non-finite xTB gradient");
            return result;
        }
    }
    result->gradient = new float[3 * atomCount];
    double gnorm2 = 0.0;
    for (int i = 0; i < 3 * atomCount; i++) {
        result->gradient[i] = (float)totalGrad[i];
        gnorm2 += totalGrad[i] * totalGrad[i];
    }
    result->gradientNorm = (float)std::sqrt(gnorm2 / atomCount);

    result->charges = new float[atomCount];
    for (int i = 0; i < atomCount; i++)
        result->charges[i] = -(float)ws.atomCharges[i];

    result->scfIterations = ws.scfIterations;
    result->converged = ws.converged;
    result->success = true;

    return result;
}

// ============================================================================
// MARK: - C API: Geometry Optimization (L-BFGS)
// ============================================================================

static DruseXTBOptResult* optimizeGeometryImpl(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    DruseXTBSolvationConfig solvation,
    DruseXTBOptLevel optLevel,
    int32_t maxSteps,
    const bool *freezeMask,
    const float *referencePositions,
    float restraintStrength)
{
    auto *result = new DruseXTBOptResult();
    std::memset(result, 0, sizeof(DruseXTBOptResult));
    result->atomCount = atomCount;

    // Convergence thresholds based on opt level
    double ethr, gthr;
    int defaultMaxSteps;
    switch (optLevel) {
        case DRUSE_XTB_OPT_CRUDE:
            ethr = 5e-4; gthr = 1e-2; defaultMaxSteps = atomCount; break;
        case DRUSE_XTB_OPT_NORMAL:
            ethr = 5e-6; gthr = 1e-3; defaultMaxSteps = 3 * atomCount; break;
        case DRUSE_XTB_OPT_TIGHT:
            ethr = 1e-6; gthr = 8e-4; defaultMaxSteps = 5 * atomCount; break;
        case DRUSE_XTB_OPT_EXTREME:
            ethr = 5e-8; gthr = 5e-5; defaultMaxSteps = 20 * atomCount; break;
        default:
            ethr = 5e-6; gthr = 1e-3; defaultMaxSteps = 3 * atomCount; break;
    }
    int nSteps = (maxSteps > 0) ? maxSteps : std::min(defaultMaxSteps, 500);

    // Working copy of positions (Angstrom)
    std::vector<float> pos(positions, positions + 3 * atomCount);

    // Determine which atoms are free to move
    std::vector<bool> frozen(atomCount, false);
    if (freezeMask) {
        for (int i = 0; i < atomCount; i++) frozen[i] = freezeMask[i];
    }

    // Map free coordinates
    int nfree = 0;
    std::vector<int> freeMap; // indices into pos[] for free coordinates
    for (int i = 0; i < atomCount; i++) {
        if (!frozen[i]) {
            freeMap.push_back(3*i);
            freeMap.push_back(3*i+1);
            freeMap.push_back(3*i+2);
            nfree += 3;
        }
    }
    if (nfree == 0) {
        result->success = false;
        std::snprintf(result->errorMessage, 512, "All atoms frozen");
        return result;
    }

    // Keep an accepted step until a trial has converged electronically
    // and decreased the restrained objective. Rejected trials neither
    // contaminate L-BFGS history nor replace the returned geometry.
    LBFGSState lbfgs;
    lbfgs.init(nfree);
    std::vector<double> prevGrad(nfree), displacement(nfree), direction;
    std::vector<double> shellGuess, totalGrad, freeGrad(nfree);
    std::vector<float> accepted(pos);
    std::vector<double> acceptedCharges;
    double prevEnergy = INFINITY;
    double stepScale = 1.0;
    int retries = 0;
    const bool restrained = referencePositions && restraintStrength > 0;
    int step = 0;
    while (true) {
        SCCWorkspace ws;
        const bool solved = runSCC(pos.data(), atomicNumbers, atomCount, totalCharge, 50, ws,
                                   true, &shellGuess) && ws.converged;
        double dispersion = 0, solvent = 0, energy = INFINITY, norm = INFINITY;
        if (solved) {
            computeTotalGradient(ws, solvation, totalGrad, dispersion, solvent);
            energy = ws.Eelec + ws.Erep + dispersion + solvent;
            double sum = 0;
            for (int k = 0; k < nfree; ++k) {
                const int idx = freeMap[k];
                double g = totalGrad[idx]*ANG_TO_BOHR;
                if (restrained) {
                    const double dr = double(pos[idx])-referencePositions[idx];
                    energy += 0.5*restraintStrength*dr*dr;
                    g += restraintStrength*dr;
                }
                freeGrad[k] = g;
                sum += g*g;
            }
            norm = std::sqrt(sum / (nfree/3))*BOHR_TO_ANG;
        }
        if (!solved || !std::isfinite(float(energy)) || !std::isfinite(float(norm)) || energy > prevEnergy) {
            if (acceptedCharges.empty()) {
                std::snprintf(result->errorMessage, 512, "No converged finite SCC result at the initial geometry");
                return result;
            }
            if (++retries > 8) {
                std::snprintf(result->errorMessage, 512, "No decreasing optimization step");
                break;
            }
            stepScale *= 0.5;
        } else {
            const double change = step ? energy-prevEnergy : 0;
            result->optimizationSteps = step;
            result->finalGradientNorm = float(norm);
            result->energyChange = float(change);
            result->totalEnergy = float(energy);
            result->electronicEnergy = float(ws.Eelec);
            result->repulsionEnergy = float(ws.Erep);
            result->dispersionEnergy = float(dispersion);
            result->solvationEnergy = float(solvent);
            accepted = pos;
            acceptedCharges = std::move(ws.atomCharges);
            shellGuess = std::move(ws.shellCharges);
            if (std::abs(change) < ethr && norm < gthr) {
                result->converged = true;
                break;
            }
            if (step == nSteps) {
                std::snprintf(result->errorMessage, 512, "Optimization did not converge within %d steps", nSteps);
                break;
            }
            lbfgs.computeDirection(freeGrad.data(), prevGrad.data(), displacement.data(), direction);
            prevGrad = freeGrad;
            prevEnergy = energy;
            // Trust radius is a distance per atom in Angstrom.
            double maximum = 0;
            for (int k = 0; k < nfree; k += 3)
                maximum = std::max(maximum, std::hypot(direction[k], direction[k+1], direction[k+2]));
            stepScale = maximum > 0.5 ? 0.5/maximum : 1.0;
            retries = 0;
            ++step;
        }
        for (int k = 0; k < nfree; ++k) {
            const int idx = freeMap[k];
            pos[idx] = float(accepted[idx] + stepScale*direction[k]);
            displacement[k] = double(pos[idx])-accepted[idx];
        }
    }
    result->charges = new float[atomCount];
    for (int i = 0; i < atomCount; ++i) result->charges[i] = -float(acceptedCharges[i]);
    result->optimizedPositions = new float[3*atomCount];
    std::copy(accepted.begin(), accepted.end(), result->optimizedPositions);
    result->success = true;
    return result;
}

extern "C" {

DruseXTBEnergyResult* druse_xtb_compute_energy(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    int32_t maxIterations,
    DruseXTBSolvationConfig solvation)
{
    if (!xtbInputsValid(positions, atomicNumbers, atomCount))
        return xtbErrorResult<DruseXTBEnergyResult>(atomCount, "Invalid xTB atom count, element or coordinates");
    if (!solventValid(solvation))
        return xtbErrorResult<DruseXTBEnergyResult>(atomCount, "Invalid solvation parameters");
    try {
        return computeEnergyImpl(positions, atomicNumbers, atomCount, totalCharge,
                                 maxIterations, solvation);
    } catch (const std::exception &e) {
        return xtbErrorResult<DruseXTBEnergyResult>(atomCount, e.what());
    } catch (...) {
        return xtbErrorResult<DruseXTBEnergyResult>(atomCount, "Unknown error in xTB energy calculation");
    }
}

void druse_xtb_free_energy_result(DruseXTBEnergyResult *result) {
    if (result) {
        delete[] result->charges;
        delete result;
    }
}

float druse_xtb_compute_d4_dispersion(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount)
{
    if (!xtbInputsValid(positions, atomicNumbers, atomCount))
        return NAN;
    try {
        std::vector<double> pos_bohr(static_cast<size_t>(atomCount) * 3);
        std::vector<int> Z(static_cast<size_t>(atomCount));
        for (int i = 0; i < atomCount; i++) {
            pos_bohr[3 * i + 0] = static_cast<double>(positions[3 * i + 0]) * ANG_TO_BOHR;
            pos_bohr[3 * i + 1] = static_cast<double>(positions[3 * i + 1]) * ANG_TO_BOHR;
            pos_bohr[3 * i + 2] = static_cast<double>(positions[3 * i + 2]) * ANG_TO_BOHR;
            Z[i] = static_cast<int>(atomicNumbers[i]);
        }
        std::vector<double> cn;
        computeCN(pos_bohr.data(), Z.data(), atomCount, cn);
        double Edisp = computeD4Dispersion(pos_bohr.data(), Z.data(), atomCount, cn, nullptr);
        return static_cast<float>(Edisp);
    } catch (...) {
        return NAN;
    }
}

DruseXTBGradientResult* druse_xtb_compute_gradient(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    int32_t maxIterations,
    DruseXTBSolvationConfig solvation)
{
    if (!xtbInputsValid(positions, atomicNumbers, atomCount))
        return xtbErrorResult<DruseXTBGradientResult>(atomCount, "Invalid xTB atom count, element or coordinates");
    if (!solventValid(solvation))
        return xtbErrorResult<DruseXTBGradientResult>(atomCount, "Invalid solvation parameters");
    try {
        return computeGradientImpl(positions, atomicNumbers, atomCount, totalCharge,
                                   maxIterations, solvation);
    } catch (const std::exception &e) {
        return xtbErrorResult<DruseXTBGradientResult>(atomCount, e.what());
    } catch (...) {
        return xtbErrorResult<DruseXTBGradientResult>(atomCount, "Unknown error in xTB gradient calculation");
    }
}

void druse_xtb_free_gradient_result(DruseXTBGradientResult *result) {
    if (result) {
        delete[] result->gradient;
        delete[] result->charges;
        delete result;
    }
}

DruseXTBOptResult* druse_xtb_optimize_geometry(
    const float *positions,
    const int32_t *atomicNumbers,
    int32_t atomCount,
    int32_t totalCharge,
    DruseXTBSolvationConfig solvation,
    DruseXTBOptLevel optLevel,
    int32_t maxSteps,
    const bool *freezeMask,
    const float *referencePositions,
    float restraintStrength)
{
    if (!xtbInputsValid(positions, atomicNumbers, atomCount))
        return xtbErrorResult<DruseXTBOptResult>(atomCount, "Invalid xTB atom count, element or coordinates");
    if (!solventValid(solvation))
        return xtbErrorResult<DruseXTBOptResult>(atomCount, "Invalid solvation parameters");
    if (maxSteps < 0 || !std::isfinite(restraintStrength) || restraintStrength < 0 ||
        (referencePositions && !xtbInputsValid(referencePositions, atomicNumbers, atomCount)))
        return xtbErrorResult<DruseXTBOptResult>(atomCount, "Invalid optimization parameters");
    try {
        return optimizeGeometryImpl(positions, atomicNumbers, atomCount, totalCharge,
                                    solvation, optLevel, maxSteps, freezeMask,
                                    referencePositions, restraintStrength);
    } catch (const std::exception &e) {
        return xtbErrorResult<DruseXTBOptResult>(atomCount, e.what());
    } catch (...) {
        return xtbErrorResult<DruseXTBOptResult>(atomCount, "Unknown error in xTB geometry optimization");
    }
}

void druse_xtb_free_opt_result(DruseXTBOptResult *result) {
    if (result) {
        delete[] result->optimizedPositions;
        delete[] result->charges;
        delete result;
    }
}

} // extern "C"
