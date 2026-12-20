/* Physicochemical graph-theoretic descriptors exploiting previously unused
 * physical frameworks directly from the 2D molecular graph:
 *
 * 1. Heteroatom Huckel Molecular Orbital (HMO) pi-electron quantum theory
 *    (HOMO, LUMO, gap, pi binding energy, delocalization energy, Mulliken
 *     chemical potential, Parr global pi-electrophilicity)
 * 2. Sanderson electronegativity equalization & Mortier-Ghosh-Shankar EEM
 *    global electrostatics via Ohno-Klopman damped Coulomb matrix
 *    (SandersonMeanEN, EEM_MolecularPotential, EEM_MolecularCapacitance,
 *     EEM_ElectrostaticEnergy, EEM_MaxPosCharge, EEM_MinNegCharge,
 *     EEM_TopoDipoleMoment)
 * 3. Pauling bond-order metric geometry, bond ionicity & BDE thermochemistry
 *    (PaulingBondIonicityMean/Max, GraphCovalentDiameter, GraphCovalentSpanRatio,
 *     EstimatedEnthalpyAtomization, WeakestBondEnergy)
 * 4. London dispersion (C6) & Clausius-Mossotti dielectric polarizability density
 *    (LondonDispersionRootC6, IntramolecularDispersionEnergy,
 *     EffectivePolarizabilityDensity)
 * 5. Elastic-network mass-weighted Badger-stiffness vibrational normal modes
 *    & bond-order-weighted effective resistance diameter
 *    (VibrationalZeroPointProxy, VibrationalEntropyProxy, SoftestCollectiveMode,
 *     StiffestBondMode, WeightedResistanceDiameter)
 *
 * All descriptors are computed directly from the molecular graph (zero calls to
 * other descriptors) and are strictly invariant to atom ordering, Kekule form,
 * and explicit hydrogens. */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "pi_response.h"
#include "fast_linalg.h"
#include "properties.h"
#include "cchem/utils/descriptors.h"

#define PHYSCHEM_GRAPH_COLUMNS(X) \
    X(HuckelHOMO, DOUBLE, "Heteroatom Huckel MO HOMO energy coefficient (in beta_0 units)") \
    X(HuckelLUMO, DOUBLE, "Heteroatom Huckel MO LUMO energy coefficient (in beta_0 units)") \
    X(HuckelHOMOLUMOGap, DOUBLE, "Heteroatom Huckel HOMO-LUMO excitation gap (|beta_0| units)") \
    X(HuckelPiEnergy, DOUBLE, "Total heteroatom Huckel pi-electron binding energy (|beta_0|)") \
    X(HuckelDelocalizationEnergy, DOUBLE, "Huckel pi-resonance delocalization energy (|beta_0|)") \
    X(HuckelChemicalPotential, DOUBLE, "Mulliken pi-electron chemical potential -0.5*(HOMO+LUMO)") \
    X(HuckelElectrophilicity, DOUBLE, "Parr global pi-electrophilicity index mu^2 / (2*eta)") \
    X(SandersonMeanEN, DOUBLE, "Sanderson geometric mean equalized molecular electronegativity") \
    X(EEM_MolecularPotential, DOUBLE, "Global EEM equalized molecular chemical potential (eV)") \
    X(EEM_MolecularCapacitance, DOUBLE, "Global EEM molecular charge capacitance dQ/dchi (e^2/eV)") \
    X(EEM_ElectrostaticEnergy, DOUBLE, "EEM intramolecular electrostatic stabilization energy (eV)") \
    X(EEM_MaxPosCharge, DOUBLE, "Maximum EEM partial atomic charge on heavy atoms (e)") \
    X(EEM_MinNegCharge, DOUBLE, "Minimum EEM partial atomic charge on heavy atoms (e)") \
    X(EEM_TopoDipoleMoment, DOUBLE, "EEM covalent-metric topological dipole moment (Debye)") \
    X(PaulingBondIonicityMean, DOUBLE, "Mean Pauling fractional bond ionic character across all bonds") \
    X(PaulingBondIonicityMax, DOUBLE, "Maximum Pauling fractional bond ionic character") \
    X(GraphCovalentDiameter, DOUBLE, "Longest shortest-path covalent-metric distance (Angstrom)") \
    X(GraphCovalentSpanRatio, DOUBLE, "Ratio of covalent diameter to total heavy-bond length") \
    X(EstimatedEnthalpyAtomization, DOUBLE, "Sum of standard covalent bond dissociation energies (kcal/mol)") \
    X(WeakestBondEnergy, DOUBLE, "Minimum covalent bond dissociation energy in molecule (kcal/mol)") \
    X(LondonDispersionRootC6, DOUBLE, "Square root of molecular London C6 dispersion sum (eV^0.5 A^3)") \
    X(IntramolecularDispersionEnergy, DOUBLE, "Intramolecular London C6/R^6 self-attraction (hops >= 3, eV)") \
    X(EffectivePolarizabilityDensity, DOUBLE, "Clausius-Mossotti total polarizability / vdW volume ratio") \
    X(VibrationalZeroPointProxy, DOUBLE, "Mass-weighted Badger-Laplacian zero-point vibrational proxy") \
    X(VibrationalEntropyProxy, DOUBLE, "Mass-weighted Badger-Laplacian soft-mode vibrational entropy") \
    X(SoftestCollectiveMode, DOUBLE, "Lowest nonzero mass-weighted Badger normal-mode frequency") \
    X(StiffestBondMode, DOUBLE, "Highest mass-weighted Badger normal-mode frequency") \
    X(WeightedResistanceDiameter, DOUBLE, "Max effective resistance across bond-order-weighted graph")

enum {
#define ENUM_ENTRY(col, type, text) PG_##col,
    PHYSCHEM_GRAPH_COLUMNS(ENUM_ENTRY)
#undef ENUM_ENTRY
    NUM_PHYSCHEM_GRAPH_DESCRIPTORS
};

#define EV_ANGSTROM 14.39964547842567
#define E_ANGSTROM_TO_DEBYE 4.80320425
#define MAX_EEM_COMPONENT 256
#define MAX_RESIST_COMPONENT 256

typedef struct {
    descriptor_value_t values[NUM_PHYSCHEM_GRAPH_DESCRIPTORS];
    int heavy_count;
    bool eem_done;
    bool missing_bond_radius;
    bool huckel_done;
    bool vib_done;
    bool resist_done;
} physchem_cache_t;

/* ============================================================================
 * Atomic & Bond Physical Helpers
 * ============================================================================ */

static double safe_en(element_t e) {
    double x = get_elem_props(e)->en;
    return (isfinite(x) && x > 0.0) ? x : 2.55;
}

static double safe_polz(element_t e) {
    double a = get_elem_props(e)->polz;
    return (isfinite(a) && a > 0.0) ? a : 1.67;
}

static double safe_ie(element_t e) {
    double ie = get_elem_props(e)->ie;
    return (isfinite(ie) && ie > 0.5) ? ie : 11.2603;
}

static double safe_ea(element_t e) {
    double ea = get_elem_props(e)->ea;
    return (isfinite(ea) && ea > 0.0) ? ea : 0.0;
}

/* Kekule-invariant bond order */
static double bond_order_exact(const bond_t* b) {
    if (b->aromatic || b->type == BOND_AROMATIC) return 1.5;
    if (b->type == BOND_DOUBLE) return 2.0;
    if (b->type == BOND_TRIPLE) return 3.0;
    return 1.0;
}

/* Pauling bond-order-corrected covalent bond length in Angstrom */
static double covalent_bond_length(element_t e1, element_t e2, double bo) {
    double d = get_elem_props(e1)->rcov + get_elem_props(e2)->rcov - 0.13 * log(bo > 0.5 ? bo : 1.0);
    return d > 0.5 ? d : 0.5;
}

/* Pauling fractional ionic character: 1 - exp(-0.25 * (dEN)^2) */
static double pauling_ionicity(element_t e1, element_t e2) {
    double d = get_elem_props(e1)->en - get_elem_props(e2)->en;
    return -expm1(-0.25 * d * d);
}

/* London dispersion coefficient C6(e1, e2) in eV * A^6 */
static double london_c6(element_t e1, element_t e2) {
    double i1 = safe_ie(e1), i2 = safe_ie(e2);
    double a1 = safe_polz(e1), a2 = safe_polz(e2);
    return 1.5 * ((i1 * i2) / (i1 + i2)) * a1 * a2;
}

/* Standard covalent bond dissociation energy (BDE, kcal/mol, CRC Handbook / Luo) */
static double bond_bde_kcal(element_t e1, element_t e2, double bo) {
    if (e1 > e2) { element_t t = e1; e1 = e2; e2 = t; }
    bool arom = fabs(bo - 1.5) < 0.1;
    bool dbl = bo >= 1.8 && bo < 2.5;
    bool trp = bo >= 2.5;

    if (e1 == ELEM_H) {
        switch (e2) {
            case ELEM_H:  return 104.2;
            case ELEM_B:  return 93.0;
            case ELEM_C:  return 99.0;
            case ELEM_N:  return 93.0;
            case ELEM_O:  return 111.0;
            case ELEM_F:  return 136.0;
            case ELEM_Si: return 76.0;
            case ELEM_P:  return 77.0;
            case ELEM_S:  return 83.0;
            case ELEM_Cl: return 103.0;
            case ELEM_Br: return 87.5;
            case ELEM_I:  return 71.3;
            default:      return 85.0;
        }
    }
    if (e1 == ELEM_C && e2 == ELEM_C) {
        if (trp) return 200.0;
        if (dbl) return 146.0;
        if (arom) return 115.0;
        return 83.0;
    }
    if (e1 == ELEM_C && e2 == ELEM_N) {
        if (trp) return 213.0;
        if (dbl) return 147.0;
        if (arom) return 105.0;
        return 73.0;
    }
    if (e1 == ELEM_C && e2 == ELEM_O) {
        if (trp) return 257.0;
        if (dbl) return 179.0;
        if (arom) return 100.0;
        return 85.5;
    }
    if (e1 == ELEM_C && e2 == ELEM_S) {
        if (dbl) return 138.0;
        if (arom) return 88.0;
        return 65.0;
    }
    if (e1 == ELEM_C && e2 == ELEM_F)  return 116.0;
    if (e1 == ELEM_C && e2 == ELEM_Cl) return 81.0;
    if (e1 == ELEM_C && e2 == ELEM_Br) return 68.0;
    if (e1 == ELEM_C && e2 == ELEM_I)  return 56.0;
    if (e1 == ELEM_C && e2 == ELEM_P)  return 63.0;
    if (e1 == ELEM_C && e2 == ELEM_Si) return 76.0;
    if (e1 == ELEM_B && e2 == ELEM_C)  return 89.0;
    if (e1 == ELEM_N && e2 == ELEM_N) {
        if (trp) return 226.0;
        if (dbl) return 100.0;
        if (arom) return 82.0;
        return 58.0;
    }
    if (e1 == ELEM_N && e2 == ELEM_O) {
        if (dbl) return 145.0;
        if (arom) return 80.0;
        return 48.0;
    }
    if (e1 == ELEM_O && e2 == ELEM_O)  return dbl ? 119.0 : 35.0;
    if (e1 == ELEM_S && e2 == ELEM_S)  return dbl ? 102.0 : 54.0;
    if (e1 == ELEM_O && e2 == ELEM_S)  return dbl ? 125.0 : 75.0;
    if (e1 == ELEM_O && e2 == ELEM_P)  return dbl ? 130.0 : 86.0;
    if (e1 == ELEM_O && e2 == ELEM_Si) return 108.0;
    if (e1 == ELEM_B && e2 == ELEM_O)  return 125.0;
    if (e1 == ELEM_N && e2 == ELEM_S)  return 68.0;

    /* Pauling electronegativity-enhanced fallback for general pairs */
    double d_en = safe_en(e1) - safe_en(e2);
    double base = 60.0 * (bo > 1.0 ? (1.0 + 0.55 * (bo - 1.0)) : 1.0);
    return base + 23.0 * d_en * d_en;
}

/* ============================================================================
 * Stage 1: Fast O(N + M) Core (Sanderson, Ionicity, BDE, London C6, Polariz.)
 * ============================================================================ */

static void compute_core(const molecule_t* mol, physchem_cache_t* cache) {
    memset(cache, 0, sizeof(*cache));
    descriptor_value_t* v = cache->values;
    if (mol->num_atoms <= 0) return;

    int heavy = 0;
    int total_atoms = 0;
    double log_sanderson_sum = 0.0;
    double total_polz = 0.0;
    double total_vdw = 0.0;
    int elem_counts[ELEM_Og + 1];
    memset(elem_counts, 0, sizeof(elem_counts));

    int total_bonds = 0;
    double ion_sum = 0.0;
    double ion_max = 0.0;
    double bde_sum = 0.0;
    double bde_min = 1e9;

    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = (a->element >= ELEM_H && a->element <= ELEM_Og) ? a->element : ELEM_UNKNOWN;
        int ih = a->implicit_h_count;

        total_atoms += 1 + ih;
        elem_counts[e]++;
        elem_counts[ELEM_H] += ih;
        if (a->element != ELEM_H) heavy++;

        if (ih > 0) {
            double ion_xh = pauling_ionicity(e, ELEM_H);
            double bde_xh = bond_bde_kcal(e, ELEM_H, 1.0);
            /* Aromatic C-H is stronger (~110 kcal/mol); benzylic/allylic C-H weaker (~88) */
            if (e == ELEM_C && a->aromatic) {
                bde_xh = 110.0;
            }
            total_bonds += ih;
            ion_sum += (double)ih * ion_xh;
            if (ion_xh > ion_max) ion_max = ion_xh;
            bde_sum += (double)ih * bde_xh;
            if (bde_xh < bde_min) bde_min = bde_xh;
        }
    }

    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t* bond = &mol->bonds[b];
        const atom_t* a1 = &mol->atoms[bond->atom1];
        const atom_t* a2 = &mol->atoms[bond->atom2];
        element_t e1 = a1->element, e2 = a2->element;
        if (e1 != ELEM_H && e2 != ELEM_H &&
            (!isfinite(get_elem_props(e1)->rcov) || !isfinite(get_elem_props(e2)->rcov))) {
            cache->missing_bond_radius = true;
        }
        double bo = bond_order_exact(bond);
        double ion = pauling_ionicity(e1, e2);
        double bde = bond_bde_kcal(e1, e2, bo);
        if ((e1 == ELEM_H && e2 == ELEM_C && a2->aromatic) ||
            (e2 == ELEM_H && e1 == ELEM_C && a1->aromatic)) {
            bde = 110.0;
        }
        total_bonds++;
        ion_sum += ion;
        if (ion > ion_max) ion_max = ion;
        bde_sum += bde;
        if (bde < bde_min) bde_min = bde;
    }

    /* Exact London dispersion sum C6_mol = sum_{i,j} C6(i,j) in O(K^2) */
    int active_elems[ELEM_Og + 1];
    int n_active = 0;
    /* Sum once per element in fixed order. Missing atomic data propagate
     * to the corresponding property, including for attachment points. */
    for (int e = ELEM_UNKNOWN; e <= ELEM_Og; e++) {
        int count = elem_counts[e];
        if (!count) continue;
        const elem_props_t* p = get_elem_props((element_t)e);
        log_sanderson_sum += count * log(p->sanderson);
        total_polz += count * p->polz;
        total_vdw += count * p->vdw;
        active_elems[n_active++] = e;
    }
    double c6_total = 0.0;
    for (int p = 0; p < n_active; p++) {
        element_t e1 = (element_t)active_elems[p];
        double c1 = (double)elem_counts[e1];
        c6_total += c1 * c1 * london_c6(e1, e1);
        for (int q = p + 1; q < n_active; q++) {
            element_t e2 = (element_t)active_elems[q];
            double c2 = (double)elem_counts[e2];
            c6_total += 2.0 * c1 * c2 * london_c6(e1, e2);
        }
    }

    v[PG_SandersonMeanEN].d = total_atoms > 0 ? exp(log_sanderson_sum / (double)total_atoms) : 0.0;
    v[PG_PaulingBondIonicityMean].d = total_bonds > 0 ? ion_sum / (double)total_bonds : 0.0;
    v[PG_PaulingBondIonicityMax].d = isfinite(ion_sum) ? ion_max : NAN;
    v[PG_EstimatedEnthalpyAtomization].d = bde_sum;
    v[PG_WeakestBondEnergy].d = total_bonds > 0 ? bde_min : 0.0;
    v[PG_LondonDispersionRootC6].d = c6_total > 0.0 ? sqrt(c6_total) : 0.0;
    v[PG_EffectivePolarizabilityDensity].d = total_vdw > 0.0 ? (total_polz / total_vdw) : NAN;

    cache->heavy_count = heavy;
}

/* ============================================================================
 * Stage 2: Covalent-Metric Distances, Intramolecular C6/R^6 & Global EEM
 * ============================================================================ */

/* Group-level Mulliken electronegativity chi0 and hardness eta0 (eV) for heavy
 * atom i with attached hydrogens folded in -> strictly explicit-H invariant. */
static void eem_group_params(const molecule_t* mol, int idx, double* out_chi, double* out_eta) {
    const atom_t* a = &mol->atoms[idx];
    double ie = safe_ie(a->element);
    double ea = safe_ea(a->element);
    double chi = 0.5 * (ie + ea);
    double eta = 0.5 * (ie - ea);
    if (eta < 2.5) eta = 2.5;

    /* Hinze-Jaffe hybridization shift for C/N/O */
    int hyb = local_hybridization(mol, a);
    if (a->element == ELEM_C || a->element == ELEM_N || a->element == ELEM_O) {
        if (hyb == 2) chi += 0.55;
        else if (hyb == 1) chi += 1.35;
    }

    int nh = attached_h(mol, a);
    if (nh > 0) {
        double chi_h = 0.5 * (safe_ie(ELEM_H) + safe_ea(ELEM_H));
        double eta_h = 0.5 * (safe_ie(ELEM_H) - safe_ea(ELEM_H));
        double w = 0.35 * (double)nh;
        *out_chi = (chi + w * chi_h) / (1.0 + w);
        *out_eta = (eta + w * eta_h) / (1.0 + w);
        if (*out_eta < 2.5) *out_eta = 2.5;
    } else {
        *out_chi = chi;
        *out_eta = eta;
    }
}

static double component_dipole_squared(const fast_graph_t* g, const int* nodes, int count,
                                       const double* rdist, const double* q, double mean) {
    /* A path's covalent distances embed exactly on a line. With charges
     * centered on the component, -sum(i<j) qi qj rij^2 = (sum qi xi)^2.
     * Sum moments first so a symmetric path does not amplify roundoff
     * when the square root is taken. This is a graph metric, not 3D. */
    int left = -1, right = -1;
    for (int i = 0; i < count; i++) {
        int u = nodes[i];
        if (g->deg[u] > 2) {
            right = -1;
            break;
        }
        if (g->deg[u] == 1) {
            if (left < 0) left = u;
            else right = u;
        }
    }
    if (right >= 0) {
        const double* dl = rdist + (size_t)left * g->n;
        const double* dr = rdist + (size_t)right * g->n;
        double mu = 0.0;
        for (int i = 0; i < count; i++)
            mu += (q[i] - mean) * (dl[nodes[i]] - dr[nodes[i]]) * 0.5;
        return mu * mu;
    }
    double mu2 = 0.0;
    for (int i = 0; i < count; i++) {
        const double* row = rdist + (size_t)nodes[i] * g->n;
        for (int j = i + 1; j < count; j++) {
            double rij = row[nodes[j]];
            mu2 -= (q[i] - mean) * (q[j] - mean) * rij * rij;
        }
    }
    return mu2;
}

static cchem_status_t compute_metric_and_eem(const molecule_t* mol, physchem_cache_t* cache) {
    descriptor_value_t* v = cache->values;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || !fast_graph_ensure_bfs(g)) return CCHEM_ERROR_MEMORY;
    int n = g->n;
    if (n <= 0) return CCHEM_OK;

    double stack_rdist[4096];
    double* rdist = (n <= 64) ? stack_rdist : malloc((size_t)n * (size_t)n * sizeof(*rdist));
    if (!rdist) return CCHEM_ERROR_MEMORY;

    for (int i = 0; i < n * n; i++) rdist[i] = 1e18;
    double total_heavy_len = 0.0;
    for (int i = 0; i < n; i++) {
        rdist[(size_t)i * (size_t)n + (size_t)i] = 0.0;
        element_t ei = mol->atoms[g->h2a[i]].element;
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            double w = covalent_bond_length(ei, mol->atoms[g->h2a[j]].element, g->adj_bo[e]);
            if (j > i) total_heavy_len += w;
            if (w < rdist[(size_t)i * (size_t)n + (size_t)j]) {
                rdist[(size_t)i * (size_t)n + (size_t)j] = w;
            }
        }
    }

    fast_floyd_warshall(rdist, n);

    double cov_diam = 0.0;
    double intra_disp = 0.0;
    const int16_t* hops = g->dist;
    for (int i = 0; i < n; i++) {
        element_t ei = mol->atoms[g->h2a[i]].element;
        const double* drow = rdist + (size_t)i * (size_t)n;
        const int16_t* hrow = hops + (size_t)i * (size_t)n;
        for (int j = i + 1; j < n; j++) {
            double dij = drow[j];
            if (dij < 1e17) {
                if (dij > cov_diam) cov_diam = dij;
                if (hrow[j] >= 3 && dij > 0.5) {
                    double r2 = dij * dij;
                    intra_disp += london_c6(ei, mol->atoms[g->h2a[j]].element) / (r2 * r2 * r2);
                }
            }
        }
    }

    double total_cap = 0.0;
    double weighted_pot = 0.0;
    double total_elec_e = 0.0;
    double dipole_sq_sum = 0.0;
    double q_max = -1e9;
    double q_min = 1e9;
    bool any_q = false;

    for (int c = 0; c < g->num_comps; c++) {
        int c0 = g->comp_off[c], c1 = g->comp_off[c + 1];
        int cn = c1 - c0;
        if (cn > MAX_EEM_COMPONENT) continue;

        double stack_mat[4096];
        double stack_vecs[6 * 64];
        double* mat = (cn <= 64) ? stack_mat : malloc((size_t)cn * (size_t)cn * sizeof(double));
        double* vecs = (cn <= 64) ? stack_vecs : malloc((size_t)(6 * cn) * sizeof(double));
        if (!mat || !vecs) {
            if (mat != stack_mat) free(mat);
            if (vecs != stack_vecs) free(vecs);
            if (rdist != stack_rdist) free(rdist);
            return CCHEM_ERROR_MEMORY;
        }
        double* chi = vecs;
        double* eta = vecs + cn;
        double* ones = vecs + 2 * cn;
        double* neg_chi = vecs + 3 * cn;
        double* u_vec = vecs + 4 * cn;
        double* w_vec = vecs + 5 * cn;

        double q_tot = 0.0;
        for (int k = 0; k < cn; k++) {
            int ai = g->h2a[g->comp_nodes[c0 + k]];
            eem_group_params(mol, ai, &chi[k], &eta[k]);
            q_tot += (double)mol->atoms[ai].charge;
            ones[k] = 1.0;
            neg_chi[k] = -chi[k];
        }

        for (int i = 0; i < cn; i++) {
            mat[(size_t)i * (size_t)cn + (size_t)i] = 2.0 * eta[i];
            int hi = g->comp_nodes[c0 + i];
            const double* rrow = rdist + (size_t)hi * (size_t)n;
            for (int j = i + 1; j < cn; j++) {
                double rij = rrow[g->comp_nodes[c0 + j]];
                double gamma = EV_ANGSTROM / sqrt(eta[i] * eta[j]);
                double jij = EV_ANGSTROM / sqrt(rij * rij + gamma * gamma);
                mat[(size_t)i * (size_t)cn + (size_t)j] = jij;
                mat[(size_t)j * (size_t)cn + (size_t)i] = jij;
            }
        }

        if (fast_cholesky_factor(mat, cn)) {
            fast_cholesky_solve(mat, cn, ones, u_vec);
            fast_cholesky_solve(mat, cn, neg_chi, w_vec);
            double sum_u = 0.0, sum_w = 0.0;
            for (int k = 0; k < cn; k++) {
                sum_u += u_vec[k];
                sum_w += w_vec[k];
            }
            if (sum_u > 1e-12) {
                double pot = (q_tot - sum_w) / sum_u;
                double e_comp = 0.5 * q_tot * pot;
                double* q_vec = neg_chi;
                for (int k = 0; k < cn; k++) {
                    double qk = w_vec[k] + pot * u_vec[k];
                    q_vec[k] = qk;
                    e_comp += 0.5 * qk * chi[k];
                    if (qk > q_max) q_max = qk;
                    if (qk < q_min) q_min = qk;
                    any_q = true;
                }
                total_cap += sum_u;
                weighted_pot += sum_u * pot;
                total_elec_e += e_comp;

                double mu2 = component_dipole_squared(g, g->comp_nodes + c0, cn,
                                                      rdist, q_vec, q_tot / cn);
                if (mu2 > 0.0) dipole_sq_sum += mu2;
            }
        }

        if (mat != stack_mat) free(mat);
        if (vecs != stack_vecs) free(vecs);
    }

    v[PG_GraphCovalentDiameter].d = cov_diam;
    v[PG_GraphCovalentSpanRatio].d = total_heavy_len > 1e-9 ? (cov_diam / total_heavy_len) : 0.0;
    v[PG_IntramolecularDispersionEnergy].d = intra_disp;
    v[PG_EEM_MolecularPotential].d = total_cap > 1e-12 ? (weighted_pot / total_cap) : 0.0;
    v[PG_EEM_MolecularCapacitance].d = total_cap;
    v[PG_EEM_ElectrostaticEnergy].d = total_elec_e;
    v[PG_EEM_MaxPosCharge].d = any_q ? q_max : 0.0;
    v[PG_EEM_MinNegCharge].d = any_q ? q_min : 0.0;
    v[PG_EEM_TopoDipoleMoment].d = dipole_sq_sum > 0.0
        ? (E_ANGSTROM_TO_DEBYE * sqrt(dipole_sq_sum)) : 0.0;

    if (rdist != stack_rdist) free(rdist);
    return CCHEM_OK;
}

/* ============================================================================
 * Stage 3: Heteroatom Huckel Molecular Orbital (HMO) Pi-System Solver
 * ============================================================================ */

static bool is_core_pi_atom(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element == ELEM_H) return false;
    if (a->aromatic) return true;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        if (b->aromatic || b->type == BOND_DOUBLE || b->type == BOND_TRIPLE) return true;
    }
    return false;
}

static bool huckel_atom_params(const molecule_t* mol, int idx, double* out_h, int* out_npi) {
    const atom_t* a = &mol->atoms[idx];
    bool core = is_core_pi_atom(mol, idx);
    bool adj_core = false;
    if (!core) {
        for (int k = 0; k < a->num_neighbors; k++) {
            if (is_core_pi_atom(mol, a->neighbors[k])) { adj_core = true; break; }
        }
    }
    if (!core && !adj_core) return false;

    switch (a->element) {
        case ELEM_C:
            if (!core) return false;
            *out_h = 0.0;
            if (a->charge > 0) *out_npi = 0;
            else if (a->charge < 0) *out_npi = 2;
            else *out_npi = 1;
            return true;
        case ELEM_B:
            if (!core && !adj_core) return false;
            if (a->num_neighbors + a->implicit_h_count > 3) return false;
            *out_h = -1.0;
            *out_npi = 0;
            return true;
        case ELEM_N:
            if (a->aromatic) {
                if (a->charge > 0) { *out_h = 2.0; *out_npi = 1; }
                else if (a->pi_electrons == 2 || attached_h(mol, a) > 0) { *out_h = 1.5; *out_npi = 2; }
                else { *out_h = 0.5; *out_npi = 1; }
                return true;
            }
            if (core) {
                if (a->charge > 0) { *out_h = 2.0; *out_npi = 1; }
                else { *out_h = 0.5; *out_npi = 1; }
                return true;
            }
            /* Conjugated lone-pair N (aniline, amide, enamine): uncharged, degree <= 3 */
            if (a->charge == 0 && a->num_neighbors + a->implicit_h_count <= 3) {
                *out_h = 1.5;
                *out_npi = 2;
                return true;
            }
            return false;
        case ELEM_O:
            if (a->aromatic) { *out_h = 2.0; *out_npi = 2; return true; }
            if (core) { *out_h = 1.0; *out_npi = 1; return true; }
            if (a->charge < 0) { *out_h = 1.5; *out_npi = 2; return true; }
            if (a->charge == 0) { *out_h = 2.0; *out_npi = 2; return true; }
            return false;
        case ELEM_S:
            if (a->aromatic) { *out_h = 1.0; *out_npi = 2; return true; }
            if (core) {
                /* Exclude hexavalent sulfones S(=O)2 from pure p-pi conjugation */
                if (heavy_degree(mol, a) >= 4) return false;
                *out_h = 0.5;
                *out_npi = 1;
                return true;
            }
            if (a->charge == 0 && heavy_degree(mol, a) <= 2) {
                *out_h = 1.0;
                *out_npi = 2;
                return true;
            }
            return false;
        case ELEM_F:  *out_h = 3.0; *out_npi = 2; return adj_core && heavy_degree(mol, a) == 1;
        case ELEM_Cl: *out_h = 2.0; *out_npi = 2; return adj_core && heavy_degree(mol, a) == 1;
        case ELEM_Br: *out_h = 1.5; *out_npi = 2; return adj_core && heavy_degree(mol, a) == 1;
        case ELEM_I:  *out_h = 1.2; *out_npi = 2; return adj_core && heavy_degree(mol, a) == 1;
        default:
            return false;
    }
}

static double huckel_bond_k(const molecule_t* mol, const bond_t* b,
                            int npi1, int npi2) {
    element_t e1 = mol->atoms[b->atom1].element;
    element_t e2 = mol->atoms[b->atom2].element;
    if (e1 > e2) {
        element_t te = e1; e1 = e2; e2 = te;
        int tn = npi1; npi1 = npi2; npi2 = tn;
    }
    double bo = bond_order_exact(b);
    if (e1 == ELEM_C && e2 == ELEM_C) {
        if (bo >= 2.5) return 1.2;
        if (bo >= 1.4) return 1.0;
        return 0.8;
    }
    if (e1 == ELEM_C && e2 == ELEM_N) return (npi2 == 2) ? 0.8 : 1.0;
    if (e1 == ELEM_C && e2 == ELEM_O) return (npi2 == 2) ? 0.8 : 1.0;
    if (e1 == ELEM_C && e2 == ELEM_S) return (npi2 == 2) ? 0.6 : 0.8;
    if (e1 == ELEM_C && e2 == ELEM_F)  return 0.7;
    if (e1 == ELEM_C && e2 == ELEM_Cl) return 0.4;
    if (e1 == ELEM_C && e2 == ELEM_Br) return 0.3;
    if (e1 == ELEM_C && e2 == ELEM_I)  return 0.2;
    return 0.8;
}

/* Either request the original energy summaries or project the eigenvectors.
 * Both paths start with the same per-component Hamiltonian. */
static cchem_status_t solve_huckel(const molecule_t* mol, descriptor_value_t* v,
                                   pi_response_t* projections) {
    int natoms = mol->num_atoms;
    if (natoms <= 0) return CCHEM_OK;
    cchem_status_t status = CCHEM_OK;
    enum { LOCAL_ATOMS = 128 };
    int indices[6 * LOCAL_ATOMS];
    double params[LOCAL_ATOMS];
    int* a2p = natoms <= LOCAL_ATOMS ? indices : malloc(6u * natoms * sizeof(int));
    double* h_param = natoms <= LOCAL_ATOMS ? params : malloc((size_t)natoms * sizeof(double));
    if (!a2p || !h_param) {
        free(a2p);
        free(h_param);
        return CCHEM_ERROR_MEMORY;
    }
    int* p2a = a2p + natoms;
    int* npi = p2a + natoms;
    int* comp = npi + natoms;
    int* queue = comp + natoms;
    int* local = queue + natoms;

    int np = 0;
    for (int i = 0; i < natoms; i++) {
        double hi = 0.0;
        int ni = 0;
        if (huckel_atom_params(mol, i, &hi, &ni)) {
            a2p[i] = np;
            p2a[np] = i;
            h_param[np] = hi;
            npi[np] = ni;
            comp[np] = -1;
            np++;
        } else {
            a2p[i] = -1;
        }
    }

    double total_e_pi = 0.0;
    double total_e_loc = 0.0;
    double global_homo = 1e9;   /* Smallest x_HOMO = highest energy occupied orbital */
    double global_lumo = -1e9;  /* Largest x_LUMO = lowest energy unoccupied orbital */
    bool has_homo = false, has_lumo = false;

    for (int start = 0; start < np; start++) {
        if (comp[start] >= 0) continue;
        int head = 0, tail = 0;
        comp[start] = start;
        queue[tail++] = start;
        while (head < tail) {
            int cur = queue[head++];
            const atom_t* a = &mol->atoms[p2a[cur]];
            for (int k = 0; k < a->num_neighbors; k++) {
                int pnb = a2p[a->neighbors[k]];
                if (pnb >= 0 && comp[pnb] < 0) {
                    comp[pnb] = start;
                    queue[tail++] = pnb;
                }
            }
        }
        int cn = tail;
        if (cn < 2) continue;
        if (cn > MAX_SPECTRUM_ATOMS) {
            if (projections) { status = CCHEM_ERROR_INVALID_INPUT; break; }
            continue;
        }

        int nelec = 0;
        double e_loc = 0.0;
        for (int k = 0; k < cn; k++) {
            int pi = queue[k];
            local[pi] = k;
            nelec += npi[pi];
            if (npi[pi] == 2) e_loc += 2.0 * h_param[pi];
            else if (npi[pi] == 1) e_loc += h_param[pi] + 1.0;
        }
        if (nelec <= 0) continue;
        if (nelec > 2 * cn) nelec = 2 * cn;

        /* One eigensolve per component. Projection workspace is reused for
         * fractional occupations and the two frontier projectors. */
        double* mat = calloc((size_t)cn * (cn + (projections ? 4 : 1)), sizeof(*mat));
        if (!mat) { status = CCHEM_ERROR_MEMORY; break; }
        double* eig = mat + (size_t)cn * (size_t)cn;

        for (int k = 0; k < cn; k++) {
            int pi = queue[k];
            mat[(size_t)k * (size_t)cn + (size_t)k] = h_param[pi];
            const atom_t* a = &mol->atoms[p2a[pi]];
            for (int j = 0; j < a->num_neighbors; j++) {
                int pnb = a2p[a->neighbors[j]];
                if (pnb >= 0) {
                    int lk = local[pnb];
                    const bond_t* bond = &mol->bonds[a->neighbor_bonds[j]];
                    double kval = huckel_bond_k(mol, bond,
                                                npi[a2p[bond->atom1]],
                                                npi[a2p[bond->atom2]]);
                    mat[(size_t)k * (size_t)cn + (size_t)lk] = kval;
                }
            }
        }

        if (projections) {
            double* work = eig + cn;
            if (!fast_symmetric_eigenvectors(mat, cn, eig, work)) {
                free(mat);
                status = CCHEM_ERROR_INVALID_INPUT;
                break;
            }
            const pi_component_t component = {
                .n = cn, .electrons = nelec, .component = queue, .atom = p2a,
                .pi = a2p, .local = local, .npi = npi, .energies = eig, .vectors = mat
            };
            pi_response_add(projections, mol, &component, work);
        } else if (fast_symmetric_eigenvalues(mat, cn, eig) == CCHEM_OK) {
            /* eig is ascending; most bonding (lowest energy) is eig[cn - 1]. */
            int rem = nelec;
            double e_pi = 0.0;
            int homo_idx = -1;
            int lumo_idx = -1;
            for (int k = cn - 1; k >= 0; k--) {
                if (rem >= 2) {
                    e_pi += 2.0 * eig[k];
                    rem -= 2;
                    homo_idx = k;
                } else if (rem == 1) {
                    e_pi += eig[k];
                    rem = 0;
                    homo_idx = k;
                    lumo_idx = k; /* SOMO acts as both HOMO and LUMO */
                } else {
                    if (lumo_idx < 0) lumo_idx = k;
                }
            }
            total_e_pi += e_pi;
            total_e_loc += e_loc;
            if (homo_idx >= 0) {
                if (!has_homo || eig[homo_idx] < global_homo) {
                    global_homo = eig[homo_idx];
                    has_homo = true;
                }
            }
            if (lumo_idx >= 0) {
                if (!has_lumo || eig[lumo_idx] > global_lumo) {
                    global_lumo = eig[lumo_idx];
                    has_lumo = true;
                }
            }
        }
        free(mat);
    }

    if (v && has_homo) {
        double homo = global_homo;
        double lumo = has_lumo ? global_lumo : homo;
        double gap = homo > lumo ? (homo - lumo) : 0.0;
        double mu = -0.5 * (homo + lumo);
        double eta = 0.5 * gap;
        double omega = eta > 1e-6 ? ((mu * mu) / (2.0 * eta)) : 0.0;
        double deloc = total_e_pi - total_e_loc;
        if (deloc < 0.0 && deloc > -1e-9) deloc = 0.0;

        v[PG_HuckelHOMO].d = homo;
        v[PG_HuckelLUMO].d = lumo;
        v[PG_HuckelHOMOLUMOGap].d = gap;
        v[PG_HuckelPiEnergy].d = total_e_pi;
        v[PG_HuckelDelocalizationEnergy].d = deloc;
        v[PG_HuckelChemicalPotential].d = mu;
        v[PG_HuckelElectrophilicity].d = omega;
    }

    if (natoms > LOCAL_ATOMS) {
        free(a2p);
        free(h_param);
    }
    return status;
}

cchem_status_t huckel_projections(const molecule_t* mol, pi_response_t* result) {
    return solve_huckel(mol, NULL, result);
}

/* ============================================================================
 * Stage 4a: Mass-Weighted Badger Vibrational Normal Modes (NEON)
 * ============================================================================ */

static void compute_vibrational(const molecule_t* mol, physchem_cache_t* cache) {
    descriptor_value_t* v = cache->values;
    cache->vib_done = true;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n < 2) return;
    int n = g->n;
    if (n > MAX_SPECTRUM_ATOMS) {
        v[PG_VibrationalZeroPointProxy].d = NAN;
        v[PG_VibrationalEntropyProxy].d = NAN;
        v[PG_SoftestCollectiveMode].d = NAN;
        v[PG_StiffestBondMode].d = NAN;
        return;
    }

    int stack_loc[128];
    int* local = (n <= 128) ? stack_loc : malloc((size_t)n * sizeof(int));
    if (!local) return;

    double h_mass = atom_mass(&(atom_t){.element = ELEM_H}, false);
    double zp_sum = 0.0, ent_sum = 0.0, softest = 1e9, stiffest = 0.0;
    bool has_mode = false;

    for (int c = 0; c < g->num_comps; c++) {
        int c0 = g->comp_off[c], c1 = g->comp_off[c + 1];
        int cn = c1 - c0;
        if (cn < 2) continue;
        for (int k = 0; k < cn; k++) local[g->comp_nodes[c0 + k]] = k;

        double stack_mat[4096 + 64];
        double stack_im[64];
        double* mat = (cn <= 64) ? stack_mat : malloc(((size_t)cn * (size_t)cn + (size_t)cn) * sizeof(double));
        double* inv_sqrt_m = (cn <= 64) ? stack_im : malloc((size_t)cn * sizeof(double));
        if (!mat || !inv_sqrt_m) {
            if (mat != stack_mat) free(mat);
            if (inv_sqrt_m != stack_im) free(inv_sqrt_m);
            continue;
        }
        memset(mat, 0, (size_t)cn * (size_t)cn * sizeof(double));
        double* eig = mat + (size_t)cn * (size_t)cn;

        for (int k = 0; k < cn; k++) {
            const atom_t* a = &mol->atoms[g->h2a[g->comp_nodes[c0 + k]]];
            double m = atom_mass(a, false) + (double)attached_h(mol, a) * h_mass;
            if (m < 1.0) m = 1.0;
            inv_sqrt_m[k] = 1.0 / sqrt(m);
        }

        for (int k = 0; k < cn; k++) {
            int u = g->comp_nodes[c0 + k];
            element_t eu = mol->atoms[g->h2a[u]].element;
            double ksum = 0.0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int nb = g->adj_to[e];
                int lk = local[nb];
                double bo = g->adj_bo[e];
                double d = covalent_bond_length(eu, mol->atoms[g->h2a[nb]].element, bo);
                double stiff = bo / (d * d);
                ksum += stiff;
                mat[(size_t)k * (size_t)cn + (size_t)lk] = -stiff * inv_sqrt_m[k] * inv_sqrt_m[lk];
            }
            mat[(size_t)k * (size_t)cn + (size_t)k] = ksum * inv_sqrt_m[k] * inv_sqrt_m[k];
        }

        if (fast_symmetric_eigenvalues(mat, cn, eig) == CCHEM_OK) {
            for (int k = 1; k < cn; k++) {
                if (eig[k] > 1e-10) {
                    double omega = sqrt(eig[k]);
                    zp_sum += 0.5 * omega;
                    ent_sum += log(1.0 + 1.0 / omega);
                    if (omega < softest) softest = omega;
                    if (omega > stiffest) stiffest = omega;
                    has_mode = true;
                }
            }
        }

        if (mat != stack_mat) free(mat);
        if (inv_sqrt_m != stack_im) free(inv_sqrt_m);
    }

    v[PG_VibrationalZeroPointProxy].d = zp_sum;
    v[PG_VibrationalEntropyProxy].d = ent_sum;
    v[PG_SoftestCollectiveMode].d = has_mode ? softest : 0.0;
    v[PG_StiffestBondMode].d = has_mode ? stiffest : 0.0;

    if (local != stack_loc) free(local);
}

/* ============================================================================
 * Stage 4b: Bond-Order-Weighted Resistance Diameter (NEON Cholesky)
 * ============================================================================ */

static void compute_resistance(const molecule_t* mol, physchem_cache_t* cache) {
    descriptor_value_t* v = cache->values;
    cache->resist_done = true;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || g->n < 2) return;
    int n = g->n;
    if (n > MAX_SPECTRUM_ATOMS) {
        v[PG_WeightedResistanceDiameter].d = NAN;
        return;
    }

    int stack_loc[128];
    int* local = (n <= 128) ? stack_loc : malloc((size_t)n * sizeof(int));
    if (!local) return;

    double max_resist = 0.0;
    for (int c = 0; c < g->num_comps; c++) {
        int c0 = g->comp_off[c], c1 = g->comp_off[c + 1];
        int cn = c1 - c0;
        if (cn < 2 || cn > MAX_RESIST_COMPONENT) continue;
        for (int k = 0; k < cn; k++) local[g->comp_nodes[c0 + k]] = k;

        double stack_mat[4096];
        double stack_inv[4096];
        double stack_rhs[64];
        double* mat = (cn <= 64) ? stack_mat : malloc((size_t)cn * (size_t)cn * sizeof(double));
        double* inv_m = (cn <= 64) ? stack_inv : malloc((size_t)cn * (size_t)cn * sizeof(double));
        double* rhs = (cn <= 64) ? stack_rhs : calloc((size_t)cn, sizeof(double));
        if (!mat || !inv_m || !rhs) {
            if (mat != stack_mat) free(mat);
            if (inv_m != stack_inv) free(inv_m);
            if (rhs != stack_rhs) free(rhs);
            continue;
        }
        if (cn <= 64) memset(rhs, 0, (size_t)cn * sizeof(double));

        double shift = 1.0 / (double)cn;
        for (int i = 0; i < cn * cn; i++) mat[i] = shift;
        for (int k = 0; k < cn; k++) {
            int u = g->comp_nodes[c0 + k];
            double bo_sum = 0.0;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int lk = local[g->adj_to[e]];
                double bo = g->adj_bo[e];
                bo_sum += bo;
                mat[(size_t)k * (size_t)cn + (size_t)lk] -= bo;
            }
            mat[(size_t)k * (size_t)cn + (size_t)k] += bo_sum;
        }

        if (fast_cholesky_factor(mat, cn)) {
            for (int col = 0; col < cn; col++) {
                rhs[col] = 1.0;
                fast_cholesky_solve(mat, cn, rhs, inv_m + (size_t)col * (size_t)cn);
                rhs[col] = 0.0;
            }
            for (int i = 0; i < cn; i++) {
                double mii = inv_m[(size_t)i * (size_t)cn + (size_t)i];
                const double* row = inv_m + (size_t)i * (size_t)cn;
                for (int j = i + 1; j < cn; j++) {
                    double reff = mii + inv_m[(size_t)j * (size_t)cn + (size_t)j] - 2.0 * row[j];
                    if (reff > max_resist) max_resist = reff;
                }
            }
        }

        if (mat != stack_mat) free(mat);
        if (inv_m != stack_inv) free(inv_m);
        if (rhs != stack_rhs) free(rhs);
    }

    v[PG_WeightedResistanceDiameter].d = max_resist;
    if (local != stack_loc) free(local);
}

/* ============================================================================
 * Thread-Local Batch Cache & Registration
 * ============================================================================ */

static bool needs_eem(int index) {
    return (index >= PG_EEM_MolecularPotential && index <= PG_EEM_TopoDipoleMoment) ||
           index == PG_GraphCovalentDiameter || index == PG_GraphCovalentSpanRatio ||
           index == PG_IntramolecularDispersionEnergy;
}

static bool needs_huckel(int index) {
    return index >= PG_HuckelHOMO && index <= PG_HuckelElectrophilicity;
}

static bool needs_vib(int index) {
    return index >= PG_VibrationalZeroPointProxy && index <= PG_StiffestBondMode;
}

static cchem_status_t physchem_value(const molecule_t* mol, int index,
                                     descriptor_value_t* value) {
    static _Thread_local physchem_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;

    if (!mol || !value || index < 0 || index >= NUM_PHYSCHEM_GRAPH_DESCRIPTORS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }

    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        compute_core(mol, &cache);
        owner = mol;
        generation = token;
    }
    /* A bond to an unspecified attachment point has no physical length. */
    if (cache.missing_bond_radius && (needs_eem(index) || needs_vib(index))) {
        value->d = NAN;
        return CCHEM_OK;
    }
    if (needs_eem(index) && !cache.eem_done) {
        cchem_status_t status = compute_metric_and_eem(mol, &cache);
        if (status != CCHEM_OK) return status;
        cache.eem_done = true;
    } else if (needs_huckel(index) && !cache.huckel_done) {
        cchem_status_t status = solve_huckel(mol, cache.values, NULL);
        if (status != CCHEM_OK) return status;
        cache.huckel_done = true;
    } else if (needs_vib(index) && !cache.vib_done) {
        compute_vibrational(mol, &cache);
    } else if (index == PG_WeightedResistanceDiameter && !cache.resist_done) {
        compute_resistance(mol, &cache);
    }
    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_pg_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return physchem_value(mol, PG_##col, value); \
}
PHYSCHEM_GRAPH_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_physchem_graph(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_pg_##col },
    static const descriptor_def_t defs[] = { PHYSCHEM_GRAPH_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_PHYSCHEM_GRAPH_DESCRIPTORS,
                   "Physchem graph descriptor count mismatch");
    for (int i = 0; i < NUM_PHYSCHEM_GRAPH_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
