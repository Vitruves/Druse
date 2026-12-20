/* Connectivity, distances and properties of induced heavy-atom graphs. */
#include <stdlib.h>
#include "cchem/compat.h"
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include "cchem/utils/descriptors.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"
#include "chemistry.h"
#include "distances.h"

static bool is_polar_atom(element_t e) {
    return e == ELEM_N || e == ELEM_O || e == ELEM_S || e == ELEM_P;
}

static bool is_hydrophobic(element_t e) {
    return e == ELEM_C || e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
}

/* Chi0: Zero-order connectivity (sum of 1/sqrt(delta) for each atom) */
static cchem_status_t desc_chi0(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    double chi0 = 0.0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        int deg = heavy_degree(mol, &mol->atoms[i]);
        if (deg > 0) {
            chi0 += 1.0 / sqrt((double)deg);
        }
    }
    value->d = chi0;
    return CCHEM_OK;
}

/* Chi1: First-order connectivity (sum over bonds of 1/sqrt(d1*d2)) */
static cchem_status_t desc_chi1(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    double chi1 = 0.0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (mol->atoms[bond->atom1].element == ELEM_H ||
            mol->atoms[bond->atom2].element == ELEM_H) continue;

        int d1 = heavy_degree(mol, &mol->atoms[bond->atom1]);
        int d2 = heavy_degree(mol, &mol->atoms[bond->atom2]);
        if (d1 > 0 && d2 > 0) {
            chi1 += 1.0 / sqrt((double)(d1 * d2));
        }
    }
    value->d = chi1;
    return CCHEM_OK;
}

/* Historical names for the same Kier–Hall indices (cached O(1) dispatch). */
static inline cchem_status_t compute_alias(const molecule_t* mol, const char* name,
                                           const descriptor_def_t** slot,
                                           descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    const descriptor_def_t* def = *slot;
    if (!def || !def->registered) {
        def = descriptor_get(name);
        if (!def) return CCHEM_ERROR_INVALID_INPUT;
        *slot = def;
    }
    return def->compute(mol, value);
}

static cchem_status_t desc_chi2_path(const molecule_t* mol, descriptor_value_t* value) {
    static _Thread_local const descriptor_def_t* def = NULL;
    return compute_alias(mol, "Chi2", &def, value);
}

static cchem_status_t desc_chi3_path(const molecule_t* mol, descriptor_value_t* value) {
    static _Thread_local const descriptor_def_t* def = NULL;
    return compute_alias(mol, "Chi3p", &def, value);
}

static cchem_status_t desc_chi3_cluster(const molecule_t* mol, descriptor_value_t* value) {
    static _Thread_local const descriptor_def_t* def = NULL;
    return compute_alias(mol, "Chi3c", &def, value);
}

/* Chi0v: Zero-order valence connectivity */
static cchem_status_t desc_chi0v(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    double chi0v = 0.0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        double delta_v = valence_delta(mol, &mol->atoms[i]);
        if (delta_v > 0) {
            chi0v += 1.0 / sqrt(delta_v);
        }
    }
    value->d = chi0v;
    return CCHEM_OK;
}

/* Chi1v: First-order valence connectivity */
static cchem_status_t desc_chi1v(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    double chi1v = 0.0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (mol->atoms[bond->atom1].element == ELEM_H ||
            mol->atoms[bond->atom2].element == ELEM_H) continue;

        double dv1 = valence_delta(mol, &mol->atoms[bond->atom1]);
        double dv2 = valence_delta(mol, &mol->atoms[bond->atom2]);
        if (dv1 > 0 && dv2 > 0) {
            chi1v += 1.0 / sqrt(dv1 * dv2);
        }
    }
    value->d = chi1v;
    return CCHEM_OK;
}

/* ============================================================================
 * Zagreb Indices
 * ============================================================================ */

/* Zagreb1: First Zagreb index = sum(degree^2) */
static cchem_status_t desc_zagreb1(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t z1 = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        int d = heavy_degree(mol, &mol->atoms[i]);
        z1 += d * d;
    }
    value->i = z1;
    return CCHEM_OK;
}

/* Zagreb2: Second Zagreb index = sum(d1*d2) over bonds */
static cchem_status_t desc_zagreb2(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t z2 = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (mol->atoms[bond->atom1].element == ELEM_H ||
            mol->atoms[bond->atom2].element == ELEM_H) continue;

        int d1 = heavy_degree(mol, &mol->atoms[bond->atom1]);
        int d2 = heavy_degree(mol, &mol->atoms[bond->atom2]);
        z2 += d1 * d2;
    }
    value->i = z2;
    return CCHEM_OK;
}

/* HyperZagreb: sum((d1+d2)^2) over bonds */
static cchem_status_t desc_hyper_zagreb(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t hz = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (mol->atoms[bond->atom1].element == ELEM_H ||
            mol->atoms[bond->atom2].element == ELEM_H) continue;

        int d1 = heavy_degree(mol, &mol->atoms[bond->atom1]);
        int d2 = heavy_degree(mol, &mol->atoms[bond->atom2]);
        int sum = d1 + d2;
        hz += sum * sum;
    }
    value->i = hz;
    return CCHEM_OK;
}

/* ============================================================================
 * Wiener-type Indices (using BFS for shortest paths)
 * ============================================================================ */

static cchem_status_t desc_wiener(const molecule_t* mol, descriptor_value_t* value) {
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->wiener;
    return CCHEM_OK;
}

static cchem_status_t desc_mean_path_length(const molecule_t* mol, descriptor_value_t* value) {
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->d = stats->average;
    return CCHEM_OK;
}

static cchem_status_t desc_max_path_length(const molecule_t* mol, descriptor_value_t* value) {
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->diameter;
    return CCHEM_OK;
}

static cchem_status_t desc_balaban_j(const molecule_t* mol, descriptor_value_t* value) {
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->d = stats->balaban;
    return CCHEM_OK;
}

/* ============================================================================
 * Neighborhood Complexity
 * ============================================================================ */

/* MeanNeighborDegree: Average degree of neighbors */
static cchem_status_t desc_mean_neighbor_degree(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    double sum = 0.0;
    int count = 0;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        const atom_t* atom = &mol->atoms[i];

        for (int j = 0; j < atom->num_neighbors; j++) {
            int nb = atom->neighbors[j];
            if (mol->atoms[nb].element == ELEM_H) continue;
            sum += heavy_degree(mol, &mol->atoms[nb]);
            count++;
        }
    }

    value->d = (count > 0) ? sum / count : 0.0;
    return CCHEM_OK;
}

/* TwoHopReachability: Average number of atoms reachable in 2 hops */
static cchem_status_t desc_two_hop_reach(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    int n = 0, pairs = 0;
    for (int i = 0; i < mol->num_atoms; i++) n += mol->atoms[i].element != ELEM_H;
    for (int i = 0; i < NUM_ATYPES; i++)
        for (int j = 0; j <= i; j++) pairs += stats->pairs[i][j][1] + stats->pairs[i][j][2];
    value->d = n ? 2.0 * pairs / n : 0;
    return CCHEM_OK;
}

/* ============================================================================
 * Ionization/Polarity Topology
 * ============================================================================ */

/* IonizableAtomDensity: Fraction of ionizable atoms */
static cchem_status_t desc_ionizable_density(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int ionizable = 0, heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        heavy++;
        if (ionizable_site(mol, &mol->atoms[i])) ionizable++;
    }

    value->d = (heavy > 0) ? (double)ionizable / heavy : 0.0;
    return CCHEM_OK;
}

/* PolarPeripheryRatio: Polar atoms with degree 1 / total polar */
static cchem_status_t desc_polar_periphery(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int polar_periph = 0, polar_total = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        element_t elem = mol->atoms[i].element;
        if (!is_polar_atom(elem)) continue;
        polar_total++;
        if (heavy_degree(mol, &mol->atoms[i]) <= 1) polar_periph++;
    }

    value->d = (polar_total > 0) ? (double)polar_periph / polar_total : 0.0;
    return CCHEM_OK;
}

/* HydrophobicCoreIndex: Hydrophobic atoms with high degree / total */
static cchem_status_t desc_hydrophobic_core(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int core = 0, total = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (!is_hydrophobic(mol->atoms[i].element)) continue;
        total++;
        if (heavy_degree(mol, &mol->atoms[i]) >= 3) core++;
    }

    value->d = (total > 0) ? (double)core / total : 0.0;
    return CCHEM_OK;
}

/* TopoPolarDegreeSum: Sum of degrees of polar atoms */
static cchem_status_t desc_topo_polar_sum(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int sum = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        element_t elem = mol->atoms[i].element;
        if (is_polar_atom(elem)) {
            sum += heavy_degree(mol, &mol->atoms[i]);
        }
    }

    value->i = sum;
    return CCHEM_OK;
}

/* ============================================================================
 * Ring System Topology
 * ============================================================================ */

/* RingSystemCount: Number of separate ring systems */
static cchem_status_t desc_ring_system_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = ring_junctions(mol).systems;
    return CCHEM_OK;
}

static cchem_status_t desc_fused_ring_ratio(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int ring = 0;
    for (int i = 0; i < mol->num_atoms; i++) ring += mol->atoms[i].ring_count > 0;
    value->d = ring ? (double)ring_junctions(mol).fused_atoms / ring : 0;
    return CCHEM_OK;
}

static cchem_status_t desc_bridge_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int bridges = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* b = &mol->bonds[i];
        bridges += !b->in_ring && mol->atoms[b->atom1].ring_count && mol->atoms[b->atom2].ring_count;
    }
    value->i = bridges;
    return CCHEM_OK;
}

/* ============================================================================
 * Additional LogD-relevant Descriptors
 * ============================================================================ */

/* One shortest-path distance per connected pair of ionizable sites. */
static cchem_status_t desc_chargeable_path_sum(const molecule_t* mol, descriptor_value_t* value) {
    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->chargeable_path_sum;
    return CCHEM_OK;
}

/* The polar metric counts vertices in the largest component. The
 * lipophilic metric takes the maximum component diameter in bonds.
 * A ring need not have a terminal atom, so start at every vertex for
 * diameters. Component sizes require only one traversal per component. */
static cchem_status_t induced_metric(const molecule_t* mol, bool diameter, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    if (mol->num_atoms <= 0) {
        value->i = 0;
        return CCHEM_OK;
    }
    neighbor_t stack_work[128];
    neighbor_t* work = (mol->num_atoms <= 128) ? stack_work : calloc(mol->num_atoms, sizeof(*work));
    if (!work) return CCHEM_ERROR_MEMORY;
    if (work == stack_work) memset(work, 0, (size_t)mol->num_atoms * sizeof(*work));
    for (int i = 0; i < mol->num_atoms; i++) {
        element_t e = mol->atoms[i].element;
        if (!(diameter ? is_hydrophobic(e) : is_polar_atom(e))) work[i].stamp = -1;
    }
    int maximum = 0;
    for (int start = 0; start < mol->num_atoms; start++) {
        int tag = diameter ? start + 1 : 1;
        if (work[start].stamp < 0 || work[start].stamp == tag) continue;
        int tail = 1;
        work[start].stamp = tag;
        work[0].atom = start;
        work[0].distance = 0;
        for (int head = 0; head < tail; head++) {
            const atom_t* a = &mol->atoms[work[head].atom];
            for (int i = 0; i < a->num_neighbors; i++) {
                int b = a->neighbors[i];
                if (work[b].stamp < 0 || work[b].stamp == tag) continue;
                work[b].stamp = tag;
                work[tail].atom = b;
                work[tail++].distance = work[head].distance + 1;
            }
        }
        int result = diameter ? work[tail - 1].distance : tail;
        if (result > maximum) maximum = result;
    }
    if (work != stack_work) free(work);
    value->i = maximum;
    return CCHEM_OK;
}

static cchem_status_t desc_lipophilic_chain(const molecule_t* mol, descriptor_value_t* value) {
    return induced_metric(mol, true, value);
}

static cchem_status_t desc_polar_cluster_size(const molecule_t* mol, descriptor_value_t* value) {
    return induced_metric(mol, false, value);
}

/* SumDegreeSquared: Sum of degree^2 / n (normalized Zagreb1) */
static cchem_status_t desc_norm_zagreb1(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t sum_sq = 0;
    int n_heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        n_heavy++;
        int d = heavy_degree(mol, &mol->atoms[i]);
        sum_sq += d * d;
    }

    value->d = (n_heavy > 0) ? (double)sum_sq / n_heavy : 0.0;
    return CCHEM_OK;
}

/* RandicIndex: Sum of 1/sqrt(d1*d2) - equivalent to Chi1 but traditional name */
static cchem_status_t desc_randic(const molecule_t* mol, descriptor_value_t* value) {
    /* Same as Chi1, included for completeness with standard name */
    return desc_chi1(mol, value);
}

/* ============================================================================
 * Registration
 * ============================================================================ */

void descriptors_register_topology(void) {
    descriptor_def_t def = {0};

    /* Kier-Hall Connectivity Indices */
    #define REG_TOPO(dname, ddesc, cat, vtype, fn) do { \
        memset(&def, 0, sizeof(def)); \
        strncpy(def.name, dname, MAX_DESCRIPTOR_NAME - 1); \
        strncpy(def.description, ddesc, sizeof(def.description) - 1); \
        def.category = cat; \
        def.value_type = vtype; \
        def.compute = fn; \
        descriptor_register(&def); \
    } while(0)

    REG_TOPO("Chi0", "Zero-order connectivity index", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi0);
    REG_TOPO("Chi1", "First-order connectivity index (path)", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi1);
    REG_TOPO("Chi2Path", "Second-order path connectivity", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi2_path);
    REG_TOPO("Chi3Path", "Third-order path connectivity", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi3_path);
    REG_TOPO("Chi3Cluster", "Third-order cluster connectivity", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi3_cluster);
    REG_TOPO("Chi0v", "Zero-order valence connectivity", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi0v);
    REG_TOPO("Chi1v", "First-order valence connectivity", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_chi1v);

    /* Zagreb Indices */
    REG_TOPO("Zagreb1", "First Zagreb index (sum degree^2)", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_zagreb1);
    REG_TOPO("Zagreb2", "Second Zagreb index (sum d1*d2)", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_zagreb2);
    REG_TOPO("HyperZagreb", "Hyper-Zagreb index (sum (d1+d2)^2)", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_hyper_zagreb);

    /* Wiener-type Indices */
    REG_TOPO("WienerIndex", "Sum of all shortest path distances", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_wiener);
    REG_TOPO("MeanPathLength", "Average shortest path length", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_mean_path_length);
    REG_TOPO("MolecularDiameter", "Maximum shortest path (diameter)", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_max_path_length);

    /* Balaban Index */
    REG_TOPO("BalabanJ", "Balaban J index", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_balaban_j);

    /* Neighborhood Complexity */
    REG_TOPO("MeanNeighborDegree", "Average neighbor degree", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_mean_neighbor_degree);
    REG_TOPO("TwoHopReachability", "Average atoms reachable in 2 hops", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_two_hop_reach);

    /* Ionization Topology */
    REG_TOPO("IonizableDensity", "Fraction of ionizable atoms", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_ionizable_density);
    REG_TOPO("PolarPeripheryRatio", "Polar atoms at periphery ratio", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_polar_periphery);
    REG_TOPO("HydrophobicCoreIndex", "Hydrophobic atoms in core ratio", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_hydrophobic_core);
    REG_TOPO("TopoPolarDegreeSum", "Sum of polar atom degrees", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_topo_polar_sum);

    /* Ring System Topology */
    REG_TOPO("RingSystemCount", "Number of separate ring systems", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_ring_system_count);
    REG_TOPO("FusedRingAtomRatio", "Atoms in fused rings / ring atoms", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_fused_ring_ratio);
    REG_TOPO("BridgeBondCount", "Bonds connecting ring systems", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_bridge_bond_count);

    /* LogD-relevant */
    REG_TOPO("ChargeablePathSum", "Sum of shortest paths over connected pairs of ionizable sites", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_chargeable_path_sum);
    REG_TOPO("LipophilicChainLength", "Maximum C/halogen component diameter in bonds", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_lipophilic_chain);
    REG_TOPO("PolarClusterSize", "Maximum N/O/S/P component size", DESC_CATEGORY_PROPERTIES, DESC_VALUE_INT, desc_polar_cluster_size);
    REG_TOPO("NormZagreb1", "Normalized first Zagreb (Z1/n)", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_norm_zagreb1);
    REG_TOPO("RandicIndex", "Randic connectivity index", DESC_CATEGORY_PROPERTIES, DESC_VALUE_DOUBLE, desc_randic);

    #undef REG_TOPO
}
