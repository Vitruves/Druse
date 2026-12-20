/**
 * @file zagreb.c
 * @brief Zagreb Indices and Related Topological Descriptors
 *
 * Implements classic graph-theoretical molecular descriptors:
 *
 * Zagreb Indices:
 * - M1 (First Zagreb): Σ(degree_i)² for all vertices
 * - M2 (Second Zagreb): Σ(degree_i × degree_j) for all edges
 * - M1v, M2v: Valence degree versions
 *
 * Connectivity Indices:
 * - Randic: Σ 1/√(d_i × d_j) for all edges
 * - Harmonic: Σ 2/(d_i + d_j) for all edges
 * - Sum Connectivity: Σ 1/√(d_i + d_j) for all edges
 * - ABC: Σ √((d_i + d_j - 2)/(d_i × d_j)) for all edges
 * - GA: Σ 2√(d_i × d_j)/(d_i + d_j) for all edges
 *
 * Balaban Indices:
 * - J: Average distance connectivity index
 *
 * Augmented Zagreb:
 * - AZI: Σ ((d_i × d_j)/(d_i + d_j - 2))³ for all edges
 *
 * Total: 24 descriptors
 */

#include "cchem/compat.h"
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "cache.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"

/* Total Zagreb-related descriptors */
#define NUM_ZAGREB_DESCRIPTORS 24

#include "distances.h"
#include "chemistry.h"

int descriptors_compute_zagreb_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;

    /* Initialize all to 0 */
    for (int i = 0; i < NUM_ZAGREB_DESCRIPTORS; i++) {
        values[i].d = 0.0;
    }

    /* Count heavy atoms and build index */
    int n_heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element != ELEM_H) n_heavy++;
    }

    if (n_heavy == 0) return NUM_ZAGREB_DESCRIPTORS;

    const distance_stats_t* stats = distance_stats(mol);
    if (!stats) return -1;

    /* ===== Vertex-based indices ===== */

    double M1 = 0.0;   /* First Zagreb: Σ d_i² */
    double M1v = 0.0;  /* Valence First Zagreb */
    double M1_3 = 0.0; /* Cubic First Zagreb: Σ d_i³ */

    double M1_mod = 0, M2_mod = 0, NK = 1;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        int d = heavy_degree(mol, a);
        double dv = valence_delta(mol, a);
        if (d > 0) {
            M1_mod += 1.0 / (d * d);
        }
        /* The Narumi-Katayama index is the product of vertex degrees.
         * Isolated vertices make it zero, including in mixtures. */
        NK = d ? NK * d : 0;
        M1 += (double)(d * d);
        M1v += dv * dv;
        M1_3 += (double)(d * d * d);
    }

    /* ===== Edge-based indices ===== */

    double M2 = 0.0;      /* Second Zagreb: Σ d_i × d_j for edges */
    double M2v = 0.0;     /* Valence Second Zagreb */
    double Randic = 0.0;  /* Randic: Σ 1/√(d_i × d_j) */
    double Harmonic = 0.0;/* Harmonic: Σ 2/(d_i + d_j) */
    double SumConn = 0.0; /* Sum Connectivity: Σ 1/√(d_i + d_j) */
    double ABC = 0.0;     /* Atom-Bond Connectivity */
    double GA = 0.0;      /* Geometric-Arithmetic */
    double AZI = 0.0;     /* Augmented Zagreb */

    int num_edges = 0;

    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t* bond = &mol->bonds[b];
        const atom_t* a = &mol->atoms[bond->atom1];
        const atom_t* b_atom = &mol->atoms[bond->atom2];
        if (a->element == ELEM_H || b_atom->element == ELEM_H) continue;
        num_edges++;
        int di = heavy_degree(mol, a), dj = heavy_degree(mol, b_atom);
        double dvi = valence_delta(mol, a), dvj = valence_delta(mol, b_atom);
        M2_mod += 1.0 / (di * dj);

        /* Second Zagreb */
        M2 += (double)(di * dj);
        M2v += dvi * dvj;

        /* Randic */
        if (di > 0 && dj > 0) {
            Randic += 1.0 / sqrt((double)(di * dj));
        }

        /* Harmonic */
        if (di + dj > 0) {
            Harmonic += 2.0 / (double)(di + dj);
        }

        /* Sum Connectivity */
        if (di + dj > 0) {
            SumConn += 1.0 / sqrt((double)(di + dj));
        }

        /* ABC: √((d_i + d_j - 2)/(d_i × d_j)) */
        if (di > 0 && dj > 0 && di + dj > 2) {
            ABC += sqrt((double)(di + dj - 2) / (double)(di * dj));
        }

        /* GA: 2√(d_i × d_j)/(d_i + d_j) */
        if (di + dj > 0) {
            GA += 2.0 * sqrt((double)(di * dj)) / (double)(di + dj);
        }

        /* Augmented Zagreb: ((d_i × d_j)/(d_i + d_j - 2))³ */
        if (di + dj > 2) {
            double term = (double)(di * dj) / (double)(di + dj - 2);
            AZI += term * term * term;
        }

    }
    int cyclomatic = num_edges - n_heavy + stats->components;
    if (cyclomatic < 0) cyclomatic = 0;

    /* Store results */
    int out_idx = 0;
    values[out_idx++].d = M1;           /* 0: First Zagreb M1 */
    values[out_idx++].d = M2;           /* 1: Second Zagreb M2 */
    values[out_idx++].d = M1v;          /* 2: Valence First Zagreb */
    values[out_idx++].d = M2v;          /* 3: Valence Second Zagreb */
    values[out_idx++].d = M1_mod;       /* 4: Modified First Zagreb */
    values[out_idx++].d = M2_mod;       /* 5: Modified Second Zagreb */
    values[out_idx++].d = M1_3;         /* 6: Cubic First Zagreb */
    values[out_idx++].d = AZI;          /* 7: Augmented Zagreb Index */
    values[out_idx++].d = Randic;       /* 8: Randic Index */
    values[out_idx++].d = Harmonic;     /* 9: Harmonic Index */
    values[out_idx++].d = SumConn;      /* 10: Sum Connectivity Index */
    values[out_idx++].d = ABC;          /* 11: Atom-Bond Connectivity */
    values[out_idx++].d = GA;           /* 12: Geometric-Arithmetic */
    values[out_idx++].d = stats->balaban;    /* 13: Balaban J Index */
    values[out_idx++].d = isfinite(NK) ? NK : NAN; /* 14: Narumi-Katayama */
    values[out_idx++].d = stats->wiener;       /* 15: Wiener Index */
    values[out_idx++].d = stats->hyper_wiener;  /* 16: Hyper-Wiener Index */
    values[out_idx++].d = stats->average;    /* 17: Average Wiener */
    values[out_idx++].d = stats->schultz;      /* 18: Schultz Index */
    values[out_idx++].d = stats->gutman;       /* 19: Gutman Index */
    values[out_idx++].d = (double)num_edges;    /* 20: Edge count (for reference) */
    values[out_idx++].d = (double)cyclomatic;   /* 21: Cyclomatic number */
    values[out_idx++].d = (double)n_heavy;      /* 22: Vertex count */
    values[out_idx++].d = (n_heavy > 0) ? M1 / n_heavy : 0.0;  /* 23: Average M1 */

    return NUM_ZAGREB_DESCRIPTORS;
}

/* ============================================================================
 * Individual Descriptor Functions with Caching
 * ============================================================================ */

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_zagreb_all, NUM_ZAGREB_DESCRIPTORS)

#define DEFINE_ZAGREB_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

DEFINE_ZAGREB_FUNC(zagreb_m1, 0)
DEFINE_ZAGREB_FUNC(zagreb_m2, 1)
DEFINE_ZAGREB_FUNC(zagreb_m1v, 2)
DEFINE_ZAGREB_FUNC(zagreb_m2v, 3)
DEFINE_ZAGREB_FUNC(zagreb_m1_mod, 4)
DEFINE_ZAGREB_FUNC(zagreb_m2_mod, 5)
DEFINE_ZAGREB_FUNC(zagreb_m1_3, 6)
DEFINE_ZAGREB_FUNC(zagreb_azi, 7)
DEFINE_ZAGREB_FUNC(randic, 8)
DEFINE_ZAGREB_FUNC(harmonic, 9)
DEFINE_ZAGREB_FUNC(sum_conn, 10)
DEFINE_ZAGREB_FUNC(abc, 11)
DEFINE_ZAGREB_FUNC(ga, 12)
DEFINE_ZAGREB_FUNC(balaban_j, 13)
DEFINE_ZAGREB_FUNC(narumi_katayama, 14)
DEFINE_ZAGREB_FUNC(wiener, 15)
DEFINE_ZAGREB_FUNC(hyper_wiener, 16)
DEFINE_ZAGREB_FUNC(avg_wiener, 17)
DEFINE_ZAGREB_FUNC(schultz, 18)
DEFINE_ZAGREB_FUNC(gutman, 19)
DEFINE_ZAGREB_FUNC(edge_count_z, 20)
DEFINE_ZAGREB_FUNC(cyclomatic, 21)
DEFINE_ZAGREB_FUNC(vertex_count_z, 22)
DEFINE_ZAGREB_FUNC(avg_m1, 23)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_ZAGREB(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_zagreb(void) {
    /* Zagreb indices */
    REGISTER_ZAGREB("Zagreb_M1", "First Zagreb index", desc_zagreb_m1);
    REGISTER_ZAGREB("Zagreb_M2", "Second Zagreb index", desc_zagreb_m2);
    REGISTER_ZAGREB("Zagreb_M1v", "Valence first Zagreb index", desc_zagreb_m1v);
    REGISTER_ZAGREB("Zagreb_M2v", "Valence second Zagreb index", desc_zagreb_m2v);
    REGISTER_ZAGREB("Zagreb_M1mod", "Modified first Zagreb", desc_zagreb_m1_mod);
    REGISTER_ZAGREB("Zagreb_M2mod", "Modified second Zagreb", desc_zagreb_m2_mod);
    REGISTER_ZAGREB("Zagreb_M1_3", "Cubic first Zagreb", desc_zagreb_m1_3);
    REGISTER_ZAGREB("AZI", "Augmented Zagreb index", desc_zagreb_azi);

    /* Connectivity indices */
    REGISTER_ZAGREB("Randic", "Randic connectivity index", desc_randic);
    REGISTER_ZAGREB("Harmonic", "Harmonic index", desc_harmonic);
    REGISTER_ZAGREB("SumConn", "Sum connectivity index", desc_sum_conn);
    REGISTER_ZAGREB("ABC", "Atom-bond connectivity index", desc_abc);
    REGISTER_ZAGREB("GA", "Geometric-arithmetic index", desc_ga);

    /* Distance-based indices */
    REGISTER_ZAGREB("Balaban_J", "Balaban J index", desc_balaban_j);
    REGISTER_ZAGREB("Wiener", "Wiener index", desc_wiener);
    REGISTER_ZAGREB("HyperWiener", "Hyper-Wiener index", desc_hyper_wiener);
    REGISTER_ZAGREB("AvgWiener", "Average Wiener index", desc_avg_wiener);

    /* Other topological indices */
    REGISTER_ZAGREB("NarumiKatayama", "Narumi-Katayama index", desc_narumi_katayama);
    REGISTER_ZAGREB("Schultz", "Schultz molecular index", desc_schultz);
    REGISTER_ZAGREB("Gutman", "Gutman index", desc_gutman);

    /* Graph properties */
    REGISTER_ZAGREB("ZagEdgeCount", "Edge count (bonds between heavy atoms)", desc_edge_count_z);
    REGISTER_ZAGREB("Cyclomatic", "Cyclomatic number", desc_cyclomatic);
    REGISTER_ZAGREB("ZagVertexCount", "Vertex count (heavy atoms)", desc_vertex_count_z);
    REGISTER_ZAGREB("AvgZagreb_M1", "Average first Zagreb per atom", desc_avg_m1);
}
