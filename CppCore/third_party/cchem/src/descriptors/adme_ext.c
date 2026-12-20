/* Structural ADME heuristics computed directly from the molecular graph.
 * None of these descriptors call or combine existing descriptors; every feature
 * is derived directly from local bonding, ring membership, conjugated networks,
 * and shortest-path BFS distances on the hydrogen-suppressed graph:
 *
 * 1. Intramolecular H-bonding & desolvation shielding (IMHB 5/6-ring, exposed
 *    donors, polar atom steric shielding)
 * 2. Hydrophobic-polar topological segregation & spatial patch geometry
 * 3. hERG / CYP2D6 / transporter / lysosomal trapping pharmacophore geometry
 * 4. Enzyme-specific Phase-I & Phase-II metabolic clearance liability sites
 *    (UGT, CES esterases, Aldehyde Oxidase, CYP O/N-dealkylation, aromatic
 *    hydroxylation, benzylic/allylic C-H, heteroatom S/N-oxidation)
 * 5. Crystal packing, permeability & metabolic blocking motifs (conjugated
 *    network size, longest aliphatic chain, biaryl axes & ortho twist, amide
 *    NH, quaternary ammonium, aromatic F, CF3, acid bioisosteres, macrocycles)
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "fast_linalg.h"
#include "cchem/utils/descriptors.h"

#define ADME_EXT_COLUMNS(X) \
    X(IMHB_5RingCount, INT, "Candidate five-membered H-bond motifs (donor-acceptor distance 3)") \
    X(IMHB_6RingCount, INT, "Candidate six-membered H-bond motifs (donor-acceptor distance 4)") \
    X(ShieldedDonorFraction, DOUBLE, "Fraction of H-bond donors shielded by a 5/6-membered IMHB") \
    X(ExposedDonorCount, INT, "H-bond donors not participating in any 5/6-membered IMHB") \
    X(PolarAtomMeanShielding, DOUBLE, "Mean heavy-atom steric crowding (radius <= 2) around N/O atoms") \
    X(HydrophobicPolarSegregation, DOUBLE, "Topological segregation d(P,L) - 0.5*(d(P,P) + d(L,L))") \
    X(PolarClusterMaxSize, INT, "Largest connected polar heavy-atom cluster (bridged at d <= 2)") \
    X(HydrophobicPatchMaxSize, INT, "Largest connected strictly apolar heavy-atom patch") \
    X(HydrophobicPatchCount, INT, "Number of distinct connected apolar patches (>= 3 heavy atoms)") \
    X(MaxPolarSeparation, INT, "Maximum topological distance between any two polar heavy atoms") \
    X(MaxHydrophobicSpan, INT, "Maximum topological distance between any two apolar heavy atoms") \
    X(BasicToAromMinDist, INT, "Minimum bond distance from a basic/cationic N to an aromatic ring") \
    X(BasicToAromSpanCount, INT, "Aromatic rings whose nearest basic N is 3-7 bonds away") \
    X(AcidToBaseMinDist, INT, "Minimum bond distance between an acidic site and basic/cationic N") \
    X(BasicNitrogenMaxShielding, INT, "Max heavy-atom steric crowding (radius <= 2) around basic N") \
    X(LysosomalTrappingBaseCount, INT, "Strongly basic aliphatic/amidine/guanidine N (high Vdss/CAD)") \
    X(UGTGlucuronidationSites, INT, "Direct Phase-II UGT glucuronidation nucleophilic sites") \
    X(EsteraseHydrolysisSites, INT, "Carboxylesterase (CES) / plasma esterase labile linkages") \
    X(AldehydeOxidaseSites, INT, "Aldehyde Oxidase vulnerable cH carbons ortho to aromatic =N-") \
    X(CYP_O_DealkylationSites, INT, "Aliphatic sp3 C-H carbons alpha to ether oxygen (O-dealkylation)") \
    X(CYP_N_DealkylationSites, INT, "Aliphatic sp3 C-H carbons alpha to non-amide N (N-dealkylation)") \
    X(CYP_AromaticHydroxylationSites, INT, "Accessible, non-deactivated aromatic cH hydroxylation sites") \
    X(CYP_BenzylicAllylicSites, INT, "Benzylic and allylic sp3 C-H CYP H-abstraction sites") \
    X(CYP_HeteroatomOxidationSites, INT, "FMO/CYP oxidizable thioethers, sulfoxides, 3-amines, phosphines") \
    X(MaxConjugatedSystemSize, INT, "Most atoms connected by conjugated bonds (0 if none)") \
    X(LongestAliphaticChain, INT, "Number of acyclic sp3 carbons in the longest contiguous chain") \
    X(BiarylAxisCount, INT, "Exocyclic single bonds directly linking two aromatic rings") \
    X(OrthoSubstitutedBiarylCount, INT, "Biaryl axes with an exocyclic heavy substituent at an ortho position") \
    X(AmideNHCount, INT, "Neutral amide, thioamide and sulfonamide N-H donor sites, including lactams") \
    X(QuaternaryAmmoniumCount, INT, "Permanently charged quaternary [N+] bonded to 4 carbons") \
    X(FluorineAromaticCount, INT, "Aromatic C-F fluorine metabolic-blocking atoms") \
    X(CF3GroupCount, INT, "Trifluoromethyl (-CF3) groups") \
    X(BioisostereAcidCount, INT, "Non-carboxylic acidic bioisosteres (tetrazole, acylsulfonamide, etc.)") \
    X(MacrocycleRingSize, INT, "Size of largest macrocyclic ring (>= 12 atoms, 0 if none)")

enum {
#define ENUM_ENTRY(col, type, text) AE_##col,
    ADME_EXT_COLUMNS(ENUM_ENTRY)
#undef ENUM_ENTRY
    NUM_ADME_EXT_DESCRIPTORS
};

typedef struct {
    descriptor_value_t values[NUM_ADME_EXT_DESCRIPTORS];
} adme_ext_cache_t;

/* ============================================================================
 * Self-Contained Local Chemical Pattern Helpers (graph-level only)
 * ============================================================================ */

static int count_bonded_double_o_or_s(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    int cnt = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        const atom_t* nb = &mol->atoms[a->neighbors[k]];
        if (!b->aromatic && b->type == BOND_DOUBLE &&
            (nb->element == ELEM_O || nb->element == ELEM_S)) {
            cnt++;
        }
    }
    return cnt;
}

static bool has_triple_bond(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    for (int k = 0; k < a->num_neighbors; k++) {
        if (mol->bonds[a->neighbor_bonds[k]].type == BOND_TRIPLE) return true;
    }
    return false;
}

static bool is_carbonyl_carbon(const molecule_t* mol, int idx) {
    const atom_t* c = &mol->atoms[idx];
    return c->element == ELEM_C && !c->aromatic && has_double_bond_to(mol, c, ELEM_O);
}

static bool is_phosphoryl_p(const molecule_t* mol, int idx) {
    const atom_t* p = &mol->atoms[idx];
    return p->element == ELEM_P && !p->aromatic && oxo_groups(mol, p).count > 0;
}

static bool is_amide_or_sulfonamide_n(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_N || a->charge > 0) return false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        int nb = a->neighbors[k];
        const atom_t* center = &mol->atoms[nb];
        /* The N-C link is aromatic in lactams such as 2-pyridone. */
        if (bond_get_int_order(b) != 1) continue;
        if (center->element == ELEM_C && count_bonded_double_o_or_s(mol, nb)) return true;
        if (!b->aromatic && is_sulfonyl_sulfur(mol, nb)) return true;
    }
    return false;
}

static bool is_carboxylic_acid_carbon(const molecule_t* mol, int idx) {
    return is_carbonyl_carbon(mol, idx) && has_acidic_oxygen(mol, &mol->atoms[idx]);
}

static bool is_nitro_n(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_N) return false;
    int ox = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        const atom_t* nb = &mol->atoms[a->neighbors[k]];
        if (nb->element == ELEM_O && heavy_degree(mol, nb) == 1) ox++;
    }
    return ox >= 2;
}

static bool is_quaternary_ammonium(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_N || a->charge != 1 || a->aromatic) return false;
    if (attached_h(mol, a) > 0) return false;
    int c_bonds = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        if (!b->aromatic && bond_base_type(b->type) == BOND_SINGLE &&
            mol->atoms[a->neighbors[k]].element == ELEM_C) {
            c_bonds++;
        }
    }
    return c_bonds == 4;
}

static bool is_acidic_atom(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element == ELEM_O) {
        if (acidic_oxygen_site(mol, a)) return true;
        if (heavy_degree(mol, a) != 1 || (a->charge != -1 && !hydroxyl_site(mol, a))) return false;
        for (int k = 0; k < a->num_neighbors; k++) {
            const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
            const atom_t* nb = &mol->atoms[a->neighbors[k]];
            if (bond_get_order(b) != 1) continue;
            if (nb->element == ELEM_B) return true;
            /* Hydroxamic acid -C(=O)-NH-OH */
            if (nb->element == ELEM_N && is_amide_or_sulfonamide_n(mol, a->neighbors[k])) {
                return true;
            }
        }
    }
    /* Tetrazole NH or acylsulfonamide NH */
    if (a->element == ELEM_N && (attached_h(mol, a) >= 1 || a->charge == -1)) {
        if (a->aromatic && a->ring_count > 0) {
            for (int r = 0; r < mol->num_rings; r++) {
                const ring_t* ring = &mol->rings[r];
                if (ring->size != 5 || !ring->aromatic) continue;
                bool in_this = false;
                int n_cnt = 0;
                for (int k = 0; k < ring->size; k++) {
                    if (ring->atoms[k] == idx) in_this = true;
                    if (mol->atoms[ring->atoms[k]].element == ELEM_N) n_cnt++;
                }
                if (in_this && n_cnt == 4) return true;
            }
        }
        /* Acylsulfonamide -S(=O)2-NH-C(=O)- */
        bool has_so2 = false, has_co = false;
        for (int k = 0; k < a->num_neighbors; k++) {
            int nb = a->neighbors[k];
            if (is_sulfonyl_sulfur(mol, nb)) has_so2 = true;
            if (is_carbonyl_carbon(mol, nb)) has_co = true;
        }
        if (has_so2 && has_co) return true;
    }
    return false;
}

static bool share_small_ring(const molecule_t* mol, int u, int w, int max_size) {
    if (mol->atoms[u].ring_count == 0 || mol->atoms[w].ring_count == 0) return false;
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->size > max_size) continue;
        bool hu = false, hw = false;
        for (int k = 0; k < ring->size; k++) {
            if (ring->atoms[k] == u) hu = true;
            if (ring->atoms[k] == w) hw = true;
        }
        if (hu && hw) return true;
    }
    return false;
}

/* Follow only edges that approach the acceptor. The first call starts
 * three or four bonds away. Triple bonds exclude internal atoms only. */
static bool imhb_path(const molecule_t* mol, const fast_graph_t* g, int u, const int16_t* dist) {
    if (dist[u] == 1) return true;
    for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
        int w = g->adj_to[e];
        if (dist[w] == dist[u] - 1 && !has_triple_bond(mol, g->h2a[w]) &&
            imhb_path(mol, g, w, dist)) return true;
    }
    return false;
}

static bool is_polar_heavy(const atom_t* a) {
    return a->element == ELEM_N || a->element == ELEM_O || a->charge != 0;
}

static bool is_apolar_heavy(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->charge != 0) return false;
    if (a->element == ELEM_F || a->element == ELEM_Cl ||
        a->element == ELEM_Br || a->element == ELEM_I) {
        return true;
    }
    if (a->element == ELEM_S) {
        /* Thioether / thiophene S without bonded oxygen is lipophilic */
        for (int k = 0; k < a->num_neighbors; k++) {
            if (mol->atoms[a->neighbors[k]].element == ELEM_O) return false;
        }
        return true;
    }
    if (a->element == ELEM_C) {
        /* Carbon not directly bonded to N or O is apolar */
        for (int k = 0; k < a->num_neighbors; k++) {
            element_t ne = mol->atoms[a->neighbors[k]].element;
            if (ne == ELEM_N || ne == ELEM_O) return false;
        }
        return true;
    }
    return false;
}

static bool is_ring_strongly_deactivated(const molecule_t* mol, int ring_idx) {
    const ring_t* ring = &mol->rings[ring_idx];
    int ring_n = 0;
    int ring_hal = 0;
    for (int k = 0; k < ring->size; k++) {
        int ai = ring->atoms[k];
        const atom_t* a = &mol->atoms[ai];
        if (a->element == ELEM_N) ring_n++;
        for (int j = 0; j < a->num_neighbors; j++) {
            int nb = a->neighbors[j];
            const atom_t* na = &mol->atoms[nb];
            if (na->element == ELEM_H) continue;
            /* Check if substituent is outside this ring */
            bool in_ring = false;
            for (int m = 0; m < ring->size; m++) {
                if (ring->atoms[m] == nb) { in_ring = true; break; }
            }
            if (in_ring) continue;
            if (is_nitro_n(mol, nb) || is_sulfonyl_sulfur(mol, nb)) return true;
            /* Cyano -C#N */
            if (na->element == ELEM_C) {
                int f_cnt = 0;
                for (int m = 0; m < na->num_neighbors; m++) {
                    const bond_t* sb = &mol->bonds[na->neighbor_bonds[m]];
                    const atom_t* sn = &mol->atoms[na->neighbors[m]];
                    if (sb->type == BOND_TRIPLE && sn->element == ELEM_N) return true;
                    if (sn->element == ELEM_F) f_cnt++;
                }
                if (f_cnt == 3) return true; /* -CF3 */
            }
            if (na->element == ELEM_F || na->element == ELEM_Cl ||
                na->element == ELEM_Br || na->element == ELEM_I) {
                ring_hal++;
            }
        }
    }
    return ring_n >= 2 || ring_hal >= 3;
}

static bool has_ortho_substituent(const molecule_t* mol, const atom_t* end) {
    for (int j = 0; j < end->num_neighbors; j++) {
        const atom_t* ortho = &mol->atoms[end->neighbors[j]];
        if (!ortho->aromatic || !mol->bonds[end->neighbor_bonds[j]].in_ring) continue;
        /* A fused junction can have three ring bonds and no substituent. */
        for (int k = 0; k < ortho->num_neighbors; k++) {
            if (!mol->bonds[ortho->neighbor_bonds[k]].in_ring &&
                mol->atoms[ortho->neighbors[k]].element != ELEM_H) return true;
        }
    }
    return false;
}

/* ============================================================================
 * Main Self-Contained Computation
 * ============================================================================ */

static cchem_status_t compute_adme_ext(const molecule_t* mol, adme_ext_cache_t* cache) {
    memset(cache, 0, sizeof(*cache));
    descriptor_value_t* v = cache->values;
    int natoms = mol->num_atoms;
    if (natoms <= 0) return CCHEM_OK;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || !fast_graph_ensure_bfs(g)) return CCHEM_ERROR_MEMORY;
    if (g->n <= 0) return CCHEM_OK;
    int heavy = g->n;
    const int* a2h = g->a2h;
    const int* h2a = g->h2a;
    const int16_t* dist = g->dist;

    int* queue = malloc((size_t)heavy * sizeof(*queue));
    bool* is_donor = calloc((size_t)heavy, sizeof(*is_donor));
    bool* is_acc = calloc((size_t)heavy, sizeof(*is_acc));
    bool* donor_shielded = calloc((size_t)heavy, sizeof(*donor_shielded));
    bool* is_polar = calloc((size_t)heavy, sizeof(*is_polar));
    bool* is_apolar = calloc((size_t)heavy, sizeof(*is_apolar));
    bool* is_basic = calloc((size_t)heavy, sizeof(*is_basic));
    bool* is_acid = calloc((size_t)heavy, sizeof(*is_acid));
    bool* visited = calloc((size_t)heavy, sizeof(*visited));

    if (!queue || !is_donor || !is_acc ||
        !donor_shielded || !is_polar || !is_apolar || !is_basic ||
        !is_acid || !visited) {
        free(queue);
        free(is_donor); free(is_acc); free(donor_shielded);
        free(is_polar); free(is_apolar); free(is_basic);
        free(is_acid); free(visited);
        return CCHEM_ERROR_MEMORY;
    }

    for (int hidx = 0; hidx < heavy; hidx++) {
        int i = h2a[hidx];
        const atom_t* a = &mol->atoms[i];
        is_donor[hidx] = hbond_donor(mol, a);
        is_acc[hidx] = hbond_acceptor(mol, a);
        is_polar[hidx] = is_polar_heavy(a);
        is_apolar[hidx] = is_apolar_heavy(mol, i);
        is_basic[hidx] = cationic_nitrogen_site(mol, a) ||
                         (a->element == ELEM_N && a->aromatic && is_acc[hidx]);
        is_acid[hidx] = is_acidic_atom(mol, i);
    }

    /* ---- 1. IMHB & Polar Shielding ---- */
    int imhb5 = 0, imhb6 = 0, total_donors = 0;
    for (int u = 0; u < heavy; u++) {
        if (!is_donor[u]) continue;
        total_donors++;
        const int16_t* du = dist + (size_t)u * (size_t)heavy;
        for (int w = 0; w < heavy; w++) {
            if (w == u || !is_acc[w]) continue;
            /* Avoid double-counting symmetric donor/acceptor pairs (both D and A) */
            if (is_donor[w] && is_acc[u] && w < u) continue;
            int d = du[w];
            if (d != 3 && d != 4) continue;
            if (share_small_ring(mol, h2a[u], h2a[w], 7)) continue;
            const int16_t* dw = dist + (size_t)w * (size_t)heavy;
            if (!imhb_path(mol, g, u, dw)) continue;
            if (d == 3) imhb5++;
            else imhb6++;
            donor_shielded[u] = true;
            if (is_donor[w] && is_acc[u]) donor_shielded[w] = true;
        }
    }
    int shielded_donors = 0;
    for (int u = 0; u < heavy; u++) {
        if (is_donor[u] && donor_shielded[u]) shielded_donors++;
    }

    double polar_shield_sum = 0.0;
    int polar_no_count = 0;
    for (int u = 0; u < heavy; u++) {
        element_t e = mol->atoms[h2a[u]].element;
        if (e != ELEM_N && e != ELEM_O) continue;
        polar_no_count++;
        const int16_t* du = dist + (size_t)u * (size_t)heavy;
        int crowd = 0;
        for (int w = 0; w < heavy; w++) {
            if (w != u && du[w] > 0 && du[w] <= 2) crowd++;
        }
        polar_shield_sum += (double)crowd;
    }

    /* ---- 2. Hydrophobic-Polar Segregation & Patch Geometry ---- */
    double sum_pp = 0.0, sum_ll = 0.0, sum_pl = 0.0;
    int64_t cnt_pp = 0, cnt_ll = 0, cnt_pl = 0;
    int max_polar_sep = 0, max_hydro_span = 0;

    for (int u = 0; u < heavy; u++) {
        const int16_t* du = dist + (size_t)u * (size_t)heavy;
        for (int w = u + 1; w < heavy; w++) {
            int d = du[w];
            if (d <= 0) continue;
            if (is_polar[u] && is_polar[w]) {
                sum_pp += (double)d;
                cnt_pp++;
                if (d > max_polar_sep) max_polar_sep = d;
            }
            if (is_apolar[u] && is_apolar[w]) {
                sum_ll += (double)d;
                cnt_ll++;
                if (d > max_hydro_span) max_hydro_span = d;
            }
            if ((is_polar[u] && is_apolar[w]) || (is_apolar[u] && is_polar[w])) {
                sum_pl += (double)d;
                cnt_pl++;
            }
        }
    }
    double segregation = 0.0;
    if (cnt_pl > 0) {
        double mean_pl = sum_pl / (double)cnt_pl;
        double mean_pp = cnt_pp > 0 ? (sum_pp / (double)cnt_pp) : 0.0;
        double mean_ll = cnt_ll > 0 ? (sum_ll / (double)cnt_ll) : 0.0;
        segregation = mean_pl - 0.5 * (mean_pp + mean_ll);
    }

    /* Polar clusters (bridged at graph distance <= 2) */
    memset(visited, 0, (size_t)heavy * sizeof(*visited));
    int max_polar_cluster = 0;
    for (int s = 0; s < heavy; s++) {
        if (!is_polar[s] || visited[s]) continue;
        int head = 0, tail = 0;
        visited[s] = true;
        queue[tail++] = s;
        while (head < tail) {
            int cur = queue[head++];
            const int16_t* dcur = dist + (size_t)cur * (size_t)heavy;
            for (int w = 0; w < heavy; w++) {
                if (is_polar[w] && !visited[w] && dcur[w] > 0 && dcur[w] <= 2) {
                    visited[w] = true;
                    queue[tail++] = w;
                }
            }
        }
        if (tail > max_polar_cluster) max_polar_cluster = tail;
    }

    /* Hydrophobic patches (connected subgraphs of strictly apolar atoms) */
    memset(visited, 0, (size_t)heavy * sizeof(*visited));
    int max_hydro_patch = 0;
    int hydro_patch_count = 0;
    for (int s = 0; s < heavy; s++) {
        if (!is_apolar[s] || visited[s]) continue;
        int head = 0, tail = 0;
        visited[s] = true;
        queue[tail++] = s;
        while (head < tail) {
            int cur = queue[head++];
            const atom_t* a = &mol->atoms[h2a[cur]];
            for (int k = 0; k < a->num_neighbors; k++) {
                int nb = a2h[a->neighbors[k]];
                if (nb >= 0 && is_apolar[nb] && !visited[nb]) {
                    visited[nb] = true;
                    queue[tail++] = nb;
                }
            }
        }
        if (tail > max_hydro_patch) max_hydro_patch = tail;
        if (tail >= 3) hydro_patch_count++;
    }

    /* ---- 3. hERG, CYP2D6, Zwitterion & Lysosomal Pharmacophore Geometry ---- */
    /* A basic ring N is zero bonds from its own ring. Keep that
     * distance distinct from an unreachable pair while minimizing. */
    int basic_to_arom_min = -1;
    int acid_to_base_min = 0;
    int basic_max_shield = 0;
    int lysosomal_bases = 0;

    for (int u = 0; u < heavy; u++) {
        if (alkyl_or_amidine_nitrogen(mol, &mol->atoms[h2a[u]])) lysosomal_bases++;
        if (!is_basic[u]) continue;
        const int16_t* du = dist + (size_t)u * (size_t)heavy;
        int shield = 0;
        for (int w = 0; w < heavy; w++) {
            int d = du[w];
            if (w != u && d > 0 && d <= 2) shield++;
            if (d > 0 && is_acid[w]) {
                if (acid_to_base_min == 0 || d < acid_to_base_min) acid_to_base_min = d;
            }
        }
        if (shield > basic_max_shield) basic_max_shield = shield;
    }

    int basic_to_arom_rings = 0;
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (!ring->aromatic) continue;
        int min_d = -1;
        for (int u = 0; u < heavy; u++) {
            if (!is_basic[u]) continue;
            const int16_t* du = dist + (size_t)u * (size_t)heavy;
            for (int k = 0; k < ring->size; k++) {
                int hw = a2h[ring->atoms[k]];
                if (hw < 0) continue;
                int d = du[hw];
                if (d >= 0 && (min_d < 0 || d < min_d)) min_d = d;
            }
        }
        if (min_d < 0) continue;
        if (basic_to_arom_min < 0 || min_d < basic_to_arom_min) basic_to_arom_min = min_d;
        if (min_d >= 3 && min_d <= 7) basic_to_arom_rings++;
    }

    /* ---- 4. Enzyme-Specific Metabolic Clearance Sites & Motifs ---- */
    int ugt_sites = 0;
    int esterase_sites = 0;
    int ao_sites = 0;
    int cyp_odealk = 0;
    int cyp_ndealk = 0;
    int cyp_arom_oh = 0;
    int cyp_benz_allyl = 0;
    int cyp_het_ox = 0;
    int amide_nh = 0;
    int quat_n = 0;
    int f_arom = 0;
    int cf3_cnt = 0;
    int bioisostere_acids = 0;

    for (int i = 0; i < natoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        int h_att = attached_h(mol, a);
        int hdeg = heavy_degree(mol, a);

        /* Quaternary ammonium */
        if (is_quaternary_ammonium(mol, i)) quat_n++;

        /* Amide & sulfonamide NH */
        if (a->element == ELEM_N && !a->charge && hbond_donor(mol, a) &&
            is_amide_or_sulfonamide_n(mol, i)) {
            amide_nh++;
        }

        /* Aromatic F */
        if (a->element == ELEM_F && hdeg == 1) {
            for (int k = 0; k < a->num_neighbors; k++) {
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (nb->element == ELEM_C && nb->aromatic &&
                    bond_get_order(&mol->bonds[a->neighbor_bonds[k]]) == 1) {
                    f_arom++;
                    break;
                }
            }
        }

        /* -CF3 group */
        if (a->element == ELEM_C && !a->aromatic && h_att == 0 && hdeg == 4) {
            int f_nbs = 0;
            for (int k = 0; k < a->num_neighbors; k++) {
                if (mol->atoms[a->neighbors[k]].element == ELEM_F) f_nbs++;
            }
            if (f_nbs == 3) cf3_cnt++;
        }

        /* UGT Phase-II glucuronidation sites */
        if (a->element == ELEM_O && !a->aromatic && hdeg == 1 && (h_att == 1 || a->charge == -1)) {
            /* Alcohol, phenol, carboxylic acid OH/O- (exclude water, nitro, sulfoxide, sulfonyl oxo) */
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (nb->element == ELEM_H || bond_base_type(b->type) != BOND_SINGLE) continue;
                if (nb->element == ELEM_C) {
                    ugt_sites++;
                    break;
                }
            }
        } else if (thiol_site(mol, a)) {
            /* Free thiol -SH */
            ugt_sites++;
        } else if (a->element == ELEM_N && h_att >= 1 && a->charge == 0) {
            if (!a->aromatic && hdeg == 1 && h_att == 2 && !is_amide_or_sulfonamide_n(mol, i)) {
                /* Primary aromatic amine (aniline-type UGT N-glucuronidation) */
                for (int k = 0; k < a->num_neighbors; k++) {
                    if (mol->atoms[a->neighbors[k]].aromatic) { ugt_sites++; break; }
                }
            } else if (is_acidic_atom(mol, i)) {
                /* Tetrazole NH or acylsulfonamide NH */
                ugt_sites++;
            } else if (a->aromatic && a->ring_count > 0) {
                /* Indole/indazole/benzimidazole-like aromatic NH */
                ugt_sites++;
            }
        }

        /* Non-carboxylic acidic bioisosteres */
        if (is_sulfonyl_sulfur(mol, i) || is_phosphoryl_p(mol, i)) {
            if (has_acidic_oxygen(mol, a)) bioisostere_acids++;
        } else if (a->element == ELEM_B && !a->aromatic) {
            int oh = 0;
            for (int k = 0; k < a->num_neighbors; k++) {
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (nb->element == ELEM_O && heavy_degree(mol, nb) == 1 &&
                    (attached_h(mol, nb) >= 1 || nb->charge == -1)) oh++;
            }
            if (oh >= 2) bioisostere_acids++; /* Boronic acid */
        } else if (a->element == ELEM_N && is_amide_or_sulfonamide_n(mol, i)) {
            /* Acylsulfonamide -SO2-NH-C(=O)- or hydroxamic acid -C(=O)-NH-OH */
            bool has_so2 = false, has_co = false, has_noh = false;
            for (int k = 0; k < a->num_neighbors; k++) {
                int nb = a->neighbors[k];
                const atom_t* na = &mol->atoms[nb];
                if (is_sulfonyl_sulfur(mol, nb)) has_so2 = true;
                if (is_carbonyl_carbon(mol, nb)) has_co = true;
                if (na->element == ELEM_O && heavy_degree(mol, na) == 1 &&
                    (attached_h(mol, na) >= 1 || na->charge == -1)) has_noh = true;
            }
            if ((has_so2 && has_co && (h_att >= 1 || a->charge == -1)) || (has_co && has_noh)) {
                bioisostere_acids++;
            }
        }

        /* Esterase (CES1/CES2) hydrolysis sites:
         * Carboxylic ester, lactone, carbonate, aryl carbamate, thioester, phosphate ester */
        if (a->element == ELEM_C && !a->aromatic && is_carbonyl_carbon(mol, i) &&
            !is_carboxylic_acid_carbon(mol, i)) {
            int ester_o = 0, ester_s = 0, n_nbs = 0, aryl_o = 0;
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (b->aromatic || bond_base_type(b->type) != BOND_SINGLE) continue;
                if (nb->element == ELEM_O && heavy_degree(mol, nb) == 2) {
                    ester_o++;
                    for (int j = 0; j < nb->num_neighbors; j++) {
                        int other = nb->neighbors[j];
                        if (other != i && mol->atoms[other].aromatic) aryl_o++;
                    }
                } else if (nb->element == ELEM_S && heavy_degree(mol, nb) == 2) {
                    ester_s++;
                } else if (nb->element == ELEM_N) {
                    n_nbs++;
                }
            }
            if ((ester_o >= 1 && n_nbs == 0) || ester_s >= 1 || (n_nbs >= 1 && aryl_o >= 1)) {
                esterase_sites++;
            }
        } else if (a->element == ELEM_P && is_phosphoryl_p(mol, i)) {
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (bond_base_type(b->type) == BOND_SINGLE && nb->element == ELEM_O && heavy_degree(mol, nb) == 2) {
                    esterase_sites++;
                    break;
                }
            }
        }

        /* Aldehyde Oxidase (AO): unsubstituted aromatic cH ortho to pyridine-type =N- */
        if (a->element == ELEM_C && a->aromatic && h_att == 1) {
            bool ortho_aza = false;
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (b->in_ring && nb->element == ELEM_N && nb->aromatic &&
                    nb->pi_electrons == 1 && attached_h(mol, nb) == 0 && nb->charge == 0) {
                    ortho_aza = true;
                    break;
                }
            }
            if (ortho_aza) ao_sites++;
        }

        /* CYP Aromatic Hydroxylation: accessible, non-deactivated 6-ring aromatic cH */
        if (a->element == ELEM_C && a->aromatic && h_att == 1 && a->ring_count > 0) {
            bool eligible_ring = false;
            bool deactivated = false;
            for (int r = 0; r < mol->num_rings; r++) {
                const ring_t* ring = &mol->rings[r];
                if (!ring->aromatic || ring->size != 6) continue;
                bool in_r = false;
                for (int k = 0; k < ring->size; k++) {
                    if (ring->atoms[k] == i) { in_r = true; break; }
                }
                if (!in_r) continue;
                eligible_ring = true;
                if (is_ring_strongly_deactivated(mol, r)) deactivated = true;
            }
            if (eligible_ring && !deactivated) {
                int ortho_blocked = 0;
                for (int k = 0; k < a->num_neighbors; k++) {
                    const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                    const atom_t* nb = &mol->atoms[a->neighbors[k]];
                    if (b->in_ring && nb->aromatic && heavy_degree(mol, nb) >= 3) {
                        ortho_blocked++;
                    }
                }
                if (ortho_blocked < 2) cyp_arom_oh++;
            }
        }

        /* CYP sp3 C-H oxidation sites: O-dealkylation, N-dealkylation, benzylic/allylic */
        if (a->element == ELEM_C && !a->aromatic && h_att >= 1 &&
            a->num_neighbors + a->implicit_h_count == 4) {
            bool alpha_ether = false;
            bool alpha_n = false;
            bool benz_or_allyl = false;
            for (int k = 0; k < a->num_neighbors; k++) {
                int nbi = a->neighbors[k];
                const atom_t* nb = &mol->atoms[nbi];
                if (nb->element == ELEM_H) continue;
                if (nb->element == ELEM_O && !nb->aromatic && heavy_degree(mol, nb) == 2) {
                    /* Ether R-O-CH (exclude ester acyl-O) */
                    bool is_ester_o = false;
                    for (int j = 0; j < nb->num_neighbors; j++) {
                        if (nb->neighbors[j] != i && is_carbonyl_carbon(mol, nb->neighbors[j])) {
                            is_ester_o = true;
                        }
                    }
                    if (!is_ester_o) alpha_ether = true;
                } else if (nb->element == ELEM_N && !is_nitro_n(mol, nbi) &&
                           !is_amide_or_sulfonamide_n(mol, nbi)) {
                    alpha_n = true;
                } else if (nb->element == ELEM_C) {
                    if (nb->aromatic) {
                        benz_or_allyl = true;
                    } else {
                        for (int j = 0; j < nb->num_neighbors; j++) {
                            const bond_t* nb_b = &mol->bonds[nb->neighbor_bonds[j]];
                            const atom_t* nb2 = &mol->atoms[nb->neighbors[j]];
                            if (!nb_b->aromatic && nb_b->type == BOND_DOUBLE &&
                                nb2->element == ELEM_C) {
                                benz_or_allyl = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (alpha_ether) cyp_odealk++;
            if (alpha_n) cyp_ndealk++;
            if (benz_or_allyl) cyp_benz_allyl++;
        }

        /* FMO / CYP Heteroatom S/N/P oxidation sites */
        if (a->element == ELEM_S && !a->aromatic && a->charge == 0) {
            int oxo = count_bonded_double_o_or_s(mol, i);
            if ((hdeg == 2 && oxo == 0) || (hdeg == 3 && oxo == 1)) {
                /* Thioether R-S-R or sulfoxide R-S(=O)-R */
                bool has_oh = false;
                for (int k = 0; k < a->num_neighbors; k++) {
                    const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                    const atom_t* nb = &mol->atoms[a->neighbors[k]];
                    if (bond_base_type(b->type) == BOND_SINGLE && nb->element == ELEM_O) has_oh = true;
                }
                if (!has_oh) cyp_het_ox++;
            }
        } else if (a->element == ELEM_N && !a->aromatic && a->charge == 0 &&
                   hdeg == 3 && h_att == 0 && alkyl_or_amidine_nitrogen(mol, a)) {
            /* Tertiary aliphatic amine -> N-oxide */
            cyp_het_ox++;
        } else if (a->element == ELEM_P && !a->aromatic && a->charge == 0 &&
                   hdeg == 3 && !is_phosphoryl_p(mol, i)) {
            cyp_het_ox++;
        }
    }

    /* Count tetrazole rings (1 per tetrazole ring for BioisostereAcidCount) */
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->size == 5 && ring->aromatic) {
            int n_cnt = 0, nh_or_neg = 0;
            for (int k = 0; k < ring->size; k++) {
                const atom_t* a = &mol->atoms[ring->atoms[k]];
                if (a->element == ELEM_N) {
                    n_cnt++;
                    if (attached_h(mol, a) >= 1 || a->charge == -1) nh_or_neg++;
                }
            }
            if (n_cnt == 4 && nh_or_neg >= 1) bioisostere_acids++;
        }
    }

    /* ---- 5. Crystal Packing, Conjugation, Aliphatic Chain, Biaryl & Macrocycles ---- */

    /* Largest connected pi-conjugated network */
    int max_conj = 0;
    memset(visited, 0, (size_t)heavy * sizeof(*visited));
    for (int s = 0; s < heavy; s++) {
        if (visited[s] || !conjugated_atom(mol, &mol->atoms[h2a[s]])) continue;
        int head = 0, tail = 0;
        visited[s] = true;
        queue[tail++] = s;
        while (head < tail) {
            int cur = queue[head++];
            const atom_t* a = &mol->atoms[h2a[cur]];
            for (int k = 0; k < a->num_neighbors; k++) {
                int nbi = a->neighbors[k];
                int hnb = a2h[nbi];
                if (hnb >= 0 && !visited[hnb] &&
                    conjugated_bond(mol, &mol->bonds[a->neighbor_bonds[k]])) {
                    visited[hnb] = true;
                    queue[tail++] = hnb;
                }
            }
        }
        if (tail > max_conj) max_conj = tail;
    }

    /* The induced acyclic sp3 carbon graph is a forest. Each path in
     * it is unique even in the full graph, so we can reuse its distances
     * for both sweeps of the tree diameter. */
    int longest_aliph = 0;
    for (int i = 0; i < heavy; i++) {
        const atom_t* a = &mol->atoms[h2a[i]];
        visited[i] = a->element != ELEM_C || a->ring_count || local_hybridization(mol, a) != 3;
    }
    for (int s = 0; s < heavy; s++) {
        if (visited[s]) continue;
        const int16_t* ds = dist + (size_t)s * heavy;
        int far = s, tail = 0;
        visited[s] = true;
        queue[tail++] = s;
        for (int head = 0; head < tail; head++) {
            int u = queue[head];
            if (ds[u] > ds[far]) far = u;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int w = g->adj_to[e];
                if (visited[w]) continue;
                visited[w] = true;
                queue[tail++] = w;
            }
        }
        const int16_t* df = dist + (size_t)far * heavy;
        for (int k = 0; k < tail; k++) {
            int length = df[queue[k]] + 1;
            if (length > longest_aliph) longest_aliph = length;
        }
    }

    /* Biaryl axes & ortho-substituted biaryls */
    int biaryl = 0;
    int ortho_biaryl = 0;
    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t* bond = &mol->bonds[b];
        if (bond->in_ring || bond->aromatic || bond_base_type(bond->type) != BOND_SINGLE) continue;
        int u = bond->atom1, w = bond->atom2;
        if (!mol->atoms[u].aromatic || !mol->atoms[w].aromatic) continue;
        biaryl++;
        if (has_ortho_substituent(mol, &mol->atoms[u]) ||
            has_ortho_substituent(mol, &mol->atoms[w])) ortho_biaryl++;
    }

    /* Largest macrocycle ring size (>= 12) */
    int max_macro = 0;
    for (int r = 0; r < mol->num_rings; r++) {
        if (mol->rings[r].size >= 12 && mol->rings[r].size > max_macro) {
            max_macro = mol->rings[r].size;
        }
    }

    /* Store all 34 outputs */
    v[AE_IMHB_5RingCount].i = imhb5;
    v[AE_IMHB_6RingCount].i = imhb6;
    v[AE_ShieldedDonorFraction].d = total_donors > 0
        ? (double)shielded_donors / (double)total_donors : 0.0;
    v[AE_ExposedDonorCount].i = total_donors - shielded_donors;
    v[AE_PolarAtomMeanShielding].d = polar_no_count > 0
        ? polar_shield_sum / (double)polar_no_count : 0.0;

    v[AE_HydrophobicPolarSegregation].d = segregation;
    v[AE_PolarClusterMaxSize].i = max_polar_cluster;
    v[AE_HydrophobicPatchMaxSize].i = max_hydro_patch;
    v[AE_HydrophobicPatchCount].i = hydro_patch_count;
    v[AE_MaxPolarSeparation].i = max_polar_sep;
    v[AE_MaxHydrophobicSpan].i = max_hydro_span;

    v[AE_BasicToAromMinDist].i = basic_to_arom_min < 0 ? 0 : basic_to_arom_min;
    v[AE_BasicToAromSpanCount].i = basic_to_arom_rings;
    v[AE_AcidToBaseMinDist].i = acid_to_base_min;
    v[AE_BasicNitrogenMaxShielding].i = basic_max_shield;
    v[AE_LysosomalTrappingBaseCount].i = lysosomal_bases;

    v[AE_UGTGlucuronidationSites].i = ugt_sites;
    v[AE_EsteraseHydrolysisSites].i = esterase_sites;
    v[AE_AldehydeOxidaseSites].i = ao_sites;
    v[AE_CYP_O_DealkylationSites].i = cyp_odealk;
    v[AE_CYP_N_DealkylationSites].i = cyp_ndealk;
    v[AE_CYP_AromaticHydroxylationSites].i = cyp_arom_oh;
    v[AE_CYP_BenzylicAllylicSites].i = cyp_benz_allyl;
    v[AE_CYP_HeteroatomOxidationSites].i = cyp_het_ox;

    v[AE_MaxConjugatedSystemSize].i = max_conj;
    v[AE_LongestAliphaticChain].i = longest_aliph;
    v[AE_BiarylAxisCount].i = biaryl;
    v[AE_OrthoSubstitutedBiarylCount].i = ortho_biaryl;
    v[AE_AmideNHCount].i = amide_nh;
    v[AE_QuaternaryAmmoniumCount].i = quat_n;
    v[AE_FluorineAromaticCount].i = f_arom;
    v[AE_CF3GroupCount].i = cf3_cnt;
    v[AE_BioisostereAcidCount].i = bioisostere_acids;
    v[AE_MacrocycleRingSize].i = max_macro;

    free(queue);
    free(is_donor); free(is_acc); free(donor_shielded);
    free(is_polar); free(is_apolar); free(is_basic);
    free(is_acid); free(visited);
    return CCHEM_OK;
}

static cchem_status_t adme_ext_value(const molecule_t* mol, int index,
                                     descriptor_value_t* value) {
    static _Thread_local adme_ext_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;

    if (!mol || !value || index < 0 || index >= NUM_ADME_EXT_DESCRIPTORS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        cchem_status_t status = compute_adme_ext(mol, &cache);
        if (status != CCHEM_OK) return status;
        owner = mol;
        generation = token;
    }
    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_ae_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return adme_ext_value(mol, AE_##col, value); \
}
ADME_EXT_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_adme_ext(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_ae_##col },
    static const descriptor_def_t defs[] = { ADME_EXT_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_ADME_EXT_DESCRIPTORS,
                   "ADME extended descriptor count mismatch");
    for (int i = 0; i < NUM_ADME_EXT_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
