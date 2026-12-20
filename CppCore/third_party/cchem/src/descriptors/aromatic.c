/* Aromatic ring topology and atom-property partitions. Fully aromatic
 * cycles are vertices of the fusion graph. Connect cycles that share
 * bonds, excluding single biaryl links and spiro junctions. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "charges.h"
#include "chemistry.h"
#include "distances.h"
#include "fast_linalg.h"
#include "properties.h"

enum { NUM_AROM_DESCRIPTORS = 64 };

typedef struct {
    int membership, attachments;
    bool spiro;
} position_t;

typedef struct {
    int count, isolated, fused2, fused3, fused4, bridged, mixed, max_size;
    int carbon, hetero_mix, naphthalene, anthracene, phenanthrene;
    int positions[4], spiro, degree;
    double mean_distance, clustering;
} topology_t;

static int shared_edge(const ring_t* a, const ring_t* b) {
    for (int i = 0; i < a->size; i++)
        for (int j = 0; j < b->size; j++)
            if (a->bonds[i] == b->bonds[j]) return i;
    return -1;
}

static void component(topology_t* t, const ring_t** rings, const uint8_t* edges,
                      const int* ids, int size) {
    if (t->max_size < size) t->max_size = size;
    if (size == 1) {
        t->isolated++;
        return;
    }
    t->fused2 += size == 2;
    t->fused3 += size == 3;
    t->fused4 += size >= 4;
    int five = 0, six = 0, degree = 0, center = -1;
    bool bridged = false;
    for (int i = 0; i < size; i++) {
        int u = ids[i], d = 0;
        five += rings[u]->size == 5;
        six += rings[u]->size == 6;
        for (int j = 0; j < size; j++) {
            int overlap = edges[u*t->count + ids[j]];
            bridged |= overlap > 1;
            d += overlap > 0;
        }
        if (d == 2) center = i;
        degree += d;
    }
    t->degree += degree;
    t->bridged += bridged;
    t->mixed += five && six;
    t->naphthalene += size == 2 && six == 2;
    if (size != 3 || six != 3 || degree != 4 || bridged || center < 0) return;
    const ring_t* r = rings[ids[center]];
    int j = shared_edge(r, rings[ids[(center+1)%3]]);
    int k = shared_edge(r, rings[ids[(center+2)%3]]);
    int gap = abs(j-k);
    t->anthracene += gap == 3;
    t->phenanthrene += gap == 2 || gap == 4;
}

static bool analyze_rings(const molecule_t* mol, position_t* atoms, topology_t* t) {
    const ring_t* rings[MAX_RINGS];
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        if (!r->aromatic) continue;
        rings[t->count++] = r;
        element_t hetero = ELEM_UNKNOWN;
        bool mixed = false;
        for (int k = 0; k < r->size; k++) {
            int j = r->atoms[k];
            atoms[j].membership++;
            element_t e = mol->atoms[j].element;
            if (e != ELEM_C) {
                mixed |= hetero != ELEM_UNKNOWN && e != hetero;
                hetero = e;
            }
            if (r->size != 6 || !atoms[j].attachments) continue;
            for (int l = 0; l < k; l++) {
                if (!atoms[r->atoms[l]].attachments) continue;
                int gap = k-l;
                t->positions[gap > 3 ? 6-gap : gap]++;
            }
        }
        t->carbon += hetero == ELEM_UNKNOWN;
        t->hetero_mix += mixed;
    }
    int n = t->count;
    if (n <= 1) {
        t->isolated = t->max_size = n;
        return true;
    }
    fast_graph_t* g = fast_graph_get(mol);
    if (!g || !fast_graph_ensure_bfs(g)) return false;
    int nh = g->n;

    uint8_t stack_edges[16 * 16];
    int stack_bond_ids[256];
    uint8_t* edges = (n <= 16) ? stack_edges : calloc((size_t)n * (size_t)n, sizeof(*edges));
    int* bond_ids = (mol->num_bonds <= 256)
        ? stack_bond_ids
        : calloc((size_t)(mol->num_bonds > 0 ? mol->num_bonds : 1), sizeof(*bond_ids));
    if (!edges || !bond_ids) {
        if (edges && edges != stack_edges) free(edges);
        if (bond_ids && bond_ids != stack_bond_ids) free(bond_ids);
        return false;
    }
    if (edges == stack_edges) memset(edges, 0, (size_t)n * (size_t)n * sizeof(*edges));
    if (bond_ids == stack_bond_ids && mol->num_bonds > 0)
        memset(bond_ids, 0, (size_t)mol->num_bonds * sizeof(*bond_ids));

    int pairs = 0;
    double length = 0;
    for (int i = 0; i < n-1; i++) {
        const ring_t* r = rings[i];
        for (int k = 0; k < r->size; k++) bond_ids[r->bonds[k]] = i+1;
        for (int j = i+1; j < n; j++) {
            const ring_t* s = rings[j];
            int common = 0, last = -1, bonds = 0, d = mol->num_atoms;
            for (int k = 0; k < s->size; k++) {
                int x = s->atoms[k];
                int hx = g->a2h[x];
                int dx = mol->num_atoms;
                if (hx >= 0) {
                    for (int m = 0; m < r->size; m++) {
                        int hy = g->a2h[r->atoms[m]];
                        if (hy < 0) continue;
                        int dr = g->dist[(size_t)hy * (size_t)nh + (size_t)hx];
                        if (dr < dx) {
                            dx = dr;
                            if (dx <= 0) break;
                        }
                    }
                } else {
                    dx = -1;
                }
                if (dx == 0) { common++; last = x; }
                if (dx < d) d = dx;
                bonds += bond_ids[s->bonds[k]] == i+1;
            }
            if (d > 0) {
                length += d;
                pairs++;
            }
            if (common == 1 && !atoms[last].spiro) {
                atoms[last].spiro = true;
                t->spiro++;
            }
            edges[i*n+j] = edges[j*n+i] = (uint8_t)bonds;
        }
    }
    t->mean_distance = pairs ? length / pairs : 0;
    bool visited[MAX_RINGS] = {false};
    int ids[MAX_RINGS];
    int64_t triples = 0, closed = 0;
    for (int i = 0; i < n; i++) {
        if (visited[i]) continue;
        int tail = 1;
        ids[0] = i;
        visited[i] = true;
        for (int h = 0; h < tail; h++) {
            int u = ids[h];
            for (int j = 0; j < n; j++) {
                if (!edges[u*n+j]) continue;
                if (!visited[j]) {
                    visited[j] = true;
                    ids[tail++] = j;
                }
                for (int k = 0; k < j; k++) {
                    if (!edges[u*n+k]) continue;
                    triples++;
                    closed += edges[j*n+k] != 0;
                }
            }
        }
        component(t, rings, edges, ids, tail);
    }
    t->clustering = triples ? (double)closed / triples : 0;
    if (bond_ids != stack_bond_ids) free(bond_ids);
    if (edges != stack_edges) free(edges);
    return true;
}

int descriptors_compute_aromatic_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    int n = 0, heavy = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        n += mol->atoms[i].aromatic;
        heavy += mol->atoms[i].element != ELEM_H;
    }
    if (!n) {
        memset(values, 0, NUM_AROM_DESCRIPTORS * sizeof(*values));
        return NUM_AROM_DESCRIPTORS;
    }
    const distance_stats_t* stats = distance_stats(mol);
    const double* q = gasteiger_charges(mol);
    if (!stats || !q) return -1;
    position_t stack_atoms[128];
    position_t* atoms = (mol->num_atoms <= 128) ? stack_atoms : calloc(mol->num_atoms, sizeof(*atoms));
    if (!atoms) return -1;
    if (atoms == stack_atoms) memset(atoms, 0, (size_t)mol->num_atoms * sizeof(*atoms));
    int bonds = 0, aromatic = 0, biaryl = 0;
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        const atom_t* a = &mol->atoms[b->atom1];
        const atom_t* x = &mol->atoms[b->atom2];
        if (a->element == ELEM_H || x->element == ELEM_H) continue;
        bonds++;
        aromatic += b->aromatic;
        if (b->in_ring) continue;
        atoms[b->atom1].attachments += a->aromatic;
        atoms[b->atom2].attachments += x->aromatic;
        biaryl += a->aromatic && x->aromatic && bond_get_order(b) == 1;
    }
    topology_t t = {0};
    if (!analyze_rings(mol, atoms, &t)) {
        if (atoms != stack_atoms) free(atoms);
        return -1;
    }
    int terminal = 0, branch = 0, shared = 0, conn[4] = {0};
    int nitrogen = 0, oxygen = 0, sulfur = 0, pi = 0, substituted = 0, attachments = 0;
    double mass = 0, all_mass = 0, area = 0, all_area = 0, overlap = 0, volume = 0;
    double en = 0, en_sq = 0, pol = 0, ip = 0, ea = 0, pos = 0, neg = 0;
    double estate = 0, low = INFINITY, high = -INFINITY;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        double m = atom_mass(a, false);
        double surface = labute_atom_area(mol, a, &overlap);
        all_area += surface;
        all_mass += m;
        if (!a->aromatic) continue;
        area += surface;
        mass += m;
        volume += mcgowan_atom_volume(a);
        terminal += attached_h(mol, a) > 0;
        branch += heavy_degree(mol, a) >= 3;
        shared += atoms[i].membership >= 2;
        attachments += atoms[i].attachments;
        substituted += atoms[i].attachments > 0;
        int degree = 0;
        for (int j = 0; j < a->num_neighbors; j++) {
            const atom_t* x = &mol->atoms[a->neighbors[j]];
            degree += !x->aromatic && x->element != ELEM_H;
        }
        conn[degree < 3 ? degree : 3]++;
        nitrogen += a->element == ELEM_N;
        oxygen += a->element == ELEM_O;
        sulfur += a->element == ELEM_S;
        const elem_props_t* p = get_elem_props(a->element);
        en += p->en;
        en_sq += p->en * p->en;
        pol += p->polz;
        ip += p->ie;
        ea += p->ea;
        pi += a->pi_electrons;
        if (q[i] > 0) pos += q[i];
        else neg += q[i];
        double e = stats->estate[i];
        estate += e;
        if (e < low) low = e;
        if (e > high) high = e;
    }
    if (atoms != stack_atoms) free(atoms);
    all_area += labute_h_area(overlap);
    double total_volume = mcgowan_volume(mol);
    double total_weight = molecule_calc_weight(mol);
    double variance = en_sq / n - (en/n)*(en/n);
    aromatic_motifs_t m = aromatic_motifs(mol);
    double v[] = {
        m.benzene, m.pyridine, m.pyrimidine, m.pyrrole, m.furan, m.thiophene, m.imidazole,
        t.fused2, t.fused3, t.fused4, biaryl, t.isolated, t.bridged, t.mixed, t.carbon, t.count - t.carbon,
        t.fused2 + t.fused3 + t.fused4, t.naphthalene, t.anthracene, t.phenanthrene,
        heavy ? (double)n / heavy : 0, bonds ? (double)aromatic / bonds : 0, all_area ? area / all_area : 0,
        total_volume ? volume / total_volume : 0, all_mass ? mass / all_mass : 0, terminal, branch, shared, n - shared,
        conn[1], conn[2], conn[3], nitrogen, oxygen, sulfur, t.hetero_mix,
        en, en / n, variance < 0 ? 0 : variance, pol, pol / n, pos + neg, pos, neg,
        estate, estate / n, low, high, ip, ea, total_weight ? mass / total_weight : 0, pi,
        biaryl, t.count ? (double)t.degree / t.count : 0, t.max_size, t.spiro, t.mean_distance, t.clustering,
        substituted, n - substituted, attachments, t.positions[1], t.positions[2], t.positions[3]
    };
    _Static_assert(sizeof(v) / sizeof(*v) == NUM_AROM_DESCRIPTORS, "Aromatic count mismatch");
    for (int i = 0; i < NUM_AROM_DESCRIPTORS; i++) values[i].d = v[i];
    return NUM_AROM_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_aromatic_all, NUM_AROM_DESCRIPTORS)

#define DEFINE_AROM_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

/* Ring Classification (20) */
DEFINE_AROM_FUNC(arom_benzene, 0)
DEFINE_AROM_FUNC(arom_pyridine, 1)
DEFINE_AROM_FUNC(arom_pyrimidine, 2)
DEFINE_AROM_FUNC(arom_pyrrole, 3)
DEFINE_AROM_FUNC(arom_furan, 4)
DEFINE_AROM_FUNC(arom_thiophene, 5)
DEFINE_AROM_FUNC(arom_imidazole, 6)
DEFINE_AROM_FUNC(arom_fused2, 7)
DEFINE_AROM_FUNC(arom_fused3, 8)
DEFINE_AROM_FUNC(arom_fused4plus, 9)
DEFINE_AROM_FUNC(arom_biphenyl, 10)
DEFINE_AROM_FUNC(arom_isolated, 11)
DEFINE_AROM_FUNC(arom_bridged, 12)
DEFINE_AROM_FUNC(arom_mixed56, 13)
DEFINE_AROM_FUNC(arom_allcarbon, 14)
DEFINE_AROM_FUNC(arom_heterocyclic, 15)
DEFINE_AROM_FUNC(arom_polycyclic, 16)
DEFINE_AROM_FUNC(arom_naphthalene, 17)
DEFINE_AROM_FUNC(arom_anthracene, 18)
DEFINE_AROM_FUNC(arom_phenanthrene, 19)

/* Density & Distribution (16) */
DEFINE_AROM_FUNC(arom_dens_atoms, 20)
DEFINE_AROM_FUNC(arom_dens_bonds, 21)
DEFINE_AROM_FUNC(arom_dens_surface, 22)
DEFINE_AROM_FUNC(arom_dens_volume, 23)
DEFINE_AROM_FUNC(arom_dens_mass, 24)
DEFINE_AROM_FUNC(arom_dist_terminal, 25)
DEFINE_AROM_FUNC(arom_dist_branch, 26)
DEFINE_AROM_FUNC(arom_dist_core, 27)
DEFINE_AROM_FUNC(arom_dist_periphery, 28)
DEFINE_AROM_FUNC(arom_conn_deg1, 29)
DEFINE_AROM_FUNC(arom_conn_deg2, 30)
DEFINE_AROM_FUNC(arom_conn_deg3, 31)
DEFINE_AROM_FUNC(arom_hetero_n, 32)
DEFINE_AROM_FUNC(arom_hetero_o, 33)
DEFINE_AROM_FUNC(arom_hetero_s, 34)
DEFINE_AROM_FUNC(arom_hetero_mix, 35)

/* Electronic Properties (16) */
DEFINE_AROM_FUNC(arom_chi_sum, 36)
DEFINE_AROM_FUNC(arom_chi_mean, 37)
DEFINE_AROM_FUNC(arom_chi_var, 38)
DEFINE_AROM_FUNC(arom_pol_sum, 39)
DEFINE_AROM_FUNC(arom_pol_mean, 40)
DEFINE_AROM_FUNC(arom_charge_sum, 41)
DEFINE_AROM_FUNC(arom_charge_pos, 42)
DEFINE_AROM_FUNC(arom_charge_neg, 43)
DEFINE_AROM_FUNC(arom_estate_sum, 44)
DEFINE_AROM_FUNC(arom_estate_mean, 45)
DEFINE_AROM_FUNC(arom_estate_min, 46)
DEFINE_AROM_FUNC(arom_estate_max, 47)
DEFINE_AROM_FUNC(arom_ip_sum, 48)
DEFINE_AROM_FUNC(arom_ea_sum, 49)
DEFINE_AROM_FUNC(arom_mass_frac, 50)
DEFINE_AROM_FUNC(arom_pi_elec, 51)

/* Topology (12) */
DEFINE_AROM_FUNC(arom_topo_bridges, 52)
DEFINE_AROM_FUNC(arom_topo_fusiondeg, 53)
DEFINE_AROM_FUNC(arom_topo_maxfused, 54)
DEFINE_AROM_FUNC(arom_topo_spiro, 55)
DEFINE_AROM_FUNC(arom_topo_distance, 56)
DEFINE_AROM_FUNC(arom_topo_clustering, 57)
DEFINE_AROM_FUNC(arom_topo_peripheral, 58)
DEFINE_AROM_FUNC(arom_topo_core, 59)
DEFINE_AROM_FUNC(arom_topo_substitution, 60)
DEFINE_AROM_FUNC(arom_topo_ortho, 61)
DEFINE_AROM_FUNC(arom_topo_meta, 62)
DEFINE_AROM_FUNC(arom_topo_para, 63)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_AROM(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_aromatic(void) {
    /* Ring Classification */
    REGISTER_AROM("Arom_Benzene", "Pure benzene rings", desc_arom_benzene);
    REGISTER_AROM("Arom_Pyridine", "Pyridine-like rings", desc_arom_pyridine);
    REGISTER_AROM("Arom_Pyrimidine", "Pyrimidine-like rings", desc_arom_pyrimidine);
    REGISTER_AROM("Arom_Pyrrole", "Pyrrole-like rings", desc_arom_pyrrole);
    REGISTER_AROM("Arom_Furan", "Furan-like rings", desc_arom_furan);
    REGISTER_AROM("Arom_Thiophene", "Thiophene-like rings", desc_arom_thiophene);
    REGISTER_AROM("Arom_Imidazole", "Imidazole-like rings", desc_arom_imidazole);
    REGISTER_AROM("Arom_Fused2", "2-ring fused aromatic systems", desc_arom_fused2);
    REGISTER_AROM("Arom_Fused3", "3-ring fused aromatic systems", desc_arom_fused3);
    REGISTER_AROM("Arom_Fused4Plus", "4+ ring fused aromatic systems", desc_arom_fused4plus);
    REGISTER_AROM("Arom_Biphenyl", "Biphenyl-like connected aromatics", desc_arom_biphenyl);
    REGISTER_AROM("Arom_Isolated", "Isolated aromatic rings", desc_arom_isolated);
    REGISTER_AROM("Arom_Bridged", "Aromatic systems with multibond fusions", desc_arom_bridged);
    REGISTER_AROM("Arom_Mixed5_6", "Mixed 5-6 fused aromatics", desc_arom_mixed56);
    REGISTER_AROM("Arom_AllCarbon", "All-carbon aromatic rings", desc_arom_allcarbon);
    REGISTER_AROM("Arom_Heterocyclic", "Heteroatom aromatic rings", desc_arom_heterocyclic);
    REGISTER_AROM("Arom_Polycyclic", "Polycyclic aromatic systems", desc_arom_polycyclic);
    REGISTER_AROM("Arom_NaphthaleneL", "Naphthalene-like systems", desc_arom_naphthalene);
    REGISTER_AROM("Arom_AnthraceneL", "Anthracene-like systems", desc_arom_anthracene);
    REGISTER_AROM("Arom_PhenanthreneL", "Phenanthrene-like systems", desc_arom_phenanthrene);

    /* Density & Distribution */
    REGISTER_AROM("AromDens_Atoms", "Aromatic atoms / heavy atoms", desc_arom_dens_atoms);
    REGISTER_AROM("AromDens_Bonds", "Aromatic bonds / total bonds", desc_arom_dens_bonds);
    REGISTER_AROM("AromDens_Surface", "Aromatic Labute area / total Labute area", desc_arom_dens_surface);
    REGISTER_AROM("AromDens_Volume", "Aromatic McGowan volume / total volume", desc_arom_dens_volume);
    REGISTER_AROM("AromDens_Mass", "Aromatic mass / heavy-atom mass", desc_arom_dens_mass);
    REGISTER_AROM("AromDist_Terminal", "H-bearing aromatic atoms", desc_arom_dist_terminal);
    REGISTER_AROM("AromDist_Branch", "Aromatic atoms of heavy degree >= 3", desc_arom_dist_branch);
    REGISTER_AROM("AromDist_Core", "Atoms in multiple aromatic rings", desc_arom_dist_core);
    REGISTER_AROM("AromDist_Periphery", "Aromatic atoms outside ring fusions", desc_arom_dist_periphery);
    REGISTER_AROM("AromConn_Deg1", "Aromatic with 1 non-arom neighbor", desc_arom_conn_deg1);
    REGISTER_AROM("AromConn_Deg2", "Aromatic with 2 non-arom neighbors", desc_arom_conn_deg2);
    REGISTER_AROM("AromConn_Deg3", "Aromatic with 3+ non-arom neighbors", desc_arom_conn_deg3);
    REGISTER_AROM("AromHetero_N", "N atoms in aromatic rings", desc_arom_hetero_n);
    REGISTER_AROM("AromHetero_O", "O atoms in aromatic rings", desc_arom_hetero_o);
    REGISTER_AROM("AromHetero_S", "S atoms in aromatic rings", desc_arom_hetero_s);
    REGISTER_AROM("AromHetero_Mix", "Mixed heteroatom aromatic rings", desc_arom_hetero_mix);

    /* Electronic Properties */
    REGISTER_AROM("AromChi_Sum", "Sum of EN for aromatic atoms", desc_arom_chi_sum);
    REGISTER_AROM("AromChi_Mean", "Mean EN of aromatic atoms", desc_arom_chi_mean);
    REGISTER_AROM("AromChi_Var", "Variance of aromatic EN", desc_arom_chi_var);
    REGISTER_AROM("AromPol_Sum", "Sum of polarizability (aromatic)", desc_arom_pol_sum);
    REGISTER_AROM("AromPol_Mean", "Mean polarizability (aromatic)", desc_arom_pol_mean);
    REGISTER_AROM("AromCharge_Sum", "Sum of partial charges (aromatic)", desc_arom_charge_sum);
    REGISTER_AROM("AromCharge_Pos", "Positive charge on aromatic", desc_arom_charge_pos);
    REGISTER_AROM("AromCharge_Neg", "Negative charge on aromatic", desc_arom_charge_neg);
    REGISTER_AROM("AromEState_Sum", "Sum of E-State (aromatic)", desc_arom_estate_sum);
    REGISTER_AROM("AromEState_Mean", "Mean E-State (aromatic)", desc_arom_estate_mean);
    REGISTER_AROM("AromEState_Min", "Min E-State (aromatic)", desc_arom_estate_min);
    REGISTER_AROM("AromEState_Max", "Max E-State (aromatic)", desc_arom_estate_max);
    REGISTER_AROM("AromIP_Sum", "Sum of IP (aromatic)", desc_arom_ip_sum);
    REGISTER_AROM("AromEA_Sum", "Sum of EA (aromatic)", desc_arom_ea_sum);
    REGISTER_AROM("AromMass_Frac", "Aromatic atom mass / molecular weight", desc_arom_mass_frac);
    REGISTER_AROM("AromPiElec", "Pi electrons in aromatic system", desc_arom_pi_elec);

    /* Topology */
    REGISTER_AROM("AromTopo_Bridges", "Bonds connecting aromatic systems", desc_arom_topo_bridges);
    REGISTER_AROM("AromTopo_FusionDeg", "Avg fusion degree", desc_arom_topo_fusiondeg);
    REGISTER_AROM("AromTopo_MaxFused", "Max rings in fused system", desc_arom_topo_maxfused);
    REGISTER_AROM("AromTopo_SpiroArom", "Spiro junctions in aromatics", desc_arom_topo_spiro);
    REGISTER_AROM("AromTopo_Distance", "Mean closest bond distance of disjoint aromatic rings", desc_arom_topo_distance);
    REGISTER_AROM("AromTopo_Clustering", "Transitivity of aromatic ring fusion graph", desc_arom_topo_clustering);
    REGISTER_AROM("AromTopo_Peripheral", "Aromatic atoms with non-ring attachments", desc_arom_topo_peripheral);
    REGISTER_AROM("AromTopo_Core", "Aromatic atoms without non-ring attachments", desc_arom_topo_core);
    REGISTER_AROM("AromTopo_Substitution", "Non-ring heavy bonds per aromatic endpoint", desc_arom_topo_substitution);
    REGISTER_AROM("AromTopo_OrthoSub", "Ortho-substituted positions", desc_arom_topo_ortho);
    REGISTER_AROM("AromTopo_MetaSub", "Meta-substituted positions", desc_arom_topo_meta);
    REGISTER_AROM("AromTopo_ParaSub", "Para-substituted positions", desc_arom_topo_para);
}
