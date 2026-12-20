/* Bemis-Murcko decomposition on the hydrogen-suppressed graph. Strip
 * leaves to find rings and the linkers connecting them (the 2-core).
 * Separately report the RDKit scaffold, which retains exocyclic =X. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "../canonicalizer/environment.h"

enum { NUM_FRAME_DESCRIPTORS = 40 };
typedef struct {
    int distance, pass, attachments;
    bool core, exocyclic;
} vertex_t;

/* Non-ring components are trees. Two BFS sweeps give the longest
 * path. A terminal tree attached to a core has a unique root, so
 * measure its depth from that root instead. Lengths count atoms. */
static int chain_length(const molecule_t* mol, vertex_t* v, int* queue, int start) {
    int root = -1;
    bool linker = v[start].core;
    for (int pass = 1; pass <= 2; pass++) {
        queue[0] = start;
        v[start].pass = pass;
        v[start].distance = 1;
        int tail = 1;
        for (int head = 0; head < tail; head++) {
            int i = queue[head];
            const atom_t* a = &mol->atoms[i];
            for (int k = 0; k < a->num_neighbors; k++) {
                int j = a->neighbors[k];
                if (mol->atoms[j].element == ELEM_H) continue;
                if (!linker && v[j].core) root = i;
                if (mol->atoms[j].ring_count || v[j].core != linker || v[j].pass >= pass) continue;
                v[j].pass = pass;
                v[j].distance = v[i].distance + 1;
                queue[tail++] = j;
            }
        }
        start = (pass == 1 && root >= 0) ? root : queue[tail-1];
    }
    return v[start].distance;
}

static double ratio(double x, int n) {
    return n ? x/n : 0;
}

int descriptors_compute_framework_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    int n = mol->num_atoms;
    if (n <= 0) {
        memset(values, 0, NUM_FRAME_DESCRIPTORS * sizeof(*values));
        return NUM_FRAME_DESCRIPTORS;
    }
    uint64_t* labels = malloc(n * sizeof(*labels));
    if (!labels) return -1;
    int classes = environment_classes(mol, labels);
    free(labels);
    if (classes < 0) return -1;
    vertex_t* v = calloc(n, sizeof(*v));
    int* queue = malloc(2 * n * sizeof(*queue));
    if (!v || !queue) {
        free(v);
        free(queue);
        return -1;
    }
    int* degree = queue + n;
    int core = molecule_scaffold_degrees(mol, degree, queue);
    for (int i = 0; i < n; i++) {
        v[i].core = degree[i] >= 2;
        v[i].exocyclic = degree[i] == 1;
    }
    int ring_bonds = 0, bridges = 0, linker_bonds = 0, unsaturation = 0;
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        int i = b->atom1, j = b->atom2;
        if (mol->atoms[i].element == ELEM_H || mol->atoms[j].element == ELEM_H) continue;
        if (b->in_ring) {
            ring_bonds++;
            continue;
        }
        v[i].attachments++;
        v[j].attachments++;
        bridges += mol->atoms[i].ring_count && mol->atoms[j].ring_count;
        if (v[i].core && v[j].core) {
            linker_bonds++;
            unsaturation += bond_get_order(b) > 1;
        }
    }
    int low = mol->num_rings ? MAX_RING_SIZE : 0, high = 0, decorated = 0, total = 0;
    double sum = 0, squares = 0;
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        int s = ring->size, groups = 0;
        if (s < low) low = s;
        if (s > high) high = s;
        sum += s;
        squares += s*s;
        for (int j = 0; j < s; j++) groups += v[ring->atoms[j]].attachments;
        decorated += groups > 0;
        total += groups;
    }
    int heavy = 0, ring = 0, scaffold = core, terminal = 0, branch = 0, hetero = 0;
    int linker_hetero = 0, links = 0, chains = 0, sum_links = 0, max_link = 0, max_chain = 0;
    int counts[MAX_NEIGHBORS+1] = {0};
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        heavy++;
        int degree = heavy_degree(mol, a);
        counts[degree]++;
        if (a->ring_count) {
            ring++;
            continue;
        }
        scaffold += v[i].exocyclic;
        terminal += degree == 1;
        branch += degree >= 3;
        hetero += a->element != ELEM_C;
        linker_hetero += v[i].core && a->element != ELEM_C;
        if (v[i].pass) continue;
        int length = chain_length(mol, v, queue, i);
        if (v[i].core) {
            links++;
            sum_links += length;
            if (length > max_link) max_link = length;
        } else {
            chains++;
            if (length > max_chain) max_chain = length;
        }
    }
    free(v);
    free(queue);
    double entropy = 0;
    for (int d = 0; d <= MAX_NEIGHBORS; d++) {
        if (!counts[d]) continue;
        double p = (double)counts[d] / heavy;
        entropy -= p * log(p);
    }
    ring_junctions_t j = ring_junctions(mol);
    int rings = mol->num_rings, chain = heavy-ring;
    double mean = ratio(sum, rings);
    double variance = ratio(squares, rings) - mean*mean;
    double out[] = {
        j.systems, j.fused_pairs, j.spiro, j.bridgeheads, bridges,
        high, low, high-low, mean, variance < 0 ? 0 : variance, ring, ring_bonds,
        core-ring, linker_bonds, max_link, ratio(sum_links, links), chains, max_chain, branch, chain,
        ratio(chain, heavy), ratio(ring, chain), (double)j.systems * (linker_bonds+1) * (branch+1),
        ratio(heavy, j.systems+chains), scaffold, ratio(scaffold, heavy), heavy-scaffold,
        ratio(heavy-scaffold, heavy), hetero, decorated, rings-decorated, core, heavy-core,
        ratio(core, heavy-core), heavy > 1 ? ratio(heavy-classes, heavy-1) : heavy,
        heavy > 1 ? entropy/log(heavy) : 0, linker_hetero, unsaturation, ratio(total, rings), terminal
    };
    _Static_assert(sizeof(out)/sizeof(*out) == NUM_FRAME_DESCRIPTORS, "Framework count mismatch");
    for (int i = 0; i < NUM_FRAME_DESCRIPTORS; i++) values[i].d = out[i];
    return NUM_FRAME_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_framework_all, NUM_FRAME_DESCRIPTORS)

#define DEFINE_FRAME_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

/* Ring System Topology (12) */
DEFINE_FRAME_FUNC(frame_ringsystems, 0)
DEFINE_FRAME_FUNC(frame_fusedpairs, 1)
DEFINE_FRAME_FUNC(frame_spirojunc, 2)
DEFINE_FRAME_FUNC(frame_bridgehead, 3)
DEFINE_FRAME_FUNC(frame_ringbridges, 4)
DEFINE_FRAME_FUNC(frame_maxringsize, 5)
DEFINE_FRAME_FUNC(frame_minringsize, 6)
DEFINE_FRAME_FUNC(frame_ringsizerange, 7)
DEFINE_FRAME_FUNC(frame_meanringsize, 8)
DEFINE_FRAME_FUNC(frame_ringsizevar, 9)
DEFINE_FRAME_FUNC(frame_totalringatoms, 10)
DEFINE_FRAME_FUNC(frame_totalringbonds, 11)

/* Chain/Linker Analysis (12) */
DEFINE_FRAME_FUNC(frame_linkeratoms, 12)
DEFINE_FRAME_FUNC(frame_linkerbonds, 13)
DEFINE_FRAME_FUNC(frame_maxlinkerlen, 14)
DEFINE_FRAME_FUNC(frame_meanlinkerlen, 15)
DEFINE_FRAME_FUNC(frame_terminalchains, 16)
DEFINE_FRAME_FUNC(frame_maxtermlen, 17)
DEFINE_FRAME_FUNC(frame_branchchains, 18)
DEFINE_FRAME_FUNC(frame_chainatoms, 19)
DEFINE_FRAME_FUNC(frame_chaindensity, 20)
DEFINE_FRAME_FUNC(frame_ringchainratio, 21)
DEFINE_FRAME_FUNC(frame_complexity, 22)
DEFINE_FRAME_FUNC(frame_compactness, 23)

/* Scaffold Metrics (16) */
DEFINE_FRAME_FUNC(frame_murckoscaff, 24)
DEFINE_FRAME_FUNC(frame_scaffoldratio, 25)
DEFINE_FRAME_FUNC(frame_sidechainatoms, 26)
DEFINE_FRAME_FUNC(frame_sidechainratio, 27)
DEFINE_FRAME_FUNC(frame_funcatoms, 28)
DEFINE_FRAME_FUNC(frame_decoratedrings, 29)
DEFINE_FRAME_FUNC(frame_nakedrings, 30)
DEFINE_FRAME_FUNC(frame_coresize, 31)
DEFINE_FRAME_FUNC(frame_peripherysize, 32)
DEFINE_FRAME_FUNC(frame_coreperiphratio, 33)
DEFINE_FRAME_FUNC(frame_symmetry, 34)
DEFINE_FRAME_FUNC(frame_topodiversity, 35)
DEFINE_FRAME_FUNC(frame_linkerhetero, 36)
DEFINE_FRAME_FUNC(frame_linkerunsat, 37)
DEFINE_FRAME_FUNC(frame_ringdecoration, 38)
DEFINE_FRAME_FUNC(frame_terminalgroups, 39)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_FRAME(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_framework(void) {
    /* Ring System Topology */
    REGISTER_FRAME("Frame_RingSystems", "Ring systems connected by shared bonds", desc_frame_ringsystems);
    REGISTER_FRAME("Frame_FusedPairs", "Number of fused ring pairs", desc_frame_fusedpairs);
    REGISTER_FRAME("Frame_SpiroJunctions", "Spiro junction count", desc_frame_spirojunc);
    REGISTER_FRAME("Frame_BridgeheadAtoms", "Bridgehead atom count", desc_frame_bridgehead);
    REGISTER_FRAME("Frame_RingBridges", "Bonds connecting ring systems", desc_frame_ringbridges);
    REGISTER_FRAME("Frame_MaxRingSize", "Largest ring in molecule", desc_frame_maxringsize);
    REGISTER_FRAME("Frame_MinRingSize", "Smallest ring in molecule", desc_frame_minringsize);
    REGISTER_FRAME("Frame_RingSizeRange", "Max - min ring size", desc_frame_ringsizerange);
    REGISTER_FRAME("Frame_MeanRingSize", "Average ring size", desc_frame_meanringsize);
    REGISTER_FRAME("Frame_RingSizeVar", "Variance of ring sizes", desc_frame_ringsizevar);
    REGISTER_FRAME("Frame_TotalRingAtoms", "Total atoms in rings", desc_frame_totalringatoms);
    REGISTER_FRAME("Frame_TotalRingBonds", "Total bonds in rings", desc_frame_totalringbonds);

    /* Chain/Linker Analysis */
    REGISTER_FRAME("Frame_LinkerAtoms", "Atoms connecting ring systems", desc_frame_linkeratoms);
    REGISTER_FRAME("Frame_LinkerBonds", "Bonds in linker regions", desc_frame_linkerbonds);
    REGISTER_FRAME("Frame_MaxLinkerLength", "Maximum linker tree diameter in atoms", desc_frame_maxlinkerlen);
    REGISTER_FRAME("Frame_MeanLinkerLength", "Mean linker tree diameter in atoms", desc_frame_meanlinkerlen);
    REGISTER_FRAME("Frame_TerminalChains", "Trees outside the heavy-atom 2-core", desc_frame_terminalchains);
    REGISTER_FRAME("Frame_MaxTerminalLen", "Maximum terminal tree depth or acyclic diameter in atoms", desc_frame_maxtermlen);
    REGISTER_FRAME("Frame_BranchChains", "Non-ring branch atoms of degree >= 3", desc_frame_branchchains);
    REGISTER_FRAME("Frame_ChainAtoms", "Non-ring atoms in chains", desc_frame_chainatoms);
    REGISTER_FRAME("Frame_ChainDensity", "Chain atoms / heavy atoms", desc_frame_chaindensity);
    REGISTER_FRAME("Frame_RingChainRatio", "Ring atoms / chain atoms", desc_frame_ringchainratio);
    REGISTER_FRAME("Frame_Complexity", "Framework complexity index", desc_frame_complexity);
    REGISTER_FRAME("Frame_Compactness", "Atoms / (ring systems + chains)", desc_frame_compactness);

    /* Scaffold Metrics */
    REGISTER_FRAME("Frame_MurckoScaffold", "Heavy atoms in Murcko scaffold", desc_frame_murckoscaff);
    REGISTER_FRAME("Frame_ScaffoldRatio", "Scaffold / total heavy atoms", desc_frame_scaffoldratio);
    REGISTER_FRAME("Frame_SideChainAtoms", "Atoms in side chains", desc_frame_sidechainatoms);
    REGISTER_FRAME("Frame_SideChainRatio", "Side chain / total ratio", desc_frame_sidechainratio);
    REGISTER_FRAME("Frame_FunctionalAtoms", "Non-ring heteroatoms", desc_frame_funcatoms);
    REGISTER_FRAME("Frame_DecoratedRings", "Rings with substituents", desc_frame_decoratedrings);
    REGISTER_FRAME("Frame_NakedRings", "Unsubstituted rings", desc_frame_nakedrings);
    REGISTER_FRAME("Frame_CoreSize", "Heavy atoms in the 2-core", desc_frame_coresize);
    REGISTER_FRAME("Frame_PeripherySize", "Heavy atoms outside the 2-core", desc_frame_peripherysize);
    REGISTER_FRAME("Frame_CorePeriphRatio", "Core / periphery ratio", desc_frame_coreperiphratio);
    REGISTER_FRAME("Frame_Symmetry", "Redundant heavy-atom classes / (n - 1)", desc_frame_symmetry);
    REGISTER_FRAME("Frame_TopoDiversity", "Degree entropy / log(heavy-atom count)", desc_frame_topodiversity);
    REGISTER_FRAME("Frame_LinkerHetero", "Heteroatoms in linker regions", desc_frame_linkerhetero);
    REGISTER_FRAME("Frame_LinkerUnsaturation", "Unsaturation in linkers", desc_frame_linkerunsat);
    REGISTER_FRAME("Frame_RingDecoration", "Mean substituents per ring", desc_frame_ringdecoration);
    REGISTER_FRAME("Frame_TerminalGroups", "Heavy atoms of degree one", desc_frame_terminalgroups);
}
