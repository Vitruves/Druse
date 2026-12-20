/* Ring junctions and complexity indices. Ring counts and fractions
 * use the same symmetrized cycle set as the main descriptors. */
#include <string.h>
#include "cache.h"
#include "chemistry.h"

/* A spiro center is the sole atom common to two rings. Bridgeheads
 * terminate a path of at least two shared bonds, not a fused edge.
 * Mark each atom once even if several pairs identify it. */
static int root(int* parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

ring_junctions_t ring_junctions(const molecule_t* mol) {
    static _Thread_local ring_junctions_t result;
    static _Thread_local uint64_t generation;
    static _Thread_local const molecule_t* owner;
    uint64_t token = descriptor_cache_generation();
    if (token && generation == token && owner == mol) return result;
    result = (ring_junctions_t){.systems = mol->num_rings};
    if (mol->num_rings > 1) {
        enum { MEMBER = 1, SPIRO = 2, BRIDGEHEAD = 4, FUSED = 8 };
        uint8_t marks[MAX_ATOMS] = {0};
        int parent[MAX_RINGS];
        for (int i = 0; i < mol->num_rings; i++) parent[i] = i;
        for (int i = 0; i < mol->num_rings; i++) {
            const ring_t* a = &mol->rings[i];
            for (int k = 0; k < a->size; k++) marks[a->atoms[k]] |= MEMBER;
            for (int j = i + 1; j < mol->num_rings; j++) {
                const ring_t* b = &mol->rings[j];
                int common = 0, last = -1;
                for (int k = 0; k < b->size; k++)
                    if (marks[b->atoms[k]] & MEMBER) {
                        common++;
                        last = b->atoms[k];
                    }
                if (!common) continue;
                if (common == 1) {
                    marks[last] |= SPIRO;
                    continue;
                }
                bool shared[MAX_RING_SIZE] = {false};
                int nb = 0;
                for (int k = 0; k < b->size; k++) {
                    const bond_t* bond = &mol->bonds[b->bonds[k]];
                    for (int l = 0; l < bond->num_rings; l++)
                        if (bond->ring_ids[l] == i) {
                            shared[k] = true;
                            nb++;
                            break;
                        }
                }
                if (!nb) continue;
                result.fused_pairs++;
                int u = root(parent, i), v = root(parent, j);
                if (u != v) {
                    parent[u] = v;
                    result.systems--;
                }
                if (nb < 2) continue;
                int endpoints = 0, ends[2];
                for (int k = 0; k < b->size; k++) {
                    int prev = (k + b->size - 1) % b->size;
                    if (shared[k] != shared[prev]) {
                        if (endpoints < 2) ends[endpoints] = b->atoms[k];
                        endpoints++;
                    }
                }
                if (endpoints == 2) {
                    marks[ends[0]] |= BRIDGEHEAD;
                    marks[ends[1]] |= BRIDGEHEAD;
                }
            }
            for (int k = 0; k < a->size; k++) marks[a->atoms[k]] &= ~MEMBER;
        }
        for (int i = 0; i < mol->num_bonds; i++) {
            const bond_t* b = &mol->bonds[i];
            if (b->num_rings > 1) {
                result.fused_bonds++;
                marks[b->atom1] |= FUSED;
                marks[b->atom2] |= FUSED;
            }
        }
        for (int i = 0; i < mol->num_atoms; i++) {
            result.spiro += (marks[i] & SPIRO) != 0;
            result.bridgeheads += (marks[i] & BRIDGEHEAD) != 0;
            result.fused_atoms += (marks[i] & FUSED) != 0;
        }
    }
    generation = token;
    owner = mol;
    return result;
}

enum { NUM_RC_DESCRIPTORS = 9 };

static int ring_complexity(const molecule_t* mol, descriptor_value_t* values) {
    int seven = 0, heterocycles = 0, heavy = 0, ring = 0, arom = 0;
    double score = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        bool hetero = false;
        for (int j = 0; j < r->size; j++)
            hetero |= mol->atoms[r->atoms[j]].element != ELEM_C;
        seven += r->size == 7;
        heterocycles += hetero;
        score += (r->size / 6.0) * (r->aromatic ? 1.5 : 1) * (hetero ? 1.2 : 1);
    }
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        heavy++;
        ring += a->ring_count > 0;
        arom += a->aromatic;
    }
    ring_junctions_t j = ring_junctions(mol);
    values[0].i = seven;
    values[1].i = heterocycles;
    values[2].i = j.fused_atoms;
    values[3].i = j.fused_bonds;
    values[4].d = score;
    values[5].d = score + 0.5 * j.fused_atoms + 0.3 * j.spiro;
    values[6].d = heavy ? (double)ring / heavy : 0;
    values[7].d = heavy ? (double)arom / heavy : 0;
    values[8].i = mol->num_rings;
    return NUM_RC_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(ring_complexity, NUM_RC_DESCRIPTORS)

#define DEFINE_RC_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

DEFINE_RC_FUNC(ring7_count, 0)
DEFINE_RC_FUNC(hetero_ring_count, 1)
DEFINE_RC_FUNC(fused_ring_atoms, 2)
DEFINE_RC_FUNC(fused_ring_bonds, 3)
DEFINE_RC_FUNC(ring_complexity_idx, 4)
DEFINE_RC_FUNC(ring_system_complexity, 5)
DEFINE_RC_FUNC(ring_atom_ratio, 6)
DEFINE_RC_FUNC(aromatic_atom_ratio, 7)
DEFINE_RC_FUNC(total_ring_count, 8)

#define REGISTER_RC_INT(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_COUNTS; \
    def.value_type = DESC_VALUE_INT; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

#define REGISTER_RC_DBL(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_ringcomplexity(void) {
    REGISTER_RC_INT("Ring7Count", "Number of 7-membered rings", desc_ring7_count);
    REGISTER_RC_INT("HeterocyclicRingCount", "Rings containing a non-carbon atom", desc_hetero_ring_count);
    REGISTER_RC_INT("FusedRingAtoms", "Atoms in fused ring systems", desc_fused_ring_atoms);
    REGISTER_RC_INT("FusedRingBonds", "Bonds shared by rings", desc_fused_ring_bonds);
    REGISTER_RC_DBL("RingComplexityIndex", "Weighted ring complexity", desc_ring_complexity_idx);
    REGISTER_RC_DBL("RingSystemComplexity", "Ring system complexity", desc_ring_system_complexity);
    REGISTER_RC_DBL("RingAtomRatio", "Fraction of ring atoms", desc_ring_atom_ratio);
    REGISTER_RC_DBL("AromaticAtomRatio", "Fraction of aromatic atoms", desc_aromatic_atom_ratio);
    REGISTER_RC_INT("TotalRingCount", "Total number of rings", desc_total_ring_count);
}
