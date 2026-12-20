/* Topological pharmacophore features. The two representations share a
 * single set of site definitions. Distances are shortest heavy-atom paths
 * in bonds. No 3D conformation or pH-dependent microstate is assumed. */
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "distances.h"
#include "fast_linalg.h"
#include "../canonicalizer/environment.h"

enum { DONOR, ACCEPTOR, POSITIVE, NEGATIVE, LIPOPHILIC, HALOGEN, AROMATIC_RING, ROLES };
enum { LIMIT = 10, PAIRS = ROLES*(ROLES+1)/2, COLUMNS = PAIRS*LIMIT };
#define BIT(role) (1u << (role))

static bool halogen(element_t e) {
    return e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
}

static uint64_t roles(const molecule_t* mol, int i) {
    const atom_t* a = &mol->atoms[i];
    element_t e = a->element;
    unsigned mask = a->aromatic ? BIT(AROMATIC_RING) : 0;
    bool lipophilic = e == ELEM_C && !a->aromatic && !a->charge;
    bool attached_carbon = false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const atom_t* b = &mol->atoms[a->neighbors[k]];
        attached_carbon |= b->element == ELEM_C;
        if (b->element != ELEM_C && b->element != ELEM_H && !halogen(b->element))
            lipophilic = false;
    }
    if (lipophilic) mask |= BIT(LIPOPHILIC);
    if (halogen(e) && !a->charge && attached_carbon) mask |= BIT(HALOGEN);
    if (hbond_donor(mol, a)) mask |= BIT(DONOR);
    if (hbond_acceptor(mol, a)) mask |= BIT(ACCEPTOR);
    int sign = pharmacophore_polarity(mol, a);
    if (sign > 0) mask |= BIT(POSITIVE);
    if (sign < 0) mask |= BIT(NEGATIVE);
    return mask;
}

int molecule_pharmacophore_fingerprint(const molecule_t* mol, int radius,
                                       uint64_t* ids, size_t capacity) {
    return environment_fingerprint(mol, radius, ids, capacity, roles);
}

/* Upper triangle, in D A P N L X R order. Count an atom pair once
 * in each applicable column, even if both endpoints have both roles. */
static void record(descriptor_value_t* out, unsigned left, unsigned right, int distance) {
    if (!left || !right || !distance) return;
    for (int i = 0; i < ROLES; i++) {
        if (!(left & BIT(i))) continue;
        for (int j = 0; j < ROLES; j++) {
            if (!(right & BIT(j))) continue;
            if (i > j && (left & BIT(j)) && (right & BIT(i))) continue;
            int x = i < j ? i : j, y = i < j ? j : i;
            int index = x*(2*ROLES - x + 1)/2 + y - x;
            out[index*LIMIT + distance - 1].i++;
        }
    }
}

static int pharm2d(const molecule_t* mol, descriptor_value_t* out) {
    memset(out, 0, COLUMNS * sizeof(*out));
    if (mol->num_atoms < 2) return COLUMNS;
    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;
    int n = g->n;
    if (n < 2) return COLUMNS;
    if (!fast_graph_ensure_bfs(g)) return -1;

    unsigned char stack_masks[128];
    unsigned char* masks = (n <= 128) ? stack_masks : malloc((size_t)n);
    if (!masks) return -1;

    int active_stack[128];
    int* active = (n <= 128) ? active_stack : malloc((size_t)n * sizeof(int));
    if (!active) {
        if (masks != stack_masks) free(masks);
        return -1;
    }

    int na = 0;
    for (int i = 0; i < n; i++) {
        unsigned char m = (unsigned char)(roles(mol, g->h2a[i]) & ~BIT(AROMATIC_RING));
        masks[i] = m;
        if (m) active[na++] = i;
    }

    const int16_t* dist = g->dist;
    for (int a = 0; a < na; a++) {
        int i = active[a];
        unsigned char mi = masks[i];
        const int16_t* drow = dist + (size_t)i * (size_t)n;
        for (int b = a + 1; b < na; b++) {
            int j = active[b];
            int d = (int)drow[j];
            if ((unsigned)(d - 1) < (unsigned)LIMIT) {
                record(out, mi, masks[j], d);
            }
        }
    }

    /* One site per aromatic ring: minimum topological distance from any ring member. */
    const int* a2h = g->a2h;
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ra = &mol->rings[r];
        if (!ra->aromatic) continue;

        for (int a = 0; a < na; a++) {
            int j = active[a];
            int best = LIMIT + 1;
            for (int k = 0; k < ra->size; k++) {
                int ha = a2h[ra->atoms[k]];
                if (ha < 0) continue;
                int d = (int)dist[(size_t)ha * (size_t)n + (size_t)j];
                if (d >= 0 && d < best) best = d;
            }
            if (best >= 1 && best <= LIMIT) {
                record(out, masks[j], BIT(AROMATIC_RING), best);
            }
        }

        for (int s = r + 1; s < mol->num_rings; s++) {
            const ring_t* rb = &mol->rings[s];
            if (!rb->aromatic) continue;
            int best = LIMIT + 1;
            for (int ka = 0; ka < ra->size; ka++) {
                int ha = a2h[ra->atoms[ka]];
                if (ha < 0) continue;
                const int16_t* drow = dist + (size_t)ha * (size_t)n;
                for (int kb = 0; kb < rb->size; kb++) {
                    int hb = a2h[rb->atoms[kb]];
                    if (hb < 0) continue;
                    int d = (int)drow[hb];
                    if (d >= 0 && d < best) best = d;
                }
            }
            if (best >= 1 && best <= LIMIT) {
                record(out, BIT(AROMATIC_RING), BIT(AROMATIC_RING), best);
            }
        }
    }

    if (masks != stack_masks) free(masks);
    if (active != active_stack) free(active);
    return COLUMNS;
}

DEFINE_DESCRIPTOR_CACHE(pharm2d, COLUMNS)

/* Keep registration, accessor names and storage slots in the same order. */
#define PAIR(X, label, slot) \
    X(label, slot, 1) X(label, slot, 2) X(label, slot, 3) X(label, slot, 4) X(label, slot, 5) \
    X(label, slot, 6) X(label, slot, 7) X(label, slot, 8) X(label, slot, 9) X(label, slot, 10)

#define PHARM_COLUMNS(FN) \
    PAIR(FN, DD, 0)  PAIR(FN, DA, 1)  PAIR(FN, DP, 2)  PAIR(FN, DN, 3) \
    PAIR(FN, DL, 4)  PAIR(FN, DX, 5)  PAIR(FN, DR, 6)  PAIR(FN, AA, 7) \
    PAIR(FN, AP, 8)  PAIR(FN, AN, 9)  PAIR(FN, AL, 10) PAIR(FN, AX, 11) \
    PAIR(FN, AR, 12) PAIR(FN, PP, 13) PAIR(FN, PN, 14) PAIR(FN, PL, 15) \
    PAIR(FN, PX, 16) PAIR(FN, PR, 17) PAIR(FN, NN, 18) PAIR(FN, NL, 19) \
    PAIR(FN, NX, 20) PAIR(FN, NR, 21) PAIR(FN, LL, 22) PAIR(FN, LX, 23) \
    PAIR(FN, LR, 24) PAIR(FN, XX, 25) PAIR(FN, XR, 26) PAIR(FN, RR, 27)

#define ACCESSOR(label, slot, d) \
static cchem_status_t pair_##label##_##d(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, (slot)*LIMIT + (d) - 1, value); \
}
PHARM_COLUMNS(ACCESSOR)

void descriptors_register_pharm2d(void) {
#define DEF(label, slot, d) { .name = "Pharm2D_" #label "_" #d, \
    .description = "Pharmacophore pair " #label " at bond distance " #d, \
    .category = DESC_CATEGORY_COUNTS, .value_type = DESC_VALUE_INT, .compute = pair_##label##_##d },
    static const descriptor_def_t defs[] = { PHARM_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == COLUMNS, "Incomplete pharmacophore grid");
    for (int i = 0; i < COLUMNS; i++) descriptor_register(&defs[i]);
}
