/* Pair counts on the hydrogen-suppressed graph. Use the same charges
 * as the PEOE surface bins. The charge cutoffs are ±0.05 electrons. */
#include <string.h>
#include "cache.h"
#include "charges.h"
#include "fast_linalg.h"

enum {
    AROM_AROM, AROM_ALIP = AROM_AROM + 7, TERM = AROM_ALIP + 7,
    TERM_BRANCH = TERM + 4, BRANCH = TERM_BRANCH + 4, BRANCH_CORE = BRANCH + 3,
    POS = BRANCH_CORE + 3, NEG = POS + 4, MIXED = NEG + 4,
    RING_RING = MIXED + 6, RING_CHAIN = RING_RING + 5, CHAIN_CHAIN = RING_CHAIN + 5,
    NUM_APEXT_DESCRIPTORS = CHAIN_CHAIN + 4
};

int descriptors_compute_atompairs_ext_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    memset(values, 0, NUM_APEXT_DESCRIPTORS * sizeof(*values));
    if (mol->num_atoms < 2) return NUM_APEXT_DESCRIPTORS;
    const double* q = gasteiger_charges(mol);
    if (!q) return -1;
    fast_graph_t* g = fast_graph_get(mol);
    if (!g || !fast_graph_ensure_bfs(g)) return -1;
    int nh = g->n;
    for (int hi = 0; hi < nh; hi++) {
        int i = g->h2a[hi];
        const atom_t* a = &mol->atoms[i];
        int x = g->deg[hi];
        double qi = q[i];
        const int16_t* row = g->dist + (size_t)hi * (size_t)nh;
        for (int hj = hi + 1; hj < nh; hj++) {
            int d = row[hj];
            if ((unsigned)(d - 1) >= 7u) continue;
            int j = g->h2a[hj];
            const atom_t* b = &mol->atoms[j];
            double qj = q[j];
            descriptor_value_t* at = values + d - 1;
            if (a->aromatic && b->aromatic) at[AROM_AROM].d++;
            if (a->aromatic != b->aromatic) at[AROM_ALIP].d++;
            if (d <= 6 && ((qi > 0.05 && qj < -0.05) ||
                           (qj > 0.05 && qi < -0.05))) at[MIXED].d++;
            if (d <= 5) {
                if (a->ring_count && b->ring_count) at[RING_RING].d++;
                else if (a->ring_count || b->ring_count) at[RING_CHAIN].d++;
                else if (d <= 4) at[CHAIN_CHAIN].d++;
            }
            if (d <= 4) {
                int y = g->deg[hj];
                if (qi > 0.05 && qj > 0.05) at[POS].d++;
                if (qi < -0.05 && qj < -0.05) at[NEG].d++;
                if (x == 1 && y == 1) at[TERM].d++;
                if ((x == 1 && y >= 3) || (y == 1 && x >= 3)) at[TERM_BRANCH].d++;
                if (d <= 3 && x >= 3 && y >= 3) at[BRANCH].d++;
                if (d <= 3 && ((x == 2 && y >= 3) || (y == 2 && x >= 3))) at[BRANCH_CORE].d++;
            }
        }
    }
    return NUM_APEXT_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_atompairs_ext_all, NUM_APEXT_DESCRIPTORS)

#define DEFINE_APEXT_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

/* Aromatic-Aromatic pairs (7) */
DEFINE_APEXT_FUNC(ap_aromarom1, 0)
DEFINE_APEXT_FUNC(ap_aromarom2, 1)
DEFINE_APEXT_FUNC(ap_aromarom3, 2)
DEFINE_APEXT_FUNC(ap_aromarom4, 3)
DEFINE_APEXT_FUNC(ap_aromarom5, 4)
DEFINE_APEXT_FUNC(ap_aromarom6, 5)
DEFINE_APEXT_FUNC(ap_aromarom7, 6)

/* Aromatic-Aliphatic pairs (7) */
DEFINE_APEXT_FUNC(ap_aromalip1, 7)
DEFINE_APEXT_FUNC(ap_aromalip2, 8)
DEFINE_APEXT_FUNC(ap_aromalip3, 9)
DEFINE_APEXT_FUNC(ap_aromalip4, 10)
DEFINE_APEXT_FUNC(ap_aromalip5, 11)
DEFINE_APEXT_FUNC(ap_aromalip6, 12)
DEFINE_APEXT_FUNC(ap_aromalip7, 13)

/* Terminal-Terminal pairs (4) */
DEFINE_APEXT_FUNC(ap_term1, 14)
DEFINE_APEXT_FUNC(ap_term2, 15)
DEFINE_APEXT_FUNC(ap_term3, 16)
DEFINE_APEXT_FUNC(ap_term4, 17)

/* Terminal-Branch pairs (4) */
DEFINE_APEXT_FUNC(ap_termbranch1, 18)
DEFINE_APEXT_FUNC(ap_termbranch2, 19)
DEFINE_APEXT_FUNC(ap_termbranch3, 20)
DEFINE_APEXT_FUNC(ap_termbranch4, 21)

/* Branch-Branch pairs (3) */
DEFINE_APEXT_FUNC(ap_branch1, 22)
DEFINE_APEXT_FUNC(ap_branch2, 23)
DEFINE_APEXT_FUNC(ap_branch3, 24)

/* Branch-Core pairs (3) */
DEFINE_APEXT_FUNC(ap_branchcore1, 25)
DEFINE_APEXT_FUNC(ap_branchcore2, 26)
DEFINE_APEXT_FUNC(ap_branchcore3, 27)

/* Positive-Positive pairs (4) */
DEFINE_APEXT_FUNC(ap_pospos1, 28)
DEFINE_APEXT_FUNC(ap_pospos2, 29)
DEFINE_APEXT_FUNC(ap_pospos3, 30)
DEFINE_APEXT_FUNC(ap_pospos4, 31)

/* Negative-Negative pairs (4) */
DEFINE_APEXT_FUNC(ap_negneg1, 32)
DEFINE_APEXT_FUNC(ap_negneg2, 33)
DEFINE_APEXT_FUNC(ap_negneg3, 34)
DEFINE_APEXT_FUNC(ap_negneg4, 35)

/* Positive-Negative pairs (6) */
DEFINE_APEXT_FUNC(ap_posneg1, 36)
DEFINE_APEXT_FUNC(ap_posneg2, 37)
DEFINE_APEXT_FUNC(ap_posneg3, 38)
DEFINE_APEXT_FUNC(ap_posneg4, 39)
DEFINE_APEXT_FUNC(ap_posneg5, 40)
DEFINE_APEXT_FUNC(ap_posneg6, 41)

/* Ring-Ring pairs (5) */
DEFINE_APEXT_FUNC(ap_ringring1, 42)
DEFINE_APEXT_FUNC(ap_ringring2, 43)
DEFINE_APEXT_FUNC(ap_ringring3, 44)
DEFINE_APEXT_FUNC(ap_ringring4, 45)
DEFINE_APEXT_FUNC(ap_ringring5, 46)

/* Ring-Chain pairs (5) */
DEFINE_APEXT_FUNC(ap_ringchain1, 47)
DEFINE_APEXT_FUNC(ap_ringchain2, 48)
DEFINE_APEXT_FUNC(ap_ringchain3, 49)
DEFINE_APEXT_FUNC(ap_ringchain4, 50)
DEFINE_APEXT_FUNC(ap_ringchain5, 51)

/* Chain-Chain pairs (4) */
DEFINE_APEXT_FUNC(ap_chainchain1, 52)
DEFINE_APEXT_FUNC(ap_chainchain2, 53)
DEFINE_APEXT_FUNC(ap_chainchain3, 54)
DEFINE_APEXT_FUNC(ap_chainchain4, 55)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_APEXT(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_atompairs_ext(void) {
    /* Aromatic-Aromatic pairs */
    REGISTER_APEXT("AP_AromArom1", "Aromatic-aromatic pairs at distance 1", desc_ap_aromarom1);
    REGISTER_APEXT("AP_AromArom2", "Aromatic-aromatic pairs at distance 2", desc_ap_aromarom2);
    REGISTER_APEXT("AP_AromArom3", "Aromatic-aromatic pairs at distance 3", desc_ap_aromarom3);
    REGISTER_APEXT("AP_AromArom4", "Aromatic-aromatic pairs at distance 4", desc_ap_aromarom4);
    REGISTER_APEXT("AP_AromArom5", "Aromatic-aromatic pairs at distance 5", desc_ap_aromarom5);
    REGISTER_APEXT("AP_AromArom6", "Aromatic-aromatic pairs at distance 6", desc_ap_aromarom6);
    REGISTER_APEXT("AP_AromArom7", "Aromatic-aromatic pairs at distance 7", desc_ap_aromarom7);

    /* Aromatic-Aliphatic pairs */
    REGISTER_APEXT("AP_AromAlip1", "Aromatic-aliphatic pairs at distance 1", desc_ap_aromalip1);
    REGISTER_APEXT("AP_AromAlip2", "Aromatic-aliphatic pairs at distance 2", desc_ap_aromalip2);
    REGISTER_APEXT("AP_AromAlip3", "Aromatic-aliphatic pairs at distance 3", desc_ap_aromalip3);
    REGISTER_APEXT("AP_AromAlip4", "Aromatic-aliphatic pairs at distance 4", desc_ap_aromalip4);
    REGISTER_APEXT("AP_AromAlip5", "Aromatic-aliphatic pairs at distance 5", desc_ap_aromalip5);
    REGISTER_APEXT("AP_AromAlip6", "Aromatic-aliphatic pairs at distance 6", desc_ap_aromalip6);
    REGISTER_APEXT("AP_AromAlip7", "Aromatic-aliphatic pairs at distance 7", desc_ap_aromalip7);

    /* Terminal-Terminal pairs */
    REGISTER_APEXT("AP_Term1", "Terminal-terminal pairs at distance 1", desc_ap_term1);
    REGISTER_APEXT("AP_Term2", "Terminal-terminal pairs at distance 2", desc_ap_term2);
    REGISTER_APEXT("AP_Term3", "Terminal-terminal pairs at distance 3", desc_ap_term3);
    REGISTER_APEXT("AP_Term4", "Terminal-terminal pairs at distance 4", desc_ap_term4);

    /* Terminal-Branch pairs */
    REGISTER_APEXT("AP_TermBranch1", "Terminal-branch pairs at distance 1", desc_ap_termbranch1);
    REGISTER_APEXT("AP_TermBranch2", "Terminal-branch pairs at distance 2", desc_ap_termbranch2);
    REGISTER_APEXT("AP_TermBranch3", "Terminal-branch pairs at distance 3", desc_ap_termbranch3);
    REGISTER_APEXT("AP_TermBranch4", "Terminal-branch pairs at distance 4", desc_ap_termbranch4);

    /* Branch-Branch pairs */
    REGISTER_APEXT("AP_Branch1", "Branch-branch pairs at distance 1", desc_ap_branch1);
    REGISTER_APEXT("AP_Branch2", "Branch-branch pairs at distance 2", desc_ap_branch2);
    REGISTER_APEXT("AP_Branch3", "Branch-branch pairs at distance 3", desc_ap_branch3);

    /* Branch-Core pairs */
    REGISTER_APEXT("AP_BranchCore1", "Branch-core pairs at distance 1", desc_ap_branchcore1);
    REGISTER_APEXT("AP_BranchCore2", "Branch-core pairs at distance 2", desc_ap_branchcore2);
    REGISTER_APEXT("AP_BranchCore3", "Branch-core pairs at distance 3", desc_ap_branchcore3);

    /* Positive-Positive pairs */
    REGISTER_APEXT("AP_PosPos1", "Positive-positive pairs at distance 1", desc_ap_pospos1);
    REGISTER_APEXT("AP_PosPos2", "Positive-positive pairs at distance 2", desc_ap_pospos2);
    REGISTER_APEXT("AP_PosPos3", "Positive-positive pairs at distance 3", desc_ap_pospos3);
    REGISTER_APEXT("AP_PosPos4", "Positive-positive pairs at distance 4", desc_ap_pospos4);

    /* Negative-Negative pairs */
    REGISTER_APEXT("AP_NegNeg1", "Negative-negative pairs at distance 1", desc_ap_negneg1);
    REGISTER_APEXT("AP_NegNeg2", "Negative-negative pairs at distance 2", desc_ap_negneg2);
    REGISTER_APEXT("AP_NegNeg3", "Negative-negative pairs at distance 3", desc_ap_negneg3);
    REGISTER_APEXT("AP_NegNeg4", "Negative-negative pairs at distance 4", desc_ap_negneg4);

    /* Positive-Negative pairs */
    REGISTER_APEXT("AP_PosNeg1", "Positive-negative pairs at distance 1", desc_ap_posneg1);
    REGISTER_APEXT("AP_PosNeg2", "Positive-negative pairs at distance 2", desc_ap_posneg2);
    REGISTER_APEXT("AP_PosNeg3", "Positive-negative pairs at distance 3", desc_ap_posneg3);
    REGISTER_APEXT("AP_PosNeg4", "Positive-negative pairs at distance 4", desc_ap_posneg4);
    REGISTER_APEXT("AP_PosNeg5", "Positive-negative pairs at distance 5", desc_ap_posneg5);
    REGISTER_APEXT("AP_PosNeg6", "Positive-negative pairs at distance 6", desc_ap_posneg6);

    /* Ring-Ring pairs */
    REGISTER_APEXT("AP_RingRing1", "Ring-ring pairs at distance 1", desc_ap_ringring1);
    REGISTER_APEXT("AP_RingRing2", "Ring-ring pairs at distance 2", desc_ap_ringring2);
    REGISTER_APEXT("AP_RingRing3", "Ring-ring pairs at distance 3", desc_ap_ringring3);
    REGISTER_APEXT("AP_RingRing4", "Ring-ring pairs at distance 4", desc_ap_ringring4);
    REGISTER_APEXT("AP_RingRing5", "Ring-ring pairs at distance 5", desc_ap_ringring5);

    /* Ring-Chain pairs */
    REGISTER_APEXT("AP_RingChain1", "Ring-chain pairs at distance 1", desc_ap_ringchain1);
    REGISTER_APEXT("AP_RingChain2", "Ring-chain pairs at distance 2", desc_ap_ringchain2);
    REGISTER_APEXT("AP_RingChain3", "Ring-chain pairs at distance 3", desc_ap_ringchain3);
    REGISTER_APEXT("AP_RingChain4", "Ring-chain pairs at distance 4", desc_ap_ringchain4);
    REGISTER_APEXT("AP_RingChain5", "Ring-chain pairs at distance 5", desc_ap_ringchain5);

    /* Chain-Chain pairs */
    REGISTER_APEXT("AP_ChainChain1", "Chain-chain pairs at distance 1", desc_ap_chainchain1);
    REGISTER_APEXT("AP_ChainChain2", "Chain-chain pairs at distance 2", desc_ap_chainchain2);
    REGISTER_APEXT("AP_ChainChain3", "Chain-chain pairs at distance 3", desc_ap_chainchain3);
    REGISTER_APEXT("AP_ChainChain4", "Chain-chain pairs at distance 4", desc_ap_chainchain4);
}
