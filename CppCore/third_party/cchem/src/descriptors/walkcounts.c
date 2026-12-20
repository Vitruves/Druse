/* Walks, simple paths and cycles of the hydrogen-suppressed graph.
 * Uses compact CSR adjacency from fast_graph_t, shared path enumeration,
 * and exact O(n*M) 3-hop vector identities for self-returning walks SRW2..6. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "fast_linalg.h"

#define NUM_WALK_DESCRIPTORS 36

/* Bound individual high-coordination neighborhoods. A molecule-wide
 * cutoff used to silently truncate the results on large or disconnected
 * graphs. Even a degree-six tree visits fewer than 600,000 paths per root. */
#define MAX_PATHS_PER_ROOT 2000000

static bool extend_path(fast_graph_t* g, uint8_t* visited, int start, int u,
                        int length, double weight, int* remaining) {
    visited[u] = 1;
    int k = length + 1;
    for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
        int v = g->adj_to[e];
        if (visited[v]) {
            if (v == start && k >= 3 && k <= 6) g->cycles[k] = true;
            continue;
        }
        if (--*remaining < 0) return false;
        double w = weight * g->adj_bo[e];
        /* A simple path and its reversal represent a single observation. */
        if (v > start) {
            g->paths[k]++;
            g->weighted_paths[k] += w;
        }
        if (k < 8 && !extend_path(g, visited, start, v, k, w, remaining)) return false;
    }
    visited[u] = 0;
    return true;
}

bool fast_graph_ensure_paths(fast_graph_t* g) {
    if (!g || g->n > MAX_ATOMS) return false;
    if (g->paths_done) return true;
    memset(g->paths, 0, sizeof(g->paths));
    memset(g->weighted_paths, 0, sizeof(g->weighted_paths));
    memset(g->cycles, 0, sizeof(g->cycles));
    g->paths[0] = g->n;
    g->weighted_paths[0] = g->n;
    uint8_t visited[MAX_ATOMS];
    memset(visited, 0, (size_t)g->n);
    for (int i = 0; i < g->n; i++) {
        int remaining = MAX_PATHS_PER_ROOT;
        if (!extend_path(g, visited, i, i, 0, 1., &remaining)) return false;
    }
    g->paths_done = true;
    return true;
}

/* Exact self-returning walks tr(A^k) for k = 2..6 in O(n * M) using only
 * 3 sparse hops per vertex:
 *   v1 = A e_s,  v2 = A v1,  v3 = A v2
 *   tr(A^2) = sum ||v1||^2,  tr(A^3) = sum v1.v2,  tr(A^4) = sum ||v2||^2,
 *   tr(A^5) = sum v2.v3,    tr(A^6) = sum ||v3||^2. */
static bool compute_srw_exact(const fast_graph_t* g, double closed[7]) {
    int n = g->n;
    const int* adj_off = g->adj_off;
    const int* adj_to = g->adj_to;

    int stack_buf[512];
    int* buf = (n <= 128) ? stack_buf : malloc((size_t)(4 * n) * sizeof(int));
    if (!buf) return false;
    int* v2 = buf;
    int* v3 = buf + n;
    int* t2 = buf + 2 * n;
    int* t3 = buf + 3 * n;
    memset(v2, 0, (size_t)n * sizeof(int));
    memset(v3, 0, (size_t)n * sizeof(int));

    double srw2 = 0.0, srw3 = 0.0, srw4 = 0.0, srw5 = 0.0, srw6 = 0.0;
    for (int s = 0; s < n; s++) {
        int e0 = adj_off[s], e1 = adj_off[s + 1];
        srw2 += (double)(e1 - e0);

        /* v2 = A (A e_s): track touched vertices in t2 for O(deg^2) cleanup */
        int n2 = 0;
        for (int e = e0; e < e1; e++) {
            int u = adj_to[e];
            for (int f = adj_off[u]; f < adj_off[u + 1]; f++) {
                int w = adj_to[f];
                if (v2[w] == 0) t2[n2++] = w;
                v2[w]++;
            }
        }
        /* v1 . v2 */
        for (int e = e0; e < e1; e++) srw3 += (double)v2[adj_to[e]];

        /* ||v2||^2 and v3 = A v2 */
        int n3 = 0;
        for (int idx = 0; idx < n2; idx++) {
            int w = t2[idx];
            int c2 = v2[w];
            srw4 += (double)c2 * (double)c2;
            for (int f = adj_off[w]; f < adj_off[w + 1]; f++) {
                int x = adj_to[f];
                if (v3[x] == 0) t3[n3++] = x;
                v3[x] += c2;
            }
        }
        /* v2 . v3 */
        for (int idx = 0; idx < n2; idx++) {
            int w = t2[idx];
            srw5 += (double)v2[w] * (double)v3[w];
            v2[w] = 0;
        }
        /* ||v3||^2 and zero v3 */
        for (int idx = 0; idx < n3; idx++) {
            int x = t3[idx];
            double c3 = (double)v3[x];
            srw6 += c3 * c3;
            v3[x] = 0;
        }
    }

    closed[2] = srw2;
    closed[3] = srw3;
    closed[4] = srw4;
    closed[5] = srw5;
    closed[6] = srw6;
    if (buf != stack_buf) free(buf);
    return true;
}

int descriptors_compute_walk_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    fast_graph_t* g = fast_graph_get(mol);
    if (!g) return -1;

    bool paths_ok = fast_graph_ensure_paths(g);
    double closed[7] = {0};
    double MWC[11] = {0};
    int n_heavy = g->n;

    if (n_heavy > 0) {
        const int* adj_off = g->adj_off;
        const int* adj_to = g->adj_to;

        if (!compute_srw_exact(g, closed)) return -1;

        double stack_w[256];
        double* wbuf = (n_heavy <= 128) ? stack_w : malloc((size_t)(2 * n_heavy) * sizeof(double));
        if (!wbuf) return -1;
        double* cur = wbuf;
        double* nxt = wbuf + n_heavy;
        for (int i = 0; i < n_heavy; i++) cur[i] = 1.0;

        for (int k = 1; k <= 10; k++) {
            double total_k = 0.0;
            for (int i = 0; i < n_heavy; i++) {
                double sum = 0.0;
                for (int e = adj_off[i]; e < adj_off[i + 1]; e++) {
                    sum += cur[adj_to[e]];
                }
                nxt[i] = sum;
                total_k += sum;
            }
            MWC[k] = total_k;
            double* tmp = cur; cur = nxt; nxt = tmp;
        }
        if (wbuf != stack_w) free(wbuf);
    }
    int idx = 0;
    double total = 0, weighted = 0, length_sum = 0;
    for (int k = 1; k <= 10; k++) {
        values[idx++].d = MWC[k];
        total += MWC[k];
        weighted += MWC[k] / k;
        length_sum += MWC[k] * k;
    }
    for (int k = 2; k <= 6; k++) values[idx++].d = closed[k];
    for (int k = 1; k <= 7; k++) values[idx++].d = paths_ok ? (double)g->paths[k] : NAN;
    values[idx++].d = total;
    values[idx++].d = weighted;
    values[idx++].d = total ? length_sum / total : 0;
    values[idx++].d = MWC[2] ? MWC[3] / MWC[2] : 0;
    values[idx++].d = MWC[1] ? sqrt(MWC[2] / MWC[1]) : 0;
    for (int k = 3; k <= 6; k++) values[idx++].d = paths_ok ? (double)g->cycles[k] : NAN;
    values[idx++].d = n_heavy ? MWC[2] / n_heavy : 0;
    values[idx++].d = n_heavy ? MWC[3] / n_heavy : 0;
    values[idx++].d = n_heavy ? total / n_heavy : 0;
    values[idx++].d = log1p(MWC[2]);
    values[idx++].d = log1p(total);
    return idx;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_walk_all, NUM_WALK_DESCRIPTORS)

#define DEFINE_WALK_FUNC(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

DEFINE_WALK_FUNC(mwc1, 0)
DEFINE_WALK_FUNC(mwc2, 1)
DEFINE_WALK_FUNC(mwc3, 2)
DEFINE_WALK_FUNC(mwc4, 3)
DEFINE_WALK_FUNC(mwc5, 4)
DEFINE_WALK_FUNC(mwc6, 5)
DEFINE_WALK_FUNC(mwc7, 6)
DEFINE_WALK_FUNC(mwc8, 7)
DEFINE_WALK_FUNC(mwc9, 8)
DEFINE_WALK_FUNC(mwc10, 9)
DEFINE_WALK_FUNC(srw2, 10)
DEFINE_WALK_FUNC(srw3, 11)
DEFINE_WALK_FUNC(srw4, 12)
DEFINE_WALK_FUNC(srw5, 13)
DEFINE_WALK_FUNC(srw6, 14)
DEFINE_WALK_FUNC(pc1, 15)
DEFINE_WALK_FUNC(pc2, 16)
DEFINE_WALK_FUNC(pc3, 17)
DEFINE_WALK_FUNC(pc4, 18)
DEFINE_WALK_FUNC(pc5, 19)
DEFINE_WALK_FUNC(pc6, 20)
DEFINE_WALK_FUNC(pc7, 21)
DEFINE_WALK_FUNC(total_mwc, 22)
DEFINE_WALK_FUNC(weighted_mwc, 23)
DEFINE_WALK_FUNC(avg_walk, 24)
DEFINE_WALK_FUNC(mwc_ratio, 25)
DEFINE_WALK_FUNC(mwc_sqrt, 26)
DEFINE_WALK_FUNC(has_3cyc, 27)
DEFINE_WALK_FUNC(has_4cyc, 28)
DEFINE_WALK_FUNC(has_5cyc, 29)
DEFINE_WALK_FUNC(has_6cyc, 30)
DEFINE_WALK_FUNC(mwc2_per_atom, 31)
DEFINE_WALK_FUNC(mwc3_per_atom, 32)
DEFINE_WALK_FUNC(mwc_per_atom, 33)
DEFINE_WALK_FUNC(log_mwc2, 34)
DEFINE_WALK_FUNC(log_mwc, 35)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REGISTER_WALK(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_PROPERTIES; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_walkcounts(void) {
    /* Molecular walk counts */
    REGISTER_WALK("MWC1", "Molecular walk count length 1", desc_mwc1);
    REGISTER_WALK("MWC2", "Molecular walk count length 2", desc_mwc2);
    REGISTER_WALK("MWC3", "Molecular walk count length 3", desc_mwc3);
    REGISTER_WALK("MWC4", "Molecular walk count length 4", desc_mwc4);
    REGISTER_WALK("MWC5", "Molecular walk count length 5", desc_mwc5);
    REGISTER_WALK("MWC6", "Molecular walk count length 6", desc_mwc6);
    REGISTER_WALK("MWC7", "Molecular walk count length 7", desc_mwc7);
    REGISTER_WALK("MWC8", "Molecular walk count length 8", desc_mwc8);
    REGISTER_WALK("MWC9", "Molecular walk count length 9", desc_mwc9);
    REGISTER_WALK("MWC10", "Molecular walk count length 10", desc_mwc10);

    /* Self-returning walks */
    REGISTER_WALK("SRW2", "Self-returning walks length 2", desc_srw2);
    REGISTER_WALK("SRW3", "Self-returning walks length 3", desc_srw3);
    REGISTER_WALK("SRW4", "Self-returning walks length 4", desc_srw4);
    REGISTER_WALK("SRW5", "Self-returning walks length 5", desc_srw5);
    REGISTER_WALK("SRW6", "Self-returning walks length 6", desc_srw6);

    /* Path counts */
    REGISTER_WALK("PathCount1", "Simple paths of length 1", desc_pc1);
    REGISTER_WALK("PathCount2", "Simple paths of length 2", desc_pc2);
    REGISTER_WALK("PathCount3", "Simple paths of length 3", desc_pc3);
    REGISTER_WALK("PathCount4", "Simple paths of length 4", desc_pc4);
    REGISTER_WALK("PathCount5", "Simple paths of length 5", desc_pc5);
    REGISTER_WALK("PathCount6", "Simple paths of length 6", desc_pc6);
    REGISTER_WALK("PathCount7", "Simple paths of length 7", desc_pc7);

    /* Summary statistics */
    REGISTER_WALK("TotalMWC", "Total molecular walk count", desc_total_mwc);
    REGISTER_WALK("WeightedMWC", "Length-weighted walk count", desc_weighted_mwc);
    REGISTER_WALK("AvgWalkLength", "Average walk length", desc_avg_walk);
    REGISTER_WALK("MWC_Ratio", "MWC3/MWC2 ratio", desc_mwc_ratio);
    REGISTER_WALK("MWC_Sqrt", "sqrt(MWC2/MWC1)", desc_mwc_sqrt);

    /* Cycle indicators */
    REGISTER_WALK("Has3Cycle", "Contains 3-membered cycle", desc_has_3cyc);
    REGISTER_WALK("Has4Cycle", "Contains 4-membered cycle", desc_has_4cyc);
    REGISTER_WALK("Has5Cycle", "Contains 5-membered cycle", desc_has_5cyc);
    REGISTER_WALK("Has6Cycle", "Contains 6-membered cycle", desc_has_6cyc);

    /* Normalized walks */
    REGISTER_WALK("MWC2_PerAtom", "MWC2 per heavy atom", desc_mwc2_per_atom);
    REGISTER_WALK("MWC3_PerAtom", "MWC3 per heavy atom", desc_mwc3_per_atom);
    REGISTER_WALK("MWC_PerAtom", "Total MWC per heavy atom", desc_mwc_per_atom);

    /* Log-transformed */
    REGISTER_WALK("LogMWC2", "Log of MWC2+1", desc_log_mwc2);
    REGISTER_WALK("LogTotalMWC", "Log of total MWC+1", desc_log_mwc);
}
