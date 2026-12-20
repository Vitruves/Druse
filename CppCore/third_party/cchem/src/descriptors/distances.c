/* Compute all distance-based summaries in O(n) scratch space. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "distances.h"
#include "fast_linalg.h"

/* Each heavy atom is visited at most once per source. Stamps avoid a
 * whole-molecule reset for a small neighborhood in a long chain. */
int heavy_neighborhood(const molecule_t* mol, int start, int radius, neighbor_t* work) {
    return heavy_neighborhood_from(mol, &start, 1, start + 1, radius, work);
}

int heavy_neighborhood_from(const molecule_t* mol, const int* sources, int count,
                            int stamp, int radius, neighbor_t* work) {
    int tail = count;
    for (int i = 0; i < count; i++) {
        work[i].atom = sources[i];
        work[i].distance = 0;
        work[sources[i]].stamp = stamp;
    }
    for (int head = 0; head < tail; head++) {
        int d = work[head].distance + 1;
        if (d > radius) break;
        const atom_t* a = &mol->atoms[work[head].atom];
        for (int k = 0; k < a->num_neighbors; k++) {
            int j = a->neighbors[k];
            if (work[j].stamp == stamp || mol->atoms[j].element == ELEM_H) continue;
            work[j].stamp = stamp;
            work[tail].atom = j;
            work[tail++].distance = d;
        }
    }
    return tail;
}

static atom_type_t get_atom_type(element_t elem) {
    switch (elem) {
        case ELEM_C:  return ATYPE_C;
        case ELEM_N:  return ATYPE_N;
        case ELEM_O:  return ATYPE_O;
        case ELEM_S:  return ATYPE_S;
        case ELEM_F:
        case ELEM_Cl:
        case ELEM_Br:
        case ELEM_I:  return ATYPE_HAL;
        default:      return ATYPE_OTHER;
    }
}

typedef struct {
    int degree, distance, weighted;
    int queue, histogram;
    bool queued, ionizable;
    double intrinsic, chi, sum, paths, dependency, betweenness;
    int hetero_h;
    atom_type_t type;
} vertex_t;

typedef struct { int left, right; } closer_t;

static double intrinsic_state(const molecule_t* mol, const atom_t* a, int degree, int period) {
    if (!degree) return 0;
    int valence = outer_electrons(a->element) - attached_h(mol, a);
    return (4.0 * valence / (period * period) + 1.0) / degree;
}

/* Unweighted BFS and Brandes dependencies. A vertex at distance d
 * receives paths from all its predecessors at d-1 before it is popped.
 * Reverse traversal needs no matrix of predecessor lists. */
static void accumulate_pairs(const molecule_t* mol, int start, int heavy, vertex_t* v,
                             closer_t* nearer, distance_stats_t* stats) {
    int head = 0, tail = 1;
    v[0].queue = start;
    v[start].distance = 0;
    v[start].paths = 1;
    v[start].dependency = 0;
    bool first = true;
    int eccentricity = 0;
    int64_t total = 0;
    while (head < tail) {
        int i = v[head++].queue;
        const atom_t* a = &mol->atoms[i];
        for (int k = 0; k < a->num_neighbors; k++) {
            int j = a->neighbors[k];
            if (mol->atoms[j].element == ELEM_H) continue;
            int d = v[i].distance + 1;
            /* For Szeged, Mostar and PIv, count this source once on the
             * nearer end of each edge. An undiscovered j is at distance d
             * because all earlier BFS layers have already been visited. */
            if (v[j].distance == -1 || v[j].distance == d) {
                int b = a->neighbor_bonds[k];
                if (mol->bonds[b].atom1 == i) nearer[b].left++;
                else nearer[b].right++;
            }
            if (v[j].distance >= 0) {
                if (v[j].distance == d) v[j].paths += v[i].paths;
                /* Non-tree edges close a cycle. Minimize over every root. */
                if (v[j].distance >= v[i].distance) {
                    int length = d + v[j].distance;
                    if (!stats->girth || length < stats->girth) stats->girth = length;
                }
                continue;
            }
            v[tail++].queue = j;
            v[j].distance = d;
            v[j].paths = v[i].paths;
            v[j].dependency = 0;
            eccentricity = d;
            total += d;
            if (j < start) {
                first = false;
                continue;
            }

            stats->connected_pairs++;
            stats->wiener += d;
            v[d].histogram++;
            stats->wiener_polarity += d == 3;
            if (v[start].ionizable && v[j].ionizable) stats->chargeable_path_sum += d;
            stats->hyper_wiener += (double)d * (d + 1) / 2;
            stats->schultz += (v[start].degree + v[j].degree) * d;
            stats->gutman += v[start].degree * v[j].degree * d;
            if (d > stats->diameter) stats->diameter = d;
            if (d < MAX_DIST) {
                atom_type_t x = v[start].type, y = v[j].type;
                stats->pairs[x][y][d]++;
                if (x != y) stats->pairs[y][x][d]++;
            }
            double delta = (v[start].intrinsic - v[j].intrinsic) / ((d + 1.) * (d + 1.));
            stats->estate[start] += delta;
            stats->estate[j] -= delta;
            /* Sum hydrogen E-States without storing a distance matrix.
             * The perturbation of chi at the two sites has opposite sign. */
            stats->hydrogen_hetero_estate -= (v[start].hetero_h - v[j].hetero_h) *
                (v[start].chi - v[j].chi) / ((d + 1.) * (d + 1.));
        }
    }
    stats->components += first;
    /* A path with n vertices maximizes the Wiener index at n(n²-1)/6.
     * Use the same component sizes when normalizing disconnected inputs. */
    if (first) stats->linear_wiener += (int64_t)tail * (tail - 1) * (tail + 1) / 6;
    stats->eccentricity[start] = (uint16_t)eccentricity;
    stats->eccentric_connectivity += v[start].degree * eccentricity;
    if (eccentricity < stats->radius) stats->radius = eccentricity;
    stats->mean_eccentricity += (double)eccentricity / heavy;
    /* Wasserman–Faust correction for disconnected graphs. */
    if (total)
        stats->mean_closeness += ((double)(tail - 1) / total) *
                                 ((double)(tail - 1) / (heavy - 1)) / heavy;
    for (int p = tail - 1; p > 0; p--) {
        int i = v[p].queue;
        v[i].betweenness += 0.5 * v[i].dependency;
        const atom_t* a = &mol->atoms[i];
        for (int k = 0; k < a->num_neighbors; k++) {
            int j = a->neighbors[k];
            if (v[j].distance == v[i].distance - 1)
                v[j].dependency += (v[j].paths / v[i].paths) * (1 + v[i].dependency);
        }
    }
}

/* Balaban J uses inverse bond orders scaled by six (single 6, aromatic 4,
 * double 3, triple 2). For <= 128 heavy atoms, compute all-pairs integer
 * shortest paths via 8-wide int16x8_t NEON Floyd-Warshall (~0.8 us total). */
static double weighted_sum(const molecule_t* mol, int start, vertex_t* v) {
    int n = mol->num_atoms;
    int head = 0, tail = 1;
    v[0].queue = start;
    v[start].weighted = 0;
    while (head != tail) {
        int i = v[head].queue;
        if (++head == n) head = 0;
        v[i].queued = false;
        const atom_t* a = &mol->atoms[i];
        for (int k = 0; k < a->num_neighbors; k++) {
            int j = a->neighbors[k];
            if (mol->atoms[j].element == ELEM_H) continue;
            const bond_t* bond = &mol->bonds[a->neighbor_bonds[k]];
            int cost = bond->aromatic ? 4 : bond->type == BOND_DOUBLE ? 3 :
                       bond->type == BOND_TRIPLE ? 2 : 6;
            int d = v[i].weighted + cost;
            if (v[j].weighted >= 0 && v[j].weighted <= d) continue;
            v[j].weighted = d;
            if (!v[j].queued) {
                v[tail].queue = j;
                if (++tail == n) tail = 0;
                v[j].queued = true;
            }
        }
    }
    int64_t sum = 0;
    for (int i = 0; i < n; i++)
        if (v[i].weighted > 0) sum += v[i].weighted;
    return sum / 6.0;
}

/* Shared per-molecule weighted Floyd-Warshall cache (<= 128 heavy atoms)
 * reused between Balaban J (distance_stats) and BertzCT (weighted_distance_classes). */
typedef struct {
    const molecule_t* owner;
    uint64_t generation;
    int heavy;
    int h2a[128];
    int16_t wmat[128 * 128];
} wmat_cache_t;

static _Thread_local wmat_cache_t g_wmat_cache;

static const wmat_cache_t* get_weighted_matrix_128(const molecule_t* mol, int heavy) {
    uint64_t token = descriptor_cache_generation();
    if (token && g_wmat_cache.generation == token && g_wmat_cache.owner == mol &&
        g_wmat_cache.heavy == heavy) {
        return &g_wmat_cache;
    }
    g_wmat_cache.generation = 0;
    int n = mol->num_atoms;
    int a2h[128];
    int idx = 0;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element == ELEM_H) a2h[i] = -1;
        else { a2h[i] = idx; g_wmat_cache.h2a[idx] = i; idx++; }
    }
    int nn = heavy * heavy;
    for (int i = 0; i < nn; i++) g_wmat_cache.wmat[i] = 16000;
    for (int i = 0; i < heavy; i++) g_wmat_cache.wmat[i * heavy + i] = 0;
    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t* bond = &mol->bonds[b];
        int u = a2h[bond->atom1], w = a2h[bond->atom2];
        if (u < 0 || w < 0) continue;
        int16_t cost = bond->aromatic ? 4 : bond->type == BOND_DOUBLE ? 3 :
                       bond->type == BOND_TRIPLE ? 2 : 6;
        if (cost < g_wmat_cache.wmat[u * heavy + w]) {
            g_wmat_cache.wmat[u * heavy + w] = g_wmat_cache.wmat[w * heavy + u] = cost;
        }
    }
    fast_floyd_warshall_i16(g_wmat_cache.wmat, heavy);
    g_wmat_cache.heavy = heavy;
    g_wmat_cache.owner = mol;
    g_wmat_cache.generation = token;
    return &g_wmat_cache;
}

static void compute_balaban_sums_neon(const molecule_t* mol, int heavy, vertex_t* v) {
    const wmat_cache_t* wc = get_weighted_matrix_128(mol, heavy);
    for (int i = 0; i < heavy; i++) {
        const int16_t* row = wc->wmat + i * heavy;
        int64_t sum = 0;
        for (int j = 0; j < heavy; j++) {
            if (row[j] < 15000) sum += row[j];
        }
        v[wc->h2a[i]].sum = (double)sum / 6.0;
    }
}

const distance_stats_t* distance_stats(const molecule_t* mol) {
    static _Thread_local distance_stats_t stats;
    static _Thread_local uint64_t generation;
    static _Thread_local const molecule_t* owner;
    uint64_t token = descriptor_cache_generation();
    if (token && generation == token && owner == mol) return &stats;
    int n = mol->num_atoms;
    if (n < 0 || n > MAX_ATOMS) return NULL;
    if (n == 0) {
        memset(&stats, 0, offsetof(distance_stats_t, estate));
        generation = token;
        owner = mol;
        return &stats;
    }
    vertex_t stack_v[128];
    closer_t stack_nearer[256];
    vertex_t* v = (n <= 128) ? stack_v : calloc((size_t)n, sizeof(*v));
    closer_t* nearer = (mol->num_bonds < 256) ? stack_nearer
                                              : calloc((size_t)mol->num_bonds + 1, sizeof(*nearer));
    if (!v || !nearer) {
        if (v && v != stack_v) free(v);
        if (nearer && nearer != stack_nearer) free(nearer);
        return NULL;
    }
    if (v == stack_v) memset(v, 0, (size_t)n * sizeof(*v));
    if (nearer == stack_nearer) memset(nearer, 0, ((size_t)mol->num_bonds + 1) * sizeof(*nearer));
    memset(&stats, 0, offsetof(distance_stats_t, estate) + n * sizeof(double));
    int heavy = 0, edges = 0;
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        heavy++;
        v[i].degree = heavy_degree(mol, a);
        v[i].ionizable = ionizable_site(mol, a);
        edges += v[i].degree;
        v[i].type = get_atom_type(a->element);
        int period = element_period(a->element);
        v[i].intrinsic = stats.estate[i] = intrinsic_state(mol, a, v[i].degree, period);
        /* Kier–Hall electronegativity and H E-State, PaDEL convention.
         * Use one H contribution for each attached hydrogen. */
        v[i].chi = (valence_delta(mol, a) - v[i].degree) / (period * period);
        v[i].hetero_h = a->element == ELEM_C ? 0 : attached_h(mol, a);
        stats.hydrogen_hetero_estate += v[i].hetero_h * (.2 + v[i].chi);
    }
    edges /= 2;
    stats.radius = heavy;
    /* Populate the shared fast_graph_t BFS distance matrix during this single
     * all-pairs BFS pass so downstream modules skip their own BFS. */
    fast_graph_t* fg = (token && heavy > 0) ? fast_graph_get(mol) : NULL;
    int16_t* fg_dist = (fg && fg->n == heavy && !fg->bfs_done) ? fast_graph_alloc_bfs(fg) : NULL;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        for (int j = 0; j < n; j++) v[j].distance = -1;
        accumulate_pairs(mol, i, heavy, v, nearer, &stats);
        if (fg_dist) {
            int hi = fg->a2h[i];
            int16_t* row = fg_dist + (size_t)hi * (size_t)heavy;
            for (int hj = 0; hj < heavy; hj++) {
                row[hj] = (int16_t)v[fg->h2a[hj]].distance;
            }
        }
    }
    if (fg_dist) fg->bfs_done = true;
    for (int k = 0; k < mol->num_bonds; k++) {
        int x = nearer[k].left, y = nearer[k].right;
        stats.szeged += (double)x * y;
        stats.mostar += abs(x - y);
        stats.vertex_pi += x + y;
    }
    if (nearer != stack_nearer) free(nearer);
    /* Only compute Balaban J weighted sums when the molecule is connected and cyclic/tree */
    if (stats.components == 1 && edges > 0 && edges + 2 > heavy) {
        if (n <= 128 && heavy <= 128) {
            compute_balaban_sums_neon(mol, heavy, v);
        } else {
            for (int i = 0; i < n; i++) {
                if (mol->atoms[i].element == ELEM_H) continue;
                for (int j = 0; j < n; j++) v[j].weighted = -1;
                v[i].sum = weighted_sum(mol, i, v);
            }
        }
    }
    for (int d = 1; d <= stats.diameter; d++) {
        double count = v[d].histogram;
        if (!count) continue;
        double p = count / stats.connected_pairs;
        stats.harary += count / d;
        stats.distance_information += count * d * log2((double)stats.wiener / d);
        stats.distance_entropy -= p * log2(p);
    }
    int polar = 0;
    for (int i = 0; i < n; i++) {
        element_t e = mol->atoms[i].element;
        if (e == ELEM_H) continue;
        stats.mean_betweenness += v[i].betweenness / heavy;
        if (v[i].betweenness > stats.max_betweenness)
            stats.max_betweenness = v[i].betweenness;
        if (e == ELEM_N || e == ELEM_O || e == ELEM_S || e == ELEM_P ||
            v[i].type == ATYPE_HAL) {
            stats.polar_betweenness += v[i].betweenness;
            polar++;
        }
    }
    if (polar) stats.polar_betweenness /= polar;
    if (stats.connected_pairs) stats.average = (double)stats.wiener / stats.connected_pairs;
    if (stats.components == 1 && edges > 0 && edges + 2 > heavy) {
        for (int k = 0; k < mol->num_bonds; k++) {
            const bond_t* b = &mol->bonds[k];
            double product = v[b->atom1].sum * v[b->atom2].sum;
            if (product > 0) stats.balaban += 1.0 / sqrt(product);
        }
        stats.balaban *= (double)edges / (edges - heavy + 2);
    }
    if (v != stack_v) free(v);
    generation = token;
    owner = mol;
    return &stats;
}

/* Bertz symmetry uses the nearest 100 weighted distances, including
 * self. Integer sixths distinguish every supported bond length exactly. */
typedef struct {
    int nearest[100], atom;
} distance_row_t;

static int compare_ints(const void* a, const void* b) {
    return *(const int*)a - *(const int*)b;
}

static int compare_rows(const void* a, const void* b) {
    const distance_row_t* x = a;
    const distance_row_t* y = b;
    return memcmp(x->nearest, y->nearest, sizeof(x->nearest));
}

static void sort_ints_asc(int* arr, int n) {
    if (n <= 48) {
        for (int i = 1; i < n; i++) {
            int x = arr[i], j = i - 1;
            while (j >= 0 && arr[j] > x) { arr[j + 1] = arr[j]; j--; }
            arr[j + 1] = x;
        }
    } else {
        qsort(arr, (size_t)n, sizeof(int), compare_ints);
    }
}

bool weighted_distance_classes(const molecule_t* mol, int* classes) {
    int n = mol->num_atoms;
    int heavy = 0;
    for (int i = 0; i < n; i++) {
        if (mol->atoms[i].element != ELEM_H) heavy++;
    }
    if (heavy == 0) return true;

    /* Fast path (<= 128 atoms): reuse cached 8-wide int16x8_t NEON Floyd-Warshall */
    if (n <= 128 && heavy <= 128) {
        const wmat_cache_t* wc = get_weighted_matrix_128(mol, heavy);
        distance_row_t rows[128];
        int dists[128];
        int inf_val = 6 * n;
        int keep = heavy < 100 ? heavy : 100;
        for (int i = 0; i < heavy; i++) {
            const int16_t* row = wc->wmat + i * heavy;
            for (int j = 0; j < heavy; j++) {
                dists[j] = row[j] >= 15000 ? inf_val : (int)row[j];
            }
            sort_ints_asc(dists, heavy);
            memset(rows[i].nearest, 0, sizeof(rows[i].nearest));
            memcpy(rows[i].nearest, dists, (size_t)keep * sizeof(int));
            rows[i].atom = wc->h2a[i];
        }
        qsort(rows, (size_t)heavy, sizeof(*rows), compare_rows);
        int group = 0;
        for (int k = 0; k < heavy; k++) {
            if (!k || compare_rows(&rows[k - 1], &rows[k])) group++;
            classes[rows[k].atom] = group;
        }
        return true;
    }

    distance_row_t* rows = calloc(n, sizeof(*rows));
    int* distances = malloc(n * sizeof(*distances));
    vertex_t* v = calloc(n, sizeof(*v));
    bool ok = rows && distances && v;
    if (ok) {
        int count = 0;
        for (int i = 0; i < n; i++) {
            if (mol->atoms[i].element == ELEM_H) continue;
            for (int j = 0; j < n; j++) v[j].weighted = -1;
            weighted_sum(mol, i, v);
            int k = 0;
            for (int j = 0; j < n; j++) {
                if (mol->atoms[j].element != ELEM_H)
                    distances[k++] = v[j].weighted < 0 ? 6*n : v[j].weighted;
            }
            qsort(distances, k, sizeof(*distances), compare_ints);
            rows[count].atom = i;
            memcpy(rows[count++].nearest, distances, (k < 100 ? k : 100) * sizeof(*distances));
        }
        qsort(rows, count, sizeof(*rows), compare_rows);
        int group = 0;
        for (int k = 0; k < count; k++) {
            if (!k || compare_rows(&rows[k-1], &rows[k])) group++;
            classes[rows[k].atom] = group;
        }
    }
    free(rows);
    free(distances);
    free(v);
    return ok;
}
