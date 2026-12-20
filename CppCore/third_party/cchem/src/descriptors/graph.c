/* Graph descriptors on the undirected hydrogen-suppressed graph. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "distances.h"
#include "fast_linalg.h"
#include "spectrum.h"

#define NUM_GRAPH_DESCRIPTORS 30

typedef struct {
    descriptor_value_t values[NUM_GRAPH_DESCRIPTORS];
    spectral_indices_t spectral;
    int min_degree, source;
    bool spectrum_done, connectivity_done;
} graph_stats_t;

/* A unit edge and its residual reverse edge occupy consecutive slots.
 * Split each vertex into in/out nodes. The capacity between them is one
 * for vertex cuts, and at least the minimum degree for edge cuts. */
typedef struct { int to, next, capacity; } arc_t;
typedef struct { int first, previous, queue; } node_t;
typedef struct {
    node_t* nodes;
    arc_t* arcs;
    int size, used;
} network_t;

static void add_arc(network_t* g, int from, int to) {
    g->arcs[g->used] = (arc_t){to, g->nodes[from].first, 1};
    g->nodes[from].first = g->used++;
    g->arcs[g->used] = (arc_t){from, g->nodes[to].first, 0};
    g->nodes[to].first = g->used++;
}

/* Menger's theorem: count disjoint paths. Stop at the best known cut. */
static int local_cut(network_t* g, int src, int dst, int bound, bool vertices) {
    node_t* v = g->nodes;
    arc_t* a = g->arcs;
    for (int i = 0; i < g->used; i += 2) {
        a[i].capacity = !vertices && i < g->size ? bound : 1;
        a[i+1].capacity = 0;
    }
    int start = 2*src + 1, end = 2*dst, flow = 0;
    while (flow < bound) {
        for (int i = 0; i < g->size; i++) v[i].previous = -1;
        v[start].previous = -2;
        v[0].queue = start;
        int tail = 1;
        for (int h = 0; h < tail && v[end].previous == -1; h++) {
            int u = v[h].queue;
            for (int k = v[u].first; k != -1; k = a[k].next) {
                int w = a[k].to;
                if (!a[k].capacity || v[w].previous != -1) continue;
                v[w].previous = k;
                v[tail++].queue = w;
            }
        }
        if (v[end].previous < 0) break;
        for (int u = end; u != start; ) {
            int k = v[u].previous;
            a[k].capacity--;
            a[k ^ 1].capacity++;
            u = a[k ^ 1].to;
        }
        flow++;
    }
    return flow;
}

static bool connectivity(const molecule_t* mol, graph_stats_t* s) {
    int vertex = s->values[1].i ? s->min_degree : 0;
    int edge = vertex;
    if (vertex > 1) {
        int n = mol->num_atoms;
        network_t g = {.size = 2*n};
        g.nodes = malloc(g.size * sizeof(*g.nodes));
        g.arcs = malloc((g.size + 4 * mol->num_bonds) * sizeof(*g.arcs));
        if (!g.nodes || !g.arcs) {
            free(g.nodes);
            free(g.arcs);
            return false;
        }
        for (int i = 0; i < g.size; i++) g.nodes[i].first = -1;
        for (int i = 0; i < n; i++) add_arc(&g, 2*i, 2*i+1);
        for (int i = 0; i < mol->num_bonds; i++) {
            int u = mol->bonds[i].atom1, v = mol->bonds[i].atom2;
            if (mol->atoms[u].element == ELEM_H || mol->atoms[v].element == ELEM_H) continue;
            add_arc(&g, 2*u+1, 2*v);
            add_arc(&g, 2*v+1, 2*u);
        }
        /* A vertex cut below delta either separates the root from a
         * non-neighbor, or removes it and separates two of its neighbors. */
        int r = s->source;
        const atom_t* root = &mol->atoms[r];
        for (int i = 0; i < n && vertex > 1; i++)
            if (i != r && mol->atoms[i].element != ELEM_H && molecule_get_bond_index(mol, r, i) < 0)
                vertex = local_cut(&g, r, i, vertex, true);
        for (int i = 0; i < root->num_neighbors && vertex > 1; i++) {
            int u = root->neighbors[i];
            if (mol->atoms[u].element == ELEM_H) continue;
            for (int j = 0; j < i; j++) {
                int v = root->neighbors[j];
                if (mol->atoms[v].element != ELEM_H && molecule_get_bond_index(mol, u, v) < 0)
                    vertex = local_cut(&g, u, v, vertex, true);
            }
        }
        /* The global edge cut separates a fixed root from some vertex,
         * and cannot be smaller than the global vertex cut. */
        for (int i = 0; i < n && edge > vertex; i++)
            if (i != r && mol->atoms[i].element != ELEM_H)
                edge = local_cut(&g, r, i, edge, false);
        free(g.nodes);
        free(g.arcs);
    }
    s->values[27].d = vertex;
    s->values[28].d = edge;
    s->connectivity_done = true;
    return true;
}

/* Diagonalize L per component using fast_graph_t CSR. */
static bool laplacian_disconnected(const fast_graph_t* g, graph_stats_t* s) {
    spectral_indices_t* indices = &s->spectral;
    double mean = s->values[5].d;
    int n = g->n;
    int stack_loc[128];
    int* loc = (n <= 128) ? stack_loc : malloc((size_t)n * sizeof(int));
    double* mat = malloc(((size_t)n * (size_t)n + (size_t)n) * sizeof(double));
    if (!loc || !mat) {
        if (loc && loc != stack_loc) free(loc);
        free(mat);
        return false;
    }
    double* eig = mat + (size_t)n * (size_t)n;
    bool ok = true;
    for (int c = 0; ok && c < g->num_comps; c++) {
        int c0 = g->comp_off[c], c1 = g->comp_off[c + 1];
        int cn = c1 - c0;
        indices->laplacian_energy += mean;
        if (cn == 1) continue;
        memset(mat, 0, (size_t)cn * (size_t)cn * sizeof(double));
        for (int k = 0; k < cn; k++) loc[g->comp_nodes[c0 + k]] = k;
        for (int k = 0; k < cn; k++) {
            int u = g->comp_nodes[c0 + k];
            mat[(size_t)k * (size_t)cn + (size_t)k] = (double)g->deg[u];
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int lk = loc[g->adj_to[e]];
                if (lk > k) mat[(size_t)k * (size_t)cn + (size_t)lk] = -1.0;
            }
        }
        ok = fast_symmetric_eigenvalues(mat, cn, eig) == CCHEM_OK && eig[1] > 0.0;
        if (!ok) break;
        indices->log_trees -= log((double)cn);
        for (int i = 1; i < cn; i++) {
            indices->kirchhoff += (double)cn / eig[i];
            indices->log_trees += log(eig[i]);
            indices->laplacian_energy += fabs(eig[i] - mean);
        }
    }
    if (loc != stack_loc) free(loc);
    free(mat);
    if (fabs(indices->log_trees) < 1e-10) indices->log_trees = 0;
    return ok;
}

static bool spectrum(const molecule_t* mol, graph_stats_t* s) {
    int n = (int)s->values[3].i;
    descriptor_value_t* v = s->values;
    spectral_indices_t* indices = &s->spectral;
    if (n > MAX_SPECTRUM_ATOMS) {
        v[17].d = v[22].d = v[23].d = v[24].d = NAN;
        *indices = (spectral_indices_t){NAN, NAN, NAN, NAN, NAN, NAN};
    } else if (n) {
        fast_graph_t* g = fast_graph_get(mol);
        if (!g) return false;

        if (g->num_comps == 1) {
            /* Solve (A, L) simultaneously via 2-lane SoA NEON Householder,
             * caching g->adj_eig for qsar_classic at the same time! */
            double stack_leig[128];
            double* leig = (n <= 128) ? stack_leig : malloc((size_t)n * sizeof(double));
            if (!leig) return false;
            bool ok = fast_graph_ensure_adj_and_lap_eig(g, leig);
            if (!ok || (n > 1 && leig[1] <= 0.0)) {
                if (leig != stack_leig) free(leig);
                return false;
            }
            double mean = v[5].d;
            indices->laplacian_energy += mean;
            if (n > 1) {
                v[24].d = leig[1];
                indices->log_trees -= log((double)n);
                for (int i = 1; i < n; i++) {
                    indices->kirchhoff += (double)n / leig[i];
                    indices->log_trees += log(leig[i]);
                    indices->laplacian_energy += fabs(leig[i] - mean);
                }
            }
            if (leig != stack_leig) free(leig);
            if (fabs(indices->log_trees) < 1e-10) indices->log_trees = 0;
        } else {
            if (!fast_graph_ensure_adj_eig(g)) return false;
            if (!laplacian_disconnected(g, s)) return false;
        }

        const double* eig = g->adj_eig;
        v[22].d = eig[n - 1];
        if (n > 1) indices->gap = eig[n - 1] - eig[n - 2];
        double even = 0.0;
        for (int i = 0; i < n; i++) {
            v[23].d += fabs(eig[i]);
            indices->estrada += exp(eig[i]);
            even += cosh(eig[i]);
        }
        indices->bipartivity = fmin(1.0, even / indices->estrada);

        if (!fast_graph_ensure_adj_vec(g)) return false;
        for (int i = 0; i < n; i++)
            v[17].d = fmax(v[17].d, fabs(g->adj_vec[i]));
    }
    s->spectrum_done = true;
    return true;
}

static bool graph_summary(const molecule_t* mol, graph_stats_t* s) {
    memset(s, 0, sizeof(*s));
    const distance_stats_t* paths = distance_stats(mol);
    if (!paths) return false;
    int n = 0, max_degree = 0, branches = 0;
    double sum = 0, squares = 0, cubes = 0, products = 0;
    double closed = 0, triples = 0, local = 0;
    s->min_degree = MAX_NEIGHBORS + 1;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        int d = heavy_degree(mol, a);
        n++;
        sum += d;
        squares += d*d;
        cubes += d*d*d;
        if (d >= 3) branches++;
        if (d > max_degree) max_degree = d;
        if (d < s->min_degree) {
            s->min_degree = d;
            s->source = i;
        }
        int triangles = 0;
        for (int k = 0; k < a->num_neighbors; k++) {
            int u = a->neighbors[k];
            if (mol->atoms[u].element == ELEM_H) continue;
            products += d * heavy_degree(mol, &mol->atoms[u]);
            for (int l = 0; l < k; l++) {
                int w = a->neighbors[l];
                if (mol->atoms[w].element != ELEM_H && molecule_get_bond_index(mol, u, w) >= 0)
                    triangles++;
            }
        }
        closed += triangles;
        triples += d * (d - 1) / 2;
        if (d > 1) local += 2.0 * triangles / (d * (d - 1));
    }
    if (!n) return true;
    int edges = (int)sum / 2;
    descriptor_value_t* v = s->values;
    v[0].d = n > 1 ? sum / (n * (n - 1)) : 0;
    v[1].i = paths->components == 1;
    v[2].i = paths->components;
    v[3].i = n;
    v[4].i = edges;
    v[5].d = sum / n;
    v[6].d = max_degree;
    v[7].d = fmax(0.0, squares / n - v[5].d * v[5].d);
    /* Pearson correlation over both directions of every bond. */
    double denom = sum * cubes - squares * squares;
    v[8].d = denom ? (sum * products - squares * squares) / denom : 0;
    v[9].d = paths->diameter;
    v[10].d = paths->radius;
    v[11].d = paths->mean_eccentricity;
    v[12].d = (double)paths->wiener;
    v[13].d = paths->average;
    v[14].d = paths->mean_betweenness;
    v[15].d = paths->max_betweenness;
    v[16].d = paths->mean_closeness;
    v[18].d = paths->polar_betweenness;
    v[19].d = v[21].d = triples ? closed / triples : 0;
    v[20].d = local / n;
    v[25].i = edges - n + paths->components;
    v[26].i = paths->girth;
    v[29].d = (double)branches / n;
    return true;
}

int descriptors_compute_graph_all(const molecule_t* mol, descriptor_value_t* values) {
    graph_stats_t s;
    if (!mol || !values || !graph_summary(mol, &s) || !spectrum(mol, &s) ||
        !connectivity(mol, &s)) return -1;
    memcpy(values, s.values, sizeof(s.values));
    return NUM_GRAPH_DESCRIPTORS;
}

/* Avoid dense eigenvalue or flow calculations for simple graph queries. */
static graph_stats_t* cached_summary(const molecule_t* mol) {
    static _Thread_local graph_stats_t stats;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;
    uint64_t token = descriptor_cache_generation();
    if (!token || token != generation || owner != mol) {
        generation = 0;
        if (!graph_summary(mol, &stats)) return NULL;
        generation = token;
        owner = mol;
    }
    return &stats;
}

const spectral_indices_t* spectral_indices(const molecule_t* mol) {
    graph_stats_t* s = cached_summary(mol);
    if (!s || (!s->spectrum_done && !spectrum(mol, s))) return NULL;
    return &s->spectral;
}

static cchem_status_t cached_value(const molecule_t* mol, int index, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    graph_stats_t* s = cached_summary(mol);
    if (!s) return CCHEM_ERROR_MEMORY;
    if ((index == 17 || (index >= 22 && index <= 24)) && !s->spectrum_done &&
        !spectrum(mol, s)) return CCHEM_ERROR_MEMORY;
    if ((index == 27 || index == 28) && !s->connectivity_done &&
        !connectivity(mol, s)) return CCHEM_ERROR_MEMORY;
    *value = s->values[index];
    return CCHEM_OK;
}

#define GRAPH_DESC_FN(name, idx) \
static cchem_status_t desc_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, idx, value); \
}

GRAPH_DESC_FN(graph_density, 0)
GRAPH_DESC_FN(is_connected, 1)
GRAPH_DESC_FN(component_count, 2)
GRAPH_DESC_FN(graph_vertex_count, 3)
GRAPH_DESC_FN(graph_edge_count, 4)
GRAPH_DESC_FN(graph_mean_degree, 5)
GRAPH_DESC_FN(graph_max_degree, 6)
GRAPH_DESC_FN(graph_degree_variance, 7)
GRAPH_DESC_FN(degree_assortativity, 8)
GRAPH_DESC_FN(graph_diameter, 9)
GRAPH_DESC_FN(graph_radius, 10)
GRAPH_DESC_FN(mean_eccentricity, 11)
GRAPH_DESC_FN(graph_wiener_index, 12)
GRAPH_DESC_FN(graph_mean_path_length, 13)
GRAPH_DESC_FN(mean_betweenness, 14)
GRAPH_DESC_FN(max_betweenness, 15)
GRAPH_DESC_FN(mean_closeness, 16)
GRAPH_DESC_FN(max_eigenvector_centrality, 17)
GRAPH_DESC_FN(polar_atom_centrality, 18)
GRAPH_DESC_FN(global_clustering, 19)
GRAPH_DESC_FN(mean_local_clustering, 20)
GRAPH_DESC_FN(graph_transitivity, 21)
GRAPH_DESC_FN(spectral_radius, 22)
GRAPH_DESC_FN(graph_energy, 23)
GRAPH_DESC_FN(algebraic_connectivity, 24)
GRAPH_DESC_FN(cyclomatic_number, 25)
GRAPH_DESC_FN(graph_girth, 26)
GRAPH_DESC_FN(vertex_connectivity, 27)
GRAPH_DESC_FN(edge_connectivity, 28)
GRAPH_DESC_FN(branching_index, 29)

/* ============================================================================
 * Registration
 * ============================================================================ */

#define REG_GRAPH_INT(dname, ddesc, fn) do { \
    memset(&def, 0, sizeof(def)); \
    strncpy(def.name, dname, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, ddesc, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_CUSTOM; \
    def.value_type = DESC_VALUE_INT; \
    def.compute = fn; \
    descriptor_register(&def); \
} while(0)

#define REG_GRAPH_DBL(dname, ddesc, fn) do { \
    memset(&def, 0, sizeof(def)); \
    strncpy(def.name, dname, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, ddesc, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_CUSTOM; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = fn; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_graph(void) {
    descriptor_def_t def;

    /* Basic properties */
    REG_GRAPH_DBL("GraphDensity", "Graph edge density (edges/possible edges)", desc_graph_density);
    REG_GRAPH_INT("IsConnected", "Is molecular graph connected (1/0)", desc_is_connected);
    REG_GRAPH_INT("ComponentCount", "Number of connected components", desc_component_count);
    REG_GRAPH_INT("GraphVertexCount", "Number of heavy atom vertices", desc_graph_vertex_count);
    REG_GRAPH_INT("GraphEdgeCount", "Number of bond edges", desc_graph_edge_count);

    /* Degree statistics */
    REG_GRAPH_DBL("GraphMeanDegree", "Mean vertex degree", desc_graph_mean_degree);
    REG_GRAPH_DBL("GraphMaxDegree", "Maximum vertex degree", desc_graph_max_degree);
    REG_GRAPH_DBL("GraphDegreeVariance", "Variance of vertex degrees", desc_graph_degree_variance);
    REG_GRAPH_DBL("DegreeAssortativity", "Degree assortativity coefficient", desc_degree_assortativity);

    /* Path-based */
    REG_GRAPH_DBL("GraphDiameter", "Graph diameter (max eccentricity)", desc_graph_diameter);
    REG_GRAPH_DBL("GraphRadius", "Graph radius (min eccentricity)", desc_graph_radius);
    REG_GRAPH_DBL("MeanEccentricity", "Mean vertex eccentricity", desc_mean_eccentricity);
    REG_GRAPH_DBL("GraphWienerIndex", "Wiener topological index", desc_graph_wiener_index);
    REG_GRAPH_DBL("GraphMeanPathLength", "Average shortest path length", desc_graph_mean_path_length);

    /* Centrality */
    REG_GRAPH_DBL("MeanBetweenness", "Mean unnormalized betweenness centrality", desc_mean_betweenness);
    REG_GRAPH_DBL("MaxBetweenness", "Maximum unnormalized betweenness centrality", desc_max_betweenness);
    REG_GRAPH_DBL("MeanCloseness", "Mean closeness centrality", desc_mean_closeness);
    REG_GRAPH_DBL("MaxEigenvectorCentrality", "Maximum eigenvector centrality", desc_max_eigenvector_centrality);
    REG_GRAPH_DBL("PolarAtomCentrality", "Mean betweenness of N, O, S, P and halogens", desc_polar_atom_centrality);

    /* Clustering */
    REG_GRAPH_DBL("GlobalClustering", "Global clustering coefficient", desc_global_clustering);
    REG_GRAPH_DBL("MeanLocalClustering", "Mean local clustering coefficient", desc_mean_local_clustering);
    REG_GRAPH_DBL("GraphTransitivity", "Graph transitivity", desc_graph_transitivity);

    /* Spectral */
    REG_GRAPH_DBL("SpectralRadius", "Largest eigenvalue of adjacency matrix", desc_spectral_radius);
    REG_GRAPH_DBL("GraphEnergy", "Graph energy (sum of |eigenvalues|)", desc_graph_energy);
    REG_GRAPH_DBL("AlgebraicConnectivity", "Second smallest Laplacian eigenvalue", desc_algebraic_connectivity);

    /* Structural */
    REG_GRAPH_INT("CyclomaticNumber", "Cyclomatic complexity (independent cycles)", desc_cyclomatic_number);
    REG_GRAPH_INT("GraphGirth", "Girth (shortest cycle length)", desc_graph_girth);
    REG_GRAPH_DBL("VertexConnectivity", "Vertex connectivity", desc_vertex_connectivity);
    REG_GRAPH_DBL("EdgeConnectivity", "Edge connectivity", desc_edge_connectivity);

    /* ADME-specific */
    REG_GRAPH_DBL("BranchingIndex", "Molecular branching index", desc_branching_index);
}
