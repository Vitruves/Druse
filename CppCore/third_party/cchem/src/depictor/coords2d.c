/**
 * @file coords2d.c
 * @brief 2D coordinate generation for molecular depiction
 *
 * Modular 2D layout coordinator supporting:
 * - Independent connected-component layout & grid packing (salts, mixtures, hydrates)
 * - Ring systems (isolated, fused, spiro, macrocycles, bridged/cage KK solver)
 * - E/Z and linear-sp chain placement
 * - Topology-preserving overlap resolution (acyclic bond flips & angular nudges)
 * - Principal horizontal axis alignment
 * - ARM NEON vectorized coordinate transforms and clash scoring
 */

#include "cchem/depictor/coords2d.h"
#include "cchem/depictor/layout2d.h"
#include "cchem/depictor/force_directed.h"
#include "cchem/depictor/types.h"
#include "cchem/canonicalizer/bond.h"
#include "cchem/canonicalizer/stereo.h"
#include "depictor_simd.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const coords2d_options_t DEFAULT_OPTIONS = COORDS2D_OPTIONS_DEFAULT;

/* ============== Overlap Resolution via Acyclic Bond Flips & Nudges ============== */

/* Compute smooth clash penalty among atoms in `comp_atoms[0..comp_n-1]`.
 * Only penalizes non-bonded pairs closer than `thresh`. */
static double component_clash_penalty(const molecule_t* mol, const point2d_t* coords,
                                      const int* comp_atoms, int comp_n, double thresh) {
    double thresh_sq = thresh * thresh;
    double penalty = 0.0;

    double stack_x[256], stack_y[256];
    double* px = (comp_n <= 256) ? stack_x : malloc((size_t)comp_n * sizeof(double));
    double* py = (comp_n <= 256) ? stack_y : malloc((size_t)comp_n * sizeof(double));
    if (!px || !py) {
        if (comp_n > 256) { free(px); free(py); }
        return 0.0;
    }
    for (int i = 0; i < comp_n; i++) {
        px[i] = coords[comp_atoms[i]].x;
        py[i] = coords[comp_atoms[i]].y;
    }

    for (int a = 0; a < comp_n; a++) {
        int u = comp_atoms[a];
        const atom_t* ua = &mol->atoms[u];
        double ax = px[a], ay = py[a];
        int b = a + 1;
#if DEPICT_HAVE_NEON
        float64x2_t vax = vdupq_n_f64(ax);
        float64x2_t vay = vdupq_n_f64(ay);
        float64x2_t vth = vdupq_n_f64(thresh_sq);
        for (; b + 1 < comp_n; b += 2) {
            float64x2_t dx = vsubq_f64(vax, vld1q_f64(px + b));
            float64x2_t dy = vsubq_f64(vay, vld1q_f64(py + b));
            float64x2_t d2 = vfmaq_f64(vmulq_f64(dx, dx), dy, dy);
            uint64x2_t hit = vcltq_f64(d2, vth);
            uint64_t h0 = vgetq_lane_u64(hit, 0);
            uint64_t h1 = vgetq_lane_u64(hit, 1);
            if (h0 | h1) {
                if (h0) {
                    int v = comp_atoms[b];
                    bool bonded = false;
                    for (int k = 0; k < ua->num_neighbors; k++)
                        if (ua->neighbors[k] == v) { bonded = true; break; }
                    if (!bonded) {
                        double diff = thresh - sqrt(vgetq_lane_f64(d2, 0));
                        penalty += diff * diff + 0.05;
                    }
                }
                if (h1) {
                    int v = comp_atoms[b + 1];
                    bool bonded = false;
                    for (int k = 0; k < ua->num_neighbors; k++)
                        if (ua->neighbors[k] == v) { bonded = true; break; }
                    if (!bonded) {
                        double diff = thresh - sqrt(vgetq_lane_f64(d2, 1));
                        penalty += diff * diff + 0.05;
                    }
                }
            }
        }
#endif
        for (; b < comp_n; b++) {
            double dx = ax - px[b];
            double dy = ay - py[b];
            double d2 = dx * dx + dy * dy;
            if (d2 < thresh_sq) {
                int v = comp_atoms[b];
                bool bonded = false;
                for (int k = 0; k < ua->num_neighbors; k++)
                    if (ua->neighbors[k] == v) { bonded = true; break; }
                if (!bonded) {
                    double diff = thresh - sqrt(d2);
                    penalty += diff * diff + 0.05;
                }
            }
        }
    }

    if (comp_n > 256) { free(px); free(py); }
    return penalty;
}

/* Check whether bond `bidx` is a double bond or directly adjacent to an E/Z-specified double bond */
static bool bond_is_ez_locked(const molecule_t* mol, int bidx) {
    const bond_t* b = &mol->bonds[bidx];
    if (bond_base_type(b->type) != BOND_SINGLE) return true;
    int ends[2] = {b->atom1, b->atom2};
    for (int e = 0; e < 2; e++) {
        const atom_t* a = &mol->atoms[ends[e]];
        for (int k = 0; k < a->num_neighbors; k++) {
            int nb_b = a->neighbor_bonds[k];
            if (nb_b < 0 || nb_b == bidx) continue;
            if (bond_base_type(mol->bonds[nb_b].type) == BOND_DOUBLE) {
                /* Check if that double bond has any E/Z stereo markers */
                const bond_t* db = &mol->bonds[nb_b];
                if (db->stereo != STEREO_NONE) return true;
                int other_end = (db->atom1 == ends[e]) ? db->atom2 : db->atom1;
                const atom_t* oa = &mol->atoms[other_end];
                for (int j = 0; j < oa->num_neighbors; j++) {
                    if (oa->neighbors[j] == ends[e]) continue;
                    int ref1 = (db->atom1 == ends[e]) ? bond_get_other_atom(b, ends[e]) : oa->neighbors[j];
                    int ref2 = (db->atom1 == ends[e]) ? oa->neighbors[j] : bond_get_other_atom(b, ends[e]);
                    if (stereo_calc_ez(mol, nb_b, ref1, ref2) != STEREO_NONE) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

/* Collect the connected subtree on the `seed` side of cut edge `(anchor, seed)` */
static int collect_subtree(const molecule_t* mol, int anchor, int seed,
                           int* out_atoms, bool* visited, int* queue) {
    int head = 0, tail = 0;
    visited[anchor] = true;
    visited[seed] = true;
    queue[tail++] = seed;
    while (head < tail) {
        int u = queue[head++];
        out_atoms[head - 1] = u;
        const atom_t* ua = &mol->atoms[u];
        for (int k = 0; k < ua->num_neighbors; k++) {
            int nb = ua->neighbors[k];
            if (!visited[nb]) {
                visited[nb] = true;
                queue[tail++] = nb;
            }
        }
    }
    /* Reset visited flags for only touched nodes */
    visited[anchor] = false;
    for (int i = 0; i < tail; i++) visited[out_atoms[i]] = false;
    return tail;
}

/* Reflect a set of atoms across the line passing through p1 and p2 */
static void reflect_atoms_across_line(point2d_t* coords, const int* atoms, int count,
                                      point2d_t p1, point2d_t p2) {
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double d2 = dx * dx + dy * dy;
    if (d2 < 1e-12) return;
    double inv_d2 = 1.0 / d2;
    double c2 = (dx * dx - dy * dy) * inv_d2;
    double s2 = (2.0 * dx * dy) * inv_d2;

    for (int i = 0; i < count; i++) {
        int a = atoms[i];
        double vx = coords[a].x - p1.x;
        double vy = coords[a].y - p1.y;
        coords[a].x = p1.x + vx * c2 + vy * s2;
        coords[a].y = p1.y + vx * s2 - vy * c2;
    }
}

/* Rotate a set of atoms around pivot by angle `rad` */
static void rotate_atoms_around_pivot(point2d_t* coords, const int* atoms, int count,
                                      point2d_t pivot, double rad) {
    double c = cos(rad), s = sin(rad);
    for (int i = 0; i < count; i++) {
        int a = atoms[i];
        double vx = coords[a].x - pivot.x;
        double vy = coords[a].y - pivot.y;
        coords[a].x = pivot.x + vx * c - vy * s;
        coords[a].y = pivot.y + vx * s + vy * c;
    }
}

/* Resolve atom overlaps within a component without distorting bond lengths or rings:
 * Pass 1: 180-degree reflections of smaller subtrees around acyclic single bonds.
 * Pass 2: Small angular nudges (+/-15, +/-30 deg) around acyclic bonds if clashes remain. */
static void resolve_component_overlaps(layout_context_t* ctx,
                                       const int* comp_atoms, int comp_n,
                                       const bool* in_comp) {
    if (comp_n < 4) return;

    const molecule_t* mol = ctx->mol;
    point2d_t* coords = ctx->coords->coords_2d;
    const double clash_thresh = ctx->bond_length * 0.65;

    double best_pen = component_clash_penalty(mol, coords, comp_atoms, comp_n, clash_thresh);
    if (best_pen <= 1e-9) return;

    /* Collect candidate acyclic single bonds in this component */
    int* cand_bonds = malloc((size_t)mol->num_bonds * sizeof(int));
    int* sub_atoms = malloc((size_t)comp_n * sizeof(int));
    int* queue = malloc((size_t)comp_n * sizeof(int));
    bool* visited = calloc((size_t)mol->num_atoms, sizeof(bool));
    if (!cand_bonds || !sub_atoms || !queue || !visited) {
        free(cand_bonds); free(sub_atoms); free(queue); free(visited);
        return;
    }

    int n_cand = 0;
    for (int b = 0; b < mol->num_bonds; b++) {
        const bond_t* bond = &mol->bonds[b];
        if (bond->in_ring) continue;
        if (!in_comp[bond->atom1] || !in_comp[bond->atom2]) continue;
        if (bond_base_type(bond->type) != BOND_SINGLE) continue;
        bool is_term_h = (mol->atoms[bond->atom1].element == ELEM_H ||
                          mol->atoms[bond->atom2].element == ELEM_H);
        if (!is_term_h &&
            (mol->atoms[bond->atom1].num_neighbors <= 1 ||
             mol->atoms[bond->atom2].num_neighbors <= 1)) continue;
        cand_bonds[n_cand++] = b;
    }

    /* Pass 1: Subtree reflections across acyclic single bonds (up to 3 sweeps) */
    for (int sweep = 0; sweep < 3 && best_pen > 1e-9; sweep++) {
        bool improved = false;
        for (int c = 0; c < n_cand && best_pen > 1e-9; c++) {
            int b = cand_bonds[c];
            int u = mol->bonds[b].atom1;
            int v = mol->bonds[b].atom2;

            /* Collect smaller side of the cut bond */
            int sub_n = collect_subtree(mol, u, v, sub_atoms, visited, queue);
            int anchor = u, pivot_nb = v;
            if (sub_n > comp_n / 2) {
                sub_n = collect_subtree(mol, v, u, sub_atoms, visited, queue);
                anchor = v;
                pivot_nb = u;
            }
            if (sub_n <= 1) continue;

            reflect_atoms_across_line(coords, sub_atoms, sub_n, coords[anchor], coords[pivot_nb]);
            double pen = component_clash_penalty(mol, coords, comp_atoms, comp_n, clash_thresh);
            if (pen + 1e-6 < best_pen) {
                best_pen = pen;
                improved = true;
            } else {
                /* Revert reflection (involution) */
                reflect_atoms_across_line(coords, sub_atoms, sub_n, coords[anchor], coords[pivot_nb]);
            }
        }
        if (!improved) break;
    }

    /* Pass 2: Small angular nudges (+/-15, +/-30, +/-45 deg) on non-E/Z-locked acyclic bonds */
    if (best_pen > 1e-9) {
        static const double nudge_angles[6] = {
            15.0 * M_PI / 180.0, -15.0 * M_PI / 180.0,
            30.0 * M_PI / 180.0, -30.0 * M_PI / 180.0,
            45.0 * M_PI / 180.0, -45.0 * M_PI / 180.0
        };
        for (int c = 0; c < n_cand && best_pen > 1e-9; c++) {
            int b = cand_bonds[c];
            if (bond_is_ez_locked(mol, b)) continue;
            int u = mol->bonds[b].atom1;
            int v = mol->bonds[b].atom2;

            int sub_n = collect_subtree(mol, u, v, sub_atoms, visited, queue);
            int anchor = u;
            if (sub_n > comp_n / 2) {
                sub_n = collect_subtree(mol, v, u, sub_atoms, visited, queue);
                anchor = v;
            }
            if (sub_n < 1) continue;

            double chosen_ang = 0.0;
            for (int k = 0; k < 6; k++) {
                rotate_atoms_around_pivot(coords, sub_atoms, sub_n, coords[anchor], nudge_angles[k]);
                double pen = component_clash_penalty(mol, coords, comp_atoms, comp_n, clash_thresh);
                if (pen + 1e-6 < best_pen) {
                    best_pen = pen;
                    chosen_ang = nudge_angles[k];
                }
                rotate_atoms_around_pivot(coords, sub_atoms, sub_n, coords[anchor], -nudge_angles[k]);
            }
            if (chosen_ang != 0.0) {
                rotate_atoms_around_pivot(coords, sub_atoms, sub_n, coords[anchor], chosen_ang);
            }
        }
    }

    free(cand_bonds);
    free(sub_atoms);
    free(queue);
    free(visited);
}

/* Align an elongated component's principal axis horizontally */
static void align_component_horizontal(point2d_t* coords, const int* atoms, int count) {
    if (count < 3) return;

    double mx = 0.0, my = 0.0;
    for (int i = 0; i < count; i++) {
        mx += coords[atoms[i]].x;
        my += coords[atoms[i]].y;
    }
    mx /= count;
    my /= count;

    double cxx = 0.0, cyy = 0.0, cxy = 0.0;
    for (int i = 0; i < count; i++) {
        double dx = coords[atoms[i]].x - mx;
        double dy = coords[atoms[i]].y - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }

    double trace = cxx + cyy;
    if (trace < 1e-9) return;
    double diff = cxx - cyy;
    double disc = sqrt(diff * diff + 4.0 * cxy * cxy);
    double lam1 = 0.5 * (trace + disc);
    double lam2 = 0.5 * (trace - disc);

    /* Only rotate clearly elongated molecules so symmetric rings keep canonical orientation */
    if (lam2 > 1e-9 && (lam1 / lam2) < 1.8) return;

    double angle = 0.5 * atan2(2.0 * cxy, diff);
    if (fabs(angle) < 1e-3) return;

    double c = cos(-angle), s = sin(-angle);
    for (int i = 0; i < count; i++) {
        int a = atoms[i];
        double dx = coords[a].x - mx;
        double dy = coords[a].y - my;
        coords[a].x = mx + dx * c - dy * s;
        coords[a].y = my + dx * s + dy * c;
    }
}

/* ============== Connected Component Decomposition ============== */

typedef struct {
    int* atoms;
    int count;
    double min_x, max_x, min_y, max_y;
} component_t;

static int compare_components_desc(const void* a, const void* b) {
    const component_t* ca = (const component_t*)a;
    const component_t* cb = (const component_t*)b;
    return cb->count - ca->count;
}

/* ============== Main API ============== */

mol_coords_t* coords2d_generate(const molecule_t* mol, const coords2d_options_t* options) {
    if (!mol || mol->num_atoms == 0) return NULL;

    const coords2d_options_t* opts = options ? options : &DEFAULT_OPTIONS;
    const int n = mol->num_atoms;

    mol_coords_t* result = mol_coords_create(n);
    if (!result) return NULL;
    result->has_2d = true;

    layout_context_t* ctx = layout_context_create(mol, result, opts);
    if (!ctx) {
        mol_coords_free(result);
        return NULL;
    }

    layout_detect_ring_systems(ctx);

    /* Find connected components via BFS */
    int* comp_id = malloc((size_t)n * sizeof(int));
    int* bfs_q = malloc((size_t)n * sizeof(int));
    if (!comp_id || !bfs_q) {
        free(comp_id); free(bfs_q);
        layout_context_free(ctx);
        mol_coords_free(result);
        return NULL;
    }
    for (int i = 0; i < n; i++) comp_id[i] = -1;

    int num_comps = 0;
    for (int i = 0; i < n; i++) {
        if (comp_id[i] >= 0) continue;
        int head = 0, tail = 0;
        comp_id[i] = num_comps;
        bfs_q[tail++] = i;
        while (head < tail) {
            int u = bfs_q[head++];
            const atom_t* ua = &mol->atoms[u];
            for (int k = 0; k < ua->num_neighbors; k++) {
                int nb = ua->neighbors[k];
                if (comp_id[nb] < 0) {
                    comp_id[nb] = num_comps;
                    bfs_q[tail++] = nb;
                }
            }
        }
        num_comps++;
    }
    free(bfs_q);

    component_t* comps = calloc((size_t)num_comps, sizeof(component_t));
    int* comp_atom_pool = malloc((size_t)n * sizeof(int));
    bool* in_comp = calloc((size_t)n, sizeof(bool));
    if (!comps || !comp_atom_pool || !in_comp) {
        free(comp_id); free(comps); free(comp_atom_pool); free(in_comp);
        layout_context_free(ctx);
        mol_coords_free(result);
        return NULL;
    }

    for (int i = 0; i < n; i++) comps[comp_id[i]].count++;
    int offset = 0;
    for (int c = 0; c < num_comps; c++) {
        comps[c].atoms = comp_atom_pool + offset;
        offset += comps[c].count;
        comps[c].count = 0;
    }
    for (int i = 0; i < n; i++) {
        int c = comp_id[i];
        comps[c].atoms[comps[c].count++] = i;
    }
    free(comp_id);

    /* Sort components largest-first so the primary molecule comes first */
    if (num_comps > 1) {
        qsort(comps, (size_t)num_comps, sizeof(component_t), compare_components_desc);
    }

    /* Lay out each connected component independently */
    point2d_t* coords = result->coords_2d;
    for (int c = 0; c < num_comps; c++) {
        for (int i = 0; i < comps[c].count; i++) {
            in_comp[comps[c].atoms[i]] = true;
        }

        layout_place_ring_systems_component(ctx, in_comp);
        layout_place_chains_component(ctx, in_comp);

        /* Safety fallback for any unplaced atom in this component */
        for (int i = 0; i < comps[c].count; i++) {
            int a = comps[c].atoms[i];
            if (!ctx->placed[a]) {
                coords[a] = (point2d_t){i * opts->bond_length, 0.0};
                ctx->placed[a] = true;
            }
        }

        resolve_component_overlaps(ctx, comps[c].atoms, comps[c].count, in_comp);
        align_component_horizontal(coords, comps[c].atoms, comps[c].count);

        /* Record component bounding box */
        double minx = coords[comps[c].atoms[0]].x, maxx = minx;
        double miny = coords[comps[c].atoms[0]].y, maxy = miny;
        for (int i = 1; i < comps[c].count; i++) {
            point2d_t p = coords[comps[c].atoms[i]];
            if (p.x < minx) minx = p.x;
            if (p.x > maxx) maxx = p.x;
            if (p.y < miny) miny = p.y;
            if (p.y > maxy) maxy = p.y;
        }
        comps[c].min_x = minx; comps[c].max_x = maxx;
        comps[c].min_y = miny; comps[c].max_y = maxy;

        for (int i = 0; i < comps[c].count; i++) {
            in_comp[comps[c].atoms[i]] = false;
        }
    }

    /* Pack multiple disconnected components cleanly (salts, counterions, mixtures) */
    if (num_comps > 1) {
        double gap = opts->bond_length * 2.2;
        double cursor_x = 0.0;
        double row_y = 0.0;
        double row_max_h = 0.0;
        int per_row = (num_comps <= 4) ? num_comps : (int)ceil(sqrt((double)num_comps));

        for (int c = 0; c < num_comps; c++) {
            if (c > 0 && (c % per_row) == 0) {
                cursor_x = 0.0;
                row_y += row_max_h + gap;
                row_max_h = 0.0;
            }
            double w = comps[c].max_x - comps[c].min_x;
            double h = comps[c].max_y - comps[c].min_y;
            double cy = 0.5 * (comps[c].min_y + comps[c].max_y);
            double shift_x = cursor_x - comps[c].min_x;
            double shift_y = row_y - cy;

            for (int i = 0; i < comps[c].count; i++) {
                int a = comps[c].atoms[i];
                coords[a].x += shift_x;
                coords[a].y += shift_y;
            }
            cursor_x += w + gap;
            if (h > row_max_h) row_max_h = h;
        }
    }

    free(comps);
    free(comp_atom_pool);
    free(in_comp);

    coords2d_center(result);
    layout_context_free(ctx);

    return result;
}

void coords2d_center(mol_coords_t* coords) {
    if (!coords || !coords->has_2d || coords->num_atoms == 0) return;

    const int n = coords->num_atoms;
    double* raw = (double*)coords->coords_2d;

#if DEPICT_HAVE_NEON
    float64x2_t vsum = vdupq_n_f64(0.0);
    for (int i = 0; i < n; i++) {
        vsum = vaddq_f64(vsum, vld1q_f64(raw + (size_t)i * 2));
    }
    float64x2_t vcentroid = vmulq_f64(vsum, vdupq_n_f64(1.0 / n));
    for (int i = 0; i < n; i++) {
        float64x2_t p = vld1q_f64(raw + (size_t)i * 2);
        vst1q_f64(raw + (size_t)i * 2, vsubq_f64(p, vcentroid));
    }
#else
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < n; i++) {
        sx += raw[(size_t)i * 2];
        sy += raw[(size_t)i * 2 + 1];
    }
    double cx = sx / n, cy = sy / n;
    for (int i = 0; i < n; i++) {
        raw[(size_t)i * 2]     -= cx;
        raw[(size_t)i * 2 + 1] -= cy;
    }
#endif
}

void coords2d_scale_to_fit(mol_coords_t* coords, double width, double height, double margin) {
    if (!coords || !coords->has_2d || coords->num_atoms == 0) return;

    const int n = coords->num_atoms;
    double* raw = (double*)coords->coords_2d;

    double min_x, min_y, max_x, max_y;
#if DEPICT_HAVE_NEON
    float64x2_t vmin = vld1q_f64(raw);
    float64x2_t vmax = vmin;
    for (int i = 1; i < n; i++) {
        float64x2_t p = vld1q_f64(raw + (size_t)i * 2);
        vmin = vminq_f64(vmin, p);
        vmax = vmaxq_f64(vmax, p);
    }
    min_x = vgetq_lane_f64(vmin, 0);
    min_y = vgetq_lane_f64(vmin, 1);
    max_x = vgetq_lane_f64(vmax, 0);
    max_y = vgetq_lane_f64(vmax, 1);
#else
    min_x = max_x = raw[0];
    min_y = max_y = raw[1];
    for (int i = 1; i < n; i++) {
        double x = raw[(size_t)i * 2];
        double y = raw[(size_t)i * 2 + 1];
        if (x < min_x) min_x = x;
        if (y < min_y) min_y = y;
        if (x > max_x) max_x = x;
        if (y > max_y) max_y = y;
    }
#endif

    double mol_w = fmax(max_x - min_x, 0.001);
    double mol_h = fmax(max_y - min_y, 0.001);
    double avail_w = fmax(width - 2.0 * margin, 1.0);
    double avail_h = fmax(height - 2.0 * margin, 1.0);
    double scale = fmin(avail_w / mol_w, avail_h / mol_h);

    /* Cap maximum scale for tiny 1-6 atom molecules so a single bond never
     * blows up to fill the entire canvas and clip atom labels/isotopes/charges. */
    double min_dim = fmin(avail_w, avail_h);
    double max_scale = min_dim * 0.16; /* ~1.5 coord units -> max ~24% of canvas, preserves label margin */
    if (n == 1) {
        scale = 1.0;
    } else if (scale > max_scale) {
        scale = max_scale;
    }

    double cx = width * 0.5;
    double cy = height * 0.5;
    double mol_cx = (min_x + max_x) * 0.5;
    double mol_cy = (min_y + max_y) * 0.5;

#if DEPICT_HAVE_NEON
    float64x2_t vscale = vdupq_n_f64(scale);
    float64x2_t voff = { cx - mol_cx * scale, cy - mol_cy * scale };
    for (int i = 0; i < n; i++) {
        float64x2_t p = vld1q_f64(raw + (size_t)i * 2);
        vst1q_f64(raw + (size_t)i * 2, vfmaq_f64(voff, p, vscale));
    }
#else
    double off_x = cx - mol_cx * scale;
    double off_y = cy - mol_cy * scale;
    for (int i = 0; i < n; i++) {
        raw[(size_t)i * 2]     = off_x + raw[(size_t)i * 2] * scale;
        raw[(size_t)i * 2 + 1] = off_y + raw[(size_t)i * 2 + 1] * scale;
    }
#endif
}

int coords2d_refine(mol_coords_t* coords, const molecule_t* mol,
                    const coords2d_options_t* options) {
    if (!coords || !mol || !coords->has_2d) return -1;

    const coords2d_options_t* opts = options ? options : &DEFAULT_OPTIONS;
    layout_context_t* ctx = layout_context_create(mol, coords, opts);
    if (!ctx) return -1;

    for (int i = 0; i < mol->num_atoms; i++) {
        ctx->placed[i] = true;
    }

    int iterations = opts->max_iterations > 0 ? opts->max_iterations : 100;
    int result = layout_force_directed_refine(ctx, iterations);

    layout_context_free(ctx);
    return result;
}
