/**
 * @file ring_placement.c
 * @brief Ring placement algorithms for 2D molecular layout
 *
 * Handles isolated rings, edge-fused polycyclic systems, spiro junctions,
 * substituent rings (with E/Z and linear-sp awareness), macrocycles, and
 * arbitrary bridged/cage systems (adamantane, norbornane, morphine, C60, etc.)
 * via deterministic Classical MDS + ARM NEON Kamada-Kawai Stress Majorization.
 */

#include "cchem/depictor/layout2d.h"
#include "cchem/depictor/templates.h"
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

/* ============== Ring Polygon Placement ============== */

void layout_place_ring_polygon(layout_context_t* ctx, const ring_t* ring,
                               point2d_t center, double start_angle, int start_atom) {
    int n = ring->size;
    double radius = layout_ring_circumradius(n, ctx->bond_length);
    double angle_step = 2.0 * M_PI / n;

    int* ordered = malloc((size_t)n * sizeof(int));
    if (!ordered) return;
    int num_ordered = 0;
    layout_get_ring_order(ring, ctx->mol, start_atom, ordered, &num_ordered);

    const int* seq = (num_ordered == n) ? ordered : ring->atoms;
    for (int i = 0; i < n; i++) {
        int atom = seq[i];
        double angle = start_angle - i * angle_step;
        ctx->coords->coords_2d[atom].x = center.x + radius * cos(angle);
        ctx->coords->coords_2d[atom].y = center.y + radius * sin(angle);
        ctx->placed[atom] = true;
    }

    free(ordered);
}

/* ============== Fused Ring Placement ============== */

bool layout_place_fused_ring(layout_context_t* ctx, const ring_t* ring) {
    int n = ring->size;
    const molecule_t* mol = ctx->mol;
    point2d_t* coords = ctx->coords->coords_2d;
    bool* placed = ctx->placed;
    double bond_length = ctx->bond_length;

    int* ordered = malloc((size_t)n * sizeof(int));
    int* placed_order_idx = malloc((size_t)n * sizeof(int));
    if (!ordered || !placed_order_idx) {
        free(ordered);
        free(placed_order_idx);
        return false;
    }

    int num_ordered = 0;
    layout_get_ring_order(ring, mol, ring->atoms[0], ordered, &num_ordered);
    if (num_ordered < n) {
        free(ordered);
        free(placed_order_idx);
        return false;
    }

    int num_placed = 0;
    for (int i = 0; i < n; i++) {
        if (placed[ordered[i]]) {
            placed_order_idx[num_placed++] = i;
        }
    }

    if (num_placed < 2) {
        free(ordered);
        free(placed_order_idx);
        return false;
    }

    /* Find two adjacent placed atoms (consecutive in ordered ring) */
    int anchor1_idx = -1, anchor2_idx = -1;
    for (int i = 0; i < num_placed && anchor1_idx < 0; i++) {
        int curr_idx = placed_order_idx[i];
        for (int j = 0; j < num_placed; j++) {
            if (i == j) continue;
            int other_idx = placed_order_idx[j];
            if ((other_idx - curr_idx + n) % n == 1) {
                anchor1_idx = curr_idx;
                anchor2_idx = other_idx;
                break;
            }
        }
    }

    if (anchor1_idx < 0) {
        anchor1_idx = placed_order_idx[0];
        anchor2_idx = placed_order_idx[1];
    }

    int atom1 = ordered[anchor1_idx];
    int atom2 = ordered[anchor2_idx];
    point2d_t p1 = coords[atom1];
    point2d_t p2 = coords[atom2];

    point2d_t mid = point2d_scale(point2d_add(p1, p2), 0.5);
    point2d_t bond_vec = point2d_sub(p2, p1);
    double bond_len = point2d_length(bond_vec);
    if (bond_len < 0.001) {
        free(ordered);
        free(placed_order_idx);
        return false;
    }

    point2d_t bond_dir = point2d_scale(bond_vec, 1.0 / bond_len);
    point2d_t perp = (point2d_t){-bond_dir.y, bond_dir.x};

    double radius = layout_ring_circumradius(n, bond_length);
    double half_chord = bond_len / 2.0;

    double apothem_sq = radius * radius - half_chord * half_chord;
    if (apothem_sq < 0.0001) apothem_sq = 0.0001;
    double apothem = sqrt(apothem_sq);

    /* Choose the side away from already-placed neighbors outside this ring */
    point2d_t neighbor_sum = {0, 0};
    int neighbor_count = 0;

    for (int p = 0; p < num_placed; p++) {
        int atom = ordered[placed_order_idx[p]];
        const atom_t* a = &mol->atoms[atom];
        for (int j = 0; j < a->num_neighbors; j++) {
            int nb = a->neighbors[j];
            if (!placed[nb]) continue;
            bool in_ring = false;
            for (int k = 0; k < n; k++) {
                if (ordered[k] == nb) { in_ring = true; break; }
            }
            if (!in_ring) {
                neighbor_sum = point2d_add(neighbor_sum, coords[nb]);
                neighbor_count++;
            }
        }
    }

    double side = 1.0;
    if (neighbor_count > 0) {
        point2d_t neighbor_center = point2d_scale(neighbor_sum, 1.0 / neighbor_count);
        point2d_t to_neighbors = point2d_sub(neighbor_center, mid);
        side = (point2d_dot(to_neighbors, perp) > 0) ? -1.0 : 1.0;
    }

    point2d_t center = point2d_add(mid, point2d_scale(perp, side * apothem));

    /* If proposed side causes a collision and opposite side does not, flip side */
    if (layout_check_ring_collision(ctx, center, radius * 0.85, ring, -1)) {
        point2d_t alt_center = point2d_add(mid, point2d_scale(perp, -side * apothem));
        if (!layout_check_ring_collision(ctx, alt_center, radius * 0.85, ring, -1)) {
            center = alt_center;
        }
    }

    point2d_t to_p1 = point2d_sub(p1, center);
    double angle_p1 = atan2(to_p1.y, to_p1.x);
    double angle_step = 2.0 * M_PI / n;

    int steps_fwd = (anchor2_idx - anchor1_idx + n) % n;
    double test_angle = angle_p1 - steps_fwd * angle_step;
    point2d_t test_p2 = {
        center.x + radius * cos(test_angle),
        center.y + radius * sin(test_angle)
    };

    double dir = (point2d_distance(test_p2, p2) > bond_length * 0.5) ? 1.0 : -1.0;

    for (int i = 0; i < n; i++) {
        int atom = ordered[i];
        if (placed[atom]) continue;
        int steps = (i - anchor1_idx + n) % n;
        double angle = angle_p1 + dir * steps * angle_step;
        coords[atom].x = center.x + radius * cos(angle);
        coords[atom].y = center.y + radius * sin(angle);
        placed[atom] = true;
    }

    free(ordered);
    free(placed_order_idx);
    return true;
}

/* ============== Bridged / Complex Ring System Solver (MDS + NEON Stress Majorization) ============== */

/* Check whether a placed ring system has clean bond lengths and no severe overlaps */
static bool ring_system_layout_is_clean(const layout_context_t* ctx,
                                        const ring_system_t* sys) {
    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    double bl = ctx->bond_length;
    double min_bl = bl * 0.65;
    double max_bl = bl * 1.35;
    double min_nb_sq = (bl * 0.45) * (bl * 0.45);

    int k = sys->num_atoms;
    for (int a = 0; a < k; a++) {
        int u = sys->all_atoms[a];
        if (!ctx->placed[u]) return false;
        const atom_t* ua = &mol->atoms[u];
        for (int b = a + 1; b < k; b++) {
            int v = sys->all_atoms[b];
            if (!ctx->placed[v]) return false;
            double dx = coords[u].x - coords[v].x;
            double dy = coords[u].y - coords[v].y;
            double d2 = dx * dx + dy * dy;

            bool bonded = false;
            for (int nb = 0; nb < ua->num_neighbors; nb++) {
                if (ua->neighbors[nb] == v) { bonded = true; break; }
            }
            if (bonded) {
                double d = sqrt(d2);
                if (d < min_bl || d > max_bl) return false;
            } else {
                if (d2 < min_nb_sq) return false;
            }
        }
    }
    return true;
}

/* Solve 2D coordinates for a ring system (especially bridged/cage systems like
 * adamantane, norbornane, cubane, morphine, Taxol bridged core, C60 fullerene)
 * using deterministic Classical MDS + ARM NEON Kamada-Kawai Stress Majorization.
 * Returns coordinates centered at origin in out_x[0..k-1], out_y[0..k-1]. */
static bool solve_ring_system_kk(const molecule_t* mol, const ring_system_t* sys,
                                 double bond_length, double* out_x, double* out_y) {
    int k = sys->num_atoms;
    if (k < 3) return false;

    /* Map global atom -> local index 0..k-1 */
    int* global_to_local = malloc((size_t)mol->num_atoms * sizeof(int));
    int* dist = malloc((size_t)k * (size_t)k * sizeof(int));
    int* queue = malloc((size_t)k * sizeof(int));
    double* L = malloc((size_t)k * (size_t)k * sizeof(double));
    double* W = malloc((size_t)k * (size_t)k * sizeof(double));
    double* wsum = calloc((size_t)k, sizeof(double));
    double* B = malloc((size_t)k * (size_t)k * sizeof(double));
    double* nx = malloc((size_t)k * sizeof(double));
    double* ny = malloc((size_t)k * sizeof(double));

    if (!global_to_local || !dist || !queue || !L || !W || !wsum || !B || !nx || !ny) {
        free(global_to_local); free(dist); free(queue);
        free(L); free(W); free(wsum); free(B); free(nx); free(ny);
        return false;
    }

    for (int i = 0; i < mol->num_atoms; i++) global_to_local[i] = -1;
    for (int i = 0; i < k; i++) global_to_local[sys->all_atoms[i]] = i;

    /* All-pairs shortest-path graph distances within the ring system via BFS */
    for (int src = 0; src < k; src++) {
        int* drow = dist + (size_t)src * k;
        for (int j = 0; j < k; j++) drow[j] = -1;
        drow[src] = 0;
        int head = 0, tail = 0;
        queue[tail++] = src;
        while (head < tail) {
            int u = queue[head++];
            const atom_t* ua = &mol->atoms[sys->all_atoms[u]];
            for (int e = 0; e < ua->num_neighbors; e++) {
                int v = global_to_local[ua->neighbors[e]];
                if (v >= 0 && drow[v] < 0) {
                    drow[v] = drow[u] + 1;
                    queue[tail++] = v;
                }
            }
        }
    }

    /* Ideal target distances L_ij and Kamada-Kawai weights W_ij */
    for (int i = 0; i < k; i++) {
        double ws = 0.0;
        for (int j = 0; j < k; j++) {
            size_t idx = (size_t)i * k + j;
            if (i == j) {
                L[idx] = 0.0;
                W[idx] = 0.0;
            } else {
                int d = dist[idx];
                if (d <= 0) d = k;
                if (d == 1) {
                    L[idx] = bond_length;
                    W[idx] = 4.0;
                } else {
                    /* Sublinear exponent 0.85 preserves crisp 2D projections of 3D cages */
                    L[idx] = bond_length * pow((double)d, 0.85);
                    W[idx] = 1.0 / ((double)d * (double)d);
                }
                ws += W[idx];
            }
        }
        wsum[i] = (ws > 1e-12) ? ws : 1.0;
    }

    /* Classical MDS initialization: double-centered Gram matrix B = -0.5 * J * L^2 * J */
    double* row_mean = calloc((size_t)k, sizeof(double));
    double total_mean = 0.0;
    if (row_mean) {
        for (int i = 0; i < k; i++) {
            double s = 0.0;
            for (int j = 0; j < k; j++) {
                double d = L[(size_t)i * k + j];
                s += d * d;
            }
            row_mean[i] = s / k;
            total_mean += row_mean[i];
        }
        total_mean /= k;

        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) {
                double d = L[(size_t)i * k + j];
                B[(size_t)i * k + j] = -0.5 * (d * d - row_mean[i] - row_mean[j] + total_mean);
            }
        }
        free(row_mean);
    }

    /* Extract top 2 eigenvectors of B via deterministic power iteration + deflation */
    double* v1 = nx;
    double* v2 = ny;
    double* tmp = malloc((size_t)k * sizeof(double));
    if (!tmp) {
        free(global_to_local); free(dist); free(queue);
        free(L); free(W); free(wsum); free(B); free(nx); free(ny);
        return false;
    }

    for (int i = 0; i < k; i++) {
        v1[i] = cos(2.399963229728653 * (i + 1));
        v2[i] = sin(2.399963229728653 * (i + 1));
    }

    double lam1 = 1.0;
    for (int it = 0; it < 25; it++) {
        for (int i = 0; i < k; i++) {
            tmp[i] = depict_simd_dot_f64(B + (size_t)i * k, v1, k);
        }
        double nrm = sqrt(depict_simd_dot_f64(tmp, tmp, k));
        if (nrm < 1e-12) break;
        lam1 = nrm;
        double inv = 1.0 / nrm;
        for (int i = 0; i < k; i++) v1[i] = tmp[i] * inv;
    }

    double lam2 = 1.0;
    for (int it = 0; it < 25; it++) {
        /* Orthogonalize against v1 */
        double proj = depict_simd_dot_f64(v2, v1, k);
        depict_simd_axpy_f64(v2, v1, -proj, k);
        for (int i = 0; i < k; i++) {
            tmp[i] = depict_simd_dot_f64(B + (size_t)i * k, v2, k);
        }
        proj = depict_simd_dot_f64(tmp, v1, k);
        depict_simd_axpy_f64(tmp, v1, -proj, k);
        double nrm = sqrt(depict_simd_dot_f64(tmp, tmp, k));
        if (nrm < 1e-12) break;
        lam2 = nrm;
        double inv = 1.0 / nrm;
        for (int i = 0; i < k; i++) v2[i] = tmp[i] * inv;
    }
    free(tmp);

    double s1 = sqrt(fmax(lam1, 0.1));
    double s2 = sqrt(fmax(lam2, 0.1));
    for (int i = 0; i < k; i++) {
        /* Add tiny deterministic golden-angle offset to break exact co-location */
        out_x[i] = v1[i] * s1 + 0.02 * bond_length * cos(2.3999632297 * i);
        out_y[i] = v2[i] * s2 + 0.02 * bond_length * sin(2.3999632297 * i);
    }

    /* Stress Majorization iterations (NEON-vectorized inner loop) */
    const int max_sm_iter = (k > 30) ? 80 : 60;
    for (int iter = 0; iter < max_sm_iter; iter++) {
        double max_move_sq = 0.0;

        for (int i = 0; i < k; i++) {
            const double xi = out_x[i];
            const double yi = out_y[i];
            const double* Wi = W + (size_t)i * k;
            const double* Li = L + (size_t)i * k;

#if DEPICT_HAVE_NEON
            float64x2_t vxi = vdupq_n_f64(xi);
            float64x2_t vyi = vdupq_n_f64(yi);
            float64x2_t vsx = vdupq_n_f64(0.0);
            float64x2_t vsy = vdupq_n_f64(0.0);
            const float64x2_t veps = vdupq_n_f64(1e-12);
            const float64x2_t vzero = vdupq_n_f64(0.0);

            int j = 0;
            for (; j + 1 < k; j += 2) {
                float64x2_t vxj = vld1q_f64(out_x + j);
                float64x2_t vyj = vld1q_f64(out_y + j);
                float64x2_t vw  = vld1q_f64(Wi + j);
                float64x2_t vl  = vld1q_f64(Li + j);

                float64x2_t dx = vsubq_f64(vxi, vxj);
                float64x2_t dy = vsubq_f64(vyi, vyj);
                float64x2_t d2 = vfmaq_f64(vmulq_f64(dx, dx), dy, dy);

                uint64x2_t mask = vcgtq_f64(d2, veps);
                float64x2_t safe_d2 = vbslq_f64(mask, d2, vdupq_n_f64(1.0));
                float64x2_t inv_d = vdivq_f64(vl, vsqrtq_f64(safe_d2));
                inv_d = vbslq_f64(mask, inv_d, vzero);

                float64x2_t tx = vfmaq_f64(vxj, dx, inv_d);
                float64x2_t ty = vfmaq_f64(vyj, dy, inv_d);

                vsx = vfmaq_f64(vsx, vw, tx);
                vsy = vfmaq_f64(vsy, vw, ty);
            }
            double sx = vaddvq_f64(vsx);
            double sy = vaddvq_f64(vsy);
            for (; j < k; j++) {
                double w = Wi[j];
                if (w == 0.0) continue;
                double dx = xi - out_x[j];
                double dy = yi - out_y[j];
                double d2 = dx * dx + dy * dy;
                double s = (d2 > 1e-12) ? (Li[j] / sqrt(d2)) : 0.0;
                sx += w * (out_x[j] + dx * s);
                sy += w * (out_y[j] + dy * s);
            }
#else
            double sx = 0.0, sy = 0.0;
            for (int j = 0; j < k; j++) {
                double w = Wi[j];
                if (w == 0.0) continue;
                double dx = xi - out_x[j];
                double dy = yi - out_y[j];
                double d2 = dx * dx + dy * dy;
                double s = (d2 > 1e-12) ? (Li[j] / sqrt(d2)) : 0.0;
                sx += w * (out_x[j] + dx * s);
                sy += w * (out_y[j] + dy * s);
            }
#endif
            double inv_ws = 1.0 / wsum[i];
            nx[i] = sx * inv_ws;
            ny[i] = sy * inv_ws;

            double mx = nx[i] - xi;
            double my = ny[i] - yi;
            double m2 = mx * mx + my * my;
            if (m2 > max_move_sq) max_move_sq = m2;
        }

        memcpy(out_x, nx, (size_t)k * sizeof(double));
        memcpy(out_y, ny, (size_t)k * sizeof(double));

        if (max_move_sq < 1e-7 * bond_length * bond_length) break;
    }

    /* Center at origin and normalize average ring-bond length to bond_length */
    double cx = 0.0, cy = 0.0;
    for (int i = 0; i < k; i++) { cx += out_x[i]; cy += out_y[i]; }
    cx /= k; cy /= k;
    for (int i = 0; i < k; i++) { out_x[i] -= cx; out_y[i] -= cy; }

    double bond_sum = 0.0;
    int bond_cnt = 0;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (dist[(size_t)i * k + j] == 1) {
                double dx = out_x[j] - out_x[i];
                double dy = out_y[j] - out_y[i];
                bond_sum += hypot(dx, dy);
                bond_cnt++;
            }
        }
    }
    if (bond_cnt > 0 && bond_sum > 1e-6) {
        double scale = bond_length / (bond_sum / bond_cnt);
        depict_simd_scale_f64(out_x, scale, k);
        depict_simd_scale_f64(out_y, scale, k);
    }

    free(global_to_local); free(dist); free(queue);
    free(L); free(W); free(wsum); free(B); free(nx); free(ny);
    return true;
}

/* Place an entire bridged/complex ring system, either at origin (first system)
 * or attached cleanly to an existing placed neighbor / spiro atom. */
static bool place_bridged_system(layout_context_t* ctx, const ring_system_t* sys,
                                 int anchor_atom, int placed_neighbor, bool is_spiro) {
    int k = sys->num_atoms;
    double* lx = malloc((size_t)k * sizeof(double));
    double* ly = malloc((size_t)k * sizeof(double));
    if (!lx || !ly) {
        free(lx); free(ly);
        return false;
    }

    if (!template_solve_bridged_system(ctx, sys, lx, ly)) {
        if (!solve_ring_system_kk(ctx->mol, sys, ctx->bond_length, lx, ly)) {
            free(lx); free(ly);
            return false;
        }
    }

    point2d_t translate = {0.0, 0.0};
    double rot = 0.0;

    if (anchor_atom >= 0) {
        int local_anchor = -1;
        for (int i = 0; i < k; i++) {
            if (sys->all_atoms[i] == anchor_atom) { local_anchor = i; break; }
        }
        if (local_anchor >= 0) {
            point2d_t target_anchor;
            point2d_t away_dir = {1.0, 0.0};

            if (is_spiro) {
                target_anchor = ctx->coords->coords_2d[anchor_atom];
                const atom_t* a = &ctx->mol->atoms[anchor_atom];
                point2d_t sum = {0, 0};
                int cnt = 0;
                for (int j = 0; j < a->num_neighbors; j++) {
                    int nb = a->neighbors[j];
                    if (ctx->placed[nb]) {
                        sum = point2d_add(sum, point2d_sub(ctx->coords->coords_2d[nb], target_anchor));
                        cnt++;
                    }
                }
                if (cnt > 0 && point2d_length(sum) > 0.01) {
                    away_dir = point2d_normalize(point2d_scale(sum, -1.0));
                }
            } else if (placed_neighbor >= 0) {
                point2d_t nb_pos = ctx->coords->coords_2d[placed_neighbor];
                const atom_t* nb_atom = &ctx->mol->atoms[placed_neighbor];
                point2d_t sum = {0, 0};
                int cnt = 0;
                for (int j = 0; j < nb_atom->num_neighbors; j++) {
                    int other = nb_atom->neighbors[j];
                    if (ctx->placed[other] && other != anchor_atom) {
                        sum = point2d_add(sum, point2d_sub(ctx->coords->coords_2d[other], nb_pos));
                        cnt++;
                    }
                }
                if (cnt > 0 && point2d_length(sum) > 0.01) {
                    away_dir = point2d_normalize(point2d_scale(sum, -1.0));
                }
                target_anchor = point2d_add(nb_pos, point2d_scale(away_dir, ctx->bond_length));
            } else {
                target_anchor = (point2d_t){0.0, 0.0};
            }

            /* Rotate local coordinates so vector (local_anchor -> centroid(0,0)) aligns with away_dir */
            double to_center_x = -lx[local_anchor];
            double to_center_y = -ly[local_anchor];
            if (hypot(to_center_x, to_center_y) > 1e-6) {
                double cur_ang = atan2(to_center_y, to_center_x);
                double want_ang = atan2(away_dir.y, away_dir.x);
                rot = want_ang - cur_ang;
            }
            double cr = cos(rot), sr = sin(rot);
            double rx = lx[local_anchor] * cr - ly[local_anchor] * sr;
            double ry = lx[local_anchor] * sr + ly[local_anchor] * cr;
            translate.x = target_anchor.x - rx;
            translate.y = target_anchor.y - ry;
        }
    }

    double cr = cos(rot), sr = sin(rot);
    for (int i = 0; i < k; i++) {
        int mol_atom = sys->all_atoms[i];
        if (is_spiro && mol_atom == anchor_atom) continue;
        double rx = lx[i] * cr - ly[i] * sr;
        double ry = lx[i] * sr + ly[i] * cr;
        ctx->coords->coords_2d[mol_atom].x = translate.x + rx;
        ctx->coords->coords_2d[mol_atom].y = translate.y + ry;
        ctx->placed[mol_atom] = true;
    }

    free(lx);
    free(ly);
    return true;
}

/* ============== Spiro Ring Placement ============== */

bool layout_place_spiro_ring(layout_context_t* ctx, const ring_t* ring, int anchor_atom) {
    const molecule_t* mol = ctx->mol;
    point2d_t* coords = ctx->coords->coords_2d;
    bool* placed = ctx->placed;
    double bond_length = ctx->bond_length;

    point2d_t anchor_pos = coords[anchor_atom];

    /* Find direction away from existing placed neighbors */
    point2d_t away_dir = {1.0, 0.0};
    const atom_t* anchor = &mol->atoms[anchor_atom];
    point2d_t sum = {0, 0};
    point2d_t first_nb_vec = {1.0, 0.0};
    int count = 0;
    for (int j = 0; j < anchor->num_neighbors; j++) {
        int nb = anchor->neighbors[j];
        if (placed[nb]) {
            point2d_t v = point2d_sub(coords[nb], anchor_pos);
            if (count == 0) first_nb_vec = v;
            sum = point2d_add(sum, v);
            count++;
        }
    }
    if (count > 0) {
        double len = point2d_length(sum);
        if (len > 0.01) {
            away_dir = point2d_scale(sum, -1.0 / len);
        } else {
            /* Collinear placed neighbors -> pick perpendicular direction */
            away_dir = point2d_normalize(point2d_perp(first_nb_vec));
        }
    }

    int n = ring->size;
    double radius = layout_ring_circumradius(n, bond_length);
    double base_angle = atan2(away_dir.y, away_dir.x);

    /* Try base direction first, then rotated directions if colliding */
    static const double offsets[8] = {
        0.0, M_PI, M_PI / 2.0, -M_PI / 2.0,
        M_PI / 3.0, -M_PI / 3.0, 2.0 * M_PI / 3.0, -2.0 * M_PI / 3.0
    };
    point2d_t best_center = point2d_add(anchor_pos, point2d_scale(away_dir, radius));
    for (int t = 0; t < 8; t++) {
        double ang = base_angle + offsets[t];
        point2d_t cand_center = {
            anchor_pos.x + radius * cos(ang),
            anchor_pos.y + radius * sin(ang)
        };
        if (!layout_check_ring_collision(ctx, cand_center, radius * 0.9, ring, anchor_atom)) {
            best_center = cand_center;
            break;
        }
    }

    double start_angle = atan2(anchor_pos.y - best_center.y, anchor_pos.x - best_center.x);
    layout_place_ring_polygon(ctx, ring, best_center, start_angle, anchor_atom);
    return true;
}

/* ============== Substituent Ring Placement ============== */

/* Check if placing ring anchor `anchor_atom` attached to `placed_neighbor` is constrained by E/Z */
static int ring_ez_required_side(const layout_context_t* ctx, int placed_neighbor,
                                 int anchor_atom, double* out_theta_d) {
    const molecule_t* mol = ctx->mol;
    const atom_t* nb_atom = &mol->atoms[placed_neighbor];

    int prev = -1;
    int dbl_bond_idx = -1;
    for (int i = 0; i < nb_atom->num_neighbors; i++) {
        int other = nb_atom->neighbors[i];
        if (!ctx->placed[other] || other == anchor_atom) continue;
        int bidx = nb_atom->neighbor_bonds[i];
        if (bidx >= 0 && bond_base_type(mol->bonds[bidx].type) == BOND_DOUBLE) {
            prev = other;
            dbl_bond_idx = bidx;
            break;
        }
    }
    if (prev < 0 || dbl_bond_idx < 0) return 0;

    const bond_t* dbl = &mol->bonds[dbl_bond_idx];
    const atom_t* prev_atom = &mol->atoms[prev];

    point2d_t p_prev = ctx->coords->coords_2d[prev];
    point2d_t p_curr = ctx->coords->coords_2d[placed_neighbor];
    point2d_t d = point2d_sub(p_curr, p_prev);
    if (point2d_length(d) < 1e-6) return 0;

    for (int i = 0; i < prev_atom->num_neighbors; i++) {
        int ref_prev = prev_atom->neighbors[i];
        if (ref_prev == placed_neighbor || !ctx->placed[ref_prev]) continue;
        int ref1 = (dbl->atom1 == prev) ? ref_prev : anchor_atom;
        int ref2 = (dbl->atom1 == prev) ? anchor_atom : ref_prev;
        stereo_ez_t ez = stereo_calc_ez(mol, dbl_bond_idx, ref1, ref2);
        if (ez == STEREO_NONE) continue;

        point2d_t v_prev = point2d_sub(ctx->coords->coords_2d[ref_prev], p_prev);
        double cross = d.x * v_prev.y - d.y * v_prev.x;
        if (fabs(cross) < 1e-6) continue;
        int ref_side = (cross > 0.0) ? 1 : -1;
        if (out_theta_d) *out_theta_d = atan2(d.y, d.x);
        return (ez == STEREO_CIS) ? ref_side : -ref_side;
    }
    return 0;
}

bool layout_place_substituent_ring(layout_context_t* ctx, const ring_t* ring,
                                   int anchor_atom, int placed_neighbor) {
    const molecule_t* mol = ctx->mol;
    point2d_t* coords = ctx->coords->coords_2d;
    bool* placed = ctx->placed;
    double bond_length = ctx->bond_length;

    point2d_t neighbor_pos = coords[placed_neighbor];

    /* Check E/Z constraint first (e.g., cis/trans stilbene) */
    double ez_theta_d = 0.0;
    int ez_side = ring_ez_required_side(ctx, placed_neighbor, anchor_atom, &ez_theta_d);

    point2d_t away_dir = {1.0, 0.0};
    bool ez_locked = false;

    if (ez_side != 0) {
        double ang = ez_theta_d + ez_side * (M_PI / 3.0);
        away_dir.x = cos(ang);
        away_dir.y = sin(ang);
        ez_locked = true;
    } else {
        const atom_t* nb_atom = &mol->atoms[placed_neighbor];
        point2d_t sum = {0, 0};
        int cnt = 0;

        for (int j = 0; j < nb_atom->num_neighbors; j++) {
            int other = nb_atom->neighbors[j];
            if (placed[other] && other != anchor_atom) {
                sum = point2d_add(sum, point2d_sub(coords[other], neighbor_pos));
                cnt++;
            }
        }

        if (cnt > 0) {
            double len = point2d_length(sum);
            if (len > 0.01) {
                double base_angle = atan2(-sum.y, -sum.x);

                /* Linear sp atoms (e.g., phenylacetylene) stay straight 180 deg */
                bool is_linear = layout_is_linear_sp_atom(mol, placed_neighbor);
                bool is_sp3_chain = (!is_linear && mol->atoms[placed_neighbor].ring_count == 0);

                if (is_sp3_chain) {
                    for (int k = 0; k < nb_atom->num_neighbors; k++) {
                        int bond_idx = nb_atom->neighbor_bonds[k];
                        if (bond_idx >= 0) {
                            bond_type_t bt = bond_base_type(mol->bonds[bond_idx].type);
                            if (bt == BOND_DOUBLE || bt == BOND_TRIPLE) {
                                is_sp3_chain = false;
                                break;
                            }
                        }
                    }
                }

                if (is_sp3_chain && cnt == 1) {
                    int neighbor_chain_dir = ctx->chain_dir[placed_neighbor];
                    int zigzag_dir = -neighbor_chain_dir;
                    if (zigzag_dir == 0) zigzag_dir = 1;
                    base_angle += zigzag_dir * (M_PI / 3.0);
                }

                away_dir.x = cos(base_angle);
                away_dir.y = sin(base_angle);
            }
        }
    }

    int n = ring->size;
    double radius = layout_ring_circumradius(n, bond_length);
    point2d_t anchor_pos = point2d_add(neighbor_pos, point2d_scale(away_dir, bond_length));
    point2d_t center = point2d_add(anchor_pos, point2d_scale(away_dir, radius));

    /* Only adjust angle for collision if not strictly locked by E/Z stereochemistry */
    if (!ez_locked && layout_check_ring_collision(ctx, center, radius, ring, placed_neighbor)) {
        double base_angle = atan2(away_dir.y, away_dir.x);
        double out_angle;
        if (layout_find_collision_free_angle(ctx, neighbor_pos, ring,
                                             base_angle, radius, placed_neighbor, &out_angle)) {
            away_dir.x = cos(out_angle);
            away_dir.y = sin(out_angle);
            anchor_pos = point2d_add(neighbor_pos, point2d_scale(away_dir, bond_length));
            center = point2d_add(anchor_pos, point2d_scale(away_dir, radius));
        }
    }

    coords[anchor_atom] = anchor_pos;
    placed[anchor_atom] = true;

    double start_angle = atan2(anchor_pos.y - center.y, anchor_pos.x - center.x);
    layout_place_ring_polygon(ctx, ring, center, start_angle, anchor_atom);
    return true;
}

/* ============== Find Best Starting Ring (within optional component mask) ============== */

static int find_most_connected_ring(const molecule_t* mol, const bool* in_comp) {
    int nr = mol->num_rings;
    int first_ring = -1;
    int best_score = -1;

    for (int i = 0; i < nr; i++) {
        const ring_t* ring = &mol->rings[i];
        if (in_comp && !in_comp[ring->atoms[0]]) continue;

        int score = 0;
        bool is_aromatic = true;
        for (int j = 0; j < ring->size; j++) {
            if (!mol->atoms[ring->atoms[j]].aromatic) {
                is_aromatic = false;
                break;
            }
        }
        if (is_aromatic) score += 1000;
        if (ring->size == 6) score += 500;
        else if (ring->size == 5) score += 200;

        int connections = 0;
        for (int j = 0; j < ring->size; j++) {
            int atom = ring->atoms[j];
            for (int k = 0; k < mol->atoms[atom].num_neighbors; k++) {
                int nb = mol->atoms[atom].neighbors[k];
                bool in_ring = false;
                for (int m = 0; m < ring->size; m++) {
                    if (ring->atoms[m] == nb) { in_ring = true; break; }
                }
                if (!in_ring) connections++;
            }
        }
        score += connections;

        if (score > best_score) {
            best_score = score;
            first_ring = i;
        }
    }

    return first_ring;
}

/* Find which ring_system_t contains a given ring index */
static int find_system_for_ring(const layout_context_t* ctx, int ring_idx) {
    for (int s = 0; s < ctx->num_ring_systems; s++) {
        const ring_system_t* sys = &ctx->ring_systems[s];
        for (int r = 0; r < sys->num_rings; r++) {
            if (sys->ring_indices[r] == ring_idx) return s;
        }
    }
    return -1;
}

/* Place all rings of a fused/bridged system; if bridged or distorted, refine via KK Stress Majorization */
static void place_ring_system_with_fallback(layout_context_t* ctx, int sys_idx,
                                            int seed_ring, int anchor_atom,
                                            int placed_neighbor, bool is_spiro,
                                            bool* ring_placed) {
    const molecule_t* mol = ctx->mol;
    ring_system_t* sys = &ctx->ring_systems[sys_idx];

    /* For explicitly bridged systems (shares 3+ atoms between rings: adamantane,
     * norbornane, cubane, morphine, C60, Taxol bridged core), go straight to KK */
    if (sys->type == RING_SYSTEM_BRIDGED && sys->num_atoms >= 5) {
        if (place_bridged_system(ctx, sys, anchor_atom, placed_neighbor, is_spiro)) {
            for (int i = 0; i < sys->num_rings; i++) {
                ring_placed[sys->ring_indices[i]] = true;
            }
            sys->placed = true;
            return;
        }
    }

    /* Otherwise, try crisp regular-polygon placement for the seed ring + fused rings */
    if (anchor_atom < 0) {
        double start_angle = M_PI / 2.0 + M_PI / mol->rings[seed_ring].size;
        layout_place_ring_polygon(ctx, &mol->rings[seed_ring],
                                  (point2d_t){0.0, 0.0}, start_angle,
                                  mol->rings[seed_ring].atoms[0]);
        ring_placed[seed_ring] = true;
    } else if (is_spiro) {
        layout_place_spiro_ring(ctx, &mol->rings[seed_ring], anchor_atom);
        ring_placed[seed_ring] = true;
    } else {
        layout_place_substituent_ring(ctx, &mol->rings[seed_ring], anchor_atom, placed_neighbor);
        ring_placed[seed_ring] = true;
    }

    /* Iteratively place remaining fused rings in this system */
    bool progress = true;
    int max_iter = sys->num_rings * sys->num_rings + 1;
    for (int iter = 0; iter < max_iter && progress; iter++) {
        progress = false;
        for (int i = 0; i < sys->num_rings; i++) {
            int r = sys->ring_indices[i];
            if (ring_placed[r]) continue;
            int placed_count = 0;
            for (int j = 0; j < mol->rings[r].size; j++) {
                if (ctx->placed[mol->rings[r].atoms[j]]) placed_count++;
            }
            if (placed_count >= 2) {
                if (layout_place_fused_ring(ctx, &mol->rings[r])) {
                    ring_placed[r] = true;
                    progress = true;
                }
            }
        }
    }

    /* Verify cleanliness for multi-ring systems: if any ring failed to place or
     * bonds are severely distorted/overlapping, fall back to MDS + KK Stress Majorization */
    bool all_placed = true;
    for (int i = 0; i < sys->num_rings; i++) {
        if (!ring_placed[sys->ring_indices[i]]) { all_placed = false; break; }
    }
    if (sys->num_rings > 1 && (!all_placed || !ring_system_layout_is_clean(ctx, sys))) {
        if (place_bridged_system(ctx, sys, anchor_atom, placed_neighbor, is_spiro)) {
            for (int i = 0; i < sys->num_rings; i++) {
                ring_placed[sys->ring_indices[i]] = true;
            }
        }
    }

    sys->placed = true;
}

/* ============== Main Ring System Placement ============== */

int layout_place_ring_systems_component(layout_context_t* ctx, const bool* in_comp) {
    if (!ctx || !ctx->mol) return -1;

    const molecule_t* mol = ctx->mol;
    bool* placed = ctx->placed;

    if (!mol->rings_computed || mol->num_rings == 0) {
        return 0;
    }

    int nr = mol->num_rings;
    bool* ring_placed = calloc((size_t)nr, sizeof(bool));
    if (!ring_placed) return -1;

    /* Mark rings outside this component as already handled */
    for (int r = 0; r < nr; r++) {
        if (in_comp && !in_comp[mol->rings[r].atoms[0]]) {
            ring_placed[r] = true;
        }
    }

    int first_ring = find_most_connected_ring(mol, in_comp);
    if (first_ring < 0) {
        free(ring_placed);
        return 0;
    }

    int first_sys = find_system_for_ring(ctx, first_ring);
    if (first_sys >= 0) {
        place_ring_system_with_fallback(ctx, first_sys, first_ring, -1, -1, false, ring_placed);
    } else {
        double start_angle = M_PI / 2.0 + M_PI / mol->rings[first_ring].size;
        layout_place_ring_polygon(ctx, &mol->rings[first_ring],
                                  (point2d_t){0.0, 0.0}, start_angle,
                                  mol->rings[first_ring].atoms[0]);
        ring_placed[first_ring] = true;
    }

    /* Place chains connected to first ring system */
    layout_place_chains_component(ctx, in_comp);

    /* Place remaining ring systems in this component (spiro or chain-linked) */
    bool remaining_progress = true;
    while (remaining_progress) {
        remaining_progress = false;

        for (int r = 0; r < nr; r++) {
            if (ring_placed[r]) continue;
            const ring_t* ring = &mol->rings[r];

            int placed_count = 0;
            int placed_ring_idx = -1;
            for (int i = 0; i < ring->size; i++) {
                if (placed[ring->atoms[i]]) {
                    placed_count++;
                    placed_ring_idx = i;
                }
            }

            if (placed_count >= 2) {
                if (layout_place_fused_ring(ctx, ring)) {
                    ring_placed[r] = true;
                    remaining_progress = true;
                }
            } else if (placed_count == 1) {
                int anchor_atom = ring->atoms[placed_ring_idx];
                int sys_idx = find_system_for_ring(ctx, r);
                if (sys_idx >= 0) {
                    place_ring_system_with_fallback(ctx, sys_idx, r, anchor_atom, -1, true, ring_placed);
                } else {
                    layout_place_spiro_ring(ctx, ring, anchor_atom);
                    ring_placed[r] = true;
                }
                remaining_progress = true;
            } else {
                int anchor_ring_idx = -1;
                int placed_neighbor = -1;
                for (int i = 0; i < ring->size && anchor_ring_idx < 0; i++) {
                    int atom = ring->atoms[i];
                    const atom_t* a = &mol->atoms[atom];
                    for (int j = 0; j < a->num_neighbors; j++) {
                        int nb = a->neighbors[j];
                        if (placed[nb]) {
                            anchor_ring_idx = i;
                            placed_neighbor = nb;
                            break;
                        }
                    }
                }
                if (anchor_ring_idx >= 0) {
                    int anchor_atom = ring->atoms[anchor_ring_idx];
                    int sys_idx = find_system_for_ring(ctx, r);
                    if (sys_idx >= 0) {
                        place_ring_system_with_fallback(ctx, sys_idx, r, anchor_atom,
                                                        placed_neighbor, false, ring_placed);
                    } else {
                        layout_place_substituent_ring(ctx, ring, anchor_atom, placed_neighbor);
                        ring_placed[r] = true;
                    }
                    remaining_progress = true;
                }
            }
        }

        if (remaining_progress) {
            layout_place_chains_component(ctx, in_comp);
        }
    }

    free(ring_placed);
    return 0;
}

int layout_place_ring_systems(layout_context_t* ctx) {
    return layout_place_ring_systems_component(ctx, NULL);
}
