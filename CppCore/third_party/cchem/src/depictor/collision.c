/**
 * @file collision.c
 * @brief Collision detection and resolution for 2D molecular layout (ARM NEON accelerated)
 */

#include "cchem/depictor/layout2d.h"
#include "depictor_simd.h"
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============== Ring Collision Detection ============== */

bool layout_check_ring_collision(const layout_context_t* ctx,
                                 point2d_t center, double radius,
                                 const ring_t* ring, int exclude_atom) {
    if (!ctx || !ring) return false;

    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    const double thresh_sq = (radius * 1.2) * (radius * 1.2);
    const double cx = center.x;
    const double cy = center.y;

    for (int k = 0; k < mol->num_atoms; k++) {
        if (!placed[k] || k == exclude_atom) continue;

        double dx = cx - coords[k].x;
        double dy = cy - coords[k].y;
        if (dx * dx + dy * dy >= thresh_sq) continue;

        /* Only check ring membership on actual close hits */
        bool in_this_ring = false;
        for (int m = 0; m < ring->size; m++) {
            if (ring->atoms[m] == k) {
                in_this_ring = true;
                break;
            }
        }
        if (!in_this_ring) {
            return true;
        }
    }

    return false;
}

bool layout_find_collision_free_angle(const layout_context_t* ctx,
                                      point2d_t neighbor_pos,
                                      const ring_t* ring,
                                      double base_angle, double radius,
                                      int exclude_atom,
                                      double* out_angle) {
    if (!ctx || !ring || !out_angle) return false;

    double bond_length = ctx->bond_length;
    static const double test_angles[] = {
        0.0, M_PI, 2.0 * M_PI / 3.0, -2.0 * M_PI / 3.0,
        M_PI / 3.0, -M_PI / 3.0, M_PI / 2.0, -M_PI / 2.0,
        M_PI / 6.0, -M_PI / 6.0, 5.0 * M_PI / 6.0, -5.0 * M_PI / 6.0
    };
    const int num_test = (int)(sizeof(test_angles) / sizeof(test_angles[0]));

    for (int t = 0; t < num_test; t++) {
        double test_angle = base_angle + test_angles[t];
        double ca = cos(test_angle);
        double sa = sin(test_angle);
        point2d_t test_center = {
            neighbor_pos.x + (bond_length + radius) * ca,
            neighbor_pos.y + (bond_length + radius) * sa
        };

        if (!layout_check_ring_collision(ctx, test_center, radius, ring, exclude_atom)) {
            *out_angle = test_angle;
            return true;
        }
    }

    return false;
}

/* ============== Atom Overlap Detection (ARM NEON Accelerated) ============== */

int layout_count_atom_overlaps(const layout_context_t* ctx, double threshold) {
    if (!ctx) return 0;

    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    const int n = mol->num_atoms;
    const double thresh_sq = threshold * threshold;
    int count = 0;

    /* Compact placed coordinates into SoA arrays for SIMD pairwise screening */
    double stack_x[256], stack_y[256];
    int stack_idx[256];
    double* px = (n <= 256) ? stack_x : malloc((size_t)n * sizeof(double));
    double* py = (n <= 256) ? stack_y : malloc((size_t)n * sizeof(double));
    int* pidx  = (n <= 256) ? stack_idx : malloc((size_t)n * sizeof(int));
    if (!px || !py || !pidx) {
        if (n > 256) { free(px); free(py); free(pidx); }
        return 0;
    }

    int m = 0;
    for (int i = 0; i < n; i++) {
        if (placed[i]) {
            px[m] = coords[i].x;
            py[m] = coords[i].y;
            pidx[m] = i;
            m++;
        }
    }

    for (int a = 0; a < m; a++) {
        const double ax = px[a];
        const double ay = py[a];
        const atom_t* atom_i = &mol->atoms[pidx[a]];

        int b = a + 1;
#if DEPICT_HAVE_NEON
        float64x2_t vax = vdupq_n_f64(ax);
        float64x2_t vay = vdupq_n_f64(ay);
        float64x2_t vth = vdupq_n_f64(thresh_sq);

        for (; b + 1 < m; b += 2) {
            float64x2_t dx = vsubq_f64(vax, vld1q_f64(px + b));
            float64x2_t dy = vsubq_f64(vay, vld1q_f64(py + b));
            float64x2_t d2 = vfmaq_f64(vmulq_f64(dx, dx), dy, dy);
            uint64x2_t hit = vcltq_f64(d2, vth);
            uint64_t h0 = vgetq_lane_u64(hit, 0);
            uint64_t h1 = vgetq_lane_u64(hit, 1);
            if (h0 | h1) {
                if (h0) {
                    int j = pidx[b];
                    bool bonded = false;
                    for (int k = 0; k < atom_i->num_neighbors; k++) {
                        if (atom_i->neighbors[k] == j) { bonded = true; break; }
                    }
                    if (!bonded) count++;
                }
                if (h1) {
                    int j = pidx[b + 1];
                    bool bonded = false;
                    for (int k = 0; k < atom_i->num_neighbors; k++) {
                        if (atom_i->neighbors[k] == j) { bonded = true; break; }
                    }
                    if (!bonded) count++;
                }
            }
        }
#endif
        for (; b < m; b++) {
            double dx = ax - px[b];
            double dy = ay - py[b];
            if (dx * dx + dy * dy < thresh_sq) {
                int j = pidx[b];
                bool bonded = false;
                for (int k = 0; k < atom_i->num_neighbors; k++) {
                    if (atom_i->neighbors[k] == j) { bonded = true; break; }
                }
                if (!bonded) count++;
            }
        }
    }

    if (n > 256) { free(px); free(py); free(pidx); }
    return count;
}

/* ============== Bond Crossing Detection ============== */

static inline bool segments_intersect(point2d_t p1, point2d_t p2,
                                      point2d_t p3, point2d_t p4) {
    /* Fast AABB rejection */
    if (fmax(p1.x, p2.x) < fmin(p3.x, p4.x) || fmax(p3.x, p4.x) < fmin(p1.x, p2.x) ||
        fmax(p1.y, p2.y) < fmin(p3.y, p4.y) || fmax(p3.y, p4.y) < fmin(p1.y, p2.y)) {
        return false;
    }

    double d1x = p2.x - p1.x, d1y = p2.y - p1.y;
    double d2x = p4.x - p3.x, d2y = p4.y - p3.y;
    double cross1 = d1x * d2y - d1y * d2x;
    if (fabs(cross1) < 1e-10) return false;

    double d3x = p3.x - p1.x, d3y = p3.y - p1.y;
    double inv_cross = 1.0 / cross1;
    double t = (d3x * d2y - d3y * d2x) * inv_cross;
    double u = (d3x * d1y - d3y * d1x) * inv_cross;

    const double eps = 0.01;
    return (t > eps && t < 1.0 - eps && u > eps && u < 1.0 - eps);
}

int layout_count_bond_crossings(const layout_context_t* ctx) {
    if (!ctx) return 0;

    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    int count = 0;

    for (int i = 0; i < mol->num_bonds; i++) {
        int a1 = mol->bonds[i].atom1;
        int a2 = mol->bonds[i].atom2;
        if (!placed[a1] || !placed[a2]) continue;

        point2d_t p1 = coords[a1], p2 = coords[a2];
        for (int j = i + 1; j < mol->num_bonds; j++) {
            int b1 = mol->bonds[j].atom1;
            int b2 = mol->bonds[j].atom2;
            if (a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2) continue;
            if (!placed[b1] || !placed[b2]) continue;

            if (segments_intersect(p1, p2, coords[b1], coords[b2])) {
                count++;
            }
        }
    }

    return count;
}

/* ============== Layout Quality Score ============== */

double layout_quality_score(const layout_context_t* ctx) {
    if (!ctx) return 1e10;

    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    double bond_length = ctx->bond_length;
    double inv_bl = (bond_length > 1e-9) ? (1.0 / bond_length) : 1.0;

    double score = 0.0;

    for (int i = 0; i < mol->num_bonds; i++) {
        int a1 = mol->bonds[i].atom1;
        int a2 = mol->bonds[i].atom2;
        if (!placed[a1] || !placed[a2]) continue;

        double dist = point2d_distance(coords[a1], coords[a2]);
        double deviation = (dist - bond_length) * inv_bl;
        score += deviation * deviation * 10.0;
    }

    double overlap_threshold = bond_length * 0.5;
    int overlaps = layout_count_atom_overlaps(ctx, overlap_threshold);
    score += overlaps * 100.0;

    int crossings = layout_count_bond_crossings(ctx);
    score += crossings * 50.0;

    return score;
}
