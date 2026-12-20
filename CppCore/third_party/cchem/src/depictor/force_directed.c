/**
 * @file force_directed.c
 * @brief Force-directed layout refinement for 2D molecular depiction (ARM NEON accelerated)
 */

#include "cchem/depictor/force_directed.h"
#include "cchem/depictor/layout2d.h"
#include "depictor_simd.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const force_params_t DEFAULT_FORCE_PARAMS = FORCE_PARAMS_DEFAULT;

/* ============== Force Calculation ============== */

point2d_t force_spring(point2d_t p1, point2d_t p2,
                       double ideal_length, double strength) {
    double dx = p2.x - p1.x;
    double dy = p2.y - p1.y;
    double dist = hypot(dx, dy);

    if (dist < 0.001) {
        return (point2d_t){strength * 0.1, 0.0};
    }

    double s = strength * (dist - ideal_length) / dist;
    return (point2d_t){dx * s, dy * s};
}

point2d_t force_repulsion(point2d_t p1, point2d_t p2,
                          double min_distance, double strength) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    double d2 = dx * dx + dy * dy;
    double cut = min_distance * 3.0;

    if (d2 > cut * cut) {
        return (point2d_t){0.0, 0.0};
    }

    if (d2 < 1e-6) {
        return (point2d_t){strength * 10.0, strength * 5.0};
    }

    double dist = sqrt(d2);
    double force_mag = strength * min_distance * min_distance / d2;
    if (force_mag > strength * 10.0) {
        force_mag = strength * 10.0;
    }

    double s = force_mag / dist;
    return (point2d_t){dx * s, dy * s};
}

void force_angular(point2d_t center, point2d_t neighbor1, point2d_t neighbor2,
                   double ideal_angle, double strength,
                   point2d_t* out_force1, point2d_t* out_force2) {
    double v1x = neighbor1.x - center.x;
    double v1y = neighbor1.y - center.y;
    double v2x = neighbor2.x - center.x;
    double v2y = neighbor2.y - center.y;

    double len1 = hypot(v1x, v1y);
    double len2 = hypot(v2x, v2y);

    if (len1 < 0.001 || len2 < 0.001) {
        *out_force1 = (point2d_t){0.0, 0.0};
        *out_force2 = (point2d_t){0.0, 0.0};
        return;
    }

    double cos_angle = (v1x * v2x + v1y * v2y) / (len1 * len2);
    if (cos_angle > 1.0) cos_angle = 1.0;
    if (cos_angle < -1.0) cos_angle = -1.0;

    double angle_diff = acos(cos_angle) - ideal_angle;
    if (fabs(angle_diff) < 0.01) {
        *out_force1 = (point2d_t){0.0, 0.0};
        *out_force2 = (point2d_t){0.0, 0.0};
        return;
    }

    double sign = ((v1x * v2y - v1y * v2x) > 0.0) ? 1.0 : -1.0;
    double fmag = strength * angle_diff * sign;

    out_force1->x = (v1y / len1) * fmag;
    out_force1->y = (-v1x / len1) * fmag;
    out_force2->x = (-v2y / len2) * fmag;
    out_force2->y = (v2x / len2) * fmag;
}

/* ============== Energy Calculation (NEON-accelerated pairwise screening) ============== */

double force_calculate_energy(const layout_context_t* ctx,
                              const force_params_t* params) {
    if (!ctx || !params) return 1e10;

    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    const int n = mol->num_atoms;

    double energy = 0.0;

    /* Spring energy from bonds */
    for (int i = 0; i < mol->num_bonds; i++) {
        int a1 = mol->bonds[i].atom1;
        int a2 = mol->bonds[i].atom2;
        if (!placed[a1] || !placed[a2]) continue;

        double dx = coords[a2].x - coords[a1].x;
        double dy = coords[a2].y - coords[a1].y;
        double delta = hypot(dx, dy) - params->ideal_bond_length;
        energy += 0.5 * params->spring_strength * delta * delta;
    }

    /* Repulsion energy with squared-distance screening + ARM NEON */
    const double min_d = params->min_atom_distance;
    const double min_d2 = min_d * min_d;

    double stack_x[256], stack_y[256];
    int stack_idx[256];
    double* px = (n <= 256) ? stack_x : malloc((size_t)n * sizeof(double));
    double* py = (n <= 256) ? stack_y : malloc((size_t)n * sizeof(double));
    int* pidx  = (n <= 256) ? stack_idx : malloc((size_t)n * sizeof(int));
    if (!px || !py || !pidx) {
        if (n > 256) { free(px); free(py); free(pidx); }
        return energy;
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
        const double ax = px[a], ay = py[a];
        const atom_t* atom_i = &mol->atoms[pidx[a]];
        int b = a + 1;
#if DEPICT_HAVE_NEON
        float64x2_t vax = vdupq_n_f64(ax);
        float64x2_t vay = vdupq_n_f64(ay);
        float64x2_t vcut = vdupq_n_f64(min_d2);
        for (; b + 1 < m; b += 2) {
            float64x2_t dx = vsubq_f64(vax, vld1q_f64(px + b));
            float64x2_t dy = vsubq_f64(vay, vld1q_f64(py + b));
            float64x2_t d2 = vfmaq_f64(vmulq_f64(dx, dx), dy, dy);
            uint64x2_t hit = vcltq_f64(d2, vcut);
            uint64_t h0 = vgetq_lane_u64(hit, 0);
            uint64_t h1 = vgetq_lane_u64(hit, 1);
            if (h0 | h1) {
                if (h0) {
                    int j = pidx[b];
                    bool bonded = false;
                    for (int k = 0; k < atom_i->num_neighbors; k++)
                        if (atom_i->neighbors[k] == j) { bonded = true; break; }
                    if (!bonded) {
                        double delta = min_d - sqrt(vgetq_lane_f64(d2, 0));
                        energy += params->repulsion_strength * delta * delta * 10.0;
                    }
                }
                if (h1) {
                    int j = pidx[b + 1];
                    bool bonded = false;
                    for (int k = 0; k < atom_i->num_neighbors; k++)
                        if (atom_i->neighbors[k] == j) { bonded = true; break; }
                    if (!bonded) {
                        double delta = min_d - sqrt(vgetq_lane_f64(d2, 1));
                        energy += params->repulsion_strength * delta * delta * 10.0;
                    }
                }
            }
        }
#endif
        for (; b < m; b++) {
            double dx = ax - px[b];
            double dy = ay - py[b];
            double d2 = dx * dx + dy * dy;
            if (d2 < min_d2) {
                int j = pidx[b];
                bool bonded = false;
                for (int k = 0; k < atom_i->num_neighbors; k++)
                    if (atom_i->neighbors[k] == j) { bonded = true; break; }
                if (!bonded) {
                    double delta = min_d - sqrt(d2);
                    energy += params->repulsion_strength * delta * delta * 10.0;
                }
            }
        }
    }

    if (n > 256) { free(px); free(py); free(pidx); }
    return energy;
}

/* ============== Force Computation (NEON-accelerated pairwise screening) ============== */

void force_calculate_forces(const layout_context_t* ctx,
                            const force_params_t* params,
                            point2d_t* forces) {
    if (!ctx || !params || !forces) return;

    const molecule_t* mol = ctx->mol;
    const point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    const int n = mol->num_atoms;

    memset(forces, 0, (size_t)n * sizeof(point2d_t));

    /* Spring forces from bonds */
    for (int i = 0; i < mol->num_bonds; i++) {
        int a1 = mol->bonds[i].atom1;
        int a2 = mol->bonds[i].atom2;
        if (!placed[a1] || !placed[a2]) continue;

        point2d_t f = force_spring(coords[a1], coords[a2],
                                   params->ideal_bond_length,
                                   params->spring_strength);
        forces[a1].x += f.x; forces[a1].y += f.y;
        forces[a2].x -= f.x; forces[a2].y -= f.y;
    }

    /* Repulsion forces with squared-distance screening + ARM NEON */
    const double cut = params->min_atom_distance * 3.0;
    const double cut_sq = cut * cut;

    double stack_x[256], stack_y[256];
    int stack_idx[256];
    double* px = (n <= 256) ? stack_x : malloc((size_t)n * sizeof(double));
    double* py = (n <= 256) ? stack_y : malloc((size_t)n * sizeof(double));
    int* pidx  = (n <= 256) ? stack_idx : malloc((size_t)n * sizeof(int));

    if (px && py && pidx) {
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
            const int i = pidx[a];
            const double ax = px[a], ay = py[a];
            const atom_t* atom_i = &mol->atoms[i];
            int b = a + 1;

#if DEPICT_HAVE_NEON
            float64x2_t vax = vdupq_n_f64(ax);
            float64x2_t vay = vdupq_n_f64(ay);
            float64x2_t vcut = vdupq_n_f64(cut_sq);
            for (; b + 1 < m; b += 2) {
                float64x2_t dx = vsubq_f64(vax, vld1q_f64(px + b));
                float64x2_t dy = vsubq_f64(vay, vld1q_f64(py + b));
                float64x2_t d2 = vfmaq_f64(vmulq_f64(dx, dx), dy, dy);
                uint64x2_t hit = vcltq_f64(d2, vcut);
                uint64_t h0 = vgetq_lane_u64(hit, 0);
                uint64_t h1 = vgetq_lane_u64(hit, 1);
                if (h0 | h1) {
                    if (h0) {
                        int j = pidx[b];
                        bool bonded = false;
                        for (int k = 0; k < atom_i->num_neighbors; k++)
                            if (atom_i->neighbors[k] == j) { bonded = true; break; }
                        if (!bonded) {
                            point2d_t f = force_repulsion(coords[i], coords[j],
                                                          params->min_atom_distance,
                                                          params->repulsion_strength);
                            forces[i].x += f.x; forces[i].y += f.y;
                            forces[j].x -= f.x; forces[j].y -= f.y;
                        }
                    }
                    if (h1) {
                        int j = pidx[b + 1];
                        bool bonded = false;
                        for (int k = 0; k < atom_i->num_neighbors; k++)
                            if (atom_i->neighbors[k] == j) { bonded = true; break; }
                        if (!bonded) {
                            point2d_t f = force_repulsion(coords[i], coords[j],
                                                          params->min_atom_distance,
                                                          params->repulsion_strength);
                            forces[i].x += f.x; forces[i].y += f.y;
                            forces[j].x -= f.x; forces[j].y -= f.y;
                        }
                    }
                }
            }
#endif
            for (; b < m; b++) {
                double dx = ax - px[b];
                double dy = ay - py[b];
                if (dx * dx + dy * dy < cut_sq) {
                    int j = pidx[b];
                    bool bonded = false;
                    for (int k = 0; k < atom_i->num_neighbors; k++)
                        if (atom_i->neighbors[k] == j) { bonded = true; break; }
                    if (!bonded) {
                        point2d_t f = force_repulsion(coords[i], coords[j],
                                                      params->min_atom_distance,
                                                      params->repulsion_strength);
                        forces[i].x += f.x; forces[i].y += f.y;
                        forces[j].x -= f.x; forces[j].y -= f.y;
                    }
                }
            }
        }
    }
    if (n > 256) { free(px); free(py); free(pidx); }

    /* Angular forces */
    if (params->angular_strength > 0.001) {
        for (int i = 0; i < n; i++) {
            if (!placed[i]) continue;
            const atom_t* atom = &mol->atoms[i];
            if (atom->num_neighbors < 2) continue;

            double ideal = force_ideal_angle(mol, i);
            for (int n1 = 0; n1 < atom->num_neighbors; n1++) {
                int nb1 = atom->neighbors[n1];
                if (!placed[nb1]) continue;
                for (int n2 = n1 + 1; n2 < atom->num_neighbors; n2++) {
                    int nb2 = atom->neighbors[n2];
                    if (!placed[nb2]) continue;

                    point2d_t f1, f2;
                    force_angular(coords[i], coords[nb1], coords[nb2],
                                  ideal, params->angular_strength, &f1, &f2);
                    forces[nb1].x += f1.x; forces[nb1].y += f1.y;
                    forces[nb2].x += f2.x; forces[nb2].y += f2.y;
                }
            }
        }
    }
}

/* ============== Ideal Angle Calculation ============== */

double force_ideal_angle(const molecule_t* mol, int atom_idx) {
    const atom_t* atom = &mol->atoms[atom_idx];
    int num_triple = 0;
    int num_double = 0;

    for (int i = 0; i < atom->num_neighbors; i++) {
        int bond_idx = atom->neighbor_bonds[i];
        if (bond_idx >= 0) {
            bond_type_t bt = bond_base_type(mol->bonds[bond_idx].type);
            if (bt == BOND_TRIPLE) num_triple++;
            else if (bt == BOND_DOUBLE || bt == BOND_AROMATIC) num_double++;
        }
    }

    if (num_triple > 0 || (num_double >= 2 && atom->num_neighbors == 2)) {
        return M_PI;
    }
    if (num_double > 0 || atom->aromatic) {
        return 2.0 * M_PI / 3.0;
    }
    return 109.5 * M_PI / 180.0;
}

void force_ideal_angles_for_neighbors(int num_neighbors, double* angles) {
    if (!angles || num_neighbors < 2) return;
    double step = 2.0 * M_PI / num_neighbors;
    for (int i = 0; i < num_neighbors - 1; i++) {
        angles[i] = step;
    }
}

/* ============== Integration ============== */

static double force_step_buf(layout_context_t* ctx, const force_params_t* params,
                             point2d_t* velocities, point2d_t* forces) {
    const molecule_t* mol = ctx->mol;
    point2d_t* coords = ctx->coords->coords_2d;
    const bool* placed = ctx->placed;
    const int n = mol->num_atoms;

    force_calculate_forces(ctx, params, forces);

    const double damp = params->damping;
    const double max_d = params->max_displacement;
    const double max_d2 = max_d * max_d;

    for (int i = 0; i < n; i++) {
        if (!placed[i]) continue;
        if (params->fix_ring_atoms && mol->atoms[i].ring_count > 0) continue;

        double vx = velocities[i].x * damp + forces[i].x;
        double vy = velocities[i].y * damp + forces[i].y;
        double s2 = vx * vx + vy * vy;
        if (s2 > max_d2) {
            double scale = max_d / sqrt(s2);
            vx *= scale;
            vy *= scale;
        }
        velocities[i].x = vx;
        velocities[i].y = vy;
        coords[i].x += vx;
        coords[i].y += vy;
    }

    return force_calculate_energy(ctx, params);
}

double force_step(layout_context_t* ctx, const force_params_t* params,
                  point2d_t* velocities) {
    if (!ctx || !params || !velocities) return 1e10;
    point2d_t* forces = malloc((size_t)ctx->mol->num_atoms * sizeof(point2d_t));
    if (!forces) return 1e10;
    double energy = force_step_buf(ctx, params, velocities, forces);
    free(forces);
    return energy;
}

int force_refine(layout_context_t* ctx, const force_params_t* params,
                 int max_iterations) {
    if (!ctx) return 0;

    const force_params_t* p = params ? params : &DEFAULT_FORCE_PARAMS;
    const molecule_t* mol = ctx->mol;
    const int n = mol->num_atoms;

    point2d_t* velocities = calloc((size_t)n, sizeof(point2d_t));
    point2d_t* forces = malloc((size_t)n * sizeof(point2d_t));
    if (!velocities || !forces) {
        free(velocities);
        free(forces);
        return 0;
    }

    double prev_energy = force_calculate_energy(ctx, p);
    int iterations = 0;

    for (int iter = 0; iter < max_iterations; iter++) {
        double energy = force_step_buf(ctx, p, velocities, forces);
        iterations++;

        if (fabs(prev_energy - energy) < p->convergence_threshold) {
            break;
        }
        prev_energy = energy;
    }

    free(velocities);
    free(forces);
    return iterations;
}

int layout_force_directed_refine(layout_context_t* ctx, int iterations) {
    if (!ctx) return 0;

    force_params_t params = DEFAULT_FORCE_PARAMS;
    params.ideal_bond_length = ctx->bond_length;
    params.min_atom_distance = ctx->bond_length * 0.5;
    return force_refine(ctx, &params, iterations);
}
