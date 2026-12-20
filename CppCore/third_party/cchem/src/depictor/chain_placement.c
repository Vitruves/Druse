/**
 * @file chain_placement.c
 * @brief Chain and substituent placement for 2D molecular layout
 *
 * Handles placement of non-ring atoms using BFS traversal with:
 * - Exact E/Z double-bond stereochemistry enforcement
 * - Linear 180-degree sp geometry (alkynes, nitriles, allenes, cumulenes, azides)
 * - Clean 90-degree cross / polyhedral geometry for 4-, 5-, 6-coordinate centers
 * - Subtree-weight prioritization for main chains vs side substituents
 * - Component-scoped layout for multi-fragment molecules and salts
 */

#include "cchem/depictor/layout2d.h"
#include "cchem/canonicalizer/bond.h"
#include "cchem/canonicalizer/element.h"
#include "cchem/canonicalizer/stereo.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============== Hybridization & Geometry Helpers ============== */

bool layout_is_linear_sp_atom(const molecule_t* mol, int atom_idx) {
    if (!mol || atom_idx < 0 || atom_idx >= mol->num_atoms) return false;
    const atom_t* atom = &mol->atoms[atom_idx];
    if (atom->ring_count > 0 || atom->num_neighbors != 2) return false;

    int n_double = 0;
    int n_triple = 0;
    for (int i = 0; i < atom->num_neighbors; i++) {
        int bidx = atom->neighbor_bonds[i];
        if (bidx < 0) continue;
        bond_type_t bt = bond_base_type(mol->bonds[bidx].type);
        if (bt == BOND_TRIPLE) n_triple++;
        else if (bt == BOND_DOUBLE) n_double++;
    }
    return (n_triple >= 1) || (n_double == 2);
}

/* Compute a bounded subtree weight for branch prioritization (main chain vs side group) */
static int subtree_priority(const molecule_t* mol, int start, int parent, const bool* placed) {
    const atom_t* a = &mol->atoms[start];
    if (a->ring_count > 0) return 2000 + a->ring_count * 100;
    if (a->num_neighbors <= 1) {
        /* Terminal heteroatoms like =O, -F, -Cl have lower priority than -CH3 */
        return (a->element == ELEM_C) ? 15 : 5;
    }

    /* Bounded BFS up to 16 nodes to estimate branch extent & ring connectivity */
    int q[24];
    int visited[24];
    int qhead = 0, qtail = 0, nvis = 0;
    q[qtail++] = start;
    visited[nvis++] = parent;
    visited[nvis++] = start;

    int score = 0;
    while (qhead < qtail && nvis < 22) {
        int u = q[qhead++];
        const atom_t* ua = &mol->atoms[u];
        score += (ua->element == ELEM_H) ? 1 : 10;
        if (ua->ring_count > 0) {
            score += 1000;
            break;
        }
        for (int i = 0; i < ua->num_neighbors && nvis < 22; i++) {
            int nb = ua->neighbors[i];
            if (placed && placed[nb]) continue;
            bool seen = false;
            for (int v = 0; v < nvis; v++) {
                if (visited[v] == nb) { seen = true; break; }
            }
            if (!seen) {
                visited[nvis++] = nb;
                q[qtail++] = nb;
            }
        }
    }
    return score;
}

/* Check if placing `nb` from `curr` is constrained by E/Z double-bond stereochemistry.
 * Returns +1 if `nb` must be placed at theta_d + pi/3, -1 for theta_d - pi/3,
 * or 0 if no E/Z constraint applies. */
static int compute_ez_required_side(const layout_context_t* ctx, int curr, int nb,
                                    double* out_theta_d) {
    const molecule_t* mol = ctx->mol;
    const atom_t* curr_atom = &mol->atoms[curr];

    /* Find a double bond from `curr` to an already-placed neighbor `prev` */
    int prev = -1;
    int dbl_bond_idx = -1;
    for (int i = 0; i < curr_atom->num_neighbors; i++) {
        int other = curr_atom->neighbors[i];
        if (!ctx->placed[other] || other == nb) continue;
        int bidx = curr_atom->neighbor_bonds[i];
        if (bidx >= 0 && bond_base_type(mol->bonds[bidx].type) == BOND_DOUBLE) {
            prev = other;
            dbl_bond_idx = bidx;
            break;
        }
    }
    if (prev < 0 || dbl_bond_idx < 0) return 0;

    const bond_t* dbl = &mol->bonds[dbl_bond_idx];
    const atom_t* prev_atom = &mol->atoms[prev];

    /* Find an already-placed substituent `ref_prev` on `prev` */
    point2d_t p_prev = ctx->coords->coords_2d[prev];
    point2d_t p_curr = ctx->coords->coords_2d[curr];
    point2d_t d = point2d_sub(p_curr, p_prev);
    double dlen = point2d_length(d);
    if (dlen < 1e-6) return 0;

    for (int i = 0; i < prev_atom->num_neighbors; i++) {
        int ref_prev = prev_atom->neighbors[i];
        if (ref_prev == curr || !ctx->placed[ref_prev]) continue;

        int ref1 = (dbl->atom1 == prev) ? ref_prev : nb;
        int ref2 = (dbl->atom1 == prev) ? nb : ref_prev;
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

/* ============== Chain Tracing ============== */

int layout_trace_chain_to_ring(const molecule_t* mol, int start_chain_atom,
                               int from_ring_atom, int* chain_length) {
    if (chain_length) *chain_length = 0;

    int curr = start_chain_atom;
    int prev = from_ring_atom;
    int length = 1;

    while (true) {
        const atom_t* atom = &mol->atoms[curr];
        int next = -1;

        for (int i = 0; i < atom->num_neighbors; i++) {
            int nb = atom->neighbors[i];
            if (nb == prev) continue;

            if (mol->atoms[nb].ring_count > 0) {
                if (chain_length) *chain_length = length;
                return nb;
            }

            if (mol->atoms[nb].ring_count == 0 && next < 0) {
                next = nb;
            }
        }

        if (next < 0) {
            if (chain_length) *chain_length = length;
            return -1;
        }

        prev = curr;
        curr = next;
        length++;

        if (length > mol->num_atoms) {
            if (chain_length) *chain_length = length;
            return -1;
        }
    }
}

/* ============== Angle Calculation ============== */

static double calculate_zigzag_angle(const layout_context_t* ctx, int curr, int nb,
                                     double incoming_angle, int* chain_dir) {
    const molecule_t* mol = ctx->mol;
    int curr_dir = ctx->chain_dir[curr];

    /* Linear sp geometry: triple bond OR linear sp center (alkyne, nitrile, allene, CO2, azide) */
    if (layout_is_linear_sp_atom(mol, curr)) {
        *chain_dir = curr_dir; /* Preserve zigzag phase across linear unit */
        return incoming_angle + M_PI;
    }

    const atom_t* curr_atom = &mol->atoms[curr];
    for (int i = 0; i < curr_atom->num_neighbors; i++) {
        if (curr_atom->neighbors[i] == nb) {
            int bond_idx = curr_atom->neighbor_bonds[i];
            if (bond_idx >= 0 && bond_base_type(mol->bonds[bond_idx].type) == BOND_TRIPLE) {
                *chain_dir = curr_dir;
                return incoming_angle + M_PI;
            }
            break;
        }
    }

    /* Enforce E/Z double-bond stereochemistry if defined */
    double theta_d = 0.0;
    int ez_side = compute_ez_required_side(ctx, curr, nb, &theta_d);
    if (ez_side != 0) {
        *chain_dir = ez_side;
        return theta_d + ez_side * (M_PI / 3.0);
    }

    /* Standard zigzag: place at 120 deg internal angle */
    int dir = -curr_dir;
    if (dir == 0) dir = 1;

    /* Check if nb has an already-placed neighbor (e.g., connecting to ring) */
    const atom_t* nb_atom = &mol->atoms[nb];
    int placed_neighbor = -1;
    for (int k = 0; k < nb_atom->num_neighbors; k++) {
        int nb_nb = nb_atom->neighbors[k];
        if (nb_nb != curr && ctx->placed[nb_nb]) {
            placed_neighbor = nb_nb;
            break;
        }
    }

    if (placed_neighbor >= 0) {
        double standard_angle = incoming_angle + M_PI + dir * M_PI / 3.0;
        double nb_x = ctx->coords->coords_2d[curr].x + ctx->bond_length * cos(standard_angle);
        double nb_y = ctx->coords->coords_2d[curr].y + ctx->bond_length * sin(standard_angle);
        point2d_t placed_pos = ctx->coords->coords_2d[placed_neighbor];
        double out_angle = atan2(placed_pos.y - nb_y, placed_pos.x - nb_x);

        double in_norm = fmod(standard_angle + 4.0 * M_PI, 2.0 * M_PI);
        double out_norm = fmod(out_angle + 4.0 * M_PI, 2.0 * M_PI);

        double angle_diff = fabs(in_norm - out_norm);
        if (angle_diff > M_PI) angle_diff = 2.0 * M_PI - angle_diff;

        bool nearly_parallel = (angle_diff < M_PI / 6.0) ||
                               (fabs(angle_diff - M_PI) < M_PI / 6.0);
        if (nearly_parallel) {
            dir = -dir;
        }
    }

    *chain_dir = dir;
    return incoming_angle + M_PI + dir * M_PI / 3.0;
}

static double calculate_largest_gap_angle(const double* angles, int n_angles,
                                          int* out_chain_dir) {
    double sorted[20];
    int count = (n_angles < 20) ? n_angles : 20;
    for (int i = 0; i < count; i++) {
        sorted[i] = angles[i];
    }
    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (sorted[i] > sorted[j]) {
                double tmp = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = tmp;
            }
        }
    }

    double max_gap = 0.0;
    int max_idx = 0;
    for (int j = 0; j < count; j++) {
        double next_angle = (j + 1 < count) ? sorted[j + 1] : sorted[0] + 2.0 * M_PI;
        double gap = next_angle - sorted[j];
        if (gap > max_gap) {
            max_gap = gap;
            max_idx = j;
        }
    }

    double angle = sorted[max_idx] + max_gap / 2.0;

    double norm_angle = fmod(angle + 2.0 * M_PI, 2.0 * M_PI);
    double vert = fabs(sin(norm_angle));

    if (vert > 0.5) {
        if ((norm_angle >= M_PI / 2.0 && norm_angle < M_PI) ||
            (norm_angle >= 3.0 * M_PI / 2.0)) {
            *out_chain_dir = -1;
        } else {
            *out_chain_dir = 1;
        }
    } else {
        *out_chain_dir = (norm_angle > M_PI) ? 1 : -1;
    }

    return angle;
}

/* Pick best seed atom for an acyclic component:
 * - For high-degree star/coordination centers (deg >= 4, or deg == 3 star), start at the hub.
 * - For linear/branched chains, start at a terminal atom for clean horizontal zigzag. */
static int pick_acyclic_seed(const molecule_t* mol, const bool* in_comp) {
    int max_deg = -1;
    int hub_atom = -1;
    int first_atom = -1;
    int terminal_atom = -1;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (in_comp && !in_comp[i]) continue;
        if (first_atom < 0) first_atom = i;
        int deg = mol->atoms[i].num_neighbors;
        if (deg > max_deg) {
            max_deg = deg;
            hub_atom = i;
        }
        if (deg == 1 && terminal_atom < 0) {
            terminal_atom = i;
        }
    }

    if (max_deg >= 4) return hub_atom;
    if (terminal_atom >= 0) return terminal_atom;
    return first_atom;
}

/* ============== Main Chain Placement ============== */

int layout_place_chains_component(layout_context_t* ctx, const bool* in_comp) {
    if (!ctx || !ctx->mol) return -1;

    const molecule_t* mol = ctx->mol;
    point2d_t* coords = ctx->coords->coords_2d;
    bool* placed = ctx->placed;
    int* chain_dir = ctx->chain_dir;
    double bond_length = ctx->bond_length;

    int* queue = malloc((size_t)mol->num_atoms * sizeof(int));
    bool* in_queue = calloc((size_t)mol->num_atoms, sizeof(bool));
    if (!queue || !in_queue) {
        free(queue);
        free(in_queue);
        return -1;
    }
    int head = 0, tail = 0;

    /* Seed with placed atoms in this component */
    for (int i = 0; i < mol->num_atoms; i++) {
        if (in_comp && !in_comp[i]) continue;
        if (placed[i]) {
            queue[tail++] = i;
            in_queue[i] = true;
        }
    }

    /* If nothing placed in this component yet (purely acyclic component), pick best seed */
    if (tail == 0 && mol->num_atoms > 0) {
        int seed = pick_acyclic_seed(mol, in_comp);
        if (seed >= 0) {
            coords[seed] = (point2d_t){0.0, 0.0};
            placed[seed] = true;
            queue[tail++] = seed;
            in_queue[seed] = true;
        }
    }

    while (head < tail) {
        int curr = queue[head++];
        const atom_t* atom = &mol->atoms[curr];
        point2d_t curr_pos = coords[curr];

        /* Collect angles to placed neighbors */
        double angles[20];
        int n_angles = 0;
        for (int i = 0; i < atom->num_neighbors && n_angles < 20; i++) {
            int nb = atom->neighbors[i];
            if (placed[nb]) {
                point2d_t d = point2d_sub(coords[nb], curr_pos);
                angles[n_angles++] = atan2(d.y, d.x);
            }
        }

        /* Collect unplaced non-ring neighbors (in this component) */
        int unplaced_nb[MAX_NEIGHBORS];
        int n_unplaced = 0;
        for (int i = 0; i < atom->num_neighbors && n_unplaced < MAX_NEIGHBORS; i++) {
            int nb = atom->neighbors[i];
            if (in_comp && !in_comp[nb]) continue;
            if (in_queue[nb] || placed[nb]) continue;
            if (mol->atoms[nb].ring_count > 0) continue;
            unplaced_nb[n_unplaced++] = nb;
        }

        /* Collect unplaced ring neighbors */
        int unplaced_ring_nb[MAX_NEIGHBORS];
        int n_unplaced_ring = 0;
        for (int i = 0; i < atom->num_neighbors && n_unplaced_ring < MAX_NEIGHBORS; i++) {
            int nb = atom->neighbors[i];
            if (in_comp && !in_comp[nb]) continue;
            if (in_queue[nb] || placed[nb]) continue;
            if (mol->atoms[nb].ring_count == 0) continue;
            unplaced_ring_nb[n_unplaced_ring++] = nb;
        }

        /* Case A: Isolated/starting hub atom with >= 3 unplaced neighbors (e.g., CH4, CCl4, SF6, PCl5, SO4) */
        if (n_angles == 0 && n_unplaced >= 3 && atom->ring_count == 0) {
            double start = (n_unplaced == 3 || n_unplaced == 5) ? (M_PI / 2.0) : 0.0;
            double step = 2.0 * M_PI / n_unplaced;
            for (int i = 0; i < n_unplaced; i++) {
                int nb = unplaced_nb[i];
                double ang = start + i * step;
                coords[nb].x = curr_pos.x + bond_length * cos(ang);
                coords[nb].y = curr_pos.y + bond_length * sin(ang);
                placed[nb] = true;
                chain_dir[nb] = (sin(ang) >= 0.0) ? 1 : -1;
                queue[tail++] = nb;
                in_queue[nb] = true;
            }
            continue;
        }

        /* Case B: High-coordinate center with 1 incoming bond and >= 3 unplaced chain neighbors
         * (e.g., t-Bu, CF3, SO2, PO4, ClO4, -SF5, octahedral complexes) */
        if (n_angles == 1 && n_unplaced >= 3 && atom->ring_count == 0) {
            /* Sort unplaced neighbors by descending subtree priority */
            int prio[MAX_NEIGHBORS];
            for (int i = 0; i < n_unplaced; i++) {
                prio[i] = subtree_priority(mol, unplaced_nb[i], curr, placed);
            }
            for (int i = 0; i < n_unplaced - 1; i++) {
                for (int j = i + 1; j < n_unplaced; j++) {
                    if (prio[j] > prio[i]) {
                        int tp = prio[i]; prio[i] = prio[j]; prio[j] = tp;
                        int tn = unplaced_nb[i]; unplaced_nb[i] = unplaced_nb[j]; unplaced_nb[j] = tn;
                    }
                }
            }

            double incoming = angles[0];
            if (n_unplaced == 3) {
                /* Clean 90-degree cross: main branch straight (180 deg), two sides at +/-90 deg */
                double cross_angles[3] = {
                    incoming + M_PI,
                    incoming + M_PI / 2.0,
                    incoming - M_PI / 2.0
                };
                int dirs[3] = { -chain_dir[curr], 1, -1 };
                if (dirs[0] == 0) dirs[0] = 1;
                for (int i = 0; i < 3; i++) {
                    int nb = unplaced_nb[i];
                    coords[nb].x = curr_pos.x + bond_length * cos(cross_angles[i]);
                    coords[nb].y = curr_pos.y + bond_length * sin(cross_angles[i]);
                    placed[nb] = true;
                    chain_dir[nb] = dirs[i];
                    queue[tail++] = nb;
                    in_queue[nb] = true;
                }
            } else {
                /* 5- or 6-coordinate: evenly distribute across full circle away from incoming */
                double step = 2.0 * M_PI / (n_unplaced + 1);
                for (int i = 0; i < n_unplaced; i++) {
                    int nb = unplaced_nb[i];
                    double ang = incoming + (i + 1) * step;
                    coords[nb].x = curr_pos.x + bond_length * cos(ang);
                    coords[nb].y = curr_pos.y + bond_length * sin(ang);
                    placed[nb] = true;
                    chain_dir[nb] = (i % 2 == 0) ? 1 : -1;
                    queue[tail++] = nb;
                    in_queue[nb] = true;
                }
            }
            continue;
        }

        /* Case C: 1 incoming bond and 2 unplaced chain neighbors (sp2 / branched sp3 center) */
        if (n_angles == 1 && n_unplaced == 2 && atom->ring_count == 0) {
            int nb0 = unplaced_nb[0];
            int nb1 = unplaced_nb[1];
            double incoming = angles[0];

            /* First check E/Z constraints on both substituents */
            double theta_d = incoming + M_PI;
            int ez0 = compute_ez_required_side(ctx, curr, nb0, &theta_d);
            int ez1 = compute_ez_required_side(ctx, curr, nb1, &theta_d);

            double ang0, ang1;
            int dir0, dir1;
            if (ez0 != 0 || ez1 != 0) {
                if (ez0 != 0 && ez1 == 0) ez1 = -ez0;
                else if (ez1 != 0 && ez0 == 0) ez0 = -ez1;
                else if (ez0 == ez1) ez1 = -ez0;
                ang0 = theta_d + ez0 * (M_PI / 3.0);
                ang1 = theta_d + ez1 * (M_PI / 3.0);
                dir0 = ez0;
                dir1 = ez1;
            } else {
                /* Put higher-priority (heavier/main-chain) branch along zigzag continuation */
                int p0 = subtree_priority(mol, nb0, curr, placed);
                int p1 = subtree_priority(mol, nb1, curr, placed);
                if (p1 > p0) {
                    int tmp = nb0; nb0 = nb1; nb1 = tmp;
                }

                int dir = -chain_dir[curr];
                if (dir == 0) {
                    double norm_in = fmod(incoming + 2.0 * M_PI, 2.0 * M_PI);
                    dir = (norm_in > M_PI / 2.0 && norm_in < 3.0 * M_PI / 2.0) ? 1 : -1;
                }
                ang0 = incoming + M_PI + dir * (M_PI / 3.0);
                ang1 = incoming + M_PI - dir * (M_PI / 3.0);
                dir0 = dir;
                dir1 = -dir;
            }

            coords[nb0].x = curr_pos.x + bond_length * cos(ang0);
            coords[nb0].y = curr_pos.y + bond_length * sin(ang0);
            placed[nb0] = true;
            chain_dir[nb0] = dir0;
            queue[tail++] = nb0;
            in_queue[nb0] = true;

            coords[nb1].x = curr_pos.x + bond_length * cos(ang1);
            coords[nb1].y = curr_pos.y + bond_length * sin(ang1);
            placed[nb1] = true;
            chain_dir[nb1] = dir1;
            queue[tail++] = nb1;
            in_queue[nb1] = true;
            continue;
        }

        /* Case D: 1 incoming bond, 1 unplaced chain neighbor, and 1 unplaced ring neighbor
         * (e.g., amide C=O or branched linker connected to ring) */
        if (n_angles == 1 && n_unplaced == 1 && n_unplaced_ring == 1 && atom->ring_count == 0) {
            int chain_nb = unplaced_nb[0];
            double incoming = angles[0];
            double theta_d = incoming + M_PI;
            int ez_side = compute_ez_required_side(ctx, curr, chain_nb, &theta_d);

            int dir;
            double side_angle;
            if (ez_side != 0) {
                side_angle = theta_d + ez_side * (M_PI / 3.0);
                dir = -ez_side;
            } else {
                dir = -chain_dir[curr];
                if (dir == 0) {
                    double norm_in = fmod(incoming + 2.0 * M_PI, 2.0 * M_PI);
                    dir = (norm_in > M_PI / 2.0 && norm_in < 3.0 * M_PI / 2.0) ? 1 : -1;
                }
                side_angle = incoming + M_PI - dir * (M_PI / 3.0);
            }

            coords[chain_nb].x = curr_pos.x + bond_length * cos(side_angle);
            coords[chain_nb].y = curr_pos.y + bond_length * sin(side_angle);
            placed[chain_nb] = true;
            chain_dir[chain_nb] = -dir;
            queue[tail++] = chain_nb;
            in_queue[chain_nb] = true;
            chain_dir[curr] = dir;
            continue;
        }

        /* General case: place remaining unplaced non-ring neighbors */
        for (int i = 0; i < atom->num_neighbors; i++) {
            int nb = atom->neighbors[i];
            if (in_comp && !in_comp[nb]) continue;
            if (in_queue[nb] || placed[nb]) continue;
            if (mol->atoms[nb].ring_count > 0) continue;

            if (mol->atoms[curr].ring_count > 0) {
                int other_ring_atom = layout_trace_chain_to_ring(mol, nb, curr, NULL);
                if (other_ring_atom >= 0 && curr > other_ring_atom && placed[other_ring_atom]) {
                    continue;
                }
            }

            double angle;
            int new_chain_dir;

            if (n_angles == 0) {
                angle = 0.0;
                new_chain_dir = 1;
            } else if (n_angles == 1) {
                angle = calculate_zigzag_angle(ctx, curr, nb, angles[0], &new_chain_dir);
            } else {
                /* If ring atom with 2 exocyclic unplaced substituents (e.g. gem-dimethyl / C(CH3)2),
                 * spread them symmetrically around the outward bisector */
                if (atom->ring_count > 0 && n_angles == 2 && n_unplaced == 2) {
                    double bisector = calculate_largest_gap_angle(angles, n_angles, &new_chain_dir);
                    int idx_in_unplaced = (nb == unplaced_nb[0]) ? 0 : 1;
                    angle = bisector + (idx_in_unplaced == 0 ? 1.0 : -1.0) * (M_PI / 6.0);
                    new_chain_dir = (idx_in_unplaced == 0) ? 1 : -1;
                } else {
                    angle = calculate_largest_gap_angle(angles, n_angles, &new_chain_dir);
                }
            }

            double bl = (mol->atoms[nb].element == ELEM_H) ? (bond_length * 0.78) : bond_length;
            coords[nb].x = curr_pos.x + bl * cos(angle);
            coords[nb].y = curr_pos.y + bl * sin(angle);
            placed[nb] = true;
            chain_dir[nb] = new_chain_dir;

            if (n_angles < 20) {
                angles[n_angles++] = angle;
            }

            queue[tail++] = nb;
            in_queue[nb] = true;
        }
    }

    free(queue);
    free(in_queue);
    return 0;
}

int layout_place_chains(layout_context_t* ctx) {
    return layout_place_chains_component(ctx, NULL);
}
