/* Stereochemical counts distinguish a potentially stereogenic site
 * from a site carrying an explicit SMILES assignment. Use connectivity
 * classes, not the input atom indices, to compare substituents. */
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "cchem/canonicalizer/stereo.h"
#include "cchem/utils/descriptors.h"
#include "../canonicalizer/environment.h"

typedef struct {
    bool tetrahedral, spatial_double;
    int double_bonds;
} site_t;

static bool rigid_nitrogen(const molecule_t* mol, const atom_t* a) {
    if (!a->ring_count || local_hybridization(mol, a) != 3 || conjugated_atom(mol, a)) return false;
    int shared = 0, ring = 0;
    for (int j = 0; j < a->num_neighbors; j++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
        shared += b->num_rings > 1;
        ring += b->in_ring;
        for (int k = 0; k < b->num_rings; k++)
            if (mol->rings[b->ring_ids[k]].size == 3) return true;
    }
    return ring >= 3 && shared >= 2;
}

static int ordinary_h(const molecule_t* mol, const atom_t* a) {
    int h = a->implicit_h_count;
    for (int j = 0; j < a->num_neighbors; j++) {
        const atom_t* x = &mol->atoms[a->neighbors[j]];
        if (x->element == ELEM_H && !x->isotope) h++;
    }
    return h;
}

static bool tetrahedral(const molecule_t* mol, const atom_t* a) {
    int degree = a->num_neighbors + a->implicit_h_count;
    if (degree < 3 || degree > 4 || a->aromatic || ordinary_h(mol, a) > 1) return false;
    if (degree == 4) return true;
    if (a->element == ELEM_P || a->element == ELEM_As) {
        atom_bonds_t b = atom_bonds(mol, a);
        return !b.doub && !b.triple;
    }
    if (ordinary_h(mol, a)) return false;
    if (a->element == ELEM_N) return rigid_nitrogen(mol, a);
    if (a->element != ELEM_S && a->element != ELEM_Se) return false;
    int v = atom_bond_valence(a, mol);
    return v == 4 || (v == 3 && a->charge == 1);
}

static bool alkene(const molecule_t* mol, const bond_t* b) {
    if (b->type != BOND_DOUBLE || b->aromatic) return false;
    for (int j = 0; j < b->num_rings; j++)
        if (mol->rings[b->ring_ids[j]].size < 8) return false;
    const atom_t* a = &mol->atoms[b->atom1];
    const atom_t* x = &mol->atoms[b->atom2];
    int u = a->num_neighbors + a->implicit_h_count;
    int v = x->num_neighbors + x->implicit_h_count;
    return u >= 2 && u <= 3 && v >= 2 && v <= 3 &&
           ordinary_h(mol, a) < 2 && ordinary_h(mol, x) < 2;
}

/* Normalize a marked center against a fixed order of its substituent
 * classes. This only tests equality of configurations, not CIP rank. */
static unsigned tetrahedral_tag(const molecule_t* mol, int i, const uint64_t* labels) {
    const atom_t* a = &mol->atoms[i];
    if (a->chirality == CHIRALITY_NONE) return 0;
    int order[4], n = 0;
    if (a->implicit_h_count) order[n++] = -1;
    for (int j = 0; j < a->num_neighbors; j++) {
        int x = a->neighbors[j], k = n;
        while (k && order[k-1] >= 0 && labels[order[k-1]] > labels[x]) {
            order[k] = order[k-1];
            k--;
        }
        if (k && order[k-1] >= 0 && labels[order[k-1]] == labels[x]) return 0;
        order[k] = x;
        n++;
    }
    chirality_t ch = stereo_calc_chirality(mol, i, order, n);
    if (ch == CHIRALITY_CW || ch == CHIRALITY_TH1) return 1;
    if (ch == CHIRALITY_CCW || ch == CHIRALITY_TH2) return 2;
    return 0;
}

static int reference_neighbor(const molecule_t* mol, int i, int skip, const uint64_t* labels) {
    const atom_t* a = &mol->atoms[i];
    int ref = -1;
    for (int j = 0; j < a->num_neighbors; j++) {
        int x = a->neighbors[j];
        if (x == skip) continue;
        if (ref >= 0 && labels[x] == labels[ref]) return -1;
        if (ref < 0 || labels[x] > labels[ref]) ref = x;
    }
    return ref;
}

static stereo_ez_t alkene_tag(const molecule_t* mol, int k, const uint64_t* labels) {
    const bond_t* b = &mol->bonds[k];
    int left = reference_neighbor(mol, b->atom1, b->atom2, labels);
    int right = reference_neighbor(mol, b->atom2, b->atom1, labels);
    if (left < 0 || right < 0) return STEREO_NONE;
    return b->stereo != STEREO_NONE ? b->stereo : stereo_calc_ez(mol, k, left, right);
}

static bool distinct(const molecule_t* mol, int i, int skip, const uint64_t* labels,
                     const bool* paired) {
    const atom_t* a = &mol->atoms[i];
    for (int j = 0; j < a->num_neighbors; j++) {
        int x = a->neighbors[j];
        if (x == skip) continue;
        for (int k = 0; k < j; k++) {
            int y = a->neighbors[k];
            if (y == skip || labels[x] != labels[y]) continue;
            /* An opposite stereosite or a fusion can distinguish two
             * otherwise symmetric paths through a ring (cis/trans). */
            if (paired && paired[a->neighbor_bonds[j]] && paired[a->neighbor_bonds[k]]) continue;
            return false;
        }
    }
    return true;
}

/* Compare ligands in the all-single-bond representation of S/P oxides.
 * P(=O)[O-] has two equivalent terminal oxygens, unlike P(=O)OH or
 * P(=O)[18O-]. Use the same labels along remote arms of another center.
 * Only the refinement reads this private copy. */
static bool ligand_graph(const molecule_t* mol, molecule_t** copy) {
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element != ELEM_S && a->element != ELEM_P) continue;
        if (!oxo_groups(mol, a).standard_valence) continue;
        for (int j = 0; j < a->num_neighbors; j++) {
            if (mol->bonds[a->neighbor_bonds[j]].type != BOND_DOUBLE) continue;
            if (!*copy) {
                *copy = molecule_clone(mol);
                if (!*copy) return false;
            }
            int o = a->neighbors[j];
            if (molecule_add_bond(*copy, i, o, BOND_SINGLE) < 0) return false;
            (*copy)->atoms[i].charge++;
            (*copy)->atoms[o].charge--;
        }
    }
    return true;
}

/* Allow equal substituent paths only on the cycle that supports
 * relative stereochemistry. A second spiro ring can still be symmetric. */
static void mark_ring_pairs(const molecule_t* mol, const site_t* sites, bool* paired) {
    memset(paired, 0, mol->num_bonds * sizeof(*paired));
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        int n = ring->size;
        bool found = false;
        for (int k = 0; k < n && !found; k++) {
            int i = ring->atoms[k];
            if (!sites[i].tetrahedral && !sites[i].double_bonds) continue;
            for (int parts = 2; parts <= (sites[i].tetrahedral ? 3 : 2); parts++) {
                if (n % parts) continue;
                bool others = true;
                for (int step = n / parts; step < n; step += n / parts) {
                    int j = ring->atoms[(k + step) % n];
                    if (!sites[j].tetrahedral && !sites[j].double_bonds) others = false;
                }
                if (others) found = true;
            }
            if (!sites[i].tetrahedral) continue;
            for (int step = 1; step <= (n + 1) / 2; step++) {
                int b = ring->bonds[(k + step - 1) % n];
                if (mol->bonds[b].num_rings < 2) break;
                int j = ring->atoms[(k + step) % n];
                if (sites[j].tetrahedral) {
                    found = true;
                    break;
                }
            }
        }
        if (found)
            for (int k = 0; k < n; k++) paired[ring->bonds[k]] = true;
    }
}

const stereo_counts_t* stereocenters(const molecule_t* mol) {
    static _Thread_local stereo_counts_t counts;
    static _Thread_local uint64_t generation;
    static _Thread_local const molecule_t* owner;
    uint64_t token = descriptor_cache_generation();
    if (token && generation == token && owner == mol) return &counts;
    int n = mol->num_atoms;
    if (n <= 0) {
        counts = (stereo_counts_t){0};
        generation = token;
        owner = mol;
        return &counts;
    }
    site_t* sites = calloc(n, sizeof(*sites));
    bool* active = calloc(2 * mol->num_bonds + 1, sizeof(*active));
    if (!sites || !active) {
        free(sites);
        free(active);
        return NULL;
    }
    bool* paired = active + mol->num_bonds;
    int candidates = 0;
    for (int i = 0; i < n; i++) {
        sites[i].tetrahedral = tetrahedral(mol, &mol->atoms[i]);
        candidates += sites[i].tetrahedral;
    }
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        if (!alkene(mol, b)) continue;
        active[k] = true;
        sites[b->atom1].double_bonds++;
        sites[b->atom2].double_bonds++;
        candidates++;
    }
    uint64_t* labels = candidates ? calloc((size_t)3 * n, sizeof(*labels)) : NULL;
    molecule_t* copy = NULL;
    if (candidates && (!labels || !ligand_graph(mol, &copy))) goto fail;
    const molecule_t* ligands = copy ? copy : mol;
    if (candidates && environment_classes(ligands, labels) < 0) goto fail;
    counts = (stereo_counts_t){0};
    uint64_t* refined = candidates ? labels + n : NULL;
    uint64_t* tags = candidates ? labels + 2*n : NULL;
    /* A ring substituent can be distinguished by a pair of assigned
     * centers further along its two paths. Preserve their configuration
     * when checking for assigned double bonds. */
    bool marked = false;
    for (int i = 0; i < n; i++) {
        if (!sites[i].tetrahedral) continue;
        tags[i] = tetrahedral_tag(mol, i, labels);
        marked |= tags[i] != 0;
    }
    if (marked && environment_classes_tagged(ligands, refined, tags) < 0) goto fail;
    if (marked) memcpy(labels, refined, n * sizeof(*labels));
    /* Pruning a geminally disubstituted atom can invalidate an
     * apparent partner across a ring. Iterate to a fixed point. */
    bool changed = candidates != 0;
    while (changed) {
        changed = false;
        mark_ring_pairs(mol, sites, paired);
        /* Unassigned sites on symmetric arms may vary independently.
         * Assigned sites with equal configurations stay equivalent. */
        for (int i = 0; i < n; i++) {
            tags[i] = 0;
            if (!sites[i].tetrahedral) continue;
            unsigned tag = tetrahedral_tag(mol, i, labels);
            tags[i] = tag ? tag : (uint64_t)i + 5;
        }
        for (int k = 0; k < mol->num_bonds; k++) {
            if (!active[k]) continue;
            const bond_t* b = &mol->bonds[k];
            stereo_ez_t tag = alkene_tag(mol, k, labels);
            uint64_t id = tag ? 2 + tag : (uint64_t)n + k + 5;
            tags[b->atom1] += id;
            tags[b->atom2] += id;
        }
        if (environment_classes_tagged(ligands, refined, tags) < 0) goto fail;
        for (int i = 0; i < n; i++) {
            if (sites[i].tetrahedral && !distinct(mol, i, -1, refined, paired)) {
                sites[i].tetrahedral = false;
                changed = true;
            }
        }
        for (int k = 0; k < mol->num_bonds; k++) {
            const bond_t* b = &mol->bonds[k];
            int i = b->atom1, j = b->atom2;
            if (!active[k]) continue;
            if (!distinct(mol, i, j, refined, paired) || !distinct(mol, j, i, refined, paired)) {
                active[k] = false;
                sites[i].double_bonds--;
                sites[j].double_bonds--;
                changed = true;
            }
        }
    }
    for (int k = 0; k < mol->num_bonds; k++) {
        const bond_t* b = &mol->bonds[k];
        int i = b->atom1, j = b->atom2;
        if (!active[k]) continue;
        counts.potential++;
        /* Potential sites follow FindPotentialStereo's per-bond convention.
         * Slash marks alone cannot assign a cumulene or a symmetric imine. */
        if (atom_bonds(mol, &mol->atoms[i]).doub > 1 || atom_bonds(mol, &mol->atoms[j]).doub > 1 ||
            !distinct(mol, i, j, labels, NULL) || !distinct(mol, j, i, labels, NULL)) continue;
        bool assigned = alkene_tag(mol, k, labels) != STEREO_NONE;
        counts.ez += assigned;
        /* SPS uses explicitly assigned geometry or a non-ring double
         * bond with a heavy substituent on each end. Terminal =NH
         * and cumulenes receive no such factor. */
        if (assigned || (!b->in_ring && heavy_degree(mol, &mol->atoms[i]) >= 2 &&
                         heavy_degree(mol, &mol->atoms[j]) >= 2))
            sites[i].spatial_double = sites[j].spatial_double = true;
    }
    for (int i = 0; i < n; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        int h = local_hybridization(mol, a);
        int d = heavy_degree(mol, a);
        int stereo = sites[i].tetrahedral || sites[i].spatial_double ? 2 : 1;
        int ring = a->ring_count && !a->aromatic ? 2 : 1;
        counts.spatial_score += (h ? h : 4) * stereo * ring * d * d;
        if (!sites[i].tetrahedral) continue;
        counts.potential++;
        counts.tetrahedral++;
        if (a->chirality != CHIRALITY_NONE) {
            counts.assigned++;
            counts.carbon += a->element == ELEM_C;
            counts.volume += mcgowan_atom_volume(a);
        }
    }
    generation = token;
    owner = mol;
    molecule_free(copy);
    free(active);
    free(labels);
    free(sites);
    return &counts;

fail:
    molecule_free(copy);
    free(active);
    free(labels);
    free(sites);
    return NULL;
}
