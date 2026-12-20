/**
 * @file molecule.c
 * @brief Molecular graph data structure implementation
 */

#include "cchem/compat.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include "cchem/canonicalizer/molecule.h"
#include "environment.h"

#define INITIAL_ATOM_CAPACITY 64
#define INITIAL_BOND_CAPACITY 64
#define INITIAL_RING_CAPACITY 16

_Static_assert(MAX_NEIGHBORS <= 16, "Hydrogen neighbor mask is too small");

molecule_t* molecule_create(void) {
    return molecule_create_with_capacity(INITIAL_ATOM_CAPACITY, INITIAL_BOND_CAPACITY);
}

molecule_t* molecule_create_with_capacity(int atom_capacity, int bond_capacity) {
    molecule_t* mol = (molecule_t*)calloc(1, sizeof(molecule_t));
    if (!mol) return NULL;

    mol->atoms_capacity = atom_capacity > 0 ? atom_capacity : INITIAL_ATOM_CAPACITY;
    mol->bonds_capacity = bond_capacity > 0 ? bond_capacity : INITIAL_BOND_CAPACITY;
    mol->rings_capacity = INITIAL_RING_CAPACITY;

    mol->atoms = (atom_t*)calloc(mol->atoms_capacity, sizeof(atom_t));
    mol->bonds = (bond_t*)calloc(mol->bonds_capacity, sizeof(bond_t));
    mol->rings = (ring_t*)calloc(mol->rings_capacity, sizeof(ring_t));

    if (!mol->atoms || !mol->bonds || !mol->rings) {
        molecule_free(mol);
        return NULL;
    }

    mol->num_atoms = 0;
    mol->num_bonds = 0;
    mol->num_rings = 0;
    mol->num_fragments = 0;
    mol->fragment_ids = NULL;
    mol->canon_order = NULL;
    mol->is_canonical = false;
    mol->rings_computed = false;
    mol->original_smiles = NULL;
    mol->total_charge = 0;
    mol->molecular_weight = 0.0;
    mol->error_msg[0] = '\0';

    return mol;
}

void molecule_free(molecule_t* mol) {
    if (!mol) return;

    if (mol->atoms) free(mol->atoms);
    if (mol->bonds) free(mol->bonds);
    if (mol->rings) free(mol->rings);
    if (mol->fragment_ids) free(mol->fragment_ids);
    if (mol->canon_order) free(mol->canon_order);
    if (mol->original_smiles) free(mol->original_smiles);

    free(mol);
}

void molecule_reset(molecule_t* mol) {
    if (!mol) return;

    /* Clear atom data */
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_reset(&mol->atoms[i]);
    }

    /* Clear bond data */
    for (int i = 0; i < mol->num_bonds; i++) {
        bond_reset(&mol->bonds[i]);
    }

    mol->num_atoms = 0;
    mol->num_bonds = 0;
    mol->num_rings = 0;
    mol->rings_computed = false;

    if (mol->fragment_ids) {
        free(mol->fragment_ids);
        mol->fragment_ids = NULL;
    }
    mol->num_fragments = 0;

    if (mol->canon_order) {
        free(mol->canon_order);
        mol->canon_order = NULL;
    }
    mol->is_canonical = false;

    if (mol->original_smiles) {
        free(mol->original_smiles);
        mol->original_smiles = NULL;
    }

    mol->total_charge = 0;
    mol->molecular_weight = 0.0;
    mol->error_msg[0] = '\0';
}

static int molecule_ensure_atom_capacity(molecule_t* mol, int needed) {
    if (mol->atoms_capacity >= needed) return 0;

    int new_capacity = mol->atoms_capacity * 2;
    while (new_capacity < needed) new_capacity *= 2;

    atom_t* new_atoms = (atom_t*)realloc(mol->atoms, new_capacity * sizeof(atom_t));
    if (!new_atoms) return -1;

    mol->atoms = new_atoms;
    mol->atoms_capacity = new_capacity;
    return 0;
}

static int molecule_ensure_bond_capacity(molecule_t* mol, int needed) {
    if (mol->bonds_capacity >= needed) return 0;

    int new_capacity = mol->bonds_capacity * 2;
    while (new_capacity < needed) new_capacity *= 2;

    bond_t* new_bonds = (bond_t*)realloc(mol->bonds, new_capacity * sizeof(bond_t));
    if (!new_bonds) return -1;

    mol->bonds = new_bonds;
    mol->bonds_capacity = new_capacity;
    return 0;
}

static void invalidate_connectivity(molecule_t* mol) {
    if (mol->canon_order) {
        free(mol->canon_order);
        mol->canon_order = NULL;
    }
    if (mol->fragment_ids) {
        free(mol->fragment_ids);
        mol->fragment_ids = NULL;
    }
    mol->num_fragments = 0;
    mol->rings_computed = false;
    mol->is_canonical = false;
}

int molecule_add_atom(molecule_t* mol, element_t element) {
    if (!mol || mol->num_atoms >= MAX_ATOMS) return -1;

    if (molecule_ensure_atom_capacity(mol, mol->num_atoms + 1) < 0) {
        snprintf(mol->error_msg, sizeof(mol->error_msg), "Failed to allocate memory for atom");
        return -1;
    }

    int idx = mol->num_atoms;
    atom_init(&mol->atoms[idx], element);
    mol->atoms[idx].index = idx;
    mol->atoms[idx].input_order = idx;
    mol->num_atoms++;
    invalidate_connectivity(mol);
    return idx;
}

int molecule_add_atom_full(molecule_t* mol, const atom_t* atom) {
    if (!mol || !atom || mol->num_atoms >= MAX_ATOMS) return -1;

    /* A caller may use an existing atom as the template. Save it before
     * growing the array invalidates the pointer. */
    atom_t saved;
    if (mol->num_atoms == mol->atoms_capacity) {
        saved = *atom;
        atom = &saved;
    }
    if (molecule_ensure_atom_capacity(mol, mol->num_atoms + 1) < 0) {
        snprintf(mol->error_msg, sizeof(mol->error_msg), "Failed to allocate memory for atom");
        return -1;
    }

    int idx = mol->num_atoms;
    atom_copy(&mol->atoms[idx], atom);
    atom_t* added = &mol->atoms[idx];
    if (added->num_neighbors) {
        /* Edges belong to the graph, never to the template. */
        added->num_neighbors = added->num_stereo_neighbors = 0;
        added->total_bond_order = added->ring_count = 0;
        added->stereo_has_previous = false;
    }
    added->hydrogen_neighbors = 0;
    mol->atoms[idx].index = idx;
    if (mol->atoms[idx].input_order < 0) {
        mol->atoms[idx].input_order = idx;
    }
    mol->num_atoms++;
    invalidate_connectivity(mol);
    return idx;
}

int molecule_add_bond(molecule_t* mol, int atom1, int atom2, bond_type_t type) {
    if (!mol || bond_base_type(type) == BOND_NONE) return -1;
    if (atom1 < 0 || atom1 >= mol->num_atoms) return -1;
    if (atom2 < 0 || atom2 >= mol->num_atoms) return -1;
    if (atom1 == atom2) return -1;  /* No self-bonds */

    /* Check for existing bond */
    int existing = molecule_get_bond_index(mol, atom1, atom2);
    if (existing >= 0) {
        /* Update bond type if already exists */
        bond_t* bond = &mol->bonds[existing];
        if (bond->type == type) return existing;
        int previous = bond_get_int_order(bond);
        bond->type = type;
        bond->aromatic = (type == BOND_AROMATIC || type == BOND_RING_AROMATIC);
        int delta = bond_get_int_order(bond) - previous;
        mol->atoms[atom1].total_bond_order += delta;
        mol->atoms[atom2].total_bond_order += delta;
        mol->is_canonical = false;
        mol->rings_computed = false;
        /* If bond is aromatic, mark both atoms as aromatic */
        if (type == BOND_AROMATIC || type == BOND_RING_AROMATIC) {
            mol->atoms[atom1].aromatic = true;
            mol->atoms[atom2].aromatic = true;
        }
        return existing;
    }

    if (mol->num_bonds >= MAX_BONDS ||
        mol->atoms[atom1].num_neighbors >= MAX_NEIGHBORS ||
        mol->atoms[atom2].num_neighbors >= MAX_NEIGHBORS) return -1;
    if (molecule_ensure_bond_capacity(mol, mol->num_bonds + 1) < 0) {
        snprintf(mol->error_msg, sizeof(mol->error_msg), "Failed to allocate memory for bond");
        return -1;
    }

    int idx = mol->num_bonds;
    bond_init(&mol->bonds[idx], atom1, atom2, type);
    mol->bonds[idx].index = idx;
    mol->num_bonds++;

    /* If bond is aromatic, mark both atoms as aromatic.
     * This handles explicit aromatic bond notation like C1:C:C:C:C:C:1 */
    if (type == BOND_AROMATIC || type == BOND_RING_AROMATIC) {
        mol->atoms[atom1].aromatic = true;
        mol->atoms[atom2].aromatic = true;
    }

    /* Update atom connectivity */
    if (mol->atoms[atom2].element == ELEM_H)
        mol->atoms[atom1].hydrogen_neighbors |= 1u << mol->atoms[atom1].num_neighbors;
    if (mol->atoms[atom1].element == ELEM_H)
        mol->atoms[atom2].hydrogen_neighbors |= 1u << mol->atoms[atom2].num_neighbors;
    atom_add_neighbor(&mol->atoms[atom1], atom2, idx);
    atom_add_neighbor(&mol->atoms[atom2], atom1, idx);

    /* Update bond order sum */
    int order = bond_get_int_order(&mol->bonds[idx]);
    mol->atoms[atom1].total_bond_order += order;
    mol->atoms[atom2].total_bond_order += order;

    invalidate_connectivity(mol);
    return idx;
}

atom_t* molecule_get_atom(molecule_t* mol, int idx) {
    if (!mol || idx < 0 || idx >= mol->num_atoms) return NULL;
    return &mol->atoms[idx];
}

const atom_t* molecule_get_atom_const(const molecule_t* mol, int idx) {
    if (!mol || idx < 0 || idx >= mol->num_atoms) return NULL;
    return &mol->atoms[idx];
}

bond_t* molecule_get_bond(molecule_t* mol, int idx) {
    if (!mol || idx < 0 || idx >= mol->num_bonds) return NULL;
    return &mol->bonds[idx];
}

const bond_t* molecule_get_bond_const(const molecule_t* mol, int idx) {
    if (!mol || idx < 0 || idx >= mol->num_bonds) return NULL;
    return &mol->bonds[idx];
}

bond_t* molecule_get_bond_between(molecule_t* mol, int atom1, int atom2) {
    int idx = molecule_get_bond_index(mol, atom1, atom2);
    if (idx < 0) return NULL;
    return &mol->bonds[idx];
}

const bond_t* molecule_get_bond_between_const(const molecule_t* mol, int atom1, int atom2) {
    int idx = molecule_get_bond_index(mol, atom1, atom2);
    if (idx < 0) return NULL;
    return &mol->bonds[idx];
}

int molecule_get_bond_index(const molecule_t* mol, int atom1, int atom2) {
    if (!mol) return -1;

    /* Check atom1's neighbors */
    const atom_t* a1 = molecule_get_atom_const(mol, atom1);
    if (!a1) return -1;

    for (int i = 0; i < a1->num_neighbors; i++) {
        if (a1->neighbors[i] == atom2) {
            return a1->neighbor_bonds[i];
        }
    }

    return -1;
}

void molecule_calc_implicit_h(molecule_t* mol) {
    if (!mol) return;

    mol->total_charge = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_t* a = &mol->atoms[i];
        /* The public atom array is mutable. Refresh explicit neighbors
         * too, in case a caller changed an element or a bond order. */
        a->hydrogen_neighbors = 0;
        a->total_bond_order = 0;
        for (int j = 0; j < a->num_neighbors; j++) {
            int neighbor = a->neighbors[j], bond = a->neighbor_bonds[j];
            if (neighbor >= 0 && neighbor < mol->num_atoms && mol->atoms[neighbor].element == ELEM_H)
                a->hydrogen_neighbors |= 1u << j;
            if (bond >= 0 && bond < mol->num_bonds)
                a->total_bond_order += bond_get_int_order(&mol->bonds[bond]);
        }
        a->implicit_h_count = atom_calc_implicit_h(a, mol);
        mol->total_charge += a->charge;
    }
    mol->molecular_weight = molecule_calc_weight(mol);
}

int molecule_scaffold_degrees(const molecule_t* mol, int* degree, int* queue) {
    int tail = 0, core = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        degree[i] = 0;
        if (atom->element == ELEM_H) continue;
        degree[i] = atom_get_heavy_degree(atom);
        core++;
        if (degree[i] < 2) queue[tail++] = i;
    }
    for (int head = 0; head < tail; head++) {
        int i = queue[head];
        degree[i] = 0;
        const atom_t* atom = &mol->atoms[i];
        for (int k = 0; k < atom->num_neighbors; k++) {
            int j = atom->neighbors[k];
            if (degree[j] > 1 && --degree[j] == 1) queue[tail++] = j;
        }
    }
    /* Retain exocyclic =X groups. Dropping a carbonyl can leave an
     * aromatic system such as caffeine without a valid Kekule form. */
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* b = &mol->bonds[i];
        if (b->type != BOND_DOUBLE) continue;
        int a = b->atom1, z = b->atom2;
        if (degree[a] >= 2 && !degree[z]) degree[z] = 1;
        if (degree[z] >= 2 && !degree[a]) degree[a] = 1;
    }
    return core - tail;
}

/* Thread-local scratch for fragment finding BFS */
#define FRAG_FINDER_MAX_ATOMS 1024
static __thread int tl_frag_queue[FRAG_FINDER_MAX_ATOMS];

/* One traversal for persistent labels and for queries on an edited
 * graph that has not gone through ring perception again yet. */
static int label_fragments(const molecule_t* mol, int* labels) {
    int* queue = mol->num_atoms <= FRAG_FINDER_MAX_ATOMS ? tl_frag_queue :
                 malloc(mol->num_atoms * sizeof(*queue));
    if (!queue) return -1;

    for (int i = 0; i < mol->num_atoms; i++) labels[i] = -1;
    int count = 0;
    for (int start = 0; start < mol->num_atoms; start++) {
        if (labels[start] >= 0) continue;
        int front = 0, back = 0;
        queue[back++] = start;
        labels[start] = count;
        while (front < back) {
            const atom_t* atom = &mol->atoms[queue[front++]];
            for (int j = 0; j < atom->num_neighbors; j++) {
                int neighbor = atom->neighbors[j];
                if (labels[neighbor] < 0) {
                    labels[neighbor] = count;
                    queue[back++] = neighbor;
                }
            }
        }
        count++;
    }

    if (queue != tl_frag_queue) free(queue);
    return count;
}

cchem_status_t molecule_find_fragments(molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;
    if (!mol->fragment_ids) {
        mol->fragment_ids = malloc(mol->atoms_capacity * sizeof(*mol->fragment_ids));
        if (!mol->fragment_ids) return CCHEM_ERROR_MEMORY;
    }
    int count = label_fragments(mol, mol->fragment_ids);
    if (count < 0) {
        free(mol->fragment_ids);
        mol->fragment_ids = NULL;
        mol->num_fragments = 0;
        return CCHEM_ERROR_MEMORY;
    }
    mol->num_fragments = count;
    return CCHEM_OK;
}

int molecule_num_fragments(const molecule_t* mol) {
    if (!mol || !mol->num_atoms) return 0;
    if (mol->fragment_ids) return mol->num_fragments;
    int* labels = malloc(mol->num_atoms * sizeof(*labels));
    if (!labels) return -1;
    int count = label_fragments(mol, labels);
    free(labels);
    return count;
}

static double molecular_mass(const molecule_t* mol, bool exact, bool heavy_only) {
    if (!mol) return 0;
    /* Atomic weights and nuclide masses have at most nine decimal
     * places. Sum at that resolution so the atom order and the H
     * spelling cannot change the result, even at MAX_ATOMS. */
    int64_t nanodaltons = 0;
    int64_t hydrogen_count = 0, charge = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (heavy_only && !element_is_heavy(atom->element)) continue;
        nanodaltons += llround(atom_mass(atom, exact) * 1e9);
        hydrogen_count += atom->implicit_h_count;
        charge += atom->charge;
    }
    if (!heavy_only && hydrogen_count) {
        double h = atom_mass(&(atom_t){.element = ELEM_H}, exact);
        nanodaltons += hydrogen_count * llround(h * 1e9);
    }
    /* Apply the electron mass once, at its full precision. */
    return nanodaltons / 1e9 - (exact ? charge * 0.000548579909 : 0);
}

double molecule_calc_weight(const molecule_t* mol) {
    return molecular_mass(mol, false, false);
}

double molecule_calc_heavy_weight(const molecule_t* mol) {
    return molecular_mass(mol, false, true);
}

double molecule_exact_mass(const molecule_t* mol) {
    return molecular_mass(mol, true, false);
}

int molecule_calc_charge(const molecule_t* mol) {
    if (!mol) return 0;

    int charge = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        charge += mol->atoms[i].charge;
    }
    return charge;
}

/* Enforce upper bounds for common second-period organic atoms. Lower
 * valences are possible for radicals and bracketed atoms. Do not infer
 * transition metal coordination or reject expanded octets on S and P. */
static bool valence_allowed(const molecule_t* mol, const atom_t* a) {
    int limit;
    switch (a->element) {
        case ELEM_H: limit = 1; break;
        case ELEM_B: case ELEM_C: case ELEM_N: case ELEM_O: case ELEM_F:
            limit = element_default_valence(a->element, a->charge);
            break;
        default: return true;
    }
    int occupied = atom_bond_valence(a, mol);
    return occupied >= 0 && occupied + a->implicit_h_count <= limit;
}

cchem_status_t molecule_validate(const molecule_t* mol) {
    if (!mol) return CCHEM_ERROR_INVALID_INPUT;

    /* Check atom indices */
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].index != i) {
            return CCHEM_ERROR_INVALID_INPUT;
        }

        if (!valence_allowed(mol, &mol->atoms[i])) return CCHEM_ERROR_INVALID_SMILES;

        /* Check neighbor validity */
        for (int j = 0; j < mol->atoms[i].num_neighbors; j++) {
            int neighbor = mol->atoms[i].neighbors[j];
            if (neighbor < 0 || neighbor >= mol->num_atoms) {
                return CCHEM_ERROR_INVALID_INPUT;
            }
        }
    }

    /* Check bond validity */
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (bond_base_type(bond->type) == BOND_NONE) return CCHEM_ERROR_INVALID_INPUT;
        if (bond->atom1 < 0 || bond->atom1 >= mol->num_atoms) {
            return CCHEM_ERROR_INVALID_INPUT;
        }
        if (bond->atom2 < 0 || bond->atom2 >= mol->num_atoms) {
            return CCHEM_ERROR_INVALID_INPUT;
        }
    }

    return CCHEM_OK;
}

bool molecule_is_connected(const molecule_t* mol) {
    return mol && (!mol->num_atoms || molecule_num_fragments(mol) == 1);
}

int molecule_num_heavy_atoms(const molecule_t* mol) {
    if (!mol) return 0;

    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (element_is_heavy(mol->atoms[i].element)) {
            count++;
        }
    }
    return count;
}

molecule_t* molecule_clone(const molecule_t* mol) {
    if (!mol) return NULL;

    molecule_t* clone = molecule_create_with_capacity(mol->num_atoms, mol->num_bonds);
    if (!clone) return NULL;

    /* Copy atoms */
    for (int i = 0; i < mol->num_atoms; i++) {
        atom_copy(&clone->atoms[i], &mol->atoms[i]);
    }
    clone->num_atoms = mol->num_atoms;

    /* Copy bonds */
    for (int i = 0; i < mol->num_bonds; i++) {
        bond_copy(&clone->bonds[i], &mol->bonds[i]);
    }
    clone->num_bonds = mol->num_bonds;

    /* Copy rings if computed */
    if (mol->rings_computed && mol->num_rings > 0) {
        if (mol->num_rings > clone->rings_capacity) {
            ring_t* new_rings = (ring_t*)realloc(clone->rings, mol->num_rings * sizeof(ring_t));
            if (!new_rings) {
                molecule_free(clone);
                return NULL;
            }
            clone->rings = new_rings;
            clone->rings_capacity = mol->num_rings;
        }
        memcpy(clone->rings, mol->rings, mol->num_rings * sizeof(ring_t));
        clone->num_rings = mol->num_rings;
        clone->rings_computed = true;
    }

    /* Copy fragment info */
    if (mol->fragment_ids) {
        clone->fragment_ids = (int*)calloc(mol->num_atoms, sizeof(int));
        if (clone->fragment_ids) {
            memcpy(clone->fragment_ids, mol->fragment_ids, mol->num_atoms * sizeof(int));
        }
        clone->num_fragments = mol->num_fragments;
    }

    /* Copy canonical order */
    if (mol->canon_order) {
        clone->canon_order = (int*)calloc(mol->num_atoms, sizeof(int));
        if (clone->canon_order) {
            memcpy(clone->canon_order, mol->canon_order, mol->num_atoms * sizeof(int));
        }
        clone->is_canonical = mol->is_canonical;
    }

    /* Copy original SMILES */
    if (mol->original_smiles) {
        clone->original_smiles = strdup(mol->original_smiles);
    }

    clone->total_charge = mol->total_charge;
    clone->molecular_weight = mol->molecular_weight;

    return clone;
}

const char* molecule_get_error(const molecule_t* mol) {
    if (!mol) return "NULL molecule";
    return mol->error_msg;
}
