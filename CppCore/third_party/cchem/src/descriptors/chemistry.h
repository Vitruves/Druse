#ifndef CCHEM_DESCRIPTOR_CHEMISTRY_H
#define CCHEM_DESCRIPTOR_CHEMISTRY_H

#include "cchem/utils/descriptors.h"

/* Hydrogen-suppressed local environment. Bracket H counts are already
 * included in implicit_h_count. Separate [H] neighbors count exactly once. */
typedef struct {
    int h, single, doub, triple, aromatic;
} atom_bonds_t;

static inline atom_bonds_t atom_bonds(const molecule_t* mol, const atom_t* atom) {
    atom_bonds_t b = {.h = atom->implicit_h_count};
    for (int j = 0; j < atom->num_neighbors; j++) {
        const bond_t* bond = &mol->bonds[atom->neighbor_bonds[j]];
        if (mol->atoms[atom->neighbors[j]].element == ELEM_H) b.h++;
        else if (bond->aromatic || bond->type == BOND_AROMATIC) b.aromatic++;
        else if (bond->type == BOND_DOUBLE) b.doub++;
        else if (bond->type == BOND_TRIPLE) b.triple++;
        else b.single++;
    }
    return b;
}

static inline int heavy_degree(const molecule_t* mol, const atom_t* atom) {
    (void)mol;
    return atom_get_heavy_degree(atom);
}

static inline int attached_h(const molecule_t* mol, const atom_t* atom) {
    return atom->implicit_h_count + atom->num_neighbors - heavy_degree(mol, atom);
}

/* One neutral O-H with exactly one heavy substituent. Water,
 * hydroxide and protonated ethers do not carry a hydroxyl group. */
static inline bool hydroxyl_site(const molecule_t* mol, const atom_t* atom) {
    return atom->element == ELEM_O && !atom->charge && !atom->aromatic &&
           atom->num_neighbors + atom->implicit_h_count == 2 && heavy_degree(mol, atom) == 1;
}

static inline bool thiol_site(const molecule_t* mol, const atom_t* atom) {
    return atom->element == ELEM_S && !atom->charge && !atom->aromatic &&
           attached_h(mol, atom) == 1 && heavy_degree(mol, atom) == 1 &&
           atom_bonds(mol, atom).single == 1;
}

int hydroxyl_neighbors(const molecule_t* mol, const atom_t* atom);

/* Oxo groups on S or P. A terminal oxide balancing the center's charge
 * represents a double bond when identifying functional groups. */
typedef struct {
    int count;
    bool standard_valence;
    const atom_t* separated[2];
} oxo_groups_t;

oxo_groups_t oxo_groups(const molecule_t* mol, const atom_t* center);

static inline bool is_sulfonyl_sulfur(const molecule_t* mol, int idx) {
    const atom_t* s = &mol->atoms[idx];
    return s->element == ELEM_S && !s->aromatic && oxo_groups(mol, s).count >= 2;
}

typedef struct {
    int systems, fused_pairs, fused_atoms, fused_bonds, spiro, bridgeheads;
} ring_junctions_t;

ring_junctions_t ring_junctions(const molecule_t* mol);

typedef struct {
    int acceptors, aromatic, alerts;
} qed_counts_t;

qed_counts_t qed_counts(const molecule_t* mol);

typedef struct {
    int benzene, pyridine, pyrimidine, pyrrole, furan, thiophene, imidazole;
    int oxazole, thiazole, triazole, tetrazole;
} aromatic_motifs_t;

aromatic_motifs_t aromatic_motifs(const molecule_t* mol);

typedef struct {
    int potential, tetrahedral, assigned, carbon, ez;
    double volume, spatial_score;
} stereo_counts_t;

const stereo_counts_t* stereocenters(const molecule_t* mol);

static inline int element_period(element_t z) {
    return z <= 2 ? 1 : z <= 10 ? 2 : z <= 18 ? 3 : z <= 36 ? 4 :
           z <= 54 ? 5 : z <= 86 ? 6 : 7;
}

int outer_electrons(element_t e);
int atom_radical_electrons(const molecule_t* mol, const atom_t* atom);
double bond_radius(element_t e);
int local_hybridization(const molecule_t* mol, const atom_t* atom);
double hall_kier_alpha(const molecule_t* mol);
cchem_status_t kier_flexibility(const molecule_t* mol, descriptor_value_t* value);
double valence_delta(const molecule_t* mol, const atom_t* atom);

bool conjugated_atom(const molecule_t* mol, const atom_t* atom);
bool conjugated_bond(const molecule_t* mol, const bond_t* bond);
int acyl_neighbors(const molecule_t* mol, const atom_t* atom);
int graph_pi_bonds(const molecule_t* mol);
int graph_unsaturation(const molecule_t* mol);
bool has_double_bond_to(const molecule_t* mol, const atom_t* atom, element_t elem);
bool acidic_oxygen_site(const molecule_t* mol, const atom_t* atom);
bool has_acidic_oxygen(const molecule_t* mol, const atom_t* center);
int pharmacophore_polarity(const molecule_t* mol, const atom_t* atom);
bool ionizable_site(const molecule_t* mol, const atom_t* atom);
bool nitro_nitrogen(const molecule_t* mol, const atom_t* atom);
bool basic_nitrogen_site(const molecule_t* mol, const atom_t* atom);
bool alkyl_or_amidine_nitrogen(const molecule_t* mol, const atom_t* atom);
bool cationic_nitrogen_site(const molecule_t* mol, const atom_t* atom);
int amine_degree(const molecule_t* mol, const atom_t* atom);
bool hbond_donor(const molecule_t* mol, const atom_t* atom);
bool hbond_acceptor(const molecule_t* mol, const atom_t* atom);
bool strict_rotor(const molecule_t* mol, const bond_t* bond);
double labute_atom_area(const molecule_t* mol, const atom_t* atom, double* h_overlap);
double labute_h_area(double h_overlap);
#define CUBIC_ANGSTROMS (1e24 / 6.02214076e23)
double mcgowan_volume(const molecule_t* mol);
double mcgowan_atom_volume(const atom_t* atom);
double ertl_tpsa(const molecule_t* mol, const atom_t* atom);

#endif
