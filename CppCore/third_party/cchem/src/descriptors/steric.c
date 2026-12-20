/* Steric descriptors use additive McGowan volumes, Labute atom
 * surfaces, and Ertl polar fragments. These are topological estimates. */
#include <math.h>
#include "cache.h"
#include "chemistry.h"
#include "crippen.h"
#include "properties.h"

/* Convert McGowan cm^3/mol to Å^3 per molecule. Deduct half of
 * 6.56 cm^3/mol per endpoint, for every bond including X-H. */
double mcgowan_atom_volume(const atom_t* a) {
    double increment = get_elem_props(a->element)->mcgowan;
    return (increment - 3.28 * (a->num_neighbors + a->implicit_h_count)) * CUBIC_ANGSTROMS;
}

double mcgowan_volume(const molecule_t* mol) {
    double v = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        v += mcgowan_atom_volume(a);
        v += a->implicit_h_count * (get_elem_props(ELEM_H)->mcgowan - 3.28) * CUBIC_ANGSTROMS;
    }
    return v;
}

static cchem_status_t desc_tpsa(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->d = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_O || atom->element == ELEM_N)
            value->d += ertl_tpsa(mol, atom);
    }
    return CCHEM_OK;
}

enum { NUM_STERIC_DESCRIPTORS = 20 };

int descriptors_compute_steric_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    double total = mcgowan_volume(mol), heavy = 0, ring = 0, arom = 0;
    double halogen = 0, terminal = 0, branch = 0;
    bool marked = false;
    double surface = 0, polar = 0, h_overlap = 0, tpsa = 0;
    int n = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        if (e == ELEM_H) continue;
        n++;
        double volume = mcgowan_atom_volume(a);
        heavy += volume;
        if (a->aromatic) arom += volume;
        if (a->ring_count) ring += volume;
        if (e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I) halogen += volume;
        int degree = heavy_degree(mol, a);
        if (degree == 1) terminal += volume;
        if (degree >= 3) branch += volume;
        marked |= a->chirality != CHIRALITY_NONE;
        double area = labute_atom_area(mol, a, &h_overlap);
        surface += area;
        /* Partition Labute area on the same scale. Ertl TPSA is a
         * separate observable and can exceed Labute's total area. */
        if (e == ELEM_N || e == ELEM_O || e == ELEM_S || e == ELEM_P) polar += area;
        tpsa += ertl_tpsa(mol, a);
    }
    surface += labute_h_area(h_overlap);
    int idx = 0;
    values[idx++].d = total;
    values[idx++].d = heavy;
    values[idx++].d = wc_total(mol).mr;
    values[idx++].d = n ? heavy / n : 0;
    values[idx++].d = cbrt(3 * total / (4 * 3.14159265358979323846));
    values[idx++].d = tpsa;
    values[idx++].d = surface - polar;
    values[idx++].d = surface;
    values[idx++].d = total ? tpsa / total : 0;
    values[idx++].d = surface ? polar / surface : 0;
    values[idx++].d = arom;
    values[idx++].d = heavy - arom;
    values[idx++].d = heavy ? ring / heavy : 0;
    values[idx++].d = heavy ? (heavy - ring) / heavy : 0;
    values[idx++].d = halogen;
    values[idx++].d = hall_kier_alpha(mol);
    values[idx++].d = total ? pow(surface, 1.5) / total : 0;
    values[idx++].d = terminal;
    values[idx++].d = branch;
    const stereo_counts_t* stats = marked ? stereocenters(mol) : NULL;
    if (marked && !stats) return -1;
    values[idx++].d = stats ? stats->volume : 0;
    return idx;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_steric_all, NUM_STERIC_DESCRIPTORS)

#define STERIC_FN(fn, index) \
static cchem_status_t fn(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, index, value); \
}

STERIC_FN(desc_total_vdw_volume, 0)
STERIC_FN(desc_heavy_atom_volume, 1)
STERIC_FN(desc_molar_refractivity_steric, 2)
STERIC_FN(desc_mean_atomic_volume, 3)
STERIC_FN(desc_effective_radius, 4)
STERIC_FN(desc_classical_tpsa, 5)
STERIC_FN(desc_non_polar_surface, 6)
STERIC_FN(desc_total_surface_area, 7)
STERIC_FN(desc_tpsa_density_steric, 8)
STERIC_FN(desc_relative_polar_surface, 9)
STERIC_FN(desc_aromatic_volume, 10)
STERIC_FN(desc_aliphatic_volume, 11)
STERIC_FN(desc_ring_volume_ratio, 12)
STERIC_FN(desc_sidechain_volume_ratio, 13)
STERIC_FN(desc_halogen_bulk, 14)
STERIC_FN(desc_hall_kier_alpha, 15)
STERIC_FN(desc_globularity_proxy, 16)
STERIC_FN(desc_terminal_volume, 17)
STERIC_FN(desc_branching_volume, 18)
STERIC_FN(desc_stereo_volume, 19)

#define REGISTER_STERIC_DESC(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_STERIC; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_steric(void) {
    /* Group A: Additive Volume & Refractivity */
    REGISTER_STERIC_DESC("TotalVdWVolume", "McGowan characteristic volume (A^3)", desc_total_vdw_volume);
    REGISTER_STERIC_DESC("HeavyAtomVolume", "VdW volume of heavy atoms only", desc_heavy_atom_volume);
    REGISTER_STERIC_DESC("MolarRefractivityS", "Wildman-Crippen molar refractivity", desc_molar_refractivity_steric);
    REGISTER_STERIC_DESC("MeanAtomicVolume", "Average volume per heavy atom", desc_mean_atomic_volume);
    REGISTER_STERIC_DESC("EffectiveRadius", "Radius of equivalent sphere", desc_effective_radius);

    /* Group B: Surface Areas (TPSA Family) */
    REGISTER_STERIC_DESC("TPSA", "Ertl polar surface area (N,O)", desc_tpsa);
    REGISTER_STERIC_DESC("ClassicalTPSA", "Ertl polar surface area (N,O,S,P)", desc_classical_tpsa);
    REGISTER_STERIC_DESC("NonPolarSurface", "Labute total less N,O,S,P contributions", desc_non_polar_surface);
    REGISTER_STERIC_DESC("TotalSurfaceArea", "Labute approximate surface area (A^2)", desc_total_surface_area);
    REGISTER_STERIC_DESC("TPSADensityS", "N,O,S,P TPSA / McGowan volume", desc_tpsa_density_steric);
    REGISTER_STERIC_DESC("RelativePolarSurface", "N,O,S,P Labute area / total Labute area", desc_relative_polar_surface);

    /* Group C: Volume Partitioning */
    REGISTER_STERIC_DESC("AromaticVolume", "Volume of aromatic atoms", desc_aromatic_volume);
    REGISTER_STERIC_DESC("AliphaticVolume", "Volume of aliphatic atoms", desc_aliphatic_volume);
    REGISTER_STERIC_DESC("RingVolumeRatio", "Ring volume / heavy atom volume", desc_ring_volume_ratio);
    REGISTER_STERIC_DESC("SideChainVolumeRatio", "Non-ring volume / heavy atom volume", desc_sidechain_volume_ratio);
    REGISTER_STERIC_DESC("HalogenBulk", "Volume of halogen atoms", desc_halogen_bulk);

    /* Group D: Shape & Compactness Topology */
    REGISTER_STERIC_DESC("HallKierAlpha", "Hall-Kier alpha correction", desc_hall_kier_alpha);
    REGISTER_STERIC_DESC("GlobularityProxy", "Surface^1.5 / Volume (shape index)", desc_globularity_proxy);
    REGISTER_STERIC_DESC("TerminalVolume", "Volume of terminal atoms", desc_terminal_volume);
    REGISTER_STERIC_DESC("BranchingVolume", "Volume of branch point atoms", desc_branching_volume);
    REGISTER_STERIC_DESC("StereoVolume", "Volume of chiral centers", desc_stereo_volume);
}
