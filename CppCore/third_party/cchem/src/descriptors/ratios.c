/* Ratio descriptors. Bond and connectivity statistics use the
 * hydrogen-suppressed graph. Whole-molecule mass and elemental sums
 * count each H once, whichever way it was written in the SMILES. */
#include <math.h>
#include <string.h>
#include "cache.h"
#include "chemistry.h"
#include "properties.h"
#include "../canonicalizer/environment.h"

static double fraction(double x, double n) {
    return n ? x / n : 0;
}

enum { NUM_RATIOS_DESCRIPTORS = 60 };

int descriptors_compute_ratios_all(const molecule_t* mol, descriptor_value_t* values) {
    if (!mol || !values) return -1;
    int count[ELEM_Og + 1] = {0};
    int n = 0, sp = 0, sp2 = 0, sp3 = 0, aromatic = 0, conjugated = 0;
    int ring = 0, ring_hetero = 0, terminal = 0, branch = 0, degree2 = 0;
    bool marked = false;
    int donors = 0, acceptors = 0, positive = 0, negative = 0;
    int buried_polar = 0, buried_lipo = 0, lone_pairs = 0, pi = 0;
    double halogen_mass = 0, hydrogen_mass = 0, polar_mass = 0, tpsa = 0;
    double sum = 0, squares = 0, min_en = INFINITY, max_en = -INFINITY, ip = 0, valence = 0;
    double mass = molecule_calc_weight(mol), volume = mcgowan_volume(mol);
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        if (e > ELEM_UNKNOWN && e <= ELEM_Og) count[e]++;
        count[ELEM_H] += a->implicit_h_count;
        valence -= a->charge;
        hydrogen_mass += a->implicit_h_count * element_atomic_mass(ELEM_H);
        if (!element_is_heavy(e)) {
            if (e == ELEM_H) hydrogen_mass += atom_mass(a, false);
            continue;
        }
        n++;
        int degree = heavy_degree(mol, a);
        bool hal = e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I;
        bool polar = e == ELEM_N || e == ELEM_O || e == ELEM_S;
        if (hal) halogen_mass += atom_mass(a, false);
        if (polar) polar_mass += atom_mass(a, false);
        terminal += degree == 1;
        degree2 += degree == 2;
        branch += degree >= 3;
        buried_polar += degree >= 3 && (polar || e == ELEM_P);
        buried_lipo += degree >= 3 && (e == ELEM_C || hal);
        marked |= e == ELEM_C && a->chirality != CHIRALITY_NONE;
        int hybrid = local_hybridization(mol, a);
        sp += hybrid == 1;
        sp2 += hybrid == 2;
        sp3 += hybrid == 3;
        aromatic += a->aromatic;
        if (a->aromatic) pi += a->pi_electrons;
        conjugated += conjugated_atom(mol, a);
        ring += a->ring_count > 0;
        ring_hetero += a->ring_count > 0 && e != ELEM_C;
        positive += a->charge > 0;
        negative += a->charge < 0;
        donors += hbond_donor(mol, a);
        acceptors += hbond_acceptor(mol, a);
        tpsa += ertl_tpsa(mol, a);
        int free_e = outer_electrons(e) - a->charge - atom_bond_valence(a, mol) - a->implicit_h_count;
        if (free_e > 0) lone_pairs += free_e / 2;
    }
    for (int e = 0; e <= ELEM_Og; e++) {
        if (!count[e]) continue;
        const elem_props_t* p = get_elem_props((element_t)e);
        sum += count[e] * p->en;
        squares += count[e] * p->en * p->en;
        ip += count[e] * p->ie;
        valence += count[e] * p->val;
        min_en = fmin(min_en, p->en);
        max_en = fmax(max_en, p->en);
    }
    int bonds = 0, single = 0, doub = 0, triple = 0, arom_bonds = 0, ring_bonds = 0, rotors = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* b = &mol->bonds[i];
        bond_type_t type = heavy_bond_type(mol, b);
        if (type == BOND_NONE) continue;
        bonds++;
        single += type == BOND_SINGLE;
        doub += type == BOND_DOUBLE;
        triple += type == BOND_TRIPLE;
        arom_bonds += type == BOND_AROMATIC;
        ring_bonds += b->in_ring;
        rotors += strict_rotor(mol, b);
    }
    int arom_rings = 0, saturated = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        arom_rings += r->aromatic;
        bool all_single = true;
        for (int k = 0; k < r->size; k++)
            if (bond_get_order(&mol->bonds[r->bonds[k]]) != 1) all_single = false;
        saturated += all_single;
    }
    int carbon = count[ELEM_C], h = count[ELEM_H], no = count[ELEM_N] + count[ELEM_O];
    int hal = count[ELEM_F] + count[ELEM_Cl] + count[ELEM_Br] + count[ELEM_I];
    int hydrophilic = no + count[ELEM_S] + count[ELEM_P];
    int charged = positive + negative, total = n + h;
    double mean = fraction(sum, total), variance = fraction(squares, total) - mean * mean;
    double range = !total ? 0.0 : isfinite(sum) ? max_en - min_en : NAN;
    int fragments = molecule_num_fragments(mol);
    if (fragments < 0) return -1;
    double complexity = fraction(mol->num_bonds - mol->num_atoms + fragments, n);
    double unsaturation = fraction(2 * doub + 3 * triple, bonds);
    const stereo_counts_t* stats = marked ? stereocenters(mol) : NULL;
    if (marked && !stats) return -1;
    double v[] = {
        fraction(carbon, n), fraction(n - carbon, n), fraction(h, carbon), fraction(hal, total), fraction(no, n),
        fraction(sp3, n), fraction(sp2, n), fraction(sp, n), fraction(aromatic, n), fraction(ring, n),
        mean, range, variance < 0 ? 0 : variance, fraction(range, mean), fraction(sum, mass),
        fraction(doub, bonds), fraction(triple, bonds), fraction(rotors, bonds), fraction(ring_bonds, bonds),
        unsaturation, fraction(charged, n), fraction(positive - negative, charged), fraction(ip, total),
        fraction(valence, n), fraction(donors, n), fraction(acceptors, n), fraction(donors, acceptors),
        fraction(terminal, n), fraction(branch, n), complexity,
        fraction(count[ELEM_N], no), fraction(count[ELEM_S], n - carbon),
        fraction(count[ELEM_F], hal), fraction(count[ELEM_Cl], hal), fraction(carbon + hal, hydrophilic),
        fraction(arom_bonds, bonds), fraction(bonds - ring_bonds, bonds), fraction(single, bonds),
        fraction(rotors, n), fraction(pi + 2 * doub + 4 * triple, n),
        fraction(halogen_mass, mass), fraction(hydrogen_mass, mass), fraction(polar_mass, mass),
        fraction(n, mass), fraction(volume, mass), fraction(degree2, n), fraction(branch, n),
        fraction(terminal, ring + 1), complexity, fraction(stats ? stats->carbon : 0, carbon),
        fraction(ring_junctions(mol).fused_atoms, ring), fraction(ring_hetero, ring),
        fraction(arom_rings, mol->num_rings), fraction(saturated, mol->num_rings),
        fraction(conjugated, n), fraction(lone_pairs, n), fraction(buried_polar, hydrophilic),
        fraction(buried_lipo, carbon + hal), fraction(tpsa, volume), fraction(100 * unsaturation, mass)
    };
    _Static_assert(sizeof(v) / sizeof(*v) == NUM_RATIOS_DESCRIPTORS, "Ratio count mismatch");
    for (int i = 0; i < NUM_RATIOS_DESCRIPTORS; i++) values[i].d = v[i];
    return NUM_RATIOS_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_ratios_all, NUM_RATIOS_DESCRIPTORS)

static cchem_status_t desc_fraction_csp3(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int carbon = 0, sp3 = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element != ELEM_C) continue;
        carbon++;
        sp3 += !a->aromatic && a->num_neighbors + a->implicit_h_count == 4;
    }
    value->d = carbon ? (double)sp3 / carbon : 0;
    return CCHEM_OK;
}

#define RATIO_FN(fn, index) \
static cchem_status_t fn(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, index, value); \
}

RATIO_FN(desc_carbon_heavy_ratio, 0)
RATIO_FN(desc_hetero_heavy_ratio, 1)
RATIO_FN(desc_hydrogen_carbon_ratio, 2)
RATIO_FN(desc_halogen_total_ratio, 3)
RATIO_FN(desc_polar_atom_ratio, 4)
RATIO_FN(desc_sp3_fraction, 5)
RATIO_FN(desc_sp2_fraction, 6)
RATIO_FN(desc_sp_fraction, 7)
RATIO_FN(desc_aromatic_fraction, 8)
RATIO_FN(desc_ring_atom_fraction, 9)
RATIO_FN(desc_mean_electronegativity, 10)
RATIO_FN(desc_chi_range, 11)
RATIO_FN(desc_chi_variance, 12)
RATIO_FN(desc_hardness_index, 13)
RATIO_FN(desc_chi_mass_ratio, 14)
RATIO_FN(desc_double_bond_fraction, 15)
RATIO_FN(desc_triple_bond_fraction, 16)
RATIO_FN(desc_rotatable_fraction, 17)
RATIO_FN(desc_ring_bond_fraction, 18)
RATIO_FN(desc_unsaturation_index, 19)
RATIO_FN(desc_charged_fraction, 20)
RATIO_FN(desc_charge_balance, 21)
RATIO_FN(desc_mean_ip, 22)
RATIO_FN(desc_valence_density, 23)
RATIO_FN(desc_donor_fraction, 24)
RATIO_FN(desc_acceptor_fraction, 25)
RATIO_FN(desc_donor_acceptor_ratio, 26)
RATIO_FN(desc_terminal_fraction, 27)
RATIO_FN(desc_branch_fraction, 28)
RATIO_FN(desc_topo_complexity, 29)
RATIO_FN(desc_nitrogen_oxygen_balance, 30)
RATIO_FN(desc_sulfur_hetero_fraction, 31)
RATIO_FN(desc_fluoro_halogen_fraction, 32)
RATIO_FN(desc_chlorine_halogen_fraction, 33)
RATIO_FN(desc_hydrophobic_hydrophilic_ratio, 34)
RATIO_FN(desc_aromatic_bond_fraction, 35)
RATIO_FN(desc_acyclic_bond_fraction, 36)
RATIO_FN(desc_single_bond_fraction, 37)
RATIO_FN(desc_rotatable_density, 38)
RATIO_FN(desc_pi_electron_density, 39)
RATIO_FN(desc_halogen_mass_fraction, 40)
RATIO_FN(desc_hydrogen_mass_fraction, 41)
RATIO_FN(desc_polar_mass_fraction, 42)
RATIO_FN(desc_heavy_atom_density, 43)
RATIO_FN(desc_specific_volume, 44)
RATIO_FN(desc_linker_atom_fraction, 45)
RATIO_FN(desc_core_atom_fraction, 46)
RATIO_FN(desc_shape_index1, 47)
RATIO_FN(desc_graph_compactness, 48)
RATIO_FN(desc_chiral_carbon_fraction, 49)
RATIO_FN(desc_fused_ring_atom_fraction, 50)
RATIO_FN(desc_hetero_in_ring_fraction, 51)
RATIO_FN(desc_aromatic_ring_fraction, 52)
RATIO_FN(desc_saturated_ring_fraction, 53)
RATIO_FN(desc_conjugated_atom_fraction, 54)
RATIO_FN(desc_lone_pair_density, 55)
RATIO_FN(desc_buried_polar_fraction, 56)
RATIO_FN(desc_buried_lipophilic_fraction, 57)
RATIO_FN(desc_polar_surface_density, 58)
RATIO_FN(desc_unsaturation_density, 59)

#define REGISTER_RATIO_DESC(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_RATIOS; \
    def.value_type = DESC_VALUE_DOUBLE; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_ratios(void) {
    /* Group A: Elemental Stoichiometry */
    REGISTER_RATIO_DESC("CarbonHeavyRatio", "Carbon atoms / heavy atoms", desc_carbon_heavy_ratio);
    REGISTER_RATIO_DESC("HeteroHeavyRatio", "Heteroatoms / heavy atoms", desc_hetero_heavy_ratio);
    REGISTER_RATIO_DESC("HydrogenCarbonRatio", "Hydrogen / carbon atoms", desc_hydrogen_carbon_ratio);
    REGISTER_RATIO_DESC("HalogenTotalRatio", "Halogens / total atoms", desc_halogen_total_ratio);
    REGISTER_RATIO_DESC("PolarAtomRatio", "(N+O) / heavy atoms", desc_polar_atom_ratio);

    /* Group B: Electronic Hybridization */
    REGISTER_RATIO_DESC("FractionCSP3", "Four-coordinate carbons / carbon atoms (Lipinski)", desc_fraction_csp3);
    REGISTER_RATIO_DESC("Sp3Fraction", "sp3 atoms / heavy atoms", desc_sp3_fraction);
    REGISTER_RATIO_DESC("Sp2Fraction", "sp2 atoms / heavy atoms", desc_sp2_fraction);
    REGISTER_RATIO_DESC("SpFraction", "sp atoms / heavy atoms", desc_sp_fraction);
    REGISTER_RATIO_DESC("AromaticFraction", "Aromatic atoms / heavy atoms", desc_aromatic_fraction);
    REGISTER_RATIO_DESC("RingAtomFraction", "Ring atoms / heavy atoms", desc_ring_atom_fraction);

    /* Group C: Electronegativity & Hardness */
    REGISTER_RATIO_DESC("MeanElectronegativity", "Average Pauling electronegativity", desc_mean_electronegativity);
    REGISTER_RATIO_DESC("ChiRange", "Max - min electronegativity", desc_chi_range);
    REGISTER_RATIO_DESC("ChiVariance", "Electronegativity variance", desc_chi_variance);
    REGISTER_RATIO_DESC("HardnessIndex", "Chi range / mean chi", desc_hardness_index);
    REGISTER_RATIO_DESC("ChiMassRatio", "Total chi / molecular weight", desc_chi_mass_ratio);

    /* Group D: Bond Dynamics */
    REGISTER_RATIO_DESC("DoubleBondFraction", "Double bonds / total bonds", desc_double_bond_fraction);
    REGISTER_RATIO_DESC("TripleBondFraction", "Triple bonds / total bonds", desc_triple_bond_fraction);
    REGISTER_RATIO_DESC("RotatableFraction", "Rotatable bonds / total bonds", desc_rotatable_fraction);
    REGISTER_RATIO_DESC("RingBondFraction", "Ring bonds / total bonds", desc_ring_bond_fraction);
    REGISTER_RATIO_DESC("UnsaturationIndex", "(2 * double + 3 * triple) / heavy bonds", desc_unsaturation_index);

    /* Group E: Charge & Ionization */
    REGISTER_RATIO_DESC("ChargedFraction", "Charged heavy atoms / heavy atoms", desc_charged_fraction);
    REGISTER_RATIO_DESC("ChargeBalance", "Positive minus negative heavy centers / charged heavy centers", desc_charge_balance);
    REGISTER_RATIO_DESC("MeanIonizationPotential", "Average first IP (eV)", desc_mean_ip);
    REGISTER_RATIO_DESC("ValenceDensity", "Valence electrons / heavy atoms", desc_valence_density);

    /* Group F: Topological Electronics */
    REGISTER_RATIO_DESC("DonorFraction", "H-bond donors / heavy atoms", desc_donor_fraction);
    REGISTER_RATIO_DESC("AcceptorFraction", "H-bond acceptors / heavy atoms", desc_acceptor_fraction);
    REGISTER_RATIO_DESC("DonorAcceptorRatio", "Donors / acceptors", desc_donor_acceptor_ratio);
    REGISTER_RATIO_DESC("TerminalFraction", "Terminal atoms / heavy atoms", desc_terminal_fraction);
    REGISTER_RATIO_DESC("BranchFraction", "Branch points / heavy atoms", desc_branch_fraction);
    REGISTER_RATIO_DESC("TopoComplexity", "Cyclomatic complexity density", desc_topo_complexity);

    /* Group G: Elemental Balance Ratios */
    REGISTER_RATIO_DESC("NitrogenOxygenBalance", "N / (N+O) balance", desc_nitrogen_oxygen_balance);
    REGISTER_RATIO_DESC("SulfurHeteroFraction", "Sulfur / heteroatoms", desc_sulfur_hetero_fraction);
    REGISTER_RATIO_DESC("FluoroHalogenFraction", "Fluorine / halogens", desc_fluoro_halogen_fraction);
    REGISTER_RATIO_DESC("ChlorineHalogenFraction", "Chlorine / halogens", desc_chlorine_halogen_fraction);
    REGISTER_RATIO_DESC("HydrophobicHydrophilicRatio", "(C+Hal) / (N+O+S+P)", desc_hydrophobic_hydrophilic_ratio);

    /* Group H: Bond Distribution Ratios */
    REGISTER_RATIO_DESC("AromaticBondFraction", "Aromatic bonds / total bonds", desc_aromatic_bond_fraction);
    REGISTER_RATIO_DESC("AcyclicBondFraction", "Non-ring bonds / total bonds", desc_acyclic_bond_fraction);
    REGISTER_RATIO_DESC("SingleBondFraction", "Single bonds / total bonds", desc_single_bond_fraction);
    REGISTER_RATIO_DESC("RotatableDensity", "Rotatable bonds / heavy atoms", desc_rotatable_density);
    REGISTER_RATIO_DESC("PiElectronDensity", "Pi electrons / heavy atoms", desc_pi_electron_density);

    /* Group I: Mass-Based Fractions */
    REGISTER_RATIO_DESC("HalogenMassFraction", "Halogen mass / MW", desc_halogen_mass_fraction);
    REGISTER_RATIO_DESC("HydrogenMassFraction", "Hydrogen mass / MW", desc_hydrogen_mass_fraction);
    REGISTER_RATIO_DESC("PolarMassFraction", "(N+O+S) mass / MW", desc_polar_mass_fraction);
    REGISTER_RATIO_DESC("HeavyAtomDensity", "Heavy atoms / MW", desc_heavy_atom_density);
    REGISTER_RATIO_DESC("SpecificVolume", "McGowan volume (A^3) / MW", desc_specific_volume);

    /* Group J: Topological Connectivity Ratios */
    REGISTER_RATIO_DESC("LinkerAtomFraction", "Degree-2 atoms / heavy atoms", desc_linker_atom_fraction);
    REGISTER_RATIO_DESC("CoreAtomFraction", "Degree-3+ atoms / heavy atoms", desc_core_atom_fraction);
    REGISTER_RATIO_DESC("ShapeIndex1", "Terminal / (ring atoms + 1)", desc_shape_index1);
    REGISTER_RATIO_DESC("GraphCompactness", "Cyclomatic / heavy atoms", desc_graph_compactness);
    REGISTER_RATIO_DESC("ChiralCarbonFraction", "Chiral C / total C", desc_chiral_carbon_fraction);

    /* Group K: Ring Environment Ratios */
    REGISTER_RATIO_DESC("FusedRingAtomFraction", "Fused ring atoms / ring atoms", desc_fused_ring_atom_fraction);
    REGISTER_RATIO_DESC("HeteroInRingFraction", "Hetero in rings / ring atoms", desc_hetero_in_ring_fraction);
    REGISTER_RATIO_DESC("AromaticRingFraction", "Aromatic rings / total rings", desc_aromatic_ring_fraction);
    REGISTER_RATIO_DESC("SaturatedRingFraction", "Saturated rings / total rings", desc_saturated_ring_fraction);

    /* Group L: Electronic & Solvation Environment */
    REGISTER_RATIO_DESC("ConjugatedAtomFraction", "Conjugated atoms / heavy atoms", desc_conjugated_atom_fraction);
    REGISTER_RATIO_DESC("LonePairDensity", "Lone pairs / heavy atoms", desc_lone_pair_density);
    REGISTER_RATIO_DESC("BuriedPolarFraction", "Buried polar / total polar", desc_buried_polar_fraction);
    REGISTER_RATIO_DESC("BuriedLipophilicFraction", "Buried lipophilic / total lipophilic", desc_buried_lipophilic_fraction);
    REGISTER_RATIO_DESC("PolarSurfaceDensity", "N,O,S,P TPSA / McGowan volume", desc_polar_surface_density);
    REGISTER_RATIO_DESC("UnsaturationDensity", "100 * UnsaturationIndex / MW", desc_unsaturation_density);
}
