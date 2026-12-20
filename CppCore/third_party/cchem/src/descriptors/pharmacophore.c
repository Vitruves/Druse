/**
 * @file pharmacophore.c
 * @brief Pharmacophore and molecular complexity descriptors
 *
 * Pharmacophore features critical for drug discovery:
 * - Lipophilic centers
 * - Positive ionizable (basic nitrogen)
 * - Negative ionizable (acidic groups)
 * - Halogen bond donors
 * - Aromatic π-stacking
 *
 * Molecular complexity measures:
 * - Bertz complexity index
 * - Bottcher complexity
 * - Information content
 * - Stereocenter complexity
 * - Drug-likeness scores
 */

#include "cchem/compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include "cchem/utils/descriptors.h"
#include "chemistry.h"
#include "crippen.h"
#include "distances.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"

/* ============================================================================
 * Helper functions
 * ============================================================================ */

/* Check if atom is sp3 carbon */
static bool is_sp3_carbon(const atom_t* atom) {
    return atom->element == ELEM_C && !atom->aromatic &&
           atom->num_neighbors + atom->implicit_h_count == 4;
}

/* Lipophilic centers are sp3 carbons with only C/H neighbors. */
static bool lipophilic_center(const molecule_t* mol, const atom_t* atom) {
    if (!is_sp3_carbon(atom)) return false;
    for (int j = 0; j < atom->num_neighbors; j++) {
        element_t e = mol->atoms[atom->neighbors[j]].element;
        if (e != ELEM_C && e != ELEM_H) return false;
    }
    return true;
}

static cchem_status_t desc_lipophilic_centers(const molecule_t* mol, descriptor_value_t* value) {
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += lipophilic_center(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

static cchem_status_t desc_basic_nitrogen_count(const molecule_t* mol, descriptor_value_t* value) {
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += basic_nitrogen_site(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* Acidic oxygen count: carboxylic, sulfonic, phosphoric acids */
static cchem_status_t desc_acidic_oxygen_count(const molecule_t* mol, descriptor_value_t* value) {
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += acidic_oxygen_site(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* Halogen bond donor count: C-X where X = Cl, Br, I (perfluorinated preferred) */
static cchem_status_t desc_halogen_bond_donor(const molecule_t* mol, descriptor_value_t* value) {
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        /* Only Cl, Br, I can be XB donors (F is too electronegative) */
        if (atom->element != ELEM_Cl && atom->element != ELEM_Br &&
            atom->element != ELEM_I) continue;

        /* Must be attached to carbon */
        for (int j = 0; j < atom->num_neighbors; j++) {
            if (mol->atoms[atom->neighbors[j]].element == ELEM_C &&
                bond_get_order(&mol->bonds[atom->neighbor_bonds[j]]) == 1) {
                count++;
                break;
            }
        }
    }
    value->i = count;
    return CCHEM_OK;
}

/* Aromatic ring count (π-stacking capable) */
static cchem_status_t desc_aromatic_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    int count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        if (mol->rings[i].aromatic) {
            count++;
        }
    }
    value->i = count;
    return CCHEM_OK;
}

/* Positive charge center count (formal positive charges) */
static cchem_status_t desc_positive_charge_centers(const molecule_t* mol, descriptor_value_t* value) {
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].charge > 0) count++;
    }
    value->i = count;
    return CCHEM_OK;
}

/* Negative charge center count (formal negative charges) */
static cchem_status_t desc_negative_charge_centers(const molecule_t* mol, descriptor_value_t* value) {
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].charge < 0) count++;
    }
    value->i = count;
    return CCHEM_OK;
}

/* Total pharmacophore points (HBD + HBA + Lipophilic + Charged) */
static cchem_status_t desc_total_pharmacophore_points(const molecule_t* mol, descriptor_value_t* value) {
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        value->i += hbond_donor(mol, atom) + hbond_acceptor(mol, atom)
                  + lipophilic_center(mol, atom) + (atom->charge != 0);
    }
    return CCHEM_OK;
}

/* Pharmacophore density (points per heavy atom) */
static cchem_status_t desc_pharmacophore_density(const molecule_t* mol, descriptor_value_t* value) {
    descriptor_value_t total;
    desc_total_pharmacophore_points(mol, &total);

    int heavy = molecule_num_heavy_atoms(mol);
    value->d = heavy > 0 ? (double)total.i / heavy : 0.0;
    return CCHEM_OK;
}

/* ============================================================================
 * Molecular Complexity Descriptors
 * ============================================================================ */

/* Molecular flexibility index: rotatable bonds / total bonds */
static cchem_status_t desc_flexibility_index(const molecule_t* mol, descriptor_value_t* value) {
    int rotatable = 0, heavy = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (mol->atoms[bond->atom1].element == ELEM_H ||
            mol->atoms[bond->atom2].element == ELEM_H) continue;
        heavy++;
        rotatable += strict_rotor(mol, bond);
    }
    value->d = heavy ? (double)rotatable / heavy : 0;
    return CCHEM_OK;
}

/* Stereocenter count (tetrahedral + double bond) */
static cchem_status_t desc_stereocenter_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    const stereo_counts_t* stats = stereocenters(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->potential;
    return CCHEM_OK;
}

/* Mean ring size plus heterocycle and fused-pair contributions. */
static cchem_status_t desc_ring_complexity(const molecule_t* mol, descriptor_value_t* value) {
    if (mol->num_rings == 0) {
        value->d = 0.0;
        return CCHEM_OK;
    }

    int sum = 0;
    int hetero_rings = 0;
    int fused = ring_junctions(mol).fused_pairs;

    for (int i = 0; i < mol->num_rings; i++) {
        sum += mol->rings[i].size;

        /* Count heterocyclic rings */
        bool has_hetero = false;
        for (int j = 0; j < mol->rings[i].size; j++) {
            element_t e = mol->atoms[mol->rings[i].atoms[j]].element;
            if (e != ELEM_C) {
                has_hetero = true;
                break;
            }
        }
        if (has_hetero) hetero_rings++;
    }

    /* Complexity = avg size + hetero bonus + fusion bonus */
    value->d = (double)sum / mol->num_rings + 0.5 * hetero_rings + 0.3 * fused;
    return CCHEM_OK;
}

/* Information content: Shannon entropy of element distribution */
static cchem_status_t desc_element_entropy(const molecule_t* mol, descriptor_value_t* value) {
    int counts[128] = {0};
    int total = 0;

    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        int e = mol->atoms[i].element;
        if (e >= 0 && e < 128) {
            counts[e]++;
            total++;
        }
    }

    if (total <= 1) {
        value->d = 0.0;
        return CCHEM_OK;
    }

    double entropy = 0.0;
    for (int i = 0; i < 128; i++) {
        if (counts[i] > 0) {
            double p = (double)counts[i] / total;
            entropy -= p * log2(p);
        }
    }

    value->d = entropy;
    return CCHEM_OK;
}

/* Heteroatom diversity: number of distinct heteroatom types */
static cchem_status_t desc_heteroatom_diversity(const molecule_t* mol, descriptor_value_t* value) {
    bool seen[128] = {false};
    int count = 0;

    for (int i = 0; i < mol->num_atoms; i++) {
        element_t e = mol->atoms[i].element;
        if (e == ELEM_C || e == ELEM_H) continue;
        if (e >= 0 && e < 128 && !seen[e]) {
            seen[e] = true;
            count++;
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* ============================================================================
 * Drug-likeness Descriptors
 * ============================================================================ */

/* Lipinski's four limits. LeadViolations additionally restricts rotors. */
static int violations(const molecule_t* mol, bool lead) {
    int donors = 0, acceptors = 0, rotors = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        donors += hbond_donor(mol, &mol->atoms[i]);
        acceptors += hbond_acceptor(mol, &mol->atoms[i]);
    }
    if (lead) {
        for (int i = 0; i < mol->num_bonds; i++) rotors += strict_rotor(mol, &mol->bonds[i]);
    }
    /* Compare at the precision of the tabulated contributions, so
     * summation order cannot flip a decision on an exact boundary. */
    return (round(molecule_calc_weight(mol) * 1e9) > (lead ? 450e9 : 500e9)) +
           (round(wc_total(mol).logp * 1e6) > (lead ? 4200000 : 5000000)) +
           (donors > (lead ? 4 : 5)) + (acceptors > (lead ? 8 : 10)) + (rotors > 10);
}

static cchem_status_t desc_ro5_violations(const molecule_t* mol, descriptor_value_t* value) {
    value->i = violations(mol, false);
    return CCHEM_OK;
}

static cchem_status_t desc_lead_violations(const molecule_t* mol, descriptor_value_t* value) {
    value->i = violations(mol, true);
    return CCHEM_OK;
}

/* Historical four-component CNS heuristic, not the six-parameter MPO. */
static cchem_status_t desc_cns_mpo(const molecule_t* mol, descriptor_value_t* value) {
    double score = 0, psa = 0, mw = molecule_calc_weight(mol);
    int hbd = 0, basic_n = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_N || atom->element == ELEM_O)
            psa += ertl_tpsa(mol, atom);
        hbd += hbond_donor(mol, atom);
        basic_n += basic_nitrogen_site(mol, atom);
    }
    /* Ertl fragments have at most two decimals. A TPSA of exactly
     * 120 can otherwise fall on either side of the upper cutoff. */
    psa = round(psa * 100) / 100;
    mw = round(mw * 1e9) / 1e9;
    /* MW: optimal < 360 */
    score += mw < 360 ? 1.0 : (mw < 500 ? 0.5 : 0.0);

    /* PSA: optimal 40-90 */
    if (psa >= 40 && psa <= 90) score += 1.0;
    else if (psa < 40 || (psa > 90 && psa <= 120)) score += 0.5;

    /* HBD: optimal <=1 */
    score += hbd <= 1 ? 1.0 : (hbd <= 2 ? 0.5 : 0.0);

    /* Basic N: optimal <=1 */
    score += basic_n <= 1 ? 1.0 : (basic_n <= 2 ? 0.5 : 0.0);

    value->d = score;
    return CCHEM_OK;
}

/* Heavy atom count */
static cchem_status_t desc_heavy_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    value->i = molecule_num_heavy_atoms(mol);
    return CCHEM_OK;
}

/* Ring count */
static cchem_status_t desc_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    value->i = mol->num_rings;
    return CCHEM_OK;
}

/* ============================================================================
 * Additional Pharmacophore Descriptors
 * ============================================================================ */

/* Donor-Acceptor balance: (HBD - HBA) / (HBD + HBA + 1) */
static cchem_status_t desc_donor_acceptor_balance(const molecule_t* mol, descriptor_value_t* value) {
    int hbd = 0, hba = 0;

    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        hbd += hbond_donor(mol, atom);
        hba += hbond_acceptor(mol, atom);
    }

    value->d = (double)(hbd - hba) / (hbd + hba + 1);
    return CCHEM_OK;
}

/* Polar surface area fraction */
static cchem_status_t desc_polar_surface_fraction(const molecule_t* mol, descriptor_value_t* value) {
    static _Thread_local const descriptor_def_t* rps_def = NULL;
    if (!rps_def || !rps_def->registered) rps_def = descriptor_get("RelativePolarSurface");
    return rps_def ? rps_def->compute(mol, value) : CCHEM_ERROR_INVALID_INPUT;
}

/* Aromatic to aliphatic ring ratio */
static cchem_status_t desc_aromatic_aliphatic_ratio(const molecule_t* mol, descriptor_value_t* value) {
    int aromatic = 0, aliphatic = 0;

    for (int i = 0; i < mol->num_rings; i++) {
        if (mol->rings[i].aromatic) {
            aromatic++;
        } else {
            aliphatic++;
        }
    }

    value->d = (aliphatic > 0) ? (double)aromatic / aliphatic : 0.0;
    return CCHEM_OK;
}

/* Functional group diversity: count of distinct functional group types */
static cchem_status_t desc_functional_diversity(const molecule_t* mol, descriptor_value_t* value) {
    /* Use the same definitions as the individual group counts. */
    static const char* const names[] = {"AmideCount", "CarboxylCount", "EsterCount",
                                        "KetoneCount", "AldehydeCount", "EtherCount",
                                        "NitroCount", "SulfoneCount", "HalogenCount"};
    enum { N = sizeof(names) / sizeof(*names) };
    static _Thread_local const descriptor_def_t* defs[N];
    static _Thread_local bool ready = false;
    if (!ready || defs[0] != descriptor_get(names[0])) {
        ready = false;
        for (int i = 0; i < N; i++) {
            defs[i] = descriptor_get(names[i]);
            if (!defs[i]) return CCHEM_ERROR_INVALID_INPUT;
        }
        ready = true;
    }
    descriptor_value_t counts[N];
    if (descriptor_cache_generation() != 0) {
        for (int i = 0; i < N; i++) {
            cchem_status_t status = defs[i]->compute(mol, &counts[i]);
            if (status != CCHEM_OK) return status;
        }
    } else {
        cchem_status_t status = descriptors_compute_resolved(mol, defs, N, counts);
        if (status != CCHEM_OK) return status;
    }
    int types = 0;
    for (int i = 0; i < N; i++) types += counts[i].i > 0;
    bool amine = false, alcohol = false;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (amine_degree(mol, atom)) amine = true;
        if (!hydroxyl_site(mol, atom)) continue;
        for (int j = 0; j < atom->num_neighbors; j++) {
            const atom_t* c = &mol->atoms[atom->neighbors[j]];
            if (c->element == ELEM_C && !has_double_bond_to(mol, c, ELEM_O)) alcohol = true;
        }
    }
    types += amine + alcohol;
    value->i = types;
    return CCHEM_OK;
}

/* Chiral center count (marked stereocenters) */
static cchem_status_t desc_chiral_centers(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    const stereo_counts_t* stats = stereocenters(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->assigned;
    return CCHEM_OK;
}

/* Bridge atom count (atoms in multiple rings) */
static cchem_status_t desc_bridge_atoms(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) count += mol->atoms[i].ring_count >= 2;
    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_spiro_centers(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = ring_junctions(mol).spiro;
    return CCHEM_OK;
}

/* Macrocycle presence (ring size >= 12) */
static cchem_status_t desc_macrocycle_count(const molecule_t* mol, descriptor_value_t* value) {
    int count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        if (mol->rings[i].size >= 12) count++;
    }
    value->i = count;
    return CCHEM_OK;
}

/* ============================================================================
 * Registration Macro
 * ============================================================================ */

#define REGISTER_PHARM_DESC_INT(name_str, desc_str, func) \
    do { \
        descriptor_def_t def = {0}; \
        strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
        strncpy(def.description, desc_str, sizeof(def.description) - 1); \
        def.category = DESC_CATEGORY_CUSTOM; \
        def.value_type = DESC_VALUE_INT; \
        def.compute = func; \
        descriptor_register(&def); \
    } while (0)

#define REGISTER_PHARM_DESC_DOUBLE(name_str, desc_str, func) \
    do { \
        descriptor_def_t def = {0}; \
        strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
        strncpy(def.description, desc_str, sizeof(def.description) - 1); \
        def.category = DESC_CATEGORY_CUSTOM; \
        def.value_type = DESC_VALUE_DOUBLE; \
        def.compute = func; \
        descriptor_register(&def); \
    } while (0)

/* ============================================================================
 * Public Registration Function
 * ============================================================================ */

void descriptors_register_pharmacophore(void) {
    /* Pharmacophore points */
    REGISTER_PHARM_DESC_INT("LipophilicCenters", "Lipophilic centers (sp3 C with only C/H neighbors)", desc_lipophilic_centers);
    REGISTER_PHARM_DESC_INT("BasicNitrogenCount", "Neutral nitrogen sites in strong or moderate basic group classes", desc_basic_nitrogen_count);
    REGISTER_PHARM_DESC_INT("AcidicOxygenCount", "Acidic oxygens (carboxylic, sulfonic, phosphoric)", desc_acidic_oxygen_count);
    REGISTER_PHARM_DESC_INT("HalogenBondDonors", "Halogen bond donors (C-Cl, C-Br, C-I)", desc_halogen_bond_donor);
    REGISTER_PHARM_DESC_INT("AromaticRings", "Aromatic rings (π-stacking capable)", desc_aromatic_ring_count);
    REGISTER_PHARM_DESC_INT("PositiveChargeCenters", "Formal positive charge centers", desc_positive_charge_centers);
    REGISTER_PHARM_DESC_INT("NegativeChargeCenters", "Formal negative charge centers", desc_negative_charge_centers);
    REGISTER_PHARM_DESC_INT("TotalPharmacophorePoints", "Total pharmacophore points", desc_total_pharmacophore_points);
    REGISTER_PHARM_DESC_DOUBLE("PharmacophoreDensity", "Pharmacophore points per heavy atom", desc_pharmacophore_density);

    /* Molecular complexity */
    REGISTER_PHARM_DESC_DOUBLE("BertzComplexity", "Bertz molecular complexity index", descriptor_bertz);
    REGISTER_PHARM_DESC_DOUBLE("FlexibilityIndex", "Molecular flexibility (rotatable/total bonds)", desc_flexibility_index);
    REGISTER_PHARM_DESC_INT("StereocenterCount", "Potential stereocenters (tetrahedral + E/Z)", desc_stereocenter_count);
    REGISTER_PHARM_DESC_DOUBLE("RingComplexity", "Ring system complexity score", desc_ring_complexity);
    REGISTER_PHARM_DESC_DOUBLE("ElementEntropy", "Shannon entropy of element distribution", desc_element_entropy);
    REGISTER_PHARM_DESC_INT("HeteroatomDiversity", "Number of distinct heteroatom types", desc_heteroatom_diversity);

    /* Drug-likeness */
    REGISTER_PHARM_DESC_INT("Ro5Violations", "Lipinski Rule of 5 violations", desc_ro5_violations);
    REGISTER_PHARM_DESC_INT("LeadViolations", "Lead-likeness violations", desc_lead_violations);
    REGISTER_PHARM_DESC_DOUBLE("CNS_MPO", "Four-component CNS heuristic (0-4)", desc_cns_mpo);

    /* Additional features */
    REGISTER_PHARM_DESC_INT("HeavyAtomCount2", "Atoms with atomic number greater than one", desc_heavy_atom_count);
    REGISTER_PHARM_DESC_INT("RingCount2", "Total ring count", desc_ring_count);
    REGISTER_PHARM_DESC_DOUBLE("DonorAcceptorBalance", "HBD-HBA balance ratio", desc_donor_acceptor_balance);
    REGISTER_PHARM_DESC_DOUBLE("PolarSurfaceFraction", "Polar/total surface area fraction", desc_polar_surface_fraction);
    REGISTER_PHARM_DESC_DOUBLE("AromaticAliphaticRatio", "Aromatic/aliphatic ring ratio", desc_aromatic_aliphatic_ratio);
    REGISTER_PHARM_DESC_INT("FunctionalDiversity", "Distinct functional group types", desc_functional_diversity);
    REGISTER_PHARM_DESC_INT("ChiralCenters", "Marked chiral centers", desc_chiral_centers);
    REGISTER_PHARM_DESC_INT("BridgeAtoms", "Atoms in multiple rings including spiro centers", desc_bridge_atoms);
    REGISTER_PHARM_DESC_INT("SpiroCenters", "Spiro junction atoms", desc_spiro_centers);
    REGISTER_PHARM_DESC_INT("MacrocycleCount", "Macrocycles (ring size >= 12)", desc_macrocycle_count);
}
