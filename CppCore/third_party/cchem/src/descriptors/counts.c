/**
 * @file counts.c
 * @brief Count-based molecular descriptors
 *
 * This module provides optimized count-based descriptors computed from
 * parsed molecule structures. All counts are computed in O(n) time
 * where n is the number of atoms or bonds.
 *
 * Descriptors:
 * - Element counts: CarbonCount, HydrogenCount, OxygenCount, NitrogenCount,
 *                   PhosphorusCount, SulfurCount, ChlorineCount, BromineCount,
 *                   IodineCount, FluorineCount
 * - AtomCount: Total heavy atoms (atomic number greater than one)
 * - HeavyAtomCount: Same as AtomCount
 * - TotalBondCount: Total number of bonds
 * - SingleBondCount: Number of single bonds
 * - DoubleBondCount: Number of double bonds
 * - TripleBondCount: Number of triple bonds
 * - AromaticBondCount: Number of aromatic bonds
 * - RingCount: Number of rings (SSSR)
 * - AromaticRingCount: Number of aromatic rings
 */

#include <string.h>
#include "cchem/utils/descriptors.h"
#include "cchem/canonicalizer/molecule.h"
#include "cchem/canonicalizer/atom.h"
#include "cchem/canonicalizer/bond.h"
#include "chemistry.h"
#include "../canonicalizer/environment.h"

/* ============================================================================
 * Element Count Descriptors
 * Ultra-optimized: single pass through atoms array
 * ============================================================================ */

/* Generic element count function */
static cchem_status_t count_element(const molecule_t* mol, element_t element, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    const int n = mol->num_atoms;
    const atom_t* atoms = mol->atoms;

    /* Tight loop for cache efficiency */
    for (int i = 0; i < n; i++) {
        count += (atoms[i].element == element);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Carbon count */
static cchem_status_t desc_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_C, value);
}

/* Hydrogen count (explicit + implicit) */
static cchem_status_t desc_hydrogen_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        /* Even an H vertex can carry a bracket H, as in [2HH]. */
        count += (a->element == ELEM_H) + a->implicit_h_count;
    }

    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_oxygen_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_O, value);
}

static cchem_status_t desc_nitrogen_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_N, value);
}

static cchem_status_t desc_phosphorus_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_P, value);
}

static cchem_status_t desc_sulfur_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_S, value);
}

static cchem_status_t desc_chlorine_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cl, value);
}

static cchem_status_t desc_bromine_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Br, value);
}

static cchem_status_t desc_iodine_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_I, value);
}

static cchem_status_t desc_fluorine_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_F, value);
}

/* Additional element counts - all elements in periodic table */
static cchem_status_t desc_helium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_He, value);
}

static cchem_status_t desc_lithium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Li, value);
}

static cchem_status_t desc_beryllium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Be, value);
}

static cchem_status_t desc_boron_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_B, value);
}

static cchem_status_t desc_neon_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ne, value);
}

static cchem_status_t desc_sodium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Na, value);
}

static cchem_status_t desc_magnesium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Mg, value);
}

static cchem_status_t desc_aluminum_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Al, value);
}

static cchem_status_t desc_silicon_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Si, value);
}

static cchem_status_t desc_argon_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ar, value);
}

static cchem_status_t desc_potassium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_K, value);
}

static cchem_status_t desc_calcium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ca, value);
}

static cchem_status_t desc_scandium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Sc, value);
}

static cchem_status_t desc_titanium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ti, value);
}

static cchem_status_t desc_vanadium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_V, value);
}

static cchem_status_t desc_chromium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cr, value);
}

static cchem_status_t desc_manganese_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Mn, value);
}

static cchem_status_t desc_iron_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Fe, value);
}

static cchem_status_t desc_cobalt_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Co, value);
}

static cchem_status_t desc_nickel_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ni, value);
}

static cchem_status_t desc_copper_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cu, value);
}

static cchem_status_t desc_zinc_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Zn, value);
}

static cchem_status_t desc_gallium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ga, value);
}

static cchem_status_t desc_germanium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ge, value);
}

static cchem_status_t desc_arsenic_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_As, value);
}

static cchem_status_t desc_selenium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Se, value);
}

static cchem_status_t desc_krypton_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Kr, value);
}

static cchem_status_t desc_rubidium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Rb, value);
}

static cchem_status_t desc_strontium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Sr, value);
}

static cchem_status_t desc_yttrium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Y, value);
}

static cchem_status_t desc_zirconium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Zr, value);
}

static cchem_status_t desc_niobium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Nb, value);
}

static cchem_status_t desc_molybdenum_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Mo, value);
}

static cchem_status_t desc_technetium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Tc, value);
}

static cchem_status_t desc_ruthenium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ru, value);
}

static cchem_status_t desc_rhodium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Rh, value);
}

static cchem_status_t desc_palladium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pd, value);
}

static cchem_status_t desc_silver_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ag, value);
}

static cchem_status_t desc_cadmium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cd, value);
}

static cchem_status_t desc_indium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_In, value);
}

static cchem_status_t desc_tin_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Sn, value);
}

static cchem_status_t desc_antimony_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Sb, value);
}

static cchem_status_t desc_tellurium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Te, value);
}

static cchem_status_t desc_xenon_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Xe, value);
}

static cchem_status_t desc_cesium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cs, value);
}

static cchem_status_t desc_barium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ba, value);
}

static cchem_status_t desc_lanthanum_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_La, value);
}

static cchem_status_t desc_cerium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ce, value);
}

static cchem_status_t desc_praseodymium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pr, value);
}

static cchem_status_t desc_neodymium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Nd, value);
}

static cchem_status_t desc_promethium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pm, value);
}

static cchem_status_t desc_samarium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Sm, value);
}

static cchem_status_t desc_europium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Eu, value);
}

static cchem_status_t desc_gadolinium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Gd, value);
}

static cchem_status_t desc_terbium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Tb, value);
}

static cchem_status_t desc_dysprosium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Dy, value);
}

static cchem_status_t desc_holmium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ho, value);
}

static cchem_status_t desc_erbium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Er, value);
}

static cchem_status_t desc_thulium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Tm, value);
}

static cchem_status_t desc_ytterbium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Yb, value);
}

static cchem_status_t desc_lutetium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Lu, value);
}

static cchem_status_t desc_hafnium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Hf, value);
}

static cchem_status_t desc_tantalum_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ta, value);
}

static cchem_status_t desc_tungsten_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_W, value);
}

static cchem_status_t desc_rhenium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Re, value);
}

static cchem_status_t desc_osmium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Os, value);
}

static cchem_status_t desc_iridium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ir, value);
}

static cchem_status_t desc_platinum_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pt, value);
}

static cchem_status_t desc_gold_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Au, value);
}

static cchem_status_t desc_mercury_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Hg, value);
}

static cchem_status_t desc_thallium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Tl, value);
}

static cchem_status_t desc_lead_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pb, value);
}

static cchem_status_t desc_bismuth_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Bi, value);
}

static cchem_status_t desc_polonium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Po, value);
}

static cchem_status_t desc_astatine_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_At, value);
}

static cchem_status_t desc_radon_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Rn, value);
}

static cchem_status_t desc_francium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Fr, value);
}

static cchem_status_t desc_radium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ra, value);
}

static cchem_status_t desc_actinium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ac, value);
}

static cchem_status_t desc_thorium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Th, value);
}

static cchem_status_t desc_protactinium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pa, value);
}

static cchem_status_t desc_uranium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_U, value);
}

static cchem_status_t desc_neptunium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Np, value);
}

static cchem_status_t desc_plutonium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Pu, value);
}

static cchem_status_t desc_americium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Am, value);
}

static cchem_status_t desc_curium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cm, value);
}

static cchem_status_t desc_berkelium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Bk, value);
}

static cchem_status_t desc_californium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cf, value);
}

static cchem_status_t desc_einsteinium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Es, value);
}

static cchem_status_t desc_fermium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Fm, value);
}

static cchem_status_t desc_mendelevium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Md, value);
}

static cchem_status_t desc_nobelium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_No, value);
}

static cchem_status_t desc_lawrencium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Lr, value);
}

static cchem_status_t desc_rutherfordium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Rf, value);
}

static cchem_status_t desc_dubnium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Db, value);
}

static cchem_status_t desc_seaborgium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Sg, value);
}

static cchem_status_t desc_bohrium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Bh, value);
}

static cchem_status_t desc_hassium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Hs, value);
}

static cchem_status_t desc_meitnerium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Mt, value);
}

static cchem_status_t desc_darmstadtium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ds, value);
}

static cchem_status_t desc_roentgenium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Rg, value);
}

static cchem_status_t desc_copernicium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Cn, value);
}

static cchem_status_t desc_nihonium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Nh, value);
}

static cchem_status_t desc_flerovium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Fl, value);
}

static cchem_status_t desc_moscovium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Mc, value);
}

static cchem_status_t desc_livermorium_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Lv, value);
}

static cchem_status_t desc_tennessine_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Ts, value);
}

static cchem_status_t desc_oganesson_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_element(mol, ELEM_Og, value);
}

/* ============================================================================
 * Atom Count Descriptors
 * ============================================================================ */

/* Total atom count (heavy atoms only, excludes explicit H) */
static cchem_status_t desc_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = molecule_num_heavy_atoms(mol);
    return CCHEM_OK;
}

/* Heavy atom count (same as atom count) */
static cchem_status_t desc_heavy_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    return desc_atom_count(mol, value);
}

/* ============================================================================
 * Bond Count Descriptors
 * Ultra-optimized: single pass through bonds array
 * ============================================================================ */

/* BOND_NONE as a filter means all heavy-atom edges. */
static cchem_status_t count_bonds(const molecule_t* mol, bond_type_t filter, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int count = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        bond_type_t type = heavy_bond_type(mol, &mol->bonds[i]);
        count += filter == BOND_NONE ? type != BOND_NONE : type == filter;
    }
    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_total_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_bonds(mol, BOND_NONE, value);
}

static cchem_status_t desc_single_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_bonds(mol, BOND_SINGLE, value);
}

static cchem_status_t desc_double_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_bonds(mol, BOND_DOUBLE, value);
}

static cchem_status_t desc_triple_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_bonds(mol, BOND_TRIPLE, value);
}

static cchem_status_t desc_aromatic_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    return count_bonds(mol, BOND_AROMATIC, value);
}

/* ============================================================================
 * Ring Count Descriptors
 * ============================================================================ */

/* Ring count (SSSR) */
static cchem_status_t desc_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    /* Rings should already be computed during parsing */
    value->i = mol->num_rings;
    return CCHEM_OK;
}

/* Aromatic ring count */
static cchem_status_t desc_aromatic_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    const int n = mol->num_rings;
    const ring_t* rings = mol->rings;

    for (int i = 0; i < n; i++) {
        count += rings[i].aromatic;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Aliphatic (non-aromatic) ring count */
static cchem_status_t desc_aliphatic_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    const int n = mol->num_rings;
    const ring_t* rings = mol->rings;

    for (int i = 0; i < n; i++) {
        count += !rings[i].aromatic;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Ring size specific counts */
static cchem_status_t desc_ring3_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        count += (mol->rings[i].size == 3);
    }
    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_ring4_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        count += (mol->rings[i].size == 4);
    }
    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_ring5_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        count += (mol->rings[i].size == 5);
    }
    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_ring6_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        count += (mol->rings[i].size == 6);
    }
    value->i = count;
    return CCHEM_OK;
}

static cchem_status_t desc_large_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        count += (mol->rings[i].size >= 7);
    }
    value->i = count;
    return CCHEM_OK;
}

/* Heterocycle count - rings containing non-C atoms */
static cchem_status_t desc_heterocycle_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* ring = &mol->rings[i];
        bool has_hetero = false;
        for (int j = 0; j < ring->size && !has_hetero; j++) {
            element_t elem = mol->atoms[ring->atoms[j]].element;
            has_hetero = (elem != ELEM_C && elem != ELEM_H);
        }
        count += has_hetero;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Aromatic heterocycle count */
static cchem_status_t desc_aromatic_heterocycle_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* ring = &mol->rings[i];
        if (!ring->aromatic) continue;

        bool has_hetero = false;
        for (int j = 0; j < ring->size && !has_hetero; j++) {
            element_t elem = mol->atoms[ring->atoms[j]].element;
            has_hetero = (elem != ELEM_C && elem != ELEM_H);
        }
        count += has_hetero;
    }

    value->i = count;
    return CCHEM_OK;
}

/* ============================================================================
 * Heteroatom Descriptors
 * ============================================================================ */

/* Heteroatom count (non-C, non-H) */
static cchem_status_t desc_heteroatom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        element_t e = mol->atoms[i].element;
        count += (e != ELEM_C && e != ELEM_H);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Halogen count (F, Cl, Br, I) */
static cchem_status_t desc_halogen_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        element_t e = mol->atoms[i].element;
        count += (e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I);
    }

    value->i = count;
    return CCHEM_OK;
}

/* ============================================================================
 * Carbon Hybridization Counts
 * ============================================================================ */

static cchem_status_t carbon_hybridization_count(const molecule_t* mol, int hyb,
                                                  descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_C) value->i += local_hybridization(mol, a) == hyb;
    }
    return CCHEM_OK;
}

static cchem_status_t desc_sp3_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    return carbon_hybridization_count(mol, 3, value);
}

static cchem_status_t desc_sp2_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    return carbon_hybridization_count(mol, 2, value);
}

static cchem_status_t desc_sp_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    return carbon_hybridization_count(mol, 1, value);
}

/* Aromatic atom count */
static cchem_status_t desc_aromatic_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        count += mol->atoms[i].aromatic;
    }

    value->i = count;
    return CCHEM_OK;
}

/* ============================================================================
 * Connectivity Descriptors
 * ============================================================================ */

/* Strict nonterminal rotor count, excluding resonance-restricted bonds. */
static cchem_status_t desc_rotatable_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = molecule_num_rotatable_bonds(mol);
    return CCHEM_OK;
}

/* Terminal atom count - heavy atoms with degree 1 */
static cchem_status_t desc_terminal_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        count += heavy_degree(mol, atom) == 1;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Branch point count - atoms with degree >= 3 */
static cchem_status_t desc_branch_point_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        count += heavy_degree(mol, atom) >= 3;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Carbon substitution is defined by the number of carbon neighbors. */
static cchem_status_t desc_quaternary_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element != ELEM_C) continue;

        int carbons = 0;
        for (int j = 0; j < atom->num_neighbors; j++)
            carbons += mol->atoms[atom->neighbors[j]].element == ELEM_C;
        count += carbons == 4;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Ring atom count */
static cchem_status_t desc_ring_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        count += (mol->atoms[i].ring_count > 0);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Non-ring atom count (chain atoms) */
static cchem_status_t desc_chain_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (mol->atoms[i].element == ELEM_H) continue;
        count += (mol->atoms[i].ring_count == 0);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Ring bond count */
static cchem_status_t desc_ring_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        count += mol->bonds[i].in_ring;
    }

    value->i = count;
    return CCHEM_OK;
}

/* ============================================================================
 * H-Bond Descriptors
 * ============================================================================ */

static cchem_status_t desc_hbond_donor_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += hbond_donor(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

static cchem_status_t desc_hbond_acceptor_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += hbond_acceptor(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* ============================================================================
 * Charge Descriptors
 * ============================================================================ */

/* Formal charge count - atoms with non-zero charge */
static cchem_status_t desc_formal_charge_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        count += (mol->atoms[i].charge != 0);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Positive charge count */
static cchem_status_t desc_positive_charge_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        count += (mol->atoms[i].charge > 0);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Negative charge count */
static cchem_status_t desc_negative_charge_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        count += (mol->atoms[i].charge < 0);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Net charge (sum of formal charges) */
static cchem_status_t desc_net_charge(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = molecule_calc_charge(mol);
    return CCHEM_OK;
}

/* ============================================================================
 * Stereo Descriptors
 * ============================================================================ */

/* Chiral center count */
static cchem_status_t desc_chiral_center_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    const stereo_counts_t* stats = stereocenters(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->assigned;
    return CCHEM_OK;
}

/* Double bond stereo count (E/Z) */
static cchem_status_t desc_stereo_double_bond_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    const stereo_counts_t* stats = stereocenters(mol);
    if (!stats) return CCHEM_ERROR_MEMORY;
    value->i = stats->ez;
    return CCHEM_OK;
}

/* ============================================================================
 * Fragment/Unsaturation Descriptors
 * ============================================================================ */

/* Fragment count (disconnected components) */
static cchem_status_t desc_fragment_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    value->i = molecule_num_fragments(mol);
    return value->i < 0 ? CCHEM_ERROR_MEMORY : CCHEM_OK;
}

/* Degree of unsaturation (DBE - double bond equivalents) */
static cchem_status_t desc_unsaturation_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    value->i = graph_unsaturation(mol);
    return value->i < 0 ? CCHEM_ERROR_MEMORY : CCHEM_OK;
}

static cchem_status_t desc_bridgehead_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = ring_junctions(mol).bridgeheads;
    return CCHEM_OK;
}

static cchem_status_t desc_spiro_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = ring_junctions(mol).spiro;
    return CCHEM_OK;
}

/* ============================================================================
 * Functional Group Counts
 * ============================================================================ */

static cchem_status_t amine_count(const molecule_t* mol, int degree, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += amine_degree(mol, &mol->atoms[i]) == degree;
    return CCHEM_OK;
}

static cchem_status_t desc_primary_amine_count(const molecule_t* mol, descriptor_value_t* value) {
    return amine_count(mol, 1, value);
}

static cchem_status_t desc_secondary_amine_count(const molecule_t* mol, descriptor_value_t* value) {
    return amine_count(mol, 2, value);
}

static cchem_status_t desc_tertiary_amine_count(const molecule_t* mol, descriptor_value_t* value) {
    return amine_count(mol, 3, value);
}

/* Aromatic nitrogen count */
static cchem_status_t desc_aromatic_nitrogen_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        count += (atom->element == ELEM_N && atom->aromatic);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Hydroxyl count - OH groups */
static cchem_status_t desc_hydroxyl_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += hydroxyl_site(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* Carbonyl count - C=O groups */
static cchem_status_t desc_carbonyl_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (bond->type != BOND_DOUBLE) continue;

        element_t e1 = mol->atoms[bond->atom1].element;
        element_t e2 = mol->atoms[bond->atom2].element;

        /* C=O double bond */
        if ((e1 == ELEM_C && e2 == ELEM_O) || (e1 == ELEM_O && e2 == ELEM_C)) {
            count++;
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Carboxyl count - COOH groups */
static cchem_status_t desc_carboxyl_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element != ELEM_C) continue;

        /* Check for C with =O and -OH */
        if (has_double_bond_to(mol, atom, ELEM_O) &&
            hydroxyl_neighbors(mol, atom)) {
            count++;
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Classify a neutral C-O-C bridge by the number of carbonyl
 * neighbors. Two indicate an anhydride. One indicates an ester. */
static cchem_status_t oxygen_bridge_count(const molecule_t* mol, int carbonyls,
                                          descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        value->i += a->element == ELEM_O && acyl_neighbors(mol, a) == carbonyls;
    }
    return CCHEM_OK;
}

static cchem_status_t desc_ether_count(const molecule_t* mol, descriptor_value_t* value) {
    return oxygen_bridge_count(mol, 0, value);
}

static cchem_status_t desc_ester_count(const molecule_t* mol, descriptor_value_t* value) {
    return oxygen_bridge_count(mol, 1, value);
}

/* Amide count - C(=O)N groups */
static cchem_status_t desc_amide_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element != ELEM_C) continue;

        /* Check for C with =O and -N */
        bool has_carbonyl_o = has_double_bond_to(mol, atom, ELEM_O);
        if (!has_carbonyl_o) continue;

        /* Check for single bond to N */
        for (int j = 0; j < atom->num_neighbors; j++) {
            int bond_idx = atom->neighbor_bonds[j];
            bond_type_t bt = mol->bonds[bond_idx].type;
            if (bt == BOND_DOUBLE || bt == BOND_TRIPLE) continue;

            if (mol->atoms[atom->neighbors[j]].element == ELEM_N) {
                count++;
                break;
            }
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Nitrile count - C#N groups */
static cchem_status_t desc_nitrile_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        if (bond->type != BOND_TRIPLE) continue;

        const atom_t* a = &mol->atoms[bond->atom1];
        const atom_t* b = &mol->atoms[bond->atom2];
        if (a->charge || b->charge) continue;  /* Cyanide and isocyanides */
        count += (a->element == ELEM_C && b->element == ELEM_N && atom_get_degree(b) == 1) ||
                 (b->element == ELEM_C && a->element == ELEM_N && atom_get_degree(a) == 1);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Nitro count - NO2 groups */
static cchem_status_t desc_nitro_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += nitro_nitrogen(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* Thiol count - SH groups */
static cchem_status_t desc_thiol_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += thiol_site(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* Both substituents of a sulfone are carbon atoms. */
static cchem_status_t desc_sulfone_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element != ELEM_S || a->num_neighbors != 4) continue;
        int carbons = 0;
        for (int j = 0; j < a->num_neighbors; j++) {
            const bond_t* b = &mol->bonds[a->neighbor_bonds[j]];
            element_t e = mol->atoms[a->neighbors[j]].element;
            carbons += e == ELEM_C && bond_get_order(b) == 1;
        }
        value->i += carbons == 2 && oxo_groups(mol, a).count == 2;
    }
    return CCHEM_OK;
}

/* Methyl count - CH3 groups */
static cchem_status_t desc_methyl_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element != ELEM_C) continue;

        int heavy = heavy_degree(mol, atom);
        int h = attached_h(mol, atom);

        /* Methyl: 1 heavy neighbor, 3 H */
        if (heavy == 1 && h == 3) {
            count++;
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Methylene count - CH2 groups in chains */
static cchem_status_t desc_methylene_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element != ELEM_C) continue;
        if (atom->ring_count > 0) continue;  /* Not in ring */

        int heavy = heavy_degree(mol, atom);
        int h = attached_h(mol, atom);

        /* Methylene: 2 heavy neighbors, 2 H, not in ring */
        if (heavy == 2 && h == 2) {
            count++;
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Methine count - CH groups */
static cchem_status_t desc_methine_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element != ELEM_C) continue;
        if (atom->aromatic) continue;

        int heavy = heavy_degree(mol, atom);
        int h = attached_h(mol, atom);

        /* Methine: 3 heavy neighbors, 1 H */
        if (heavy == 3 && h == 1) {
            count++;
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Aliphatic carbon count - non-aromatic carbons */
static cchem_status_t desc_aliphatic_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        count += (atom->element == ELEM_C && !atom->aromatic);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Aromatic carbon count */
static cchem_status_t desc_aromatic_carbon_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        count += (atom->element == ELEM_C && atom->aromatic);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Aromatic 5-ring count */
static cchem_status_t desc_aromatic5_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* ring = &mol->rings[i];
        count += (ring->aromatic && ring->size == 5);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Aromatic 6-ring count */
static cchem_status_t desc_aromatic6_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* ring = &mol->rings[i];
        count += (ring->aromatic && ring->size == 6);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Saturated ring count - rings with no double bonds */
static cchem_status_t desc_saturated_ring_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* ring = &mol->rings[i];
        if (ring->aromatic) continue;

        bool saturated = true;
        for (int j = 0; j < ring->size; j++) {
            if (ring->bonds[j] < 0 || bond_get_order(&mol->bonds[ring->bonds[j]]) != 1) {
                saturated = false;
                break;
            }
        }
        count += saturated;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Carbocycle count - rings containing only C atoms */
static cchem_status_t desc_carbocycle_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* ring = &mol->rings[i];
        bool all_carbon = true;
        for (int j = 0; j < ring->size && all_carbon; j++) {
            if (mol->atoms[ring->atoms[j]].element != ELEM_C) {
                all_carbon = false;
            }
        }
        count += all_carbon;
    }

    value->i = count;
    return CCHEM_OK;
}

/* Degree 2 atom count - atoms with exactly 2 heavy neighbors */
static cchem_status_t desc_degree2_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        int heavy = heavy_degree(mol, atom);
        count += (heavy == 2);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Degree 3 atom count - atoms with exactly 3 heavy neighbors */
static cchem_status_t desc_degree3_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        int heavy = heavy_degree(mol, atom);
        count += (heavy == 3);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Degree 4 atom count - atoms with exactly 4 heavy neighbors */
static cchem_status_t desc_degree4_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        if (atom->element == ELEM_H) continue;
        int heavy = heavy_degree(mol, atom);
        count += (heavy == 4);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Polar atom count - O, N, S atoms */
static cchem_status_t desc_polar_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        element_t e = mol->atoms[i].element;
        count += (e == ELEM_O || e == ELEM_N || e == ELEM_S);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Acidic proton count - H on O or N */
static cchem_status_t desc_acidic_proton_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* atom = &mol->atoms[i];
        element_t e = atom->element;

        if (e == ELEM_O || e == ELEM_N) {
            count += attached_h(mol, atom);
        }
    }

    value->i = count;
    return CCHEM_OK;
}

/* Explicit H count - only explicit H atoms */
static cchem_status_t desc_explicit_h_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    int64_t count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        count += (mol->atoms[i].element == ELEM_H);
    }

    value->i = count;
    return CCHEM_OK;
}

/* Conjugated atom count - atoms in alternating single-double pattern */
static cchem_status_t desc_conjugated_atom_count(const molecule_t* mol, descriptor_value_t* value) {
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;

    value->i = 0;
    for (int i = 0; i < mol->num_atoms; i++)
        value->i += conjugated_atom(mol, &mol->atoms[i]);
    return CCHEM_OK;
}

/* ============================================================================
 * Registration
 * ============================================================================ */

/* Helper macro for registering count descriptors */
#define REGISTER_COUNT_DESC(name_str, desc_str, func) do { \
    descriptor_def_t def = {0}; \
    strncpy(def.name, name_str, MAX_DESCRIPTOR_NAME - 1); \
    strncpy(def.description, desc_str, sizeof(def.description) - 1); \
    def.category = DESC_CATEGORY_COUNTS; \
    def.value_type = DESC_VALUE_INT; \
    def.compute = func; \
    descriptor_register(&def); \
} while(0)

void descriptors_register_counts(void) {
    /* Element counts */
    REGISTER_COUNT_DESC("CarbonCount", "Number of carbon atoms", desc_carbon_count);
    REGISTER_COUNT_DESC("HydrogenCount", "Number of hydrogen atoms (explicit + implicit)", desc_hydrogen_count);
    REGISTER_COUNT_DESC("OxygenCount", "Number of oxygen atoms", desc_oxygen_count);
    REGISTER_COUNT_DESC("NitrogenCount", "Number of nitrogen atoms", desc_nitrogen_count);
    REGISTER_COUNT_DESC("PhosphorusCount", "Number of phosphorus atoms", desc_phosphorus_count);
    REGISTER_COUNT_DESC("SulfurCount", "Number of sulfur atoms", desc_sulfur_count);
    REGISTER_COUNT_DESC("ChlorineCount", "Number of chlorine atoms", desc_chlorine_count);
    REGISTER_COUNT_DESC("BromineCount", "Number of bromine atoms", desc_bromine_count);
    REGISTER_COUNT_DESC("IodineCount", "Number of iodine atoms", desc_iodine_count);
    REGISTER_COUNT_DESC("FluorineCount", "Number of fluorine atoms", desc_fluorine_count);

    /* Additional element counts - Period 1-2 */
    REGISTER_COUNT_DESC("HeliumCount", "Number of helium atoms", desc_helium_count);
    REGISTER_COUNT_DESC("LithiumCount", "Number of lithium atoms", desc_lithium_count);
    REGISTER_COUNT_DESC("BerylliumCount", "Number of beryllium atoms", desc_beryllium_count);
    REGISTER_COUNT_DESC("BoronCount", "Number of boron atoms", desc_boron_count);
    REGISTER_COUNT_DESC("NeonCount", "Number of neon atoms", desc_neon_count);

    /* Period 3 */
    REGISTER_COUNT_DESC("SodiumCount", "Number of sodium atoms", desc_sodium_count);
    REGISTER_COUNT_DESC("MagnesiumCount", "Number of magnesium atoms", desc_magnesium_count);
    REGISTER_COUNT_DESC("AluminumCount", "Number of aluminum atoms", desc_aluminum_count);
    REGISTER_COUNT_DESC("SiliconCount", "Number of silicon atoms", desc_silicon_count);
    REGISTER_COUNT_DESC("ArgonCount", "Number of argon atoms", desc_argon_count);

    /* Period 4 */
    REGISTER_COUNT_DESC("PotassiumCount", "Number of potassium atoms", desc_potassium_count);
    REGISTER_COUNT_DESC("CalciumCount", "Number of calcium atoms", desc_calcium_count);
    REGISTER_COUNT_DESC("ScandiumCount", "Number of scandium atoms", desc_scandium_count);
    REGISTER_COUNT_DESC("TitaniumCount", "Number of titanium atoms", desc_titanium_count);
    REGISTER_COUNT_DESC("VanadiumCount", "Number of vanadium atoms", desc_vanadium_count);
    REGISTER_COUNT_DESC("ChromiumCount", "Number of chromium atoms", desc_chromium_count);
    REGISTER_COUNT_DESC("ManganeseCount", "Number of manganese atoms", desc_manganese_count);
    REGISTER_COUNT_DESC("IronCount", "Number of iron atoms", desc_iron_count);
    REGISTER_COUNT_DESC("CobaltCount", "Number of cobalt atoms", desc_cobalt_count);
    REGISTER_COUNT_DESC("NickelCount", "Number of nickel atoms", desc_nickel_count);
    REGISTER_COUNT_DESC("CopperCount", "Number of copper atoms", desc_copper_count);
    REGISTER_COUNT_DESC("ZincCount", "Number of zinc atoms", desc_zinc_count);
    REGISTER_COUNT_DESC("GalliumCount", "Number of gallium atoms", desc_gallium_count);
    REGISTER_COUNT_DESC("GermaniumCount", "Number of germanium atoms", desc_germanium_count);
    REGISTER_COUNT_DESC("ArsenicCount", "Number of arsenic atoms", desc_arsenic_count);
    REGISTER_COUNT_DESC("SeleniumCount", "Number of selenium atoms", desc_selenium_count);
    REGISTER_COUNT_DESC("KryptonCount", "Number of krypton atoms", desc_krypton_count);

    /* Period 5 */
    REGISTER_COUNT_DESC("RubidiumCount", "Number of rubidium atoms", desc_rubidium_count);
    REGISTER_COUNT_DESC("StrontiumCount", "Number of strontium atoms", desc_strontium_count);
    REGISTER_COUNT_DESC("YttriumCount", "Number of yttrium atoms", desc_yttrium_count);
    REGISTER_COUNT_DESC("ZirconiumCount", "Number of zirconium atoms", desc_zirconium_count);
    REGISTER_COUNT_DESC("NiobiumCount", "Number of niobium atoms", desc_niobium_count);
    REGISTER_COUNT_DESC("MolybdenumCount", "Number of molybdenum atoms", desc_molybdenum_count);
    REGISTER_COUNT_DESC("TechnetiumCount", "Number of technetium atoms", desc_technetium_count);
    REGISTER_COUNT_DESC("RutheniumCount", "Number of ruthenium atoms", desc_ruthenium_count);
    REGISTER_COUNT_DESC("RhodiumCount", "Number of rhodium atoms", desc_rhodium_count);
    REGISTER_COUNT_DESC("PalladiumCount", "Number of palladium atoms", desc_palladium_count);
    REGISTER_COUNT_DESC("SilverCount", "Number of silver atoms", desc_silver_count);
    REGISTER_COUNT_DESC("CadmiumCount", "Number of cadmium atoms", desc_cadmium_count);
    REGISTER_COUNT_DESC("IndiumCount", "Number of indium atoms", desc_indium_count);
    REGISTER_COUNT_DESC("TinCount", "Number of tin atoms", desc_tin_count);
    REGISTER_COUNT_DESC("AntimonyCount", "Number of antimony atoms", desc_antimony_count);
    REGISTER_COUNT_DESC("TelluriumCount", "Number of tellurium atoms", desc_tellurium_count);
    REGISTER_COUNT_DESC("XenonCount", "Number of xenon atoms", desc_xenon_count);

    /* Period 6 */
    REGISTER_COUNT_DESC("CesiumCount", "Number of cesium atoms", desc_cesium_count);
    REGISTER_COUNT_DESC("BariumCount", "Number of barium atoms", desc_barium_count);
    REGISTER_COUNT_DESC("LanthanumCount", "Number of lanthanum atoms", desc_lanthanum_count);
    REGISTER_COUNT_DESC("CeriumCount", "Number of cerium atoms", desc_cerium_count);
    REGISTER_COUNT_DESC("PraseodymiumCount", "Number of praseodymium atoms", desc_praseodymium_count);
    REGISTER_COUNT_DESC("NeodymiumCount", "Number of neodymium atoms", desc_neodymium_count);
    REGISTER_COUNT_DESC("PromethiumCount", "Number of promethium atoms", desc_promethium_count);
    REGISTER_COUNT_DESC("SamariumCount", "Number of samarium atoms", desc_samarium_count);
    REGISTER_COUNT_DESC("EuropiumCount", "Number of europium atoms", desc_europium_count);
    REGISTER_COUNT_DESC("GadoliniumCount", "Number of gadolinium atoms", desc_gadolinium_count);
    REGISTER_COUNT_DESC("TerbiumCount", "Number of terbium atoms", desc_terbium_count);
    REGISTER_COUNT_DESC("DysprosiumCount", "Number of dysprosium atoms", desc_dysprosium_count);
    REGISTER_COUNT_DESC("HolmiumCount", "Number of holmium atoms", desc_holmium_count);
    REGISTER_COUNT_DESC("ErbiumCount", "Number of erbium atoms", desc_erbium_count);
    REGISTER_COUNT_DESC("ThuliumCount", "Number of thulium atoms", desc_thulium_count);
    REGISTER_COUNT_DESC("YtterbiumCount", "Number of ytterbium atoms", desc_ytterbium_count);
    REGISTER_COUNT_DESC("LutetiumCount", "Number of lutetium atoms", desc_lutetium_count);
    REGISTER_COUNT_DESC("HafniumCount", "Number of hafnium atoms", desc_hafnium_count);
    REGISTER_COUNT_DESC("TantalumCount", "Number of tantalum atoms", desc_tantalum_count);
    REGISTER_COUNT_DESC("TungstenCount", "Number of tungsten atoms", desc_tungsten_count);
    REGISTER_COUNT_DESC("RheniumCount", "Number of rhenium atoms", desc_rhenium_count);
    REGISTER_COUNT_DESC("OsmiumCount", "Number of osmium atoms", desc_osmium_count);
    REGISTER_COUNT_DESC("IridiumCount", "Number of iridium atoms", desc_iridium_count);
    REGISTER_COUNT_DESC("PlatinumCount", "Number of platinum atoms", desc_platinum_count);
    REGISTER_COUNT_DESC("GoldCount", "Number of gold atoms", desc_gold_count);
    REGISTER_COUNT_DESC("MercuryCount", "Number of mercury atoms", desc_mercury_count);
    REGISTER_COUNT_DESC("ThalliumCount", "Number of thallium atoms", desc_thallium_count);
    REGISTER_COUNT_DESC("LeadCount", "Number of lead atoms", desc_lead_count);
    REGISTER_COUNT_DESC("BismuthCount", "Number of bismuth atoms", desc_bismuth_count);
    REGISTER_COUNT_DESC("PoloniumCount", "Number of polonium atoms", desc_polonium_count);
    REGISTER_COUNT_DESC("AstatineCount", "Number of astatine atoms", desc_astatine_count);
    REGISTER_COUNT_DESC("RadonCount", "Number of radon atoms", desc_radon_count);

    /* Period 7 */
    REGISTER_COUNT_DESC("FranciumCount", "Number of francium atoms", desc_francium_count);
    REGISTER_COUNT_DESC("RadiumCount", "Number of radium atoms", desc_radium_count);
    REGISTER_COUNT_DESC("ActiniumCount", "Number of actinium atoms", desc_actinium_count);
    REGISTER_COUNT_DESC("ThoriumCount", "Number of thorium atoms", desc_thorium_count);
    REGISTER_COUNT_DESC("ProtactiniumCount", "Number of protactinium atoms", desc_protactinium_count);
    REGISTER_COUNT_DESC("UraniumCount", "Number of uranium atoms", desc_uranium_count);
    REGISTER_COUNT_DESC("NeptuniumCount", "Number of neptunium atoms", desc_neptunium_count);
    REGISTER_COUNT_DESC("PlutoniumCount", "Number of plutonium atoms", desc_plutonium_count);
    REGISTER_COUNT_DESC("AmericiumCount", "Number of americium atoms", desc_americium_count);
    REGISTER_COUNT_DESC("CuriumCount", "Number of curium atoms", desc_curium_count);
    REGISTER_COUNT_DESC("BerkeliumCount", "Number of berkelium atoms", desc_berkelium_count);
    REGISTER_COUNT_DESC("CaliforniumCount", "Number of californium atoms", desc_californium_count);
    REGISTER_COUNT_DESC("EinsteiniumCount", "Number of einsteinium atoms", desc_einsteinium_count);
    REGISTER_COUNT_DESC("FermiumCount", "Number of fermium atoms", desc_fermium_count);
    REGISTER_COUNT_DESC("MendeleviumCount", "Number of mendelevium atoms", desc_mendelevium_count);
    REGISTER_COUNT_DESC("NobeliumCount", "Number of nobelium atoms", desc_nobelium_count);
    REGISTER_COUNT_DESC("LawrenciumCount", "Number of lawrencium atoms", desc_lawrencium_count);
    REGISTER_COUNT_DESC("RutherfordiumCount", "Number of rutherfordium atoms", desc_rutherfordium_count);
    REGISTER_COUNT_DESC("DubniumCount", "Number of dubnium atoms", desc_dubnium_count);
    REGISTER_COUNT_DESC("SeaborgiumCount", "Number of seaborgium atoms", desc_seaborgium_count);
    REGISTER_COUNT_DESC("BohriumCount", "Number of bohrium atoms", desc_bohrium_count);
    REGISTER_COUNT_DESC("HassiumCount", "Number of hassium atoms", desc_hassium_count);
    REGISTER_COUNT_DESC("MeitneriumCount", "Number of meitnerium atoms", desc_meitnerium_count);
    REGISTER_COUNT_DESC("DarmstadtiumCount", "Number of darmstadtium atoms", desc_darmstadtium_count);
    REGISTER_COUNT_DESC("RoentgeniumCount", "Number of roentgenium atoms", desc_roentgenium_count);
    REGISTER_COUNT_DESC("CoperniciumCount", "Number of copernicium atoms", desc_copernicium_count);
    REGISTER_COUNT_DESC("NihoniumCount", "Number of nihonium atoms", desc_nihonium_count);
    REGISTER_COUNT_DESC("FleroviumCount", "Number of flerovium atoms", desc_flerovium_count);
    REGISTER_COUNT_DESC("MoscoviumCount", "Number of moscovium atoms", desc_moscovium_count);
    REGISTER_COUNT_DESC("LivermoriumCount", "Number of livermorium atoms", desc_livermorium_count);
    REGISTER_COUNT_DESC("TennessineCount", "Number of tennessine atoms", desc_tennessine_count);
    REGISTER_COUNT_DESC("OganessonCount", "Number of oganesson atoms", desc_oganesson_count);

    /* Heteroatom counts */
    REGISTER_COUNT_DESC("HeteroatomCount", "Non-carbon, non-hydrogen atoms", desc_heteroatom_count);
    REGISTER_COUNT_DESC("HalogenCount", "Number of halogen atoms (F, Cl, Br, I)", desc_halogen_count);

    /* Atom counts */
    REGISTER_COUNT_DESC("AtomCount", "Atoms with atomic number greater than one", desc_atom_count);
    REGISTER_COUNT_DESC("HeavyAtomCount", "Atoms with atomic number greater than one", desc_heavy_atom_count);
    REGISTER_COUNT_DESC("AromaticAtomCount", "Number of aromatic atoms", desc_aromatic_atom_count);

    /* Carbon hybridization */
    REGISTER_COUNT_DESC("SP3CarbonCount", "sp3 hybridized carbons (tetrahedral)", desc_sp3_carbon_count);
    REGISTER_COUNT_DESC("SP2CarbonCount", "sp2 hybridized carbons (trigonal planar)", desc_sp2_carbon_count);
    REGISTER_COUNT_DESC("SPCarbonCount", "sp hybridized carbons (linear)", desc_sp_carbon_count);

    /* Bond counts */
    REGISTER_COUNT_DESC("TotalBondCount", "Bonds between heavy atoms", desc_total_bond_count);
    REGISTER_COUNT_DESC("SingleBondCount", "Single bonds between heavy atoms", desc_single_bond_count);
    REGISTER_COUNT_DESC("DoubleBondCount", "Number of double bonds", desc_double_bond_count);
    REGISTER_COUNT_DESC("TripleBondCount", "Number of triple bonds", desc_triple_bond_count);
    REGISTER_COUNT_DESC("AromaticBondCount", "Number of aromatic bonds", desc_aromatic_bond_count);
    REGISTER_COUNT_DESC("RingBondCount", "Number of bonds in rings", desc_ring_bond_count);
    REGISTER_COUNT_DESC("RotatableBondCount", "Number of rotatable bonds (strict)", desc_rotatable_bond_count);

    /* Ring counts */
    REGISTER_COUNT_DESC("RingCount", "Number of rings (symmetrized SSSR)", desc_ring_count);
    REGISTER_COUNT_DESC("AromaticRingCount", "Number of aromatic rings", desc_aromatic_ring_count);
    REGISTER_COUNT_DESC("AliphaticRingCount", "Number of non-aromatic rings", desc_aliphatic_ring_count);
    REGISTER_COUNT_DESC("HeterocycleCount", "Rings containing heteroatoms", desc_heterocycle_count);
    REGISTER_COUNT_DESC("AromaticHeterocycleCount", "Aromatic rings with heteroatoms", desc_aromatic_heterocycle_count);

    /* Ring size counts */
    REGISTER_COUNT_DESC("Ring3Count", "Number of 3-membered rings", desc_ring3_count);
    REGISTER_COUNT_DESC("Ring4Count", "Number of 4-membered rings", desc_ring4_count);
    REGISTER_COUNT_DESC("Ring5Count", "Number of 5-membered rings", desc_ring5_count);
    REGISTER_COUNT_DESC("Ring6Count", "Number of 6-membered rings", desc_ring6_count);
    REGISTER_COUNT_DESC("LargeRingCount", "Number of 7+ membered rings", desc_large_ring_count);

    /* Connectivity */
    REGISTER_COUNT_DESC("RingAtomCount", "Heavy atoms in rings", desc_ring_atom_count);
    REGISTER_COUNT_DESC("ChainAtomCount", "Heavy atoms not in rings", desc_chain_atom_count);
    REGISTER_COUNT_DESC("TerminalAtomCount", "Heavy atoms with degree 1", desc_terminal_atom_count);
    REGISTER_COUNT_DESC("BranchPointCount", "Atoms with degree >= 3", desc_branch_point_count);
    REGISTER_COUNT_DESC("QuaternaryCarbonCount", "Carbons bonded to four other carbons", desc_quaternary_carbon_count);
    REGISTER_COUNT_DESC("BridgeheadAtomCount", "Ends of shared ring paths of at least two bonds", desc_bridgehead_atom_count);
    REGISTER_COUNT_DESC("SpiroAtomCount", "Spiro junction atoms", desc_spiro_atom_count);

    /* H-bonding */
    REGISTER_COUNT_DESC("HBondDonorCount", "H-bond donors (N, O, S)", desc_hbond_donor_count);
    REGISTER_COUNT_DESC("HBondAcceptorCount", "H-bond acceptors (N, O, S)", desc_hbond_acceptor_count);

    /* Charge */
    REGISTER_COUNT_DESC("FormalChargeCount", "Atoms with formal charge", desc_formal_charge_count);
    REGISTER_COUNT_DESC("PositiveChargeCount", "Atoms with positive charge", desc_positive_charge_count);
    REGISTER_COUNT_DESC("NegativeChargeCount", "Atoms with negative charge", desc_negative_charge_count);
    REGISTER_COUNT_DESC("NetCharge", "Sum of formal charges", desc_net_charge);

    /* Stereochemistry */
    REGISTER_COUNT_DESC("ChiralCenterCount", "Tetrahedral centers with assigned stereochemistry", desc_chiral_center_count);
    REGISTER_COUNT_DESC("StereoDoubleBondCount", "Double bonds with E/Z stereo", desc_stereo_double_bond_count);

    /* Fragments and unsaturation */
    REGISTER_COUNT_DESC("FragmentCount", "Number of disconnected fragments", desc_fragment_count);
    REGISTER_COUNT_DESC("UnsaturationCount", "Degree of unsaturation (DBE)", desc_unsaturation_count);

    /* Amine classification */
    REGISTER_COUNT_DESC("PrimaryAmineCount", "Primary amine groups (-NH2)", desc_primary_amine_count);
    REGISTER_COUNT_DESC("SecondaryAmineCount", "Secondary amine groups (-NH-)", desc_secondary_amine_count);
    REGISTER_COUNT_DESC("TertiaryAmineCount", "Tertiary amine groups (-N<)", desc_tertiary_amine_count);
    REGISTER_COUNT_DESC("AromaticNitrogenCount", "Nitrogen atoms in aromatic rings", desc_aromatic_nitrogen_count);

    /* Functional groups */
    REGISTER_COUNT_DESC("HydroxylCount", "Hydroxyl groups (-OH)", desc_hydroxyl_count);
    REGISTER_COUNT_DESC("CarbonylCount", "Carbonyl groups (C=O)", desc_carbonyl_count);
    REGISTER_COUNT_DESC("CarboxylCount", "Carboxyl groups (-COOH)", desc_carboxyl_count);
    REGISTER_COUNT_DESC("EtherCount", "Ether linkages (non-acyl C-O-C)", desc_ether_count);
    REGISTER_COUNT_DESC("EsterCount", "Ester linkages (C(=O)-O-C, excluding anhydrides)", desc_ester_count);
    REGISTER_COUNT_DESC("AmideCount", "Amide carbonyls (including substituted amides and ureas)", desc_amide_count);
    REGISTER_COUNT_DESC("NitrileCount", "Neutral C#N groups with terminal N", desc_nitrile_count);
    REGISTER_COUNT_DESC("NitroCount", "Nitro groups (-NO2)", desc_nitro_count);
    REGISTER_COUNT_DESC("ThiolCount", "Thiol groups (-SH)", desc_thiol_count);
    REGISTER_COUNT_DESC("SulfoneCount", "Sulfones (C-S(=O)2-C)", desc_sulfone_count);

    /* Carbon types */
    REGISTER_COUNT_DESC("MethylCount", "Methyl groups (-CH3)", desc_methyl_count);
    REGISTER_COUNT_DESC("MethyleneCount", "Methylene groups in chains (-CH2-)", desc_methylene_count);
    REGISTER_COUNT_DESC("MethineCount", "Methine groups (>CH-)", desc_methine_count);
    REGISTER_COUNT_DESC("AliphaticCarbonCount", "Non-aromatic carbon atoms", desc_aliphatic_carbon_count);
    REGISTER_COUNT_DESC("AromaticCarbonCount", "Aromatic carbon atoms", desc_aromatic_carbon_count);

    /* Ring classification */
    REGISTER_COUNT_DESC("Aromatic5RingCount", "5-membered aromatic rings", desc_aromatic5_ring_count);
    REGISTER_COUNT_DESC("Aromatic6RingCount", "6-membered aromatic rings", desc_aromatic6_ring_count);
    REGISTER_COUNT_DESC("SaturatedRingCount", "Fully saturated rings", desc_saturated_ring_count);
    REGISTER_COUNT_DESC("CarbocycleCount", "Carbon-only rings", desc_carbocycle_count);

    /* Degree distribution */
    REGISTER_COUNT_DESC("Degree2AtomCount", "Atoms with 2 heavy neighbors", desc_degree2_atom_count);
    REGISTER_COUNT_DESC("Degree3AtomCount", "Atoms with 3 heavy neighbors", desc_degree3_atom_count);
    REGISTER_COUNT_DESC("Degree4AtomCount", "Atoms with 4 heavy neighbors", desc_degree4_atom_count);

    /* Polarity and acidity */
    REGISTER_COUNT_DESC("PolarAtomCount", "Polar atoms (O, N, S)", desc_polar_atom_count);
    REGISTER_COUNT_DESC("AcidicProtonCount", "Protons on O or N", desc_acidic_proton_count);
    REGISTER_COUNT_DESC("ExplicitHCount", "Separate hydrogen atoms in the input graph", desc_explicit_h_count);
    REGISTER_COUNT_DESC("ConjugatedAtomCount", "Atoms in conjugated systems", desc_conjugated_atom_count);
}


/* Legacy 83-slot layout: ten common elements and 72 other counts.
 * The last slot was always reserved. Use the same functions as the
 * named API, which also offers the rest of the periodic table. */
int descriptors_compute_counts_all(const molecule_t* mol, descriptor_value_t* values) {
    static const descriptor_compute_fn columns[] = {
        desc_carbon_count, desc_hydrogen_count, desc_oxygen_count,
        desc_nitrogen_count, desc_phosphorus_count, desc_sulfur_count,
        desc_chlorine_count, desc_bromine_count, desc_iodine_count,
        desc_fluorine_count, desc_heteroatom_count, desc_halogen_count,
        desc_atom_count, desc_heavy_atom_count, desc_aromatic_atom_count,
        desc_sp3_carbon_count, desc_sp2_carbon_count, desc_sp_carbon_count,
        desc_total_bond_count, desc_single_bond_count, desc_double_bond_count,
        desc_triple_bond_count, desc_aromatic_bond_count, desc_ring_bond_count,
        desc_rotatable_bond_count, desc_ring_count, desc_aromatic_ring_count,
        desc_aliphatic_ring_count, desc_heterocycle_count, desc_aromatic_heterocycle_count,
        desc_ring3_count, desc_ring4_count, desc_ring5_count,
        desc_ring6_count, desc_large_ring_count, desc_ring_atom_count,
        desc_chain_atom_count, desc_terminal_atom_count, desc_branch_point_count,
        desc_quaternary_carbon_count, desc_bridgehead_atom_count, desc_spiro_atom_count,
        desc_hbond_donor_count, desc_hbond_acceptor_count, desc_formal_charge_count,
        desc_positive_charge_count, desc_negative_charge_count, desc_net_charge,
        desc_chiral_center_count, desc_stereo_double_bond_count, desc_fragment_count,
        desc_unsaturation_count, desc_primary_amine_count, desc_secondary_amine_count,
        desc_tertiary_amine_count, desc_aromatic_nitrogen_count, desc_hydroxyl_count,
        desc_carbonyl_count, desc_carboxyl_count, desc_ether_count,
        desc_ester_count, desc_amide_count, desc_nitrile_count,
        desc_nitro_count, desc_thiol_count, desc_sulfone_count,
        desc_methyl_count, desc_methylene_count, desc_methine_count,
        desc_aliphatic_carbon_count, desc_aromatic_carbon_count, desc_aromatic5_ring_count,
        desc_aromatic6_ring_count, desc_saturated_ring_count, desc_carbocycle_count,
        desc_degree2_atom_count, desc_degree3_atom_count, desc_degree4_atom_count,
        desc_polar_atom_count, desc_acidic_proton_count, desc_explicit_h_count,
        desc_conjugated_atom_count,
    };
    _Static_assert(sizeof(columns) / sizeof(*columns) == 82, "legacy count columns");
    if (!mol || !values) return -1;
    for (int i = 0; i < 82; i++) {
        if (columns[i](mol, &values[i]) != CCHEM_OK) return -1;
    }
    values[82].i = 0;
    return 83;
}
