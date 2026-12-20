/* Empirical indices on the heavy-atom graph. The Born, Hansen, HLB and
 * reactivity names are historical. The scores are not measured energies,
 * bulk solubility parameters or quantum chemical calculations. */
#include <math.h>
#include "cache.h"
#include "chemistry.h"
#include "crippen.h"
#include "distances.h"
#include "properties.h"

#define ENERGETIC_COLUMNS(X) \
    X(BornEnergyPotential, "Sum of squared Pauling electronegativity over vdW radius on heavy atoms") \
    X(LocalDipolePotential, "Sum of absolute electronegativity differences on heavy bonds") \
    X(DielectricSaturation, "N,O,F,S count over sum of atomic vdW radii including H") \
    X(PolarizabilityVolume, "Sum of atomic polarizabilities including H") \
    X(MolarRefractivityEnergy, "Wildman-Crippen molar refractivity") \
    X(TotalIonizationPotential, "Sum of atomic first ionization potentials including H") \
    X(TotalElectronAffinity, "Sum of atomic electron affinity weights including H") \
    X(ChemicalHardness, "Atomic sum proxy (IP-EA)/2") \
    X(ElectrophilicityIndex, "Electrophilicity proxy from atomic IP and EA sums") \
    X(AbsoluteElectronegativity, "Atomic sum proxy (IP+EA)/2") \
    X(CavityEnergyProxy, "Squared sum of atomic radii times 0.072") \
    X(HydrophobicSurfaceDensity, "C,Cl,Br,I count over sum of atomic vdW radii including H") \
    X(HydrationEnergyIndex, "Empirical hydration score from fixed elemental weights") \
    X(AmphiphilicMoment, "Absolute difference of mean polar and hydrophobic eccentricities") \
    X(CarbonScaleEntropy, "Sum of log carbon atom masses") \
    X(HansenDispersion, "Dispersion proxy from heavy-atom polarizabilities") \
    X(HansenPolar, "Polarity proxy from electronegativities relative to carbon") \
    X(HansenHBond, "H-bond proxy scoring donors 5 and acceptor-only sites 3") \
    X(CohesiveEnergyDensity, "Squared norm of the three Hansen proxies") \
    X(HLB, "Balance proxy from N,O,F,S mass fraction times 20") \
    X(LinearCenterOfMass, "Mass-weighted mean heavy-atom eccentricity") \
    X(LinearCenterOfPolarity, "Electronegativity-weighted mean heavy-atom eccentricity") \
    X(LinearMomentOfInertia, "Mass-weighted sum of squared deviations of eccentricity") \
    X(PolarDistributionSpread, "Standard deviation of polar atom eccentricity") \
    X(MassDistributionAsymmetry, "Mass-weighted skewness of eccentricity") \
    X(RotationalFreedomCost, "Rotatable bond count times 2.479 per unit molecular weight") \
    X(RigidityPenalty, "Ring atoms plus nonaromatic double bonds per atom including H") \
    X(KierFlexibility, "Kier flexibility Phi, Kappa1 times Kappa2 per heavy atom") \
    X(TerminalMassFraction, "Mass fraction of heavy atoms with one heavy neighbor") \
    X(FoldingPotential, "Compactness proxy, one minus Wiener index relative to linear chains")

#define SLOT(name, text) name,
enum { ENERGETIC_COLUMNS(SLOT) NUM_ENERGETIC_DESCRIPTORS };
#undef SLOT

static bool polar(element_t e) {
    return e == ELEM_N || e == ELEM_O || e == ELEM_F || e == ELEM_S;
}

static double hydration_weight(element_t e) {
    static const double weights[ELEM_Og + 1] = {
        [ELEM_C] = 8.4, [ELEM_N] = -20, [ELEM_O] = -25, [ELEM_F] = -15,
        [ELEM_P] = -10, [ELEM_S] = -5, [ELEM_Cl] = 5, [ELEM_Br] = 7,
        [ELEM_I] = 10, [ELEM_Si] = 5, [ELEM_B] = -5, [ELEM_Se] = 3, [ELEM_As] = 5
    };
    return e >= ELEM_H && e <= ELEM_Og && weights[e] ? weights[e] : NAN;
}

static double radius(const elem_props_t* p) {
    return cbrt(3 * p->vdw / (4 * 3.14159265358979323846));
}

int descriptors_compute_energetic_all(const molecule_t* mol, descriptor_value_t* v) {
    if (!mol || !v) return -1;
    const distance_stats_t* paths = distance_stats(mol);
    if (!paths || kier_flexibility(mol, &v[KierFlexibility]) != CCHEM_OK) return -1;

    int heavy = 0, h = 0, np = 0, nh = 0, rigid = 0, rotors = 0;
    double born = 0, dipole = 0, radii = 0, dispersion = 0, ip = 0, ea = 0;
    double hydration = 0, carbon = 0, polarity = 0, hb = 0;
    double mass = 0, polar_mass = 0, terminal = 0, en = 0;
    double mass_x = 0, en_x = 0, polar_x = 0, hydrophobic_x = 0;
    const elem_props_t* hydrogen = get_elem_props(ELEM_H);
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        h += a->implicit_h_count;
        if (e == ELEM_H) {
            h++;
            continue;
        }
        heavy++;
        const elem_props_t* p = get_elem_props(e);
        double r = radius(p), m = atom_mass(a, false);
        /* Eccentricity is the maximum reachable heavy-atom distance.
         * It replaces the arbitrary SMILES position as a 1D coordinate. */
        double x = paths->eccentricity[i];
        radii += r;
        born += p->en * p->en / r;
        dispersion += p->polz;
        ip += p->ie;
        ea += p->ea;
        hydration += hydration_weight(e);
        if (e == ELEM_C) carbon += log(m);
        polarity += p->en - get_elem_props(ELEM_C)->en;
        if (hbond_donor(mol, a)) hb += 5;
        else if (hbond_acceptor(mol, a)) hb += 3;
        mass += m;
        mass_x += m * x;
        en += p->en;
        en_x += p->en * x;
        if (polar(e)) {
            np++;
            polar_mass += m;
            polar_x += x;
        }
        if (e == ELEM_C || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I) {
            nh++;
            hydrophobic_x += x;
        }
        if (heavy_degree(mol, a) == 1) terminal += m;
        if (a->ring_count) rigid++;
    }
    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* b = &mol->bonds[i];
        element_t a = mol->atoms[b->atom1].element, c = mol->atoms[b->atom2].element;
        if (a == ELEM_H || c == ELEM_H) continue;
        dipole += fabs(get_elem_props(a)->en - get_elem_props(c)->en);
        if (!b->aromatic && b->type == BOND_DOUBLE) rigid++;
        if (strict_rotor(mol, b)) rotors++;
    }
    double weight = molecule_calc_weight(mol);
    radii += h * radius(hydrogen);
    ip += h * hydrogen->ie;
    ea += h * hydrogen->ea;
    double chi = (ip + ea) / 2, hardness = (ip - ea) / 2;
    double center = mass ? mass_x / mass : 0;
    double polar_center = np ? polar_x / np : 0;
    double m2 = 0, m3 = 0, spread = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        double x = paths->eccentricity[i], delta = x - center;
        double inertia = atom_mass(a, false) * delta * delta;
        m2 += inertia;
        m3 += inertia * delta;
        if (polar(a->element)) spread += (x - polar_center) * (x - polar_center);
    }
    double sd = mass ? sqrt(m2 / mass) : 0;
    v[BornEnergyPotential].d = born;
    v[LocalDipolePotential].d = dipole;
    v[DielectricSaturation].d = (heavy + h) ? np / radii : 0;
    v[PolarizabilityVolume].d = dispersion + h * hydrogen->polz;
    v[MolarRefractivityEnergy].d = wc_total(mol).mr;
    v[TotalIonizationPotential].d = ip;
    v[TotalElectronAffinity].d = ea;
    v[ChemicalHardness].d = hardness;
    v[ElectrophilicityIndex].d = hardness ? chi * chi / (2 * hardness) : 0;
    v[AbsoluteElectronegativity].d = chi;
    v[CavityEnergyProxy].d = radii * radii * .072;
    v[HydrophobicSurfaceDensity].d = (heavy + h) ? nh / radii : 0;
    v[HydrationEnergyIndex].d = hydration;
    v[AmphiphilicMoment].d = nh && np ? fabs(hydrophobic_x / nh - polar_center) : 0;
    v[CarbonScaleEntropy].d = carbon;
    v[HansenDispersion].d = dispersion;
    v[HansenPolar].d = polarity;
    v[HansenHBond].d = hb;
    v[CohesiveEnergyDensity].d = dispersion*dispersion + polarity*polarity + hb*hb;
    v[HLB].d = weight ? 20 * polar_mass / weight : 0;
    v[LinearCenterOfMass].d = center;
    v[LinearCenterOfPolarity].d = en ? en_x / en : 0;
    v[LinearMomentOfInertia].d = m2;
    v[PolarDistributionSpread].d = np ? sqrt(spread / np) : 0;
    v[MassDistributionAsymmetry].d = sd > 1e-10 ? m3 / (mass * sd * sd * sd) : 0;
    v[RotationalFreedomCost].d = weight ? 2.479 * rotors / weight : 0;
    v[RigidityPenalty].d = (heavy + h) ? (double)rigid / (heavy + h) : 0;
    v[TerminalMassFraction].d = mass ? terminal / mass : 0;
    v[FoldingPotential].d = paths->linear_wiener ? 1 - (double)paths->wiener / paths->linear_wiener : 0;
    return NUM_ENERGETIC_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_energetic_all, NUM_ENERGETIC_DESCRIPTORS)
#define ACCESSOR(name, text) \
static cchem_status_t energy_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, name, value); \
}
ENERGETIC_COLUMNS(ACCESSOR)

void descriptors_register_energetic(void) {
#define DEF(key, text) { .name = #key, .description = text, .category = DESC_CATEGORY_ENERGETIC, \
    .value_type = DESC_VALUE_DOUBLE, .compute = energy_##key },
    static const descriptor_def_t defs[] = { ENERGETIC_COLUMNS(DEF) };
#undef DEF
    for (int i = 0; i < NUM_ENERGETIC_DESCRIPTORS; i++) descriptor_register(&defs[i]);
}
