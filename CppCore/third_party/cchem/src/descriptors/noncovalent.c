/* Non-covalent molecular recognition & supramolecular interaction descriptors
 * derived directly from the 2D molecular graph (zero calls to other descriptors):
 *
 * 1. Halogen bonding (sigma-hole V_S,max & equatorial belt acceptor potential)
 * 2. Chalcogen bonding (divalent S/Se/Te sigma-holes & 1,4/1,5 S...O/N locks)
 * 3. Pnictogen (P/As/Sb), tetrel sigma-hole & carbonyl pi-hole (Burgi-Dunitz)
 * 4. Aromatic pi-pi stacking, ring quadrupole moment (Q_zz richness/deficiency),
 *    donor-acceptor complementarity, cation-pi, anion-pi & CH-pi interactions
 * 5. Sulfur-pi, orthogonal multipolar C-F...C=O, amide-pi, cation-pi donors &
 *    salt-bridge pharmacophores
 * 6. Metal-binding groups (MBGs), bidentate chelation motifs, CYP450 Type-II
 *    heme-iron coordinating nitrogens & Lewis-acidic centers (B/Si/metals)
 * 7. Hinge-binding HBD-HBA dyads, single-water bridge motifs & multimodal
 *    non-covalent interaction richness
 *
 * Strictly invariant to atom ordering, Kekule representation, and explicit H. */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "fast_linalg.h"
#include "properties.h"
#include "cchem/utils/descriptors.h"

#define NONCOVALENT_COLUMNS(X) \
    X(HalogenBondPotentialSum, DOUBLE, "Sum of halogen sigma-hole electrostatic potentials (kcal/mol proxy)") \
    X(HalogenBondPotentialMax, DOUBLE, "Strongest halogen sigma-hole donor potential (I > Br > Cl; F = 0)") \
    X(HalogenBondStrongCount, INT, "Number of strong halogen-bond sigma-hole donors (V_sigma >= 15)") \
    X(HalogenBeltAcceptorSum, DOUBLE, "Sum of equatorial negative halogen belt acceptor potentials") \
    X(ChalcogenBondDonorCount, INT, "Number of divalent S/Se/Te chalcogen-bond donor atoms") \
    X(ChalcogenBondPotentialSum, DOUBLE, "Sum of directional divalent S/Se/Te chalcogen sigma-hole potentials") \
    X(ChalcogenBondPotentialMax, DOUBLE, "Strongest single chalcogen sigma-hole donor potential") \
    X(IntramolChalcogenLockCount, INT, "Divalent S/Se/Te and N/O acceptor pairs 3 or 4 bonds apart outside small rings") \
    X(PnictogenBondPotential, DOUBLE, "Sum of trivalent P/As/Sb pnictogen sigma-hole potentials") \
    X(TetrelSigmaHoleCount, INT, "Number of electron-depleted tetrel (C/Si/Ge/Sn) sigma-hole centers") \
    X(PiHoleCarbonylPotential, DOUBLE, "Sum of trigonal carbonyl/imine/nitro pi-hole (n->pi*) potentials") \
    X(PiStackingPotentialSum, DOUBLE, "Total polarizable aromatic pi-pi stacking capacity") \
    X(AromaticQuadrupoleMaxRich, DOUBLE, "Most electron-rich aromatic ring pi-face quadrupole index") \
    X(AromaticQuadrupoleMaxPoor, DOUBLE, "Most electron-poor aromatic ring pi-face quadrupole deficiency") \
    X(PiDonorAcceptorComplementarity, DOUBLE, "Max intramolecular aromatic ring quadrupole contrast (rich - poor)") \
    X(CationPiBinderPotential, DOUBLE, "Total electron-rich aromatic cation-pi binding potential") \
    X(AnionPiBinderPotential, DOUBLE, "Total electron-poor aromatic anion-pi binding potential") \
    X(CHPiDonorPotential, DOUBLE, "Polarized/activated C-H...pi interaction donor potential") \
    X(SulfurPiInteractionSites, INT, "Divalent sulfur/thiol centers capable of S...pi dispersion binding") \
    X(MultipolarFluorineCount, INT, "Fluorine atoms capable of orthogonal C-F...C=O multipolar binding") \
    X(AmidePiStackingPotential, DOUBLE, "Planar amide/urea/carbamate pi-surface stacking potential") \
    X(CationPiDonorCount, INT, "Cationic/protonatable N groups capable of cation-pi donation") \
    X(SaltBridgePotentialCount, INT, "Strong ionizable acid + base centers forming salt bridges") \
    X(MetalBindingGroupCount, INT, "Classic metalloenzyme metal-binding groups (Zn/Fe/Mg MBGs)") \
    X(BidentateChelateMotifCount, INT, "5- and 6-membered bidentate O/N/S metal-chelation donor pairs") \
    X(HemeIronCoordNitrogenCount, INT, "Sterically accessible aromatic sp2 =N- CYP heme-iron coordinators") \
    X(LewisAcidCenterCount, INT, "Empty-orbital Lewis-acidic centers (boronic acids, reactive Si/metals)") \
    X(DonorAcceptorDyadCount, INT, "Distinct donor-acceptor pairs at a distance of 2 or 3 bonds") \
    X(WaterBridgePotentialCount, INT, "Distinct H-bonding site pairs at a distance of 4 or 5 bonds") \
    X(NonCovalentInteractionRichness, DOUBLE, "Fraction of 10 distinct non-covalent binding modalities active [0,1]")

enum {
#define ENUM_ENTRY(col, type, text) NC_##col,
    NONCOVALENT_COLUMNS(ENUM_ENTRY)
#undef ENUM_ENTRY
    NUM_NONCOVALENT_DESCRIPTORS
};

typedef struct {
    descriptor_value_t values[NUM_NONCOVALENT_DESCRIPTORS];
} noncovalent_cache_t;

/* ============================================================================
 * Self-Contained Electronic & Structural Helpers
 * ============================================================================ */

static double safe_pauling(element_t e) {
    double x = get_elem_props(e)->en;
    return (isfinite(x) && x > 0.0) ? x : 2.55;
}

static bool is_carbonyl_c(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_C || a->aromatic) return false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        const atom_t* nb = &mol->atoms[a->neighbors[k]];
        if (!b->aromatic && b->type == BOND_DOUBLE && nb->element == ELEM_O) return true;
    }
    return false;
}

static bool is_nitro_n(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_N) return false;
    int ox = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        const atom_t* nb = &mol->atoms[a->neighbors[k]];
        if (nb->element == ELEM_O && heavy_degree(mol, nb) == 1) ox++;
    }
    return ox >= 2;
}

static bool is_cyano_c(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_C || a->aromatic) return false;
    for (int k = 0; k < a->num_neighbors; k++) {
        if (mol->bonds[a->neighbor_bonds[k]].type == BOND_TRIPLE &&
            mol->atoms[a->neighbors[k]].element == ELEM_N) {
            return true;
        }
    }
    return false;
}

static bool is_cf3_c(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_C || a->aromatic || attached_h(mol, a) > 0) return false;
    int nf = 0;
    for (int k = 0; k < a->num_neighbors; k++) {
        if (mol->atoms[a->neighbors[k]].element == ELEM_F) nf++;
    }
    return nf >= 3;
}

static bool is_amide_n(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_N || a->aromatic || a->charge > 0) return false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        if (bond_get_order(b) == 1 &&
            (is_carbonyl_c(mol, a->neighbors[k]) || is_sulfonyl_sulfur(mol, a->neighbors[k]))) {
            return true;
        }
    }
    return false;
}

/* Electronic substituent effect (Hammett-like, positive = electron-donating,
 * negative = electron-withdrawing) of exocyclic neighbor nb attached to ring atom. */
static double substituent_electronic_shift(const molecule_t* mol, int nb) {
    const atom_t* a = &mol->atoms[nb];
    element_t e = a->element;
    if (e == ELEM_F)  return -0.40;
    if (e == ELEM_Cl) return -0.25;
    if (e == ELEM_Br) return -0.25;
    if (e == ELEM_I)  return -0.22;
    if (e == ELEM_N) {
        if (is_nitro_n(mol, nb)) return -0.80;
        if (a->charge > 0) return -0.85;
        if (is_amide_n(mol, nb)) return +0.15;
        if (!a->aromatic) return +0.75; /* -NH2 / -NR2 strong EDG */
        return +0.20;
    }
    if (e == ELEM_O) {
        if (a->charge < 0) return +0.90; /* phenolate -O- */
        /* Ester Ar-O-C(=O)R is much weaker EDG than phenol/ether */
        for (int k = 0; k < a->num_neighbors; k++) {
            if (is_carbonyl_c(mol, a->neighbors[k])) return +0.10;
        }
        return +0.55; /* -OH / -OR strong EDG */
    }
    if (e == ELEM_S) {
        int oxo = oxo_groups(mol, a).count;
        if (oxo >= 2) return -0.65;
        if (oxo == 1) return -0.50;
        return +0.20; /* -SR / -SH mild EDG */
    }
    if (e == ELEM_C) {
        if (is_cyano_c(mol, nb)) return -0.65;
        if (is_cf3_c(mol, nb)) return -0.55;
        if (is_carbonyl_c(mol, nb)) return -0.45;
        if (a->aromatic) return 0.0; /* aryl neutral */
        /* Check -CCl3 / -CHF2 */
        int hal = 0;
        for (int k = 0; k < a->num_neighbors; k++) {
            element_t ne = mol->atoms[a->neighbors[k]].element;
            if (ne == ELEM_F || ne == ELEM_Cl || ne == ELEM_Br) hal++;
        }
        if (hal >= 2) return -0.40;
        return +0.15; /* alkyl mild EDG */
    }
    if (e == ELEM_P) return -0.35;
    if (e == ELEM_B) return -0.20;
    return 0.0;
}

/* Ring-level pi-electronic richness (quadrupole proxy Q_zz):
 * > 0: electron-rich negative pi-face (cation-pi binder: indole, phenol, benzene)
 * < 0: electron-poor positive pi-face (anion-pi binder: C6F6, triazine, pyrimidine) */
static double aromatic_ring_richness(const molecule_t* mol, int ring_idx) {
    const ring_t* ring = &mol->rings[ring_idx];
    double base = 1.00; /* Benzene baseline */
    int aza_n = 0;
    int pyrrole_n = 0;
    int ring_o = 0;
    int ring_s = 0;

    for (int k = 0; k < ring->size; k++) {
        const atom_t* a = &mol->atoms[ring->atoms[k]];
        if (a->element == ELEM_N) {
            if (a->charge > 0) aza_n += 2; /* pyridinium very electron-poor */
            else if (a->pi_electrons == 2 || attached_h(mol, a) > 0) pyrrole_n++;
            else aza_n++;
        } else if (a->element == ELEM_O) {
            ring_o++;
        } else if (a->element == ELEM_S || a->element == ELEM_Se) {
            ring_s++;
        }
    }

    if (ring->size == 5) {
        base = 0.0;
        base += 1.80 * pyrrole_n + 1.20 * ring_o + 1.15 * ring_s - 0.90 * aza_n;
    } else {
        base = 1.00 - 0.85 * aza_n + 0.30 * pyrrole_n;
    }

    /* Exocyclic substituent electronic effects */
    double sub_sum = 0.0;
    for (int k = 0; k < ring->size; k++) {
        int ai = ring->atoms[k];
        const atom_t* a = &mol->atoms[ai];
        for (int j = 0; j < a->num_neighbors; j++) {
            int nb = a->neighbors[j];
            if (mol->atoms[nb].element == ELEM_H) continue;
            bool in_r = false;
            for (int m = 0; m < ring->size; m++) {
                if (ring->atoms[m] == nb) { in_r = true; break; }
            }
            if (in_r) continue;
            sub_sum += substituent_electronic_shift(mol, nb);
        }
    }
    /* All increments are hundredths. A zero sum must keep its sign
     * classification when the ring is traversed in a different order. */
    return round((base + sub_sum) * 100.0) / 100.0;
}

/* Inductive EWG activation around attachment carbon c_idx (excluding donor x_idx) */
static double ewg_activation_at(const molecule_t* mol, int c_idx, int x_idx) {
    const atom_t* c = &mol->atoms[c_idx];
    double act = 0.0;
    /* Direct neighbors of c (alpha inductive effect) */
    for (int k = 0; k < c->num_neighbors; k++) {
        int nb = c->neighbors[k];
        if (nb == x_idx || mol->atoms[nb].element == ELEM_H) continue;
        double d_en = safe_pauling(mol->atoms[nb].element) - 2.55;
        if (d_en > 0.0) act += 4.5 * d_en;
        if (mol->atoms[nb].charge > 0) act += 6.0;
    }
    /* If c is in an aromatic ring, incorporate ring electron-deficiency! */
    if (c->aromatic && c->ring_count > 0) {
        double worst_def = 0.0;
        for (int r = 0; r < mol->num_rings; r++) {
            const ring_t* ring = &mol->rings[r];
            if (!ring->aromatic) continue;
            bool in_r = false;
            for (int k = 0; k < ring->size; k++) {
                if (ring->atoms[k] == c_idx) { in_r = true; break; }
            }
            if (!in_r) continue;
            double rich = aromatic_ring_richness(mol, r);
            /* Shift relative to benzene (+1.0): electron-poor rings boost sigma-hole */
            double def = 1.0 - rich;
            if (def > worst_def) worst_def = def;
        }
        act += 5.0 * worst_def;
    }
    return act;
}

static bool share_small_ring(const molecule_t* mol, int u, int w, int max_size) {
    if (mol->atoms[u].ring_count == 0 || mol->atoms[w].ring_count == 0) return false;
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->size > max_size) continue;
        bool hu = false, hw = false;
        for (int k = 0; k < ring->size; k++) {
            if (ring->atoms[k] == u) hu = true;
            if (ring->atoms[k] == w) hw = true;
        }
        if (hu && hw) return true;
    }
    return false;
}

static bool is_divalent_chalcogen(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->element != ELEM_S && a->element != ELEM_Se && a->element != ELEM_Te) return false;
    if (a->charge != 0) return false;
    if (heavy_degree(mol, a) != 2 || attached_h(mol, a) != 0) return false;
    for (int k = 0; k < a->num_neighbors; k++) {
        const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
        if (!b->aromatic && bond_get_order(b) != 1) return false;
    }
    return true;
}

static bool is_lewis_base_donor_atom(const molecule_t* mol, int idx) {
    const atom_t* a = &mol->atoms[idx];
    if (a->charge > 0) return false;
    if (a->element == ELEM_O) return !a->aromatic;
    if (a->element == ELEM_N) {
        if (is_nitro_n(mol, idx)) return false;
        if (a->aromatic) return a->pi_electrons == 1 && attached_h(mol, a) == 0;
        return !is_amide_n(mol, idx);
    }
    if (a->element == ELEM_S) {
        return !a->aromatic && (is_divalent_chalcogen(mol, idx) ||
                                (heavy_degree(mol, a) == 1 && (attached_h(mol, a) == 1 || a->charge == -1)));
    }
    return false;
}

/* ============================================================================
 * Main Self-Contained Computation
 * ============================================================================ */

static cchem_status_t compute_noncovalent(const molecule_t* mol, noncovalent_cache_t* cache) {
    memset(cache, 0, sizeof(*cache));
    descriptor_value_t* v = cache->values;
    int natoms = mol->num_atoms;
    if (natoms <= 0) return CCHEM_OK;

    fast_graph_t* g = fast_graph_get(mol);
    if (!g || !fast_graph_ensure_bfs(g)) return CCHEM_ERROR_MEMORY;
    if (g->n <= 0) return CCHEM_OK;
    int heavy = g->n;
    const int* a2h = g->a2h;
    const int* h2a = g->h2a;
    const int16_t* dist = g->dist;

    /* ---- 1. Halogen, Chalcogen, Pnictogen, Tetrel & Pi-Hole ---- */
    double xb_sum = 0.0, xb_max = 0.0, xb_belt = 0.0;
    int xb_strong = 0;
    int ch_cnt = 0;
    double ch_sum = 0.0, ch_max = 0.0;
    int ch_locks = 0;
    double pn_sum = 0.0;
    int tetrel_cnt = 0;
    double pihole_sum = 0.0;

    double chpi_sum = 0.0;
    int s_pi_cnt = 0;
    int mp_f_cnt = 0;
    double amide_pi = 0.0;
    int catpi_donor = 0;
    int salt_bridge = 0;
    int mbg_cnt = 0;
    int heme_n = 0;
    int lewis_acid = 0;
    int has_hbond = 0;

    for (int i = 0; i < natoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        if (e == ELEM_H) continue;
        int hdeg = heavy_degree(mol, a);
        int hatt = attached_h(mol, a);

        if (hbond_donor(mol, a) || hbond_acceptor(mol, a)) has_hbond = 1;

        /* 1a. Halogen bonding (sigma-hole & negative belt) */
        if ((e == ELEM_F || e == ELEM_Cl || e == ELEM_Br || e == ELEM_I) &&
            hdeg == 1 && a->charge == 0) {
            int c_idx = -1;
            for (int k = 0; k < a->num_neighbors; k++) {
                if (mol->atoms[a->neighbors[k]].element != ELEM_H) { c_idx = a->neighbors[k]; break; }
            }
            if (c_idx >= 0) {
                int hyb = local_hybridization(mol, &mol->atoms[c_idx]);
                double act = ewg_activation_at(mol, c_idx, i);
                double vs = 0.0;
                if (e == ELEM_I) {
                    double base = (hyb == 1) ? 36.0 : (hyb == 2 ? 26.0 : 18.0);
                    vs = fmax(0.0, base + act);
                    xb_belt += fmax(0.5, 4.0 - 0.15 * act);
                } else if (e == ELEM_Br) {
                    double base = (hyb == 1) ? 28.0 : (hyb == 2 ? 19.0 : 12.0);
                    vs = fmax(0.0, base + 0.85 * act);
                    xb_belt += fmax(1.0, 6.0 - 0.15 * act);
                } else if (e == ELEM_Cl) {
                    double base = (hyb == 1) ? 18.0 : (hyb == 2 ? 11.0 : 5.0);
                    vs = fmax(0.0, base + 0.70 * act);
                    xb_belt += fmax(1.5, 8.5 - 0.15 * act);
                } else { /* ELEM_F: no classical sigma-hole, strong negative belt & multipolar F */
                    xb_belt += fmax(3.0, 12.0 - 0.15 * act);
                    /* Multipolar C-F...C=O (aromatic, sp2, or polyfluoro CF2/CF3) */
                    const atom_t* ca = &mol->atoms[c_idx];
                    int f_on_c = 0;
                    for (int k = 0; k < ca->num_neighbors; k++) {
                        if (mol->atoms[ca->neighbors[k]].element == ELEM_F) f_on_c++;
                    }
                    if (ca->aromatic || hyb <= 2 || f_on_c >= 2) mp_f_cnt++;
                }
                if (vs > 0.0) {
                    xb_sum += vs;
                    if (vs > xb_max) xb_max = vs;
                    if (vs >= 15.0) xb_strong++;
                }
            }
        }

        /* 1b. Chalcogen bonding (divalent S/Se/Te: 2 directional sigma-holes + S-pi) */
        if (is_divalent_chalcogen(mol, i)) {
            ch_cnt++;
            if (e == ELEM_S) s_pi_cnt++;
            double base = (e == ELEM_Te) ? 34.0 : (e == ELEM_Se ? 24.0 : 15.0);
            for (int k = 0; k < a->num_neighbors; k++) {
                int nb = a->neighbors[k];
                if (mol->atoms[nb].element == ELEM_H) continue;
                /* Sigma-hole opposite the (i - nb) bond is activated by EWG power of nb */
                double act = 4.0 * (safe_pauling(mol->atoms[nb].element) - 2.55) +
                             0.5 * ewg_activation_at(mol, nb, i);
                double vs = fmax(2.0, base + act);
                ch_sum += vs;
                if (vs > ch_max) ch_max = vs;
            }
            /* Intramolecular 1,4 (d=3) & 1,5 (d=4) S/Se...O or S/Se...N locks */
            int hu = a2h[i];
            const int16_t* du = dist + (size_t)hu * (size_t)heavy;
            for (int hw = 0; hw < heavy; hw++) {
                int d = du[hw];
                if (d != 3 && d != 4) continue;
                int wi = h2a[hw];
                const atom_t* wa = &mol->atoms[wi];
                if (wa->element != ELEM_O && wa->element != ELEM_N) continue;
                if (!hbond_acceptor(mol, wa)) continue;
                if (share_small_ring(mol, i, wi, 6)) continue;
                ch_locks++;
            }
        } else if (thiol_site(mol, a)) {
            s_pi_cnt++; /* Free thiol -SH can form S-pi & metal binding */
            mbg_cnt++;
        }

        /* 1c. Pnictogen bonding (trivalent uncharged P/As/Sb) */
        if ((e == ELEM_P || e == ELEM_As || e == ELEM_Sb) && a->charge == 0 &&
            !a->aromatic && hdeg == 3) {
            bool has_dbl_o = false;
            double ewg = 0.0;
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (b->type == BOND_DOUBLE && nb->element == ELEM_O) has_dbl_o = true;
                double d_en = safe_pauling(nb->element) - 2.55;
                if (d_en > 0.0) ewg += 5.0 * d_en;
            }
            if (!has_dbl_o) {
                double base = (e == ELEM_Sb) ? 24.0 : (e == ELEM_As ? 18.0 : 12.0);
                pn_sum += base + ewg;
            }
        }

        /* 1d. Tetrel sigma-hole centers (activated C / Si / Ge / Sn) */
        if (e == ELEM_C && !a->aromatic && a->num_neighbors + a->implicit_h_count == 4) {
            int ewg_nbs = 0;
            bool in_3ring = false;
            for (int k = 0; k < a->num_neighbors; k++) {
                element_t ne = mol->atoms[a->neighbors[k]].element;
                if (ne == ELEM_F || ne == ELEM_Cl || ne == ELEM_Br ||
                    ne == ELEM_O || ne == ELEM_N) {
                    ewg_nbs++;
                }
            }
            for (int r = 0; r < mol->num_rings; r++) {
                if (mol->rings[r].size == 3) {
                    for (int k = 0; k < 3; k++) {
                        if (mol->rings[r].atoms[k] == i) in_3ring = true;
                    }
                }
            }
            if (ewg_nbs >= 2 || (in_3ring && ewg_nbs >= 1)) tetrel_cnt++;
        } else if (e == ELEM_Si || e == ELEM_Ge || e == ELEM_Sn) {
            for (int k = 0; k < a->num_neighbors; k++) {
                element_t ne = mol->atoms[a->neighbors[k]].element;
                if (ne == ELEM_F || ne == ELEM_Cl || ne == ELEM_O || ne == ELEM_N) {
                    tetrel_cnt++;
                    break;
                }
            }
        }

        /* 1e. Pi-hole (Burgi-Dunitz) above carbonyls, imines, cyanides & nitro groups */
        if (e == ELEM_C && is_carbonyl_c(mol, i)) {
            double ph = 14.0;
            int n_nbs = 0, o_single = 0, hal_nbs = 0, c_nbs = 0, h_nbs = hatt;
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (b->type == BOND_DOUBLE && nb->element == ELEM_O) continue;
                if (nb->element == ELEM_N) n_nbs++;
                else if (nb->element == ELEM_O) o_single++;
                else if (nb->element == ELEM_F || nb->element == ELEM_Cl || nb->element == ELEM_Br) hal_nbs++;
                else if (nb->element == ELEM_C) c_nbs++;
            }
            if (hal_nbs >= 1) ph = 24.0;          /* Acyl halide: very strong pi-hole */
            else if (h_nbs >= 1 && n_nbs == 0 && o_single == 0) ph = 18.0; /* Aldehyde */
            else if (n_nbs >= 2) ph = 6.0;        /* Urea: resonance-quenched */
            else if (n_nbs == 1) ph = 9.0;        /* Amide */
            else if (o_single >= 1) ph = 12.0;    /* Ester / acid */
            else if (c_nbs >= 2) ph = 14.0;       /* Ketone */
            pihole_sum += ph;
            /* Planar amide/urea/carbamate pi-stacking surface */
            if (n_nbs >= 1) amide_pi += (n_nbs >= 2 ? 1.4 : 1.0);
        } else if (e == ELEM_N && is_nitro_n(mol, i)) {
            pihole_sum += 20.0; /* Strong nitro pi-hole */
        } else if (e == ELEM_C && is_cyano_c(mol, i)) {
            pihole_sum += 16.0; /* Cyano pi-hole */
        }

        /* 1f. CH-pi donor potential (polarized C-H hydrogens) */
        if (e == ELEM_C && hatt > 0) {
            double w = 0.0;
            if (local_hybridization(mol, a) == 1) {
                w = 1.6; /* Terminal alkyne C#CH: strongest CH-pi donor */
            } else if (a->aromatic) {
                w = 0.45;
                for (int k = 0; k < a->num_neighbors; k++) {
                    const atom_t* nb = &mol->atoms[a->neighbors[k]];
                    if (nb->element == ELEM_N && nb->aromatic && nb->pi_electrons == 1) {
                        w = 0.90; /* Electron-poor aza-aromatic cH */
                        break;
                    }
                }
            } else {
                /* Polarized aliphatic C-H alpha to [N+], C=O, O, N, F, Cl, CN, SO2 */
                double pol = 0.0;
                for (int k = 0; k < a->num_neighbors; k++) {
                    int nbi = a->neighbors[k];
                    const atom_t* nb = &mol->atoms[nbi];
                    if (nb->element == ELEM_H) continue;
                    if (nb->element == ELEM_N && nb->charge > 0) pol += 1.0;
                    else if (nb->element == ELEM_F || nb->element == ELEM_Cl) pol += 0.65;
                    else if (nb->element == ELEM_O || nb->element == ELEM_N) pol += 0.35;
                    else if (is_carbonyl_c(mol, nbi) || is_cyano_c(mol, nbi) ||
                             is_sulfonyl_sulfur(mol, nbi)) pol += 0.50;
                }
                if (pol > 0.0) w = fmin(1.2, pol);
            }
            if (w > 0.0) chpi_sum += w * (double)hatt;
        }

        /* 1g. Cation-pi donor & Salt-bridge centers */
        if (cationic_nitrogen_site(mol, a)) {
            catpi_donor++;
            salt_bridge++;
        }
        /* One site per oxoacid center, including the conjugate base. */
        if ((e == ELEM_C || e == ELEM_P || e == ELEM_S) && has_acidic_oxygen(mol, a)) {
            salt_bridge++;
            mbg_cnt++;
        }

        /* 1h. Additional Metal-Binding Groups (primary sulfonamide, hydroxamic, phenol-ortho-OH) */
        if (e == ELEM_N && !a->aromatic && hdeg == 1 && hatt == 2) {
            for (int k = 0; k < a->num_neighbors; k++) {
                if (is_sulfonyl_sulfur(mol, a->neighbors[k])) { mbg_cnt++; break; } /* -SO2NH2 (CA inhibitor) */
            }
        }
        if (e == ELEM_N && is_amide_n(mol, i)) {
            for (int k = 0; k < a->num_neighbors; k++) {
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (nb->element == ELEM_O && heavy_degree(mol, nb) == 1 &&
                    (attached_h(mol, nb) >= 1 || nb->charge == -1)) {
                    mbg_cnt++; /* Hydroxamic acid -C(=O)-NH-OH (HDAC/MMP MBG) */
                    break;
                }
            }
        }

        /* 1i. CYP450 Type-II Heme-Iron coordinating aromatic =N- */
        if (e == ELEM_N && a->aromatic && a->charge == 0 && a->pi_electrons == 1 &&
            hatt == 0 && hdeg == 2) {
            /* Steric accessibility: at most 1 ortho ring neighbor has an exocyclic substituent */
            int ortho_sub = 0;
            for (int k = 0; k < a->num_neighbors; k++) {
                const bond_t* b = &mol->bonds[a->neighbor_bonds[k]];
                const atom_t* nb = &mol->atoms[a->neighbors[k]];
                if (b->in_ring && heavy_degree(mol, nb) >= 3) ortho_sub++;
            }
            if (ortho_sub <= 1) {
                heme_n++;
                /* Imidazole / triazole 5-ring =N- is also a prime metalloenzyme MBG */
                for (int r = 0; r < mol->num_rings; r++) {
                    const ring_t* ring = &mol->rings[r];
                    if (ring->size == 5 && ring->aromatic) {
                        bool in_r = false;
                        for (int k = 0; k < 5; k++) if (ring->atoms[k] == i) in_r = true;
                        if (in_r) { mbg_cnt++; break; }
                    }
                }
            }
        }

        /* 1j. Lewis-acidic centers (trigonal boron, reactive Si, metals) */
        if (e == ELEM_B && !a->aromatic && a->num_neighbors + a->implicit_h_count <= 3) {
            lewis_acid++;
        } else if (e == ELEM_Al || e == ELEM_Zn || e == ELEM_Fe || e == ELEM_Mg ||
                   e == ELEM_Cu || e == ELEM_Pt || e == ELEM_Pd || e == ELEM_Ru ||
                   e == ELEM_Ti || e == ELEM_Ga) {
            lewis_acid++;
        }
    }

    /* ---- 2. Aromatic Ring Pi-Stacking & Quadrupole Moment Analysis ---- */
    double pi_stack_sum = 0.0;
    double max_rich = 0.0;
    double max_poor = 0.0;
    double min_q = 1e9, max_q = -1e9;
    int arom_ring_count = 0;
    double catpi_bind = 0.0;
    double anpi_bind = 0.0;

    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (!ring->aromatic) continue;
        arom_ring_count++;
        double q = aromatic_ring_richness(mol, r);
        double size_w = (double)ring->size / 6.0;

        /* Polarizable pi-stacking capacity (increases with ring polarizability & fusion) */
        double ring_polz = 0.0;
        int fused_atoms = 0;
        for (int k = 0; k < ring->size; k++) {
            const atom_t* ra = &mol->atoms[ring->atoms[k]];
            double p = get_elem_props(ra->element)->polz;
            ring_polz += isfinite(p) ? p : 1.67;
            if (ra->ring_count >= 2) fused_atoms++;
        }
        pi_stack_sum += (ring_polz / 10.0) * (1.0 + 0.15 * (double)fused_atoms);

        if (q > max_q) max_q = q;
        if (q < min_q) min_q = q;
        if (q > max_rich) max_rich = q;
        if (-q > max_poor) max_poor = -q;
        if (q > 0.0) catpi_bind += q * size_w;
        if (q < 0.0) anpi_bind += (-q) * size_w;
    }
    double pi_comp = (arom_ring_count >= 2 && max_q > min_q) ? (max_q - min_q) : 0.0;

    /* Tetrazole ring counts as salt bridge & MBG */
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->size == 5 && ring->aromatic) {
            int nc = 0, nh = 0;
            for (int k = 0; k < 5; k++) {
                const atom_t* a = &mol->atoms[ring->atoms[k]];
                if (a->element == ELEM_N) {
                    nc++;
                    if (attached_h(mol, a) >= 1 || a->charge == -1) nh++;
                }
            }
            if (nc == 4 && nh >= 1) { salt_bridge++; mbg_cnt++; }
        }
    }

    /* ---- 3. Pairwise Recognition Motifs (Bidentate Chelation, Dyads, Water Bridges) ---- */
    int bidentate = 0;
    int dyads = 0;
    int water_bridges = 0;

    for (int hu = 0; hu < heavy; hu++) {
        int ui = h2a[hu];
        bool u_lb = is_lewis_base_donor_atom(mol, ui);
        bool u_hbd = hbond_donor(mol, &mol->atoms[ui]);
        bool u_hba = hbond_acceptor(mol, &mol->atoms[ui]);
        bool u_hb = u_hbd || u_hba;
        const int16_t* du = dist + (size_t)hu * (size_t)heavy;

        for (int hw = hu + 1; hw < heavy; hw++) {
            int d = du[hw];
            if (d < 2 || d > 5) continue;
            int wi = h2a[hw];

            /* Bidentate metal chelation: O/N/S donor pairs at d=3 (5-ring) or d=4 (6-ring) */
            if ((d == 3 || d == 4) && u_lb && is_lewis_base_donor_atom(mol, wi) &&
                !share_small_ring(mol, ui, wi, 6)) {
                bidentate++;
            }

            /* Hinge-binding HBD-HBA dyads at d=2 or d=3 */
            bool w_hbd = hbond_donor(mol, &mol->atoms[wi]);
            bool w_hba = hbond_acceptor(mol, &mol->atoms[wi]);
            if ((d == 2 || d == 3) && ((u_hbd && w_hba) || (w_hbd && u_hba))) {
                dyads++;
            }

            /* Single-water bridge motif: polar H-bonding pairs at d=4 or d=5 */
            if ((d == 4 || d == 5) && u_hb && (w_hbd || w_hba)) {
                water_bridges++;
            }
        }
    }

    /* ---- 4. Non-Covalent Interaction Richness (10 orthogonal modalities) ---- */
    int modalities = 0;
    if (has_hbond) modalities++;
    if (xb_sum > 0.0) modalities++;
    if (ch_cnt > 0) modalities++;
    if (catpi_bind > 0.0) modalities++;
    if (anpi_bind > 0.0) modalities++;
    if (s_pi_cnt > 0) modalities++;
    if (mp_f_cnt > 0) modalities++;
    if (amide_pi > 0.0) modalities++;
    if (mbg_cnt > 0 || bidentate > 0) modalities++;
    if (salt_bridge > 0) modalities++;

    v[NC_HalogenBondPotentialSum].d = xb_sum;
    v[NC_HalogenBondPotentialMax].d = xb_max;
    v[NC_HalogenBondStrongCount].i = xb_strong;
    v[NC_HalogenBeltAcceptorSum].d = xb_belt;

    v[NC_ChalcogenBondDonorCount].i = ch_cnt;
    v[NC_ChalcogenBondPotentialSum].d = ch_sum;
    v[NC_ChalcogenBondPotentialMax].d = ch_max;
    v[NC_IntramolChalcogenLockCount].i = ch_locks;

    v[NC_PnictogenBondPotential].d = pn_sum;
    v[NC_TetrelSigmaHoleCount].i = tetrel_cnt;
    v[NC_PiHoleCarbonylPotential].d = pihole_sum;

    v[NC_PiStackingPotentialSum].d = pi_stack_sum;
    v[NC_AromaticQuadrupoleMaxRich].d = max_rich;
    v[NC_AromaticQuadrupoleMaxPoor].d = max_poor;
    v[NC_PiDonorAcceptorComplementarity].d = pi_comp;
    v[NC_CationPiBinderPotential].d = catpi_bind;
    v[NC_AnionPiBinderPotential].d = anpi_bind;
    v[NC_CHPiDonorPotential].d = chpi_sum;

    v[NC_SulfurPiInteractionSites].i = s_pi_cnt;
    v[NC_MultipolarFluorineCount].i = mp_f_cnt;
    v[NC_AmidePiStackingPotential].d = amide_pi;
    v[NC_CationPiDonorCount].i = catpi_donor;
    v[NC_SaltBridgePotentialCount].i = salt_bridge;

    v[NC_MetalBindingGroupCount].i = mbg_cnt;
    v[NC_BidentateChelateMotifCount].i = bidentate;
    v[NC_HemeIronCoordNitrogenCount].i = heme_n;
    v[NC_LewisAcidCenterCount].i = lewis_acid;

    v[NC_DonorAcceptorDyadCount].i = dyads;
    v[NC_WaterBridgePotentialCount].i = water_bridges;
    v[NC_NonCovalentInteractionRichness].d = (double)modalities / 10.0;
    return CCHEM_OK;
}

static cchem_status_t noncovalent_value(const molecule_t* mol, int index,
                                        descriptor_value_t* value) {
    static _Thread_local noncovalent_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;

    if (!mol || !value || index < 0 || index >= NUM_NONCOVALENT_DESCRIPTORS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        cchem_status_t status = compute_noncovalent(mol, &cache);
        if (status != CCHEM_OK) return status;
        owner = mol;
        generation = token;
    }
    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_nc_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return noncovalent_value(mol, NC_##col, value); \
}
NONCOVALENT_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_noncovalent(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_nc_##col },
    static const descriptor_def_t defs[] = { NONCOVALENT_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_NONCOVALENT_DESCRIPTORS,
                   "Non-covalent descriptor count mismatch");
    for (int i = 0; i < NUM_NONCOVALENT_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
