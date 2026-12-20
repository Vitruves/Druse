/* Abraham solute parameters, Platts, Butina, Abraham & Hersey,
 * J. Chem. Inf. Comput. Sci. 39 (1999) 835-845, doi:10.1021/ci980339t.
 *
 * Native group contributions on the perceived molecular graph. Use
 * PaDEL's six-column convention. These are fragment estimates, not
 * experimental solvation measurements. The published increments have
 * three decimal places. Sum integer thousandths for order independence.
 */
#include <stdlib.h>
#include "cache.h"
#include "chemistry.h"
#include "../canonicalizer/aromaticity.h"

/* In the fragment definitions aromatic and aliphatic atoms are distinct.
 * Negative types denote aromatic atoms, 0 is an element wildcard. */
enum {
    C = ELEM_C, N = ELEM_N, O = ELEM_O, S = ELEM_S, P = ELEM_P,
    F = ELEM_F, Cl = ELEM_Cl, Br = ELEM_Br, Iod = ELEM_I,
    ArC = -ELEM_C, ArN = -ELEM_N, ArO = -ELEM_O, ArS = -ELEM_S,
    AROMATIC = 4
};

typedef struct site site_t;
struct site {
    int type, h, charge, valence, degree, x;
    bool one_ring;
    const site_t* neighbor[MAX_NEIGHBORS];
    int order[MAX_NEIGHBORS];
};

typedef struct {
    int64_t a, bh, bo, s, e, l;
} solute_t;

static void add(solute_t* v, int count, int a, int bh, int bo, int s, int e, int l) {
    v->a  += (int64_t)count*a;
    v->bh += (int64_t)count*bh;
    v->bo += (int64_t)count*bo;
    v->s  += (int64_t)count*s;
    v->e  += (int64_t)count*e;
    v->l  += (int64_t)count*l;
}

static int pairs(int n) { return n*(n-1)/2; }

static int neighbors(const site_t* a, int type, int order) {
    int count = 0;
    for (int j = 0; j < a->degree; j++)
        if ((!type || a->neighbor[j]->type == type) && (!order || a->order[j] == order))
            count++;
    return count;
}

static int aromatic_neighbors(const site_t* a) {
    int n = 0;
    for (int j = 0; j < a->degree; j++)
        n += a->neighbor[j]->type < 0 && (a->order[j] == 1 || a->order[j] == AROMATIC);
    return n;
}

static bool halogen(int e) {
    return e == F || e == Cl || e == Br || e == Iod;
}

static bool oh(const site_t* a) {
    return a->type == O && a->h == 1 && a->x == 2;
}

static bool nh(const site_t* a) {
    return a->type == N && (a->h == 1 || a->h == 2 || (a->h == 3 && a->charge == 1));
}

static bool ionized_o(const site_t* a) {
    return a->type == O && !a->h && a->x == 1 && a->charge == -1;
}

static int oxo(const site_t* a) {
    int n = 0;
    for (int j = 0; j < a->degree; j++) {
        const site_t* b = a->neighbor[j];
        n += a->order[j] == 2 && b->type == O && b->x == 1;
    }
    return n;
}

static int acid(const site_t* a) {
    if (a->type != C || a->x != 3 || !neighbors(a, O, 2)) return 0;
    int n = 0;
    for (int j = 0; j < a->degree; j++) {
        const site_t* b = a->neighbor[j];
        n += a->order[j] == 1 && (oh(b) || ionized_o(b));
    }
    return n;
}

static bool nitro(const site_t* a) {
    if (a->type != N || a->x != 3) return false;
    int oxygen = neighbors(a, O, 2);
    if (oxygen == 2) return true;
    if (oxygen != 1 || a->charge != 1) return false;
    for (int j = 0; j < a->degree; j++)
        if (ionized_o(a->neighbor[j])) return true;
    return false;
}

static bool withdrawing(const site_t* a) {
    return halogen(a->type) || nitro(a) ||
           (a->type == C && (neighbors(a, N, 3) || (a->x == 4 && neighbors(a, F, 1) >= 3)));
}

static int substituents(const site_t* a, const site_t* skip, bool (*accept)(const site_t*)) {
    int n = 0;
    for (int j = 0; j < a->degree; j++)
        if (a->order[j] == 1 && a->neighbor[j] != skip && accept(a->neighbor[j])) n++;
    return n;
}

/* Aliphatic and aromatic carbon, unsaturation and vicinal fragments. */
static void carbon(solute_t* v, const site_t* a) {
    if (a->type == C && a->x == 4) {
        switch (a->h) {
            case 3: add(v, 1, 0, 7, 0, -75, -104, 321); break;
            case 2: add(v, 1, 0, 0, 0, 0, 0, 499); break;
            case 1: add(v, 1, 0, 11, 20, 36, 89, 449); break;
            case 0: add(v, 1, 0, 37, 47, 71, 187, 443); break;
        }
    }
    int ar = aromatic_neighbors(a);
    if (a->type == ArC && ar >= 3) add(v, 1, 0, 19, 18, 121, 300, 744);
    if (a->type != C) return;
    if (a->x == 3 && a->h == 2) {
        for (int j = 0; j < a->degree; j++) {
            const site_t* b = a->neighbor[j];
            if (a->order[j] == 2 && !(b->type == C && b->x == 3 && b->h == 2 && b < a))
                add(v, 1, 0, 19, 24, -85, -45, 244);
        }
    }
    int ew = substituents(a, NULL, withdrawing);
    if (a->h == 1) v->a += 19*ew + 50*pairs(ew);
    if (a->x != 4) return;
    add(v, pairs(ew), 0, -14, -16, -50, -17, -111);
    int alcohol = substituents(a, NULL, oh);
    int carboxyl = 0;
    for (int j = 0; j < a->degree; j++)
        if (a->order[j] == 1) carboxyl += acid(a->neighbor[j]);
    v->a += ew * (118*carboxyl + 100*alcohol);
    for (int j = 0; j < a->degree; j++) {
        const site_t* b = a->neighbor[j];
        if (b->type != C || b->x != 4 || a->order[j] != 1) continue;
        int other = substituents(b, a, oh);
        int left = ew - withdrawing(b);
        v->a += 51*left*other;
        if (b < a) continue;
        int right = substituents(b, a, withdrawing);
        /* A common substituent in a three-membered ring cannot be
         * both ends of a four-atom path. */
        int same = 0;
        for (int k = 0; k < a->degree && left && right; k++) {
            const site_t* x = a->neighbor[k];
            if (x == b || !withdrawing(x)) continue;
            for (int l = 0; l < b->degree; l++) same += b->neighbor[l] == x;
        }
        add(v, left*right-same, 0, 13, 10, 0, 12, 54);
        add(v, alcohol*other, 0, 0, -18, 52, -43, 100);
        for (int k = 0; k < b->degree; k++)
            if (b->order[k] == 1) v->a -= 362*carboxyl*acid(b->neighbor[k]);
    }
}

/* Count one sp2 contribution per atom bearing a double bond to CH
 * or substituted carbon, or the corresponding aromatic environment. */
static void unsaturated(solute_t* v, const site_t* a) {
    int ar = aromatic_neighbors(a);
    bool ch = a->type == ArC && a->x == 3 && a->h == 1 && ar == 2;
    bool substituted = false;
    for (int j = 0; j < a->degree; j++) {
        const site_t* x = a->neighbor[j];
        if (a->type == ArC && a->x == 3 && ar == 2 && a->order[j] == 1 && x->type > 0)
            substituted = true;
        if (a->order[j] == 2 && x->type == C && x->x == 3) {
            ch |= x->h == 1;
            substituted |= x->h == 0;
        }
        if (a->order[j] == 3 && x > a && (x->type == C || a->type == C)) {
            int terminal = a->type == C && x->type == C && (x->h == 1 || a->h == 1);
            add(v, 1, terminal ? 82 : 0, 28, 32, 34, 40, 332);
        }
    }
    if (ch) add(v, 1, 0, 11, 12, 50, 68, 469);
    if (substituted) add(v, 1, 0, 0, 0, 101, 180, 624);
}

static void nitrogen(solute_t* v, const site_t* a) {
    int acyl = 0, c = 0, ar = 0, negative_o = 0;
    for (int j = 0; j < a->degree; j++) {
        const site_t* b = a->neighbor[j];
        if (a->order[j] == 3 && b->type == C) {
            for (int k = 0; k < b->degree; k++) {
                if (b->order[k] != 1) continue;
                if (b->neighbor[k]->type < 0) add(v, 1, 0, 103, 93, 390, 0, 732);
                else add(v, 1, 0, 242, 245, 694, 0, 757);
            }
        }
        if (a->order[j] != 1 && a->order[j] != AROMATIC) continue;
        c += b->type == C;
        ar += b->type == ArC;
        acyl += b->type == C && oxo(b);
        negative_o += ionized_o(b);
    }
    if (a->charge == 1 && negative_o && neighbors(a, O, 0) == 1 && !neighbors(a, N, 2))
        add(v, 1, 0, -408, -405, 434, 0, 0);
    if (a->type == ArN) {
        if (a->x == 3 && a->h == 1) add(v, pairs(ar), 371, 316, 267, 221, -30, 1250);
        if (a->x == 3 && !a->h) add(v, pairs(ar), 0, 392, 338, 265, 83, 794);
        if ((a->x == 2 && !a->h) || (a->x == 3 && a->h == 1 && a->charge == 1))
            add(v, pairs(aromatic_neighbors(a)), 0, 321, 300, 223, 46, 574);
        return;
    }
    if (a->x == 3) {
        if (a->h == 2) {
            add(v, c, 177, 481, 486, 175, 85, 781);
            add(v, ar, acyl ? 0 : 247, 275, 326, 383, 163, 949);
        } else if (a->h == 1) {
            add(v, pairs(c), a->one_ring ? 321 : 87, 541, 543, 265, 138, 568);
            add(v, ar, acyl ? 0 : 194*c, 415, 426, 311, 192, 912);
        } else if (!a->h) {
            if (c == 3) add(v, 1, 0, 653, 655, 323, 220, 400);
            if (ar == 1 && c == 2) add(v, 1, 0, 321, 338, 295, 346, 869);
        }
        add(v, pairs(acyl), 0, -148, -149, -510, 0, 0);
    }
    if (a->valence == 3) {
        int doubles = 0;
        for (int j = 0; j < a->degree; j++) {
            const site_t* b = a->neighbor[j];
            if (a->order[j] != 2) continue;
            if (b < a && b->type == N && b->valence == 3 && b->one_ring == a->one_ring) continue;
            doubles++;
        }
        if (a->one_ring) add(v, doubles, 0, 596, 589, 254, 121, -240);
        else add(v, doubles, 0, 200, 202, 125, 117, -235);
    }
    if (nitro(a)) {
        for (int k = 0; k < a->degree; k++) {
            const site_t* b = a->neighbor[k];
            if (a->order[k] != 1 || ionized_o(b)) continue;
            if (b->type < 0) add(v, 1, 0, -525, -533, -231, 210, 347);
            else add(v, 1, 0, -476, -595, 0, 200, 278);
            if (b->type == O) add(v, 1, 0, -204, -202, -476, 0, 0);
        }
    }
}

/* Acids, carbonates, amides, ureas, imides and carbamates. */
static void acyl_groups(solute_t* v, const site_t* a) {
    int n = 0, nh1 = 0, nh0 = 0, carbamate = 0, ester = 0, oxygens = 0;
    int carbonyl = oxo(a);
    if (!carbonyl && !neighbors(a, N, 2)) return;
    for (int j = 0; j < a->degree; j++) {
        const site_t* b = a->neighbor[j];
        if (a->order[j] != 1) continue;
        if (b->type == O) {
            oxygens++;
            carbamate += b->x == 2 || ionized_o(b);
            if (b->x == 2 && !b->h) {
                ester++;
                if (a->x != 3 || !carbonyl) continue;
                if (!a->one_ring) add(v, 1, 0, -206, -223, -225, -113, -390);
                else if (b->one_ring) add(v, 1, 0, -214, -169, 360, 0, 406);
            }
        } else if (b->type == ArN && carbonyl) {
            add(v, 1, 0, -95, -38, -76, 221, 0);
        } else if (b->type == N) {
            n++;
            if (b->x == 3) {
                nh0 += b->h == 0;
                nh1 += b->h == 1;
                if (carbonyl && a->x == 3) {
                    if (b->h == 2) v->a += 275;
                    if (b->h == 1) {
                        v->a += 281*(neighbors(b, C, 1)-1);
                        v->a -= 91*neighbors(b, ArC, 1);
                    }
                }
            }
            if (!carbonyl) continue;
            if (!b->one_ring) add(v, 1, 0, -287, -292, 175, 0, 603);
            else if (a->one_ring) add(v, 1, 0, -231, -242, -100, 61, 583);
        }
    }
    if (neighbors(a, N, 2)) v->a += 170*nh1*nh0;
    if (!carbonyl) return;
    v->a -= 165*pairs(nh1) + 119*nh1*nh0 + 105*nh1*oxygens;
    add(v, pairs(n), 0, -76, -54, -553, -110, 0);
    if (a->x != 3) return;
    add(v, pairs(ester), 0, -267, -298, -190, 0, 0);
    add(v, acid(a), 243, -308, -312, -412, -192, -369);
    if (carbamate && n) {
        for (int j = 0; j < a->degree; j++) {
            const site_t* b = a->neighbor[j];
            if (b->type == N && (b->x == 3 || (b->x == 4 && b->charge == 1)))
                add(v, carbamate, 0, -252, -251, -588, 0, 0);
        }
    }
}

static void oxygen(solute_t* v, const site_t* a) {
    if (a->type == ArO) {
        if (a->x == 2) add(v, pairs(aromatic_neighbors(a)), 0, 47, 60, 0, -125, 57);
        return;
    }
    for (int j = 0; j < a->degree; j++)
        if (a->order[j] == 2 && (a->neighbor[j]->type != O || a->neighbor[j] > a))
            add(v, 1, 0, 334, 339, 370, -41, 495);
    if (a->h == 1) add(v, 1, 0, 307, 311, 247, 61, 672);
    if (a->x != 2) return;
    if (a->h == 1) {
        v->a += 345*neighbors(a, C, 1) + 543*neighbors(a, ArC, 1);
    } else if (!a->h) {
        if (a->one_ring) add(v, 1, 0, 331, 330, 185, 13, 359);
        else add(v, 1, 0, 211, 226, 185, 14, 360);
    }
}

static void sulfur(solute_t* v, const site_t* a) {
    int residual = 1;
    if (a->x == 2 && !a->h) {
        if (a->type == ArS) {
            int n = pairs(aromatic_neighbors(a));
            add(v, n, 0, 43, 83, 0, 116, 848);
            residual -= n;
        } else if (neighbors(a, 0, 1) == 2) {
            add(v, 1, 0, 168, 175, 189, 330, 1258);
            residual--;
        }
    }
    int doubles = neighbors(a, 0, 2);
    if (a->type == S && a->x == 1) {
        add(v, doubles, 0, 71, 69, 618, 364, 954);
        residual -= doubles;
    }
    if (a->type == S && a->x == 3) {
        add(v, doubles, 0, 448, 319, 1065, 413, 2196);
        residual -= doubles;
    }
    if (a->x == 4) {
        int oxide = 0, other = 0, ester = 0, amide = 0, donor = 0;
        for (int j = 0; j < a->degree; j++) {
            const site_t* x = a->neighbor[j];
            if (a->order[j] != 1) continue;
            other += x->type != O;
            oxide += ionized_o(x);
            ester += x->type == O && x->x == 2 && !x->h;
            amide += x->type == N && x->x == 3;
            donor += nh(x);
        }
        if (oxo(a) >= 2 || (a->charge == 2 && oxide >= 2)) {
            if (other && ester) {
                add(v, 1, 0, -188, -190, -505, 0, 0);
                residual--;
            }
            if (other >= 2 && a->type == S)
                add(v, amide > 0, 0, -446, -443, -569, -111, 0);
            if (other >= 2 && donor && a->type == S) v->a += 356;
        }
    }
    /* Only sulfur not covered by a more specific environment. */
    add(v, residual, 0, 0, 0, 643, 465, 554);
}

static void phosphorus(solute_t* v, const site_t* a) {
    add(v, 1, 0, 1183, 1189, 703, 295, 2051);
    if (a->type != P) return;
    for (int j = 0; j < a->degree; j++) {
        const site_t* b = a->neighbor[j];
        if (b->type == O && a->order[j] == 1 && (b->h == 1 || b->charge == -1))
            v->a += 493;
    }
    int n = oxo(a), o = neighbors(a, O, 1);
    add(v, n*o*(o-1)*(o-2)/6, 0, -394, -408, -240, -100, -483);
    add(v, n*neighbors(a, N, 1), 0, -668, -668, -452, -80, 0);
}

/* Intramolecular donor-acceptor corrections along aliphatic paths.
 * A symmetric pair such as HO-CH2-CH2-OH is counted once. */
static void donor_paths(solute_t* v, const site_t* donor) {
    bool hydroxyl = oh(donor);
    for (int i = 0; i < donor->degree; i++) {
        const site_t* a = donor->neighbor[i];
        if (a->type != C || donor->order[i] != 1) continue;
        for (int j = 0; j < a->degree; j++) {
            const site_t* b = a->neighbor[j];
            if (b == donor || a->order[j] != 1) continue;
            if ((b->type == C || b->type == N) && hydroxyl)
                add(v, neighbors(b, O, 2)+neighbors(b, S, 2), -161, -68, -90, -95, 0, -337);
            if (b->type != C && b->type != ArC) continue;
            for (int k = 0; k < b->degree; k++) {
                const site_t* x = b->neighbor[k];
                if (x == donor || x == a) continue;
                if (b->type == C && b->order[k] == 1 &&
                    (x->type == N || x->type == O)) {
                    if (hydroxyl && (!oh(x) || donor < x))
                        add(v, 1, -89, 0, 0, -67, 29, -72);
                    if (!hydroxyl && (!nh(x) || donor < x))
                        add(v, 1, -155, 0, 0, -102, 0, 62);
                }
                if (hydroxyl && (x->type == C || x->type == ArC)) v->a -= 601*oxo(x);
            }
        }
    }
}

/* Aromatic paths made of one to three aromatic bonds. These differ from
 * ring substitution patterns below: the two paths across a para-disubstituted
 * phenyl have different atom sets, so both count. */
static int external_polar(const site_t* a) {
    int n = 0;
    for (int j = 0; j < a->degree; j++) {
        int e = a->neighbor[j]->type;
        n += a->order[j] == 1 && (halogen(e) || e == O || e == N || e == S);
    }
    return n;
}

static void hetero_paths(solute_t* v, const site_t* a) {
    for (int i = 0; i < a->degree; i++) {
        if (a->order[i] != AROMATIC) continue;
        const site_t* b = a->neighbor[i];
        if (b->type == ArN) {
            if (a->type == ArO) add(v, 1, 0, -157, -141, 47, -113, 0);
            else if (a < b) {
                int count = (a->x == 3 && a->h == 1) || (b->x == 3 && b->h == 1);
                add(v, 1, 194*count, -132, -94, 24, 92, -179);
            }
        }
        if (b->type != ArC) continue;
        if (a->type == ArN) add(v, neighbors(b, N, 1), 0, -42, -57, 98, 185, 149);
        for (int j = 0; j < b->degree; j++) {
            const site_t* c = b->neighbor[j];
            if (c == a || b->order[j] != AROMATIC) continue;
            if (c->type == ArN) {
                if (a->type == ArO) add(v, 1, 0, -170, -184, 87, 52, 209);
                else if (a < c) {
                    int count = (a->x == 3 && a->h == 1) || (c->x == 3 && c->h == 1);
                    add(v, 1, 42*count, -98, -113, -40, 0, 42);
                }
            }
            if (c->type != ArC || a->type != ArN) continue;
            for (int k = 0; k < c->degree; k++) {
                const site_t* d = c->neighbor[k];
                if (c->order[k] == AROMATIC && d->type == ArN && d > a)
                    add(v, 1, 0, -89, -73, -51, 0, -58);
            }
        }
    }
}

static int outer_oxygens(const site_t* a) {
    int n = 0;
    for (int j = 0; j < a->degree; j++)
        n += a->order[j] == 1 && a->neighbor[j]->type == O && a->neighbor[j]->x == 2;
    return n;
}

static void aromatic_paths(solute_t* v, const site_t* a) {
    int polar = external_polar(a);
    bool benzyl_alcohol = false;
    for (int i = 0; i < a->degree; i++) {
        const site_t* b = a->neighbor[i];
        if (b->type == C && a->order[i] == 1 && !acid(b) && substituents(b, a, oh))
            benzyl_alcohol = true;
        if (b->type != ArC || a->order[i] != AROMATIC) continue;
        if (a < b) {
            add(v, polar*external_polar(b), 0, 31, 25, -43, 0, -81);
            add(v, outer_oxygens(a)*outer_oxygens(b), 0, -216, -218, 380, 0, 0);
        }
        if (!polar) continue;
        for (int j = 0; j < b->degree; j++) {
            const site_t* c = b->neighbor[j];
            if (c == a || c->type != ArC || b->order[j] != AROMATIC) continue;
            if (a < c) add(v, polar*external_polar(c), 0, -35, -33, -38, 0, -26);
            for (int k = 0; k < c->degree; k++) {
                const site_t* d = c->neighbor[k];
                if (d != b && d > a && d->type == ArC && c->order[k] == AROMATIC)
                    add(v, polar*external_polar(d), 0, -23, -25, 0, 0, 0);
            }
        }
    }
    if (benzyl_alcohol) add(v, 1, 0, 131, 129, 0, 0, -145);
}

/* Check for 8-hydroxyquinoline. Starting with the two fusion carbons,
 * the outer path of the pyridine ring contains N-C-C-C in that order. */
static bool quinoline(const molecule_t* mol, const site_t* sites, int start, int end) {
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        if (r->size != 6 || !r->aromatic) continue;
        for (int k = 0; k < 6; k++) {
            if (r->atoms[k] != start) continue;
            int step = r->atoms[(k+5)%6] == end ? 1 : 5;
            if (r->atoms[(k+5*step)%6] != end) continue;
            if (sites[r->atoms[(k+step)%6]].type == ArN &&
                sites[r->atoms[(k+2*step)%6]].type == ArC &&
                sites[r->atoms[(k+3*step)%6]].type == ArC &&
                sites[r->atoms[(k+4*step)%6]].type == ArC) return true;
        }
    }
    return false;
}

static void ortho(solute_t* v, const site_t* a, const site_t* b) {
    bool oxy = oh(a), amine = nh(a);
    int pi = neighbors(b, O, 2) + neighbors(b, S, 2);
    if (oxy) {
        if (b->type == O || b->type == N) {
            if (b->type == O && oh(b) && b < a) return;
            if (b->type == O || b->x == 3) v->a -= 251;
            if (b->type == O || b->valence == 3) add(v, 1, 0, -79, -122, -237, -69, 0);
        }
        if (b->type == C) {
            add(v, pi, -418, -387, -403, -344, 0, -303);
            v->a += 195*substituents(b, NULL, withdrawing);
        }
        if (nitro(b)) add(v, 1, -450, -126, -120, -276, 0, -364);
        if (b->type == Cl || b->type == Br || b->type == Iod)
            add(v, 1, -110, -130, -130, -120, -100, -400);
    }
    if (amine) {
        if (b->type == O || (b->type == N && (!nh(b) || a < b)))
            add(v, 1, 0, -59, -27, 0, 0, 0);
        if (b->type == C || b->type == N)
            add(v, pi, -93, -45, -69, -140, 0, 169);
    }
}

static void phenyl(solute_t* v, const molecule_t* mol, const site_t* sites, const ring_t* r) {
    const site_t* sub[6] = {0};
    for (int k = 0; k < 6; k++) {
        const site_t* c = &sites[r->atoms[k]];
        if (c->type != ArC) return;
        for (int j = 0; j < c->degree; j++) {
            if (c->order[j] != 1) continue;
            if (c->neighbor[j] == &sites[r->atoms[(k+1)%6]] ||
                c->neighbor[j] == &sites[r->atoms[(k+5)%6]]) continue;
            sub[k] = c->neighbor[j];
        }
    }
    for (int k = 0; k < 6; k++) {
        const site_t* a = sub[k];
        if (!a || !(oh(a) || nh(a) || acid(a))) continue;
        int blocked = 0;
        for (int offset = 1; offset <= 5; offset++) {
            const site_t* b = sub[(k+offset)%6];
            if (offset == 1 || offset == 5) {
                if (oh(a) && !b && mol->atoms[r->atoms[(k+offset)%6]].ring_count > 1 &&
                    quinoline(mol, sites, r->atoms[(k+offset)%6], r->atoms[(k+2*offset)%6]))
                    v->a -= 475;
                if (!b || b == a) continue;
                blocked += b->type == C && b->x == 4;
                ortho(v, a, b);
                continue;
            }
            if (!b || b == a) continue;
            bool para = offset == 3;
            if (withdrawing(b)) {
                if (oh(a)) v->a += para ? 176 : 119;
                if (nh(a)) v->a += para ? 84 : 80;
                if (acid(a)) v->a += para ? 55 : 85;
            }
            if (oh(a) && b->type == C) {
                v->a += acid(b)*(para ? 96 : -203);
                if (neighbors(b, O, 2) && (b->h == 1 || neighbors(b, C, 1)))
                    v->a += para ? 203 : 185;
            }
        }
        if (blocked == 2) {
            if (oh(a)) v->a -= 162;
            if (nh(a)) v->a -= 181;
        }
    }
}

static bool quinone(const molecule_t* mol, const site_t* sites, const ring_t* r) {
    for (int j = 0; j < 6; j++)
        if (sites[r->atoms[j]].type != C) return false;
    for (int j = 0; j < 3; j++) {
        if (!oxo(&sites[r->atoms[j]]) || !oxo(&sites[r->atoms[j+3]])) continue;
        bool matches = true;
        for (int k = 0; k < 6; k++) {
            const bond_t* b = &mol->bonds[r->bonds[(j+k)%6]];
            if (bond_get_order(b) != (k % 3 == 1 ? 2 : 1)) matches = false;
        }
        if (matches) return true;
    }
    return false;
}

/* The Platts fragments used by PaDEL treat a cycle containing an
 * exocyclic carbonyl as nonaromatic (pyridones, lactones, xanthines).
 * Keep unaffected fused rings aromatic. Localize the remaining pi bonds
 * on a private view so neither the input nor other descriptors change. */
static bool fragment_aromaticity(const molecule_t* mol, site_t* sites) {
    bool affected = false;
    for (int i = 0; i < mol->num_atoms; i++)
        if (sites[i].type < 0 && neighbors(&sites[i], 0, 2)) affected = true;
    if (!affected) return true;
    bool* retained = calloc(2*(size_t)mol->num_atoms + mol->num_bonds, sizeof(*retained));
    int* mates = malloc(mol->num_atoms * sizeof(*mates));
    if (!retained || !mates) {
        free(retained);
        free(mates);
        return false;
    }
    /* Only reconsider fused systems connected to an exocyclic double
     * bond. A separate aromatic component must not affect the result. */
    bool* exposed = retained + mol->num_atoms;
    bool* aromatic = exposed + mol->num_atoms;
    int count = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        if (sites[i].type >= 0 || !neighbors(&sites[i], 0, 2)) continue;
        exposed[i] = true;
        mates[count++] = i;
    }
    for (int i = 0; i < count; i++) {
        const site_t* a = &sites[mates[i]];
        for (int j = 0; j < a->degree; j++) {
            int x = (int)(a->neighbor[j] - sites);
            if (a->order[j] != AROMATIC || exposed[x]) continue;
            exposed[x] = true;
            mates[count++] = x;
        }
    }
    for (int i = 0; i < mol->num_atoms; i++) retained[i] = !exposed[i];
    for (int i = 0; i < mol->num_rings; i++) {
        const ring_t* r = &mol->rings[i];
        if (!r->aromatic || !exposed[r->atoms[0]]) continue;
        bool keep = true;
        int pi = 0;
        for (int k = 0; k < r->size; k++) {
            pi += mol->atoms[r->atoms[k]].pi_electrons;
            if (neighbors(&sites[r->atoms[k]], 0, 2)) keep = false;
        }
        /* A fused perimeter can be aromatic even if one of its rings
         * is not independently conjugated after removing the carbonyl. */
        if (!keep || pi % 4 != 2) continue;
        for (int k = 0; k < r->size; k++) {
            retained[r->atoms[k]] = true;
            aromatic[r->bonds[k]] = true;
        }
    }
    cchem_status_t status = aromatic_matching(mol, retained, mates);
    /* A fused imine can require a double bond into a retained ring. */
    if (status == CCHEM_ERROR_INVALID_SMILES) status = aromatic_matching(mol, NULL, mates);
    if (status == CCHEM_OK) {
        for (int i = 0; i < mol->num_atoms; i++) {
            if (!exposed[i]) continue;
            site_t* a = &sites[i];
            if (!retained[i] && a->type < 0) a->type = -a->type;
            for (int j = 0; j < a->degree; j++) {
                if (a->order[j] != AROMATIC) continue;
                int x = (int)(a->neighbor[j] - sites);
                if (!aromatic[molecule_get_bond_index(mol, i, x)])
                    a->order[j] = mates[i] == x ? 2 : 1;
            }
        }
    }
    free(retained);
    free(mates);
    return status == CCHEM_OK;
}

static int mlfer(const molecule_t* mol, descriptor_value_t* values) {
    if (mol->num_atoms <= 0) {
        static const double intercept[6] = {0.003, 0.071, 0.064, 0.277, 0.248, 0.130};
        for (int i = 0; i < 6; i++) values[i].d = intercept[i];
        return 6;
    }
    site_t* sites = calloc(mol->num_atoms, sizeof(*sites));
    if (!sites) return -1;
    /* Collapse standalone hydrogen vertices into the attached H count.
     * Molecular connectivity X includes hydrogen, path searches do not. */
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        if (a->element == ELEM_H) continue;
        site_t* p = &sites[i];
        p->type = a->aromatic ? -(int)a->element : (int)a->element;
        p->x = a->num_neighbors + a->implicit_h_count;
        p->h = attached_h(mol, a);
        p->charge = a->charge;
        p->valence = atom_bond_valence(a, mol) + a->implicit_h_count;
        /* The MLFER R queries in CDK 1.4.15 require exactly one
         * smallest ring. Use the symmetrized set so equal-length
         * alternatives never depend on the input atom order. */
        p->one_ring = a->ring_count == 1;
        for (int j = 0; j < a->num_neighbors; j++) {
            int k = a->neighbors[j];
            if (mol->atoms[k].element == ELEM_H) continue;
            const bond_t* bond = &mol->bonds[a->neighbor_bonds[j]];
            p->neighbor[p->degree] = &sites[k];
            p->order[p->degree++] = bond->aromatic ? AROMATIC : bond_get_int_order(bond);
        }
    }

    if (!fragment_aromaticity(mol, sites)) {
        free(sites);
        return -1;
    }
    solute_t v = {3, 71, 64, 277, 248, 130};
    for (int i = 0; i < mol->num_atoms; i++) {
        const site_t* a = &sites[i];
        if (a->type == 0) continue;
        unsaturated(&v, a);
        switch (a->type) {
            case C:     carbon(&v, a); acyl_groups(&v, a); break;
            case ArC:   carbon(&v, a); aromatic_paths(&v, a); break;
            case N: case ArN: nitrogen(&v, a); break;
            case O: case ArO: oxygen(&v, a); break;
            case S: case ArS: sulfur(&v, a); break;
            case P: case -P: phosphorus(&v, a); break;
            case F:
                for (int j = 0; j < a->degree; j++) {
                    if (a->order[j] != 1) continue;
                    if (a->neighbor[j]->type < 0) add(&v, 1, 0, 0, 0, 0, -230, -147);
                    else add(&v, 1, 0, -36, -33, -42, -180, -143);
                }
                break;
            case Cl:  add(&v, 1, 0, 0, 0, 82, 23, 669); break;
            case Br:  add(&v, 1, 0, -11, 0, 161, 196, 1097); break;
            case Iod: add(&v, 1, 0, 0, 0, 198, 533, 1590); break;
            default: break;
        }
        if (a->type == ArN || a->type == ArO) hetero_paths(&v, a);
        if (oh(a) || nh(a)) donor_paths(&v, a);
    }
    for (int r = 0; r < mol->num_rings; r++) {
        const ring_t* ring = &mol->rings[r];
        if (ring->size != 6) continue;
        phenyl(&v, mol, sites, ring);
        if (quinone(mol, sites, ring)) add(&v, 1, 0, -51, -50, -411, 0, 0);
    }
    free(sites);
    values[0].d = v.a / 1000.0;
    values[1].d = v.bh / 1000.0;
    values[2].d = v.bo / 1000.0;
    values[3].d = v.s / 1000.0;
    values[4].d = v.e / 1000.0;
    values[5].d = v.l / 1000.0;
    return 6;
}

DEFINE_DESCRIPTOR_CACHE(mlfer, 6)

#define MLFER_COLUMNS(X) \
    X(A,  0, "Abraham solute hydrogen-bond acidity") \
    X(BH, 1, "Abraham solute hydrogen-bond basicity B (beta H)") \
    X(BO, 2, "Abraham alternative hydrogen-bond basicity B0 (beta 0)") \
    X(S,  3, "Abraham dipolarity/polarizability") \
    X(E,  4, "Abraham excess molar refraction in units of 10 cm^3/mol") \
    X(L,  5, "Abraham log10 gas-to-hexadecane partition coefficient at 298 K")

#define ACCESSOR(key, index, text) \
static cchem_status_t mlfer_##key(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, index, value); \
}
MLFER_COLUMNS(ACCESSOR)

void descriptors_register_mlfer(void) {
#define DEF(key, index, text) { .name = "MLFER_" #key, .description = text, \
    .category = DESC_CATEGORY_PROPERTIES, .value_type = DESC_VALUE_DOUBLE, .compute = mlfer_##key },
    static const descriptor_def_t defs[] = { MLFER_COLUMNS(DEF) };
    for (int i = 0; i < 6; i++) descriptor_register(&defs[i]);
}
