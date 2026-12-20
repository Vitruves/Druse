/* Local projections of the heteroatom Huckel Hamiltonian, computed directly
 * from the input graph. No other molecular descriptors are evaluated. */
#include <math.h>
#include <string.h>

#include "chemistry.h"
#include "pi_response.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(CCHEM_PI_DISABLE_NEON)
#include <arm_neon.h>
#define PI_NEON 1
#else
#define PI_NEON 0
#endif

#define PI_RESPONSE_LIST(X) \
    X(Electron_MaxNH, "Peak electron-addition density on pi nitrogens bearing H") \
    X(Dual_MeanArCH, "Mean electron minus hole density on aromatic CH sites") \
    X(Dual_MaxIpso, "Peak electron minus hole density on substituted aromatic sites") \
    X(Charge_MeanIpso, "Mean reference minus occupied pi population on substituted aromatic sites") \
    X(Polar_MaxExit, "Peak static pi response at a bond to a non-pi heavy atom") \
    X(BondHole_MeanHet, "Mean signed hole bond projection sum on non-carbon pi sites") \
    X(BondHole_MinAll, "Minimum signed hole bond projection sum across pi sites") \
    X(BondElectron_MaxAr, "Peak signed electron-addition bond projection sum on aromatic sites") \
    X(BondElectron_MaxLink, "Peak signed electron-addition bond projection sum on nonaromatic pi links")

#define PI_INDEX(name, text) PI_##name,
enum { PI_RESPONSE_LIST(PI_INDEX) PI_RESPONSE_COUNT };

struct pi_response {
    double value[PI_RESPONSE_COUNT];
    int count[PI_RESPONSE_COUNT];
};

static void add_mean(pi_response_t* r, int k, double x) {
    r->value[k] += x;
    r->count[k]++;
}

static void add_extreme(pi_response_t* r, int k, double x) {
    if (!r->count[k] || (k == PI_BondHole_MinAll ? x < r->value[k] : x > r->value[k]))
        r->value[k] = x;
    r->count[k] = 1;
}

/* Distribute occupation and each frontier projector over whole degenerate
 * eigenspaces. Eigenvalues are ascending in beta units, so fill from the end. */
static void occupations(int n, int electrons, const double* eig,
                        double* occ, double* hole, double* electron) {
    int h = n - (electrons + 1) / 2, l = n - 1 - electrons / 2;
    for (int end = n; end > 0;) {
        int begin = end - 1;
        while (begin && eig[end - 1] - eig[begin - 1] < 1e-8) begin--;
        int size = end - begin;
        int filled = electrons < 2 * size ? electrons : 2 * size;
        for (int k = begin; k < end; k++) {
            occ[k] = (double)filled / size;
            hole[k] = h >= begin && h < end ? 1.0 / size : 0;
            electron[k] = l >= begin && l < end ? 1.0 / size : 0;
        }
        electrons -= filled;
        end = begin;
    }
}

/* Diagonal or bonded off-diagonal elements of three spectral projectors. */
typedef struct { double density, hole, electron; } projection_t;

static inline projection_t project(int n, const double* a, const double* b,
                                   const double* occ, const double* hole, const double* electron) {
    int k = 0;
    projection_t p = {0};
#if PI_NEON
    float64x2_t d = vdupq_n_f64(0), h = d, e = d;
    for (; k + 1 < n; k += 2) {
        float64x2_t c = vmulq_f64(vld1q_f64(a+k), vld1q_f64(b+k));
        d = vfmaq_f64(d, c, vld1q_f64(occ+k));
        h = vfmaq_f64(h, c, vld1q_f64(hole+k));
        e = vfmaq_f64(e, c, vld1q_f64(electron+k));
    }
    p = (projection_t){vaddvq_f64(d), vaddvq_f64(h), vaddvq_f64(e)};
#endif
    for (; k < n; k++) {
        double c = a[k] * b[k];
        p.density += c * occ[k];
        p.hole += c * hole[k];
        p.electron += c * electron[k];
    }
    return p;
}

/* Static on-site density response with a 0.1 |beta| Lorentzian width.
 * Equal occupations do not contribute, including within degenerate levels. */
static double susceptibility(int n, const double* c, const double* eig, const double* occ) {
    double response = 0;
    for (int k = 0; k < n && occ[k] < 2; k++) {
        double sum = 0;
        for (int j = n - 1; j > k && occ[j] > occ[k]; j--) {
            double gap = eig[j] - eig[k];
            sum += (occ[j] - occ[k]) * c[j] * c[j] * gap / (gap * gap + .01);
        }
        response += 2 * c[k] * c[k] * sum;
    }
    return response;
}

void pi_response_add(pi_response_t* result, const molecule_t* mol,
                     const pi_component_t* sys, double* work) {
    int n = sys->n;
    double *occ = work, *hole = work + n, *electron = work + 2*n;
    occupations(n, sys->electrons, sys->energies, occ, hole, electron);
    for (int i = 0; i < n; i++) {
        int pi = sys->component[i];
        const atom_t* a = &mol->atoms[sys->atom[pi]];
        const double* c = sys->vectors + i*n;
        int h = attached_h(mol, a);
        int exits = 0, ring_bonds = 0, neighbors = 0;
        double horder = 0, eorder = 0;
        for (int j = 0; j < a->num_neighbors; j++) {
            int atom = a->neighbors[j];
            if (mol->atoms[atom].element == ELEM_H) continue;
            ring_bonds += mol->bonds[a->neighbor_bonds[j]].in_ring;
            int other = sys->pi[atom];
            if (other < 0) { exits++; continue; }
            neighbors++;
            const double* adjacent = sys->vectors + sys->local[other]*n;
            projection_t b = project(n, c, adjacent, occ, hole, electron);
            horder += b.hole;
            eorder += b.electron;
        }
        add_extreme(result, PI_BondHole_MinAll, horder);
        if (a->element != ELEM_C) add_mean(result, PI_BondHole_MeanHet, horder);
        if (a->aromatic) add_extreme(result, PI_BondElectron_MaxAr, eorder);
        else if (neighbors > 1) add_extreme(result, PI_BondElectron_MaxLink, eorder);
        if (exits) {
            double polar = susceptibility(n, c, sys->energies, occ);
            add_extreme(result, PI_Polar_MaxExit, polar);
        }
        bool nh = a->element == ELEM_N && h;
        bool arch = a->aromatic && a->element == ELEM_C && h == 1;
        bool ipso = a->aromatic && neighbors + exits == 3 && ring_bonds == 2;
        if (!nh && !arch && !ipso) continue;
        projection_t p = project(n, c, c, occ, hole, electron);
        if (nh) add_extreme(result, PI_Electron_MaxNH, p.electron);
        if (arch) add_mean(result, PI_Dual_MeanArCH, p.electron - p.hole);
        if (ipso) {
            add_extreme(result, PI_Dual_MaxIpso, p.electron - p.hole);
            add_mean(result, PI_Charge_MeanIpso, sys->npi[pi] - p.density);
        }
    }
}

static cchem_status_t pi_value(const molecule_t* mol, int index, descriptor_value_t* value) {
    static _Thread_local pi_response_t result;
    static _Thread_local uint64_t generation;
    static _Thread_local const molecule_t* owner;
    uint64_t token = descriptor_cache_generation();
    if (!mol || !value) return CCHEM_ERROR_INVALID_INPUT;
    if (!token || generation != token || owner != mol) {
        generation = 0;
        memset(&result, 0, sizeof(result));
        cchem_status_t status = huckel_projections(mol, &result);
        if (status != CCHEM_OK) return status;
        owner = mol;
        generation = token;
    }
    int count = result.count[index];
    double x = count ? result.value[index] / count : 0;
    value->d = fabs(x) < 1e-12 ? 0 : x;
    return CCHEM_OK;
}

#define ACCESSOR(name, text) \
static cchem_status_t pi_##name(const molecule_t* mol, descriptor_value_t* v) { \
    return pi_value(mol, PI_##name, v); \
}
PI_RESPONSE_LIST(ACCESSOR)

void descriptors_register_pi_response(void) {
#define DEF(key, text) \
    { .name = "PiMO_" #key, .description = text, .category = DESC_CATEGORY_ELECTRONIC, \
      .value_type = DESC_VALUE_DOUBLE, .compute = pi_##key },
    static const descriptor_def_t defs[] = { PI_RESPONSE_LIST(DEF) };
    for (int k = 0; k < PI_RESPONSE_COUNT; k++) descriptor_register(&defs[k]);
}
