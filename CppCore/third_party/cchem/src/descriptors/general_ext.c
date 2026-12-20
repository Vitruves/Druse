/* General cheminformatics descriptors:
 * - Distance-based topological indices (Wiener polarity, Harary, Petitjean,
 *   Eccentric Connectivity, Szeged, Mostar, Padmakar-Ivan, Bonchev-Trinajstic)
 * - Degree-based & adjacency indices (Sombor, Forgotten, Geometric-Arithmetic,
 *   Symmetric Division Deg, Inverse Sum Indeg, Augmented Zagreb, Platt,
 *   Modified Zagreb 1 & 2, Vertex Adjacency Information)
 * - Spectral, Laplacian & resistance-distance indices (Estrada, Laplacian Energy,
 *   Kirchhoff, Log Spanning Tree Count, Spectral Gap, Bipartivity)
 * - Spatial complexity, volumetric, electronic & topological symmetry descriptors
 *   (SPS, nSPS, VABCVolume, McGowanVolume, HeavyAtomMolWt, NumValenceElectrons,
 *    NumRadicalElectrons, SymmetryClassCount, SymmetryClassRatio,
 *    TopologicalSymmetryEntropy)
 *
 * Heavy-atom graph indices ignore separate H atoms. The volume and
 * electron counts include both implicit and explicit hydrogens. */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "chemistry.h"
#include "distances.h"
#include "spectrum.h"
#include "../canonicalizer/environment.h"
#include "cchem/utils/descriptors.h"

#define GENERAL_EXT_COLUMNS(X) \
    X(WienerPolarity, INT, "Wiener polarity number (heavy-atom pairs at distance 3)") \
    X(HararyIndex, DOUBLE, "Harary reciprocal-distance topological index") \
    X(PetitjeanIndex, DOUBLE, "Petitjean topological shape index (D - R) / D") \
    X(EccentricConnectivity, DOUBLE, "Eccentric connectivity index (Sharma-Goswami-Madan)") \
    X(SzegedIndex, DOUBLE, "Szeged topological index (cyclic generalization of Wiener)") \
    X(MostarIndex, DOUBLE, "Mostar bond peripherality / asymmetry index (Doslic 2018)") \
    X(PadmakarIvanIndex, DOUBLE, "Vertex Padmakar-Ivan (PIv) topological index") \
    X(BonchevTrinajsticInfo, DOUBLE, "Bonchev-Trinajstic distance-magnitude information index") \
    X(DistanceDistributionEntropy, DOUBLE, "Shannon entropy of heavy-atom shortest-path distances") \
    X(SomborIndex, DOUBLE, "Sombor geometric degree-based topological index (Gutman 2021)") \
    X(ForgottenIndex, DOUBLE, "Forgotten (F) topological index, sum of cubed degrees") \
    X(GeometricArithmeticIndex, DOUBLE, "Geometric-Arithmetic (GA) topological index") \
    X(SymmetricDivisionDeg, DOUBLE, "Symmetric Division Deg (SDD) discrete Adriatic index") \
    X(InverseSumIndeg, DOUBLE, "Inverse Sum Indeg (ISI) discrete Adriatic index") \
    X(AugmentedZagrebIndex, DOUBLE, "Augmented Zagreb Index (AZI)") \
    X(PlattIndex, DOUBLE, "Platt index (sum of heavy-atom edge degrees)") \
    X(FirstModifiedZagreb, DOUBLE, "First modified Zagreb index (mZagreb1)") \
    X(SecondModifiedZagreb, DOUBLE, "Second modified Zagreb index (mZagreb2)") \
    X(VertexAdjacencyInfo, DOUBLE, "Vertex adjacency information index (1 + log2(m))") \
    X(EstradaIndex, DOUBLE, "Estrada subgraph folding index sum(exp(lambda_i))") \
    X(LaplacianEnergy, DOUBLE, "Graph Laplacian energy (Gutman-Zhou 2006)") \
    X(KirchhoffIndex, DOUBLE, "Kirchhoff resistance-distance index (Klein-Randic 1993)") \
    X(LogSpanningTreeCount, DOUBLE, "Natural log of spanning forest count (Matrix-Tree theorem)") \
    X(SpectralGap, DOUBLE, "Adjacency spectral gap (lambda_1 - lambda_2)") \
    X(BipartivityIndex, DOUBLE, "Estrada-Rodriguez-Velazquez graph bipartivity index") \
    X(SPS, DOUBLE, "Spacial Score (Krzyzanowski et al. 2023)") \
    X(nSPS, DOUBLE, "Size-normalized Spacial Score (SPS / HeavyAtomCount)") \
    X(VABCVolume, DOUBLE, "Zhao-Abraham-Zissimos (2003) ABC van der Waals volume (A^3)") \
    X(McGowanVolume, DOUBLE, "McGowan characteristic molecular volume (cm^3/mol)") \
    X(HeavyAtomMolWt, DOUBLE, "Molecular weight of heavy atoms excluding hydrogens") \
    X(NumValenceElectrons, INT, "Total number of valence electrons") \
    X(NumRadicalElectrons, INT, "Total number of unpaired radical electrons") \
    X(SymmetryClassCount, INT, "Number of distinct heavy-atom topological symmetry classes") \
    X(SymmetryClassRatio, DOUBLE, "Ratio of topological symmetry classes to heavy atoms") \
    X(TopologicalSymmetryEntropy, DOUBLE, "Shannon entropy of heavy-atom symmetry class sizes")

enum {
#define ENUM_ENTRY(col, type, text) GE_##col,
    GENERAL_EXT_COLUMNS(ENUM_ENTRY)
#undef ENUM_ENTRY
    NUM_GENERAL_EXT_DESCRIPTORS
};

/* Atomic increments from the spreadsheet accompanying Zhao, Abraham &
 * Zissimos, JOC 2003, DOI 10.1021/jo034808o. Boron is from the article.
 * These are not interchangeable with the general CRC volumes (notably H).
 * Do not substitute another element for an unavailable parameter. */
static double vabc_increment(element_t z) {
    switch (z) {
        case ELEM_H:  return 7.2382293504;
        case ELEM_B:  return 40.48;
        case ELEM_C:  return 20.5795259250667;
        case ELEM_N:  return 15.5985308577667;
        case ELEM_O:  return 14.7102267005611;
        case ELEM_F:  return 13.3057882007064;
        case ELEM_Si: return 38.7923854248;
        case ELEM_P: case ELEM_S: return 24.4290240576;
        case ELEM_Cl: return 22.4492971208333;
        case ELEM_As: case ELEM_Br: return 26.5218483279667;
        case ELEM_Se: return 28.7309115245333;
        case ELEM_I:  return 32.5150310206656;
        default: return NAN;
    }
}

typedef struct {
    descriptor_value_t values[NUM_GENERAL_EXT_DESCRIPTORS];
    int heavy;
    bool symmetry_done;
} general_ext_cache_t;

static bool compute_core(const molecule_t* mol, general_ext_cache_t* cache) {
    memset(cache, 0, sizeof(*cache));
    descriptor_value_t* v = cache->values;
    int bonds = mol->num_bonds, heavy_edges = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        int h = a->implicit_h_count;
        bonds += h;
        v[GE_VABCVolume].d += vabc_increment(a->element) + h * vabc_increment(ELEM_H);
        v[GE_NumValenceElectrons].i += outer_electrons(a->element) - a->charge + h;
        v[GE_NumRadicalElectrons].i += atom_radical_electrons(mol, a);
        if (a->element == ELEM_H) continue;
        cache->heavy++;
    }
    int aromatic = 0;
    for (int r = 0; r < mol->num_rings; r++) aromatic += mol->rings[r].aromatic;
    /* Use the number of independent rings. Symmetry-equivalent extra
     * faces (e.g. the sixth square of cubane) are not extra cycles. */
    int fragments = molecule_num_fragments(mol);
    if (fragments < 0) return false;
    int cycles = mol->num_bonds - mol->num_atoms + fragments;
    if (aromatic > cycles) aromatic = cycles;
    v[GE_VABCVolume].d -= 5.92*bonds + 14.7*aromatic + 3.8*(cycles-aromatic);
    v[GE_McGowanVolume].d = mcgowan_volume(mol) / CUBIC_ANGSTROMS;
    for (int k = 0; k < mol->num_bonds; k++) {
        const atom_t* a = &mol->atoms[mol->bonds[k].atom1];
        const atom_t* b = &mol->atoms[mol->bonds[k].atom2];
        if (a->element == ELEM_H || b->element == ELEM_H) continue;
        heavy_edges++;
        double x = heavy_degree(mol, a), y = heavy_degree(mol, b);
        v[GE_SomborIndex].d += hypot(x, y);
        v[GE_SymmetricDivisionDeg].d += x/y + y/x;
        v[GE_InverseSumIndeg].d += x*y / (x+y);
        v[GE_PlattIndex].d += x+y-2;
    }
    if (heavy_edges) v[GE_VertexAdjacencyInfo].d = 1 + log2(heavy_edges);
    return true;
}

static int cmp_u64(const void* a, const void* b) {
    uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
    return (x > y) - (x < y);
}

static bool symmetry(const molecule_t* mol, general_ext_cache_t* cache) {
    int n = cache->heavy;
    if (!n) return true;
    uint64_t* labels = malloc(mol->num_atoms * sizeof(*labels));
    if (!labels) return false;
    int classes = environment_classes(mol, labels);
    if (classes < 0) {
        free(labels);
        return false;
    }
    for (int i = 0, k = 0; i < mol->num_atoms; i++)
        if (mol->atoms[i].element != ELEM_H) labels[k++] = labels[i];
    qsort(labels, n, sizeof(*labels), cmp_u64);
    double entropy = 0;
    for (int i = 0; i < n;) {
        int j = i + 1;
        while (j < n && labels[j] == labels[i]) j++;
        double p = (double)(j-i) / n;
        entropy -= p * log2(p);
        i = j;
    }
    free(labels);
    cache->values[GE_SymmetryClassCount].i = classes;
    cache->values[GE_SymmetryClassRatio].d = (double)classes / n;
    cache->values[GE_TopologicalSymmetryEntropy].d = entropy;
    return true;
}

static cchem_status_t general_ext_value(const molecule_t* mol, int index,
                                        descriptor_value_t* value) {
    if (!mol || !value || index < 0 || index >= NUM_GENERAL_EXT_DESCRIPTORS)
        return CCHEM_ERROR_INVALID_INPUT;
    /* Existing Zagreb descriptors have identical definitions. */
    switch (index) {
        case GE_HeavyAtomMolWt:
            value->d = molecule_calc_heavy_weight(mol);
            return CCHEM_OK;
        case GE_ForgottenIndex: return descriptor_compute(mol, "Zagreb_M1_3", value);
        case GE_GeometricArithmeticIndex: return descriptor_compute(mol, "GA", value);
        case GE_AugmentedZagrebIndex: return descriptor_compute(mol, "AZI", value);
        case GE_FirstModifiedZagreb: return descriptor_compute(mol, "Zagreb_M1mod", value);
        case GE_SecondModifiedZagreb: return descriptor_compute(mol, "Zagreb_M2mod", value);
    }
    if (index <= GE_DistanceDistributionEntropy) {
        const distance_stats_t* d = distance_stats(mol);
        if (!d) return CCHEM_ERROR_MEMORY;
        switch (index) {
            case GE_WienerPolarity: value->i = d->wiener_polarity; break;
            case GE_HararyIndex: value->d = d->harary; break;
            case GE_PetitjeanIndex:
                value->d = d->diameter ? 1 - (double)d->radius / d->diameter : 0;
                break;
            case GE_EccentricConnectivity: value->d = d->eccentric_connectivity; break;
            case GE_SzegedIndex: value->d = d->szeged; break;
            case GE_MostarIndex: value->d = d->mostar; break;
            case GE_PadmakarIvanIndex: value->d = d->vertex_pi; break;
            case GE_BonchevTrinajsticInfo: value->d = d->distance_information; break;
            case GE_DistanceDistributionEntropy: value->d = d->distance_entropy; break;
        }
        return CCHEM_OK;
    }
    if (index >= GE_EstradaIndex && index <= GE_BipartivityIndex) {
        const spectral_indices_t* s = spectral_indices(mol);
        if (!s) return CCHEM_ERROR_MEMORY;
        switch (index) {
            case GE_EstradaIndex: value->d = s->estrada; break;
            case GE_LaplacianEnergy: value->d = s->laplacian_energy; break;
            case GE_KirchhoffIndex: value->d = s->kirchhoff; break;
            case GE_LogSpanningTreeCount: value->d = s->log_trees; break;
            case GE_SpectralGap: value->d = s->gap; break;
            case GE_BipartivityIndex: value->d = s->bipartivity; break;
        }
        return CCHEM_OK;
    }

    static _Thread_local general_ext_cache_t cache;
    static _Thread_local const molecule_t* owner;
    static _Thread_local uint64_t generation;
    uint64_t token = descriptor_cache_generation();
    if (!token || generation != token || owner != mol) {
        generation = 0;
        if (!compute_core(mol, &cache)) return CCHEM_ERROR_MEMORY;
        owner = mol;
        generation = token;
    }
    if (index == GE_SPS || index == GE_nSPS) {
        const stereo_counts_t* st = stereocenters(mol);
        if (!st) return CCHEM_ERROR_MEMORY;
        value->d = st->spatial_score;
        if (index == GE_nSPS && cache.heavy) value->d /= cache.heavy;
        return CCHEM_OK;
    }
    if (index >= GE_SymmetryClassCount && !cache.symmetry_done) {
        if (!symmetry(mol, &cache)) return CCHEM_ERROR_MEMORY;
        cache.symmetry_done = true;
    }
    *value = cache.values[index];
    return CCHEM_OK;
}

#define ACCESSOR(col, type, text) \
static cchem_status_t desc_ge_##col(const molecule_t* mol, descriptor_value_t* value) { \
    return general_ext_value(mol, GE_##col, value); \
}
GENERAL_EXT_COLUMNS(ACCESSOR)
#undef ACCESSOR

void descriptors_register_general_ext(void) {
#define DEF(col, type, text) \
    { .name = #col, .description = text, .category = DESC_CATEGORY_CUSTOM, \
      .value_type = DESC_VALUE_##type, .compute = desc_ge_##col },
    static const descriptor_def_t defs[] = { GENERAL_EXT_COLUMNS(DEF) };
#undef DEF
    _Static_assert(sizeof(defs) / sizeof(*defs) == NUM_GENERAL_EXT_DESCRIPTORS,
                   "General extended descriptor count mismatch");
    for (int i = 0; i < NUM_GENERAL_EXT_DESCRIPTORS; i++) {
        descriptor_register(&defs[i]);
    }
}
