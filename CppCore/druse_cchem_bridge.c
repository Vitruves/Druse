// SPDX-FileCopyrightText: 2026 Johan H.G. Natter
// SPDX-License-Identifier: Apache-2.0

#include "druse_qsar.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cchem/cchem.h"
#include "cchem/splitter/splitter.h"

// Ensure one-time thread-safe initialization of cchem's global descriptor registry.
static pthread_once_t g_cchem_init_once = PTHREAD_ONCE_INIT;

static void init_cchem_registry_once(void) {
    descriptors_init();
}

static void ensure_cchem_initialized(void) {
    pthread_once(&g_cchem_init_once, init_cchem_registry_once);
}

// Per-thread alternating molecule slots so consecutive molecules NEVER share the
// same pointer address (required by descriptor modules that key thread-local caches
// on `const molecule_t*` without checking cache generation).
typedef struct {
    molecule_t *slots[2];
    int next_slot;
} druse_cchem_tl_mol_t;

static _Thread_local druse_cchem_tl_mol_t g_tl_mol = { { NULL, NULL }, 0 };

static molecule_t* tl_acquire_molecule_slot(void) {
    int idx = g_tl_mol.next_slot & 1;
    g_tl_mol.next_slot ^= 1;
    if (!g_tl_mol.slots[idx]) {
        g_tl_mol.slots[idx] = molecule_create();
    }
    return g_tl_mol.slots[idx];
}

void druse_cchem_tl_cleanup(void) {
    for (int i = 0; i < 2; i++) {
        if (g_tl_mol.slots[i]) {
            molecule_free(g_tl_mol.slots[i]);
            g_tl_mol.slots[i] = NULL;
        }
    }
}

// ============================================================================
// MARK: - Descriptor Catalog
// ============================================================================

int32_t druse_qsar_descriptor_count(void) {
    ensure_cchem_initialized();
    return (int32_t)descriptor_count();
}

int32_t druse_qsar_get_descriptor_catalog(
    DruseQSARDescriptorInfo *outInfos,
    int32_t maxCount
) {
    ensure_cchem_initialized();
    if (!outInfos || maxCount <= 0) return 0;

    int total = descriptor_count();
    int limit = total < maxCount ? total : maxCount;
    for (int i = 0; i < limit; i++) {
        const descriptor_def_t *def = &g_descriptor_registry.descriptors[i];
        DruseQSARDescriptorInfo *info = &outInfos[i];
        info->index = i;
        snprintf(info->name, sizeof(info->name), "%s", def->name);
        const char *cat = descriptor_category_name(def->category);
        snprintf(info->category, sizeof(info->category), "%s", cat ? cat : "Other");
        snprintf(info->description, sizeof(info->description), "%s", def->description);
        info->isInteger = (def->value_type == DESC_VALUE_INT);
    }
    return limit;
}

// ============================================================================
// MARK: - Canonicalization, Sanitization & Murcko Scaffold
// ============================================================================

static molecule_t* parse_smiles_into_tl(const char *smiles, bool sanitize) {
    if (!smiles || smiles[0] == '\0') return NULL;

    char err[256] = {0};
    char *working = NULL;

    if (sanitize) {
        sanitize_flags_t flags = (sanitize_flags_t)(
            SANITIZE_UNSALT | SANITIZE_AROMATIZE | SANITIZE_NEUTRALIZE | SANITIZE_NORMALIZE
        );
        char *sanitized = smiles_sanitize(smiles, flags, err, sizeof(err));
        if (sanitized && sanitized[0] != '\0') {
            working = sanitized;
        } else {
            free(sanitized);
        }
    }

    const char *to_canon = working ? working : smiles;
    char *canonical = smiles_canonicalize(to_canon, NULL, err, sizeof(err));
    free(working);

    const char *to_parse = (canonical && canonical[0] != '\0') ? canonical : smiles;
    molecule_t *slot = tl_acquire_molecule_slot();
    if (!slot) {
        free(canonical);
        return NULL;
    }

    cchem_status_t st = smiles_to_molecule_reuse(slot, to_parse, err, sizeof(err));
    free(canonical);
    if (st != CCHEM_OK || slot->num_atoms <= 0) {
        return NULL;
    }

    return slot;
}

bool druse_qsar_canonicalize_smiles(
    const char *smiles,
    bool sanitize,
    char *outBuf,
    int32_t outBufSize
) {
    ensure_cchem_initialized();
    if (!smiles || !outBuf || outBufSize <= 1) return false;
    outBuf[0] = '\0';

    char err[256] = {0};
    char *working = NULL;
    if (sanitize) {
        sanitize_flags_t flags = (sanitize_flags_t)(
            SANITIZE_UNSALT | SANITIZE_AROMATIZE | SANITIZE_NEUTRALIZE | SANITIZE_NORMALIZE
        );
        working = smiles_sanitize(smiles, flags, err, sizeof(err));
    }

    const char *src = (working && working[0] != '\0') ? working : smiles;
    char *canonical = smiles_canonicalize(src, NULL, err, sizeof(err));
    free(working);

    if (!canonical || canonical[0] == '\0') {
        free(canonical);
        return false;
    }

    snprintf(outBuf, (size_t)outBufSize, "%s", canonical);
    free(canonical);
    return true;
}

bool druse_qsar_murcko_scaffold(
    const char *smiles,
    char *outBuf,
    int32_t outBufSize
) {
    ensure_cchem_initialized();
    if (!smiles || !outBuf || outBufSize <= 1) return false;
    outBuf[0] = '\0';

    molecule_t *mol = parse_smiles_into_tl(smiles, true);
    if (!mol) return false;

    if (!mol->rings_computed) {
        molecule_find_rings(mol);
    }

    cchem_status_t st = molecule_get_murcko_scaffold(mol, outBuf, (size_t)outBufSize);
    if (st != CCHEM_OK) {
        outBuf[0] = '\0';
        return false;
    }
    return true;
}

// ============================================================================
// MARK: - Single-Molecule Descriptor Vector (called from TBB workers in C++)
// ============================================================================

bool druse_cchem_compute_row(
    const char *smiles,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    bool sanitize,
    double *outRow
) {
    ensure_cchem_initialized();
    if (!outRow || descriptorCount <= 0) return false;

    for (int32_t j = 0; j < descriptorCount; j++) {
        outRow[j] = NAN;
    }

    molecule_t *mol = parse_smiles_into_tl(smiles, sanitize);
    if (!mol) return false;

    int total = g_descriptor_registry.num_descriptors;
    const descriptor_def_t *defs[MAX_DESCRIPTORS];
    descriptor_value_t vals[MAX_DESCRIPTORS];
    int validCols[MAX_DESCRIPTORS];
    int nReq = 0;

    for (int32_t j = 0; j < descriptorCount && nReq < MAX_DESCRIPTORS; j++) {
        int32_t idx = descriptorIndices ? descriptorIndices[j] : j;
        if (idx >= 0 && idx < total) {
            defs[nReq] = &g_descriptor_registry.descriptors[idx];
            validCols[nReq] = j;
            nReq++;
        }
    }

    if (nReq > 0 && descriptors_compute_resolved(mol, defs, nReq, vals) == CCHEM_OK) {
        for (int k = 0; k < nReq; k++) {
            double v = (defs[k]->value_type == DESC_VALUE_INT) ? (double)vals[k].i : vals[k].d;
            outRow[validCols[k]] = isfinite(v) ? v : NAN;
        }
        return true;
    }

    // Per-descriptor fallback if a single descriptor returned an error for an unusual molecule
    for (int k = 0; k < nReq; k++) {
        descriptor_value_t val;
        memset(&val, 0, sizeof(val));
        if (defs[k]->compute(mol, &val) == CCHEM_OK) {
            double v = (defs[k]->value_type == DESC_VALUE_INT) ? (double)val.i : val.d;
            outRow[validCols[k]] = isfinite(v) ? v : NAN;
        }
    }
    return true;
}

bool druse_cchem_compute_wave_autocorr_row(
    const char *smiles,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    bool sanitize,
    double *outRow
) {
    ensure_cchem_initialized();
    const int32_t nWave = (waveRadius >= 0 && waveChannels > 0)
        ? (waveRadius + 1) * 2 * waveChannels : 0;
    const int32_t nAC = includeAutocorr2D ? CCHEM_AUTOCORR2D_FP_SIZE : 0;
    const int32_t total = nWave + nAC;
    if (!outRow || total <= 0) return false;

    for (int32_t j = 0; j < total; j++) {
        outRow[j] = NAN;
    }

    molecule_t *mol = parse_smiles_into_tl(smiles, sanitize);
    if (!mol) return false;
    if (!mol->rings_computed) {
        molecule_find_rings(mol);
    }

    int32_t offset = 0;
    if (nWave > 0) {
        float waveBuf[5 * 2 * CCHEM_WAVE_FP_MAX_CHANNELS];
        int got = molecule_wave_fingerprint(mol, waveRadius, waveChannels, waveBuf, (size_t)nWave);
        if (got != nWave) return false;
        for (int32_t j = 0; j < nWave; j++) {
            outRow[offset + j] = isfinite(waveBuf[j]) ? (double)waveBuf[j] : 0.0;
        }
        offset += nWave;
    }
    if (nAC > 0) {
        float acBuf[CCHEM_AUTOCORR2D_FP_SIZE];
        int got = molecule_autocorr2d_fingerprint(mol, acBuf, CCHEM_AUTOCORR2D_FP_SIZE);
        if (got != CCHEM_AUTOCORR2D_FP_SIZE) return false;
        for (int32_t j = 0; j < nAC; j++) {
            outRow[offset + j] = isfinite(acBuf[j]) ? (double)acBuf[j] : 0.0;
        }
    }
    return true;
}

static inline uint64_t druse_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static bool fold_cchem_ids_to_bits(
    const molecule_t *mol,
    int32_t radius,
    int32_t numBits,
    bool pharmacophore,
    double *outBits
) {
    for (int32_t b = 0; b < numBits; b++) {
        outBits[b] = 0.0;
    }
    int needed = pharmacophore
        ? molecule_pharmacophore_fingerprint(mol, radius, NULL, 0)
        : molecule_circular_fingerprint(mol, radius, NULL, 0);
    if (needed < 0) return false;
    if (needed == 0) return true;

    uint64_t stackBuf[2048];
    uint64_t *ids = stackBuf;
    if (needed > 2048) {
        ids = (uint64_t *)malloc((size_t)needed * sizeof(uint64_t));
        if (!ids) return false;
    }
    int got = pharmacophore
        ? molecule_pharmacophore_fingerprint(mol, radius, ids, (size_t)needed)
        : molecule_circular_fingerprint(mol, radius, ids, (size_t)needed);
    if (got > 0) {
        uint64_t mod = (uint64_t)numBits;
        for (int i = 0; i < got; i++) {
            uint64_t h = druse_splitmix64(ids[i]);
            outBits[h % mod] = 1.0;
        }
    }
    if (ids != stackBuf) {
        free(ids);
    }
    return got >= 0;
}

bool druse_cchem_compute_circular_fp_row(
    const char *smiles,
    int32_t pharmRadius,
    int32_t pharmBits,
    int32_t circRadius,
    int32_t circBits,
    bool sanitize,
    double *outRow
) {
    ensure_cchem_initialized();
    const int32_t nPharm = (pharmRadius >= 0 && pharmBits > 0) ? pharmBits : 0;
    const int32_t nCirc  = (circRadius  >= 0 && circBits  > 0) ? circBits  : 0;
    const int32_t total = nPharm + nCirc;
    if (!outRow || total <= 0) return false;

    for (int32_t j = 0; j < total; j++) {
        outRow[j] = NAN;
    }

    molecule_t *mol = parse_smiles_into_tl(smiles, sanitize);
    if (!mol) return false;
    if (!mol->rings_computed) {
        molecule_find_rings(mol);
    }

    int32_t offset = 0;
    if (nPharm > 0) {
        if (!fold_cchem_ids_to_bits(mol, pharmRadius, nPharm, true, outRow + offset)) {
            return false;
        }
        offset += nPharm;
    }
    if (nCirc > 0) {
        if (!fold_cchem_ids_to_bits(mol, circRadius, nCirc, false, outRow + offset)) {
            return false;
        }
    }
    return true;
}

bool druse_cchem_compute_fused_row(
    const char *smiles,
    const int32_t *descriptorIndices,
    int32_t descriptorCount,
    int32_t waveRadius,
    int32_t waveChannels,
    bool includeAutocorr2D,
    int32_t pharmRadius,
    int32_t pharmBits,
    int32_t circRadius,
    int32_t circBits,
    bool sanitize,
    double *outDescriptors,
    double *outWaveAutocorr,
    double *outCircularFP
) {
    ensure_cchem_initialized();

    const int32_t nDesc  = (outDescriptors && descriptorCount > 0) ? descriptorCount : 0;
    const int32_t nWave  = (outWaveAutocorr && waveRadius >= 0 && waveChannels > 0)
        ? (waveRadius + 1) * 2 * waveChannels : 0;
    const int32_t nAC    = (outWaveAutocorr && includeAutocorr2D) ? CCHEM_AUTOCORR2D_FP_SIZE : 0;
    const int32_t nWaveAC = nWave + nAC;
    const int32_t nPharm = (outCircularFP && pharmRadius >= 0 && pharmBits > 0) ? pharmBits : 0;
    const int32_t nCirc  = (outCircularFP && circRadius  >= 0 && circBits  > 0) ? circBits  : 0;
    const int32_t nCircFP = nPharm + nCirc;

    if (nDesc <= 0 && nWaveAC <= 0 && nCircFP <= 0) return false;

    for (int32_t j = 0; j < nDesc; j++) outDescriptors[j] = NAN;
    for (int32_t j = 0; j < nWaveAC; j++) outWaveAutocorr[j] = NAN;
    for (int32_t j = 0; j < nCircFP; j++) outCircularFP[j] = NAN;

    molecule_t *mol = parse_smiles_into_tl(smiles, sanitize);
    if (!mol) return false;

    // 1. Selected cchem descriptors
    if (nDesc > 0) {
        int total = g_descriptor_registry.num_descriptors;
        const descriptor_def_t *defs[MAX_DESCRIPTORS];
        descriptor_value_t vals[MAX_DESCRIPTORS];
        int validCols[MAX_DESCRIPTORS];
        int nReq = 0;

        for (int32_t j = 0; j < nDesc && nReq < MAX_DESCRIPTORS; j++) {
            int32_t idx = descriptorIndices ? descriptorIndices[j] : j;
            if (idx >= 0 && idx < total) {
                defs[nReq] = &g_descriptor_registry.descriptors[idx];
                validCols[nReq] = j;
                nReq++;
            }
        }

        if (nReq > 0) {
            if (descriptors_compute_resolved(mol, defs, nReq, vals) == CCHEM_OK) {
                for (int k = 0; k < nReq; k++) {
                    double v = (defs[k]->value_type == DESC_VALUE_INT) ? (double)vals[k].i : vals[k].d;
                    outDescriptors[validCols[k]] = isfinite(v) ? v : NAN;
                }
            } else {
                for (int k = 0; k < nReq; k++) {
                    descriptor_value_t val;
                    memset(&val, 0, sizeof(val));
                    if (defs[k]->compute(mol, &val) == CCHEM_OK) {
                        double v = (defs[k]->value_type == DESC_VALUE_INT) ? (double)val.i : val.d;
                        outDescriptors[validCols[k]] = isfinite(v) ? v : NAN;
                    }
                }
            }
        }
    }

    // 2. WaveFP + Autocorr2D on the same parsed molecule_t
    if (nWaveAC > 0) {
        if (!mol->rings_computed) {
            molecule_find_rings(mol);
        }
        int32_t offset = 0;
        if (nWave > 0) {
            float waveBuf[5 * 2 * CCHEM_WAVE_FP_MAX_CHANNELS];
            int got = molecule_wave_fingerprint(mol, waveRadius, waveChannels, waveBuf, (size_t)nWave);
            if (got != nWave) return false;
            for (int32_t j = 0; j < nWave; j++) {
                outWaveAutocorr[offset + j] = isfinite(waveBuf[j]) ? (double)waveBuf[j] : 0.0;
            }
            offset += nWave;
        }
        if (nAC > 0) {
            float acBuf[CCHEM_AUTOCORR2D_FP_SIZE];
            int got = molecule_autocorr2d_fingerprint(mol, acBuf, CCHEM_AUTOCORR2D_FP_SIZE);
            if (got != CCHEM_AUTOCORR2D_FP_SIZE) return false;
            for (int32_t j = 0; j < nAC; j++) {
                outWaveAutocorr[offset + j] = isfinite(acBuf[j]) ? (double)acBuf[j] : 0.0;
            }
        }
    }

    // 3. Pharmacophore FCFP + Circular ECFP on the same parsed molecule_t
    if (nCircFP > 0) {
        if (!mol->rings_computed) {
            molecule_find_rings(mol);
        }
        int32_t offset = 0;
        if (nPharm > 0) {
            if (!fold_cchem_ids_to_bits(mol, pharmRadius, nPharm, true, outCircularFP + offset)) {
                return false;
            }
            offset += nPharm;
        }
        if (nCirc > 0) {
            if (!fold_cchem_ids_to_bits(mol, circRadius, nCirc, false, outCircularFP + offset)) {
                return false;
            }
        }
    }

    return true;
}
