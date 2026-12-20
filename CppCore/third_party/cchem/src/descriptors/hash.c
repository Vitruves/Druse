/* Non-cryptographic string features. The supplied SMILES spelling is
 * significant. Character classes are textual patterns, not chemistry. */
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "cchem/canonicalizer/smiles_writer.h"

/* xxHash32, Copyright (c) 2012-2021 Yann Collet, BSD-2-Clause.
 * See pycchem/LICENSE-xxHash.txt. */
#define XXH_PRIME32_1  0x9E3779B1U
#define XXH_PRIME32_2  0x85EBCA77U
#define XXH_PRIME32_3  0xC2B2AE3DU
#define XXH_PRIME32_4  0x27D4EB2FU
#define XXH_PRIME32_5  0x165667B1U

static inline uint32_t xxh32_rotl(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

static inline uint32_t xxh32_round(uint32_t acc, uint32_t input) {
    acc += input * XXH_PRIME32_2;
    acc = xxh32_rotl(acc, 13);
    acc *= XXH_PRIME32_1;
    return acc;
}

static inline uint32_t xxh32_avalanche(uint32_t h32) {
    h32 ^= h32 >> 15;
    h32 *= XXH_PRIME32_2;
    h32 ^= h32 >> 13;
    h32 *= XXH_PRIME32_3;
    h32 ^= h32 >> 16;
    return h32;
}

static uint32_t read_le32(const uint8_t* p) {
    return p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t xxhash32(const void* input, size_t len, uint32_t seed) {
    const uint8_t* p = (const uint8_t*)input;
    const uint8_t* end = p + len;
    uint32_t h32;

    if (len >= 16) {
        const uint8_t* limit = end - 16;
        uint32_t v1 = seed + XXH_PRIME32_1 + XXH_PRIME32_2;
        uint32_t v2 = seed + XXH_PRIME32_2;
        uint32_t v3 = seed + 0;
        uint32_t v4 = seed - XXH_PRIME32_1;

        do {
            v1 = xxh32_round(v1, read_le32(p));
            v2 = xxh32_round(v2, read_le32(p + 4));
            v3 = xxh32_round(v3, read_le32(p + 8));
            v4 = xxh32_round(v4, read_le32(p + 12));
            p += 16;
        } while (p <= limit);

        h32 = xxh32_rotl(v1, 1) + xxh32_rotl(v2, 7) +
              xxh32_rotl(v3, 12) + xxh32_rotl(v4, 18);
    } else {
        h32 = seed + XXH_PRIME32_5;
    }

    h32 += (uint32_t)len;

    while (end - p >= 4) {
        uint32_t k1 = read_le32(p);
        h32 += k1 * XXH_PRIME32_3;
        h32 = xxh32_rotl(h32, 17) * XXH_PRIME32_4;
        p += 4;
    }

    while (p < end) {
        h32 += (*p++) * XXH_PRIME32_5;
        h32 = xxh32_rotl(h32, 11) * XXH_PRIME32_1;
    }

    return xxh32_avalanche(h32);
}

#define HASH_COLUMNS(X) \
    X(HashFull0, "XXH32 of SMILES, seed 0") \
    X(HashFull1, "XXH32 of SMILES, seed 0x12345678") \
    X(HashFull2, "XXH32 of SMILES, seed 0xDEADBEEF") \
    X(HashBigram, "Mean hash of character bigrams") \
    X(HashTrigram, "Mean hash of character trigrams") \
    X(HashQuadgram, "Mean hash of character quadgrams") \
    X(HashAromatic, "Hash of lowercase letters") \
    X(HashAliphatic, "Hash of uppercase letters") \
    X(HashHetero, "Hash of N,O,S,P,F,I letters and Cl,Br tokens") \
    X(HashRing, "Hash of digits including isotope and bracket digits") \
    X(HashBranch, "Hash of branch parentheses") \
    X(MinHash0, "Bigram MinHash signature 0") \
    X(MinHash1, "Bigram MinHash signature 1") \
    X(MinHash2, "Bigram MinHash signature 2") \
    X(MinHash3, "Bigram MinHash signature 3") \
    X(MinHash4, "Bigram MinHash signature 4") \
    X(MinHash5, "Bigram MinHash signature 5") \
    X(MinHash6, "Bigram MinHash signature 6") \
    X(MinHash7, "Bigram MinHash signature 7") \
    X(HashWindowMin, "Minimum four-byte window hash") \
    X(HashWindowMax, "Maximum four-byte window hash") \
    X(HashWindowMean, "Mean four-byte window hash") \
    X(HashPosWeight, "Position-weighted mean character hash") \
    X(HashXorChain, "XOR of position-seeded byte hashes") \
    X(HashTransition, "Hash of transitions between character classes") \
    X(HashAcidic, "Hash of O letters following a branch or double-bond pattern") \
    X(HashBasic, "Hash of N or n letters not preceded by an equals sign") \
    X(HashEntropy, "Window hash range divided by mean") \
    X(HashMinVar, "Variance of eight MinHash values") \
    X(HashIonizable, "XOR of HashAcidic and right-shifted HashBasic")

#define SLOT(name, text) name,
enum { HASH_COLUMNS(SLOT) NUM_HASH_DESCRIPTORS };
#undef SLOT

static const double UNIT = 1.0 / 4294967296.0;

enum { LOWER, UPPER, HETERO, DIGITS, BRANCH, ACID, BASE, FILTERS };

static void text_hashes(const char* s, size_t n, char* work, descriptor_value_t* v) {
    static const unsigned seeds[] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xAC, 0xBA};
    static const int slots[] = {HashAromatic, HashAliphatic, HashHetero, HashRing, HashBranch,
                                HashAcidic, HashBasic};
    char* buf[FILTERS];
    size_t lengths[FILTERS] = {0};
    for (int j = 0; j < FILTERS; j++) buf[j] = work + n*j;
    char previous = 0;
    uint32_t chain = 0, transitions = 0;
    double weighted = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        char type = 'o';
        if (islower(c)) {
            buf[LOWER][lengths[LOWER]++] = c;
            type = 'a';
        } else if (isupper(c)) {
            buf[UPPER][lengths[UPPER]++] = c;
            type = 'A';
        } else if (isdigit(c)) {
            buf[DIGITS][lengths[DIGITS]++] = c;
            type = 'd';
        } else if (c == '(' || c == ')') {
            buf[BRANCH][lengths[BRANCH]++] = c;
            type = 'b';
        }
        if (strchr("NnOoSsPpFI", c)) buf[HETERO][lengths[HETERO]++] = c;
        if ((c == 'C' && s[i+1] == 'l') || (c == 'B' && s[i+1] == 'r')) {
            buf[HETERO][lengths[HETERO]++] = c;
            buf[HETERO][lengths[HETERO]++] = s[i+1];
        }
        if (c == 'O' && i >= 2 && (s[i-1] == ')' || (i >= 4 && s[i-2] == '=')))
            buf[ACID][lengths[ACID]++] = c;
        if ((c == 'N' || c == 'n') && (!i || s[i-1] != '='))
            buf[BASE][lengths[BASE]++] = c;
        if (previous && type != previous) {
            char pair[] = {previous, type};
            transitions ^= xxhash32(pair, 2, (uint32_t)i);
        }
        previous = type;
        chain ^= xxhash32(s+i, 1, (uint32_t)i * 31);
        weighted += (double)xxhash32(s+i, 1, 0) * (i+1);
    }
    uint32_t hash[FILTERS];
    for (int j = 0; j < FILTERS; j++) {
        hash[j] = lengths[j] ? xxhash32(buf[j], lengths[j], seeds[j]) : 0;
        v[slots[j]].d = UNIT * hash[j];
    }
    v[HashIonizable].d = UNIT * (hash[ACID] ^ (hash[BASE] >> 1));
    v[HashXorChain].d = UNIT * chain;
    v[HashTransition].d = UNIT * transitions;
    v[HashPosWeight].d = UNIT * weighted / (.5 * n * (n + 1));
}

static void windows(const char* s, size_t n, descriptor_value_t* v) {
    for (size_t length = 2; length <= 4 && length <= n; length++) {
        uint64_t sum = 0;
        for (size_t i = 0; i + length <= n; i++)
            sum += xxhash32(s+i, length, (uint32_t)length * 0x1111);
        v[HashBigram + length - 2].d = UNIT * sum / (n - length + 1);
    }
    if (n < 2) return;
    double mean = 0;
    for (int j = 0; j < 8; j++) {
        uint32_t minimum = UINT32_MAX;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t hash = xxhash32(s+i, 2, j * 0x1111);
            if (hash < minimum) minimum = hash;
        }
        v[MinHash0 + j].d = UNIT * minimum;
        mean += v[MinHash0 + j].d / 8;
    }
    for (int j = 0; j < 8; j++) {
        double delta = v[MinHash0 + j].d - mean;
        v[HashMinVar].d += delta * delta / 8;
    }
    if (n < 4) return;
    uint32_t lo = UINT32_MAX, hi = 0;
    uint64_t sum = 0;
    for (size_t i = 0; i + 3 < n; i++) {
        uint32_t hash = xxhash32(s+i, 4, 0xAAAA);
        if (hash < lo) lo = hash;
        if (hash > hi) hi = hash;
        sum += hash;
    }
    v[HashWindowMin].d = UNIT * lo;
    v[HashWindowMax].d = UNIT * hi;
    v[HashWindowMean].d = UNIT * sum / (n - 3);
    v[HashEntropy].d = sum ? UNIT * (hi - lo) / v[HashWindowMean].d : 0;
}

int descriptors_compute_hash_all(const molecule_t* mol, descriptor_value_t* v) {
    if (!mol || !v) return -1;
    char* generated = mol->original_smiles ? NULL : molecule_to_smiles(mol, NULL);
    const char* text = generated ? generated : mol->original_smiles;
    if (!text) return -1;
    size_t n = strlen(text);
    memset(v, 0, NUM_HASH_DESCRIPTORS * sizeof(*v));
    if (n) {
        char* work = calloc(n, FILTERS);
        if (!work) {
            free(generated);
            return -1;
        }
        v[HashFull0].d = UNIT * xxhash32(text, n, 0);
        v[HashFull1].d = UNIT * xxhash32(text, n, 0x12345678);
        v[HashFull2].d = UNIT * xxhash32(text, n, 0xDEADBEEF);
        text_hashes(text, n, work, v);
        free(work);
        windows(text, n, v);
    }
    free(generated);
    return NUM_HASH_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_hash_all, NUM_HASH_DESCRIPTORS)
#define ACCESSOR(name, text) \
static cchem_status_t hash_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, name, value); \
}
HASH_COLUMNS(ACCESSOR)

void descriptors_register_hash(void) {
#define DEF(key, text) { .name = #key, .description = text, .category = DESC_CATEGORY_FINGERPRINT, \
    .value_type = DESC_VALUE_DOUBLE, .compute = hash_##key },
    static const descriptor_def_t defs[] = { HASH_COLUMNS(DEF) };
#undef DEF
    for (int i = 0; i < NUM_HASH_DESCRIPTORS; i++) descriptor_register(&defs[i]);
}
