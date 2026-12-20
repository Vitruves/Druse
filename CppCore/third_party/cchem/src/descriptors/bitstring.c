/* Byte statistics describe the SMILES supplied to the parser. The three
 * elemental summaries below use parsed atoms to distinguish e.g. Cl from C
 * and ignore stereo labels and explicit hydrogen characters. */
#include "cchem/compat.h"
#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cache.h"
#include "properties.h"
#include "cchem/canonicalizer/element.h"
#include "cchem/canonicalizer/smiles_writer.h"

#define BITSTRING_COLUMNS(X) \
    X(LowercaseRatio, "Fraction of lowercase bytes") \
    X(CaseAlternation, "Case transitions between successive letters") \
    X(Bit5Sum, "Byte count with bit 5 set") \
    X(CaseEntropy, "Base-two entropy of letter case") \
    X(BitColumnSum, "Sum of bit column counts") \
    X(BitColumnVariance, "Population variance of eight bit column counts") \
    X(HighNibbleSum, "Sum of high nibbles") \
    X(LowNibbleSum, "Sum of low nibbles") \
    X(NibbleRatio, "High nibble / low nibble sum") \
    X(HammingDistanceSum, "Sum of adjacent Hamming distances") \
    X(MeanHammingDistance, "Mean adjacent Hamming distance") \
    X(XORChainValue, "XOR of all bytes") \
    X(BitTransitions, "Bit flips between adjacent bytes") \
    X(TotalPopcount, "Total popcount of SMILES") \
    X(MeanPopcount, "Mean popcount per byte") \
    X(PopcountVariance, "Population variance of byte popcounts") \
    X(BitDensity, "Fraction of set bits") \
    X(StructureCharCount, "Count of bracket, branch, stereo and multiple bond symbols") \
    X(DigitCount, "Count of digits including isotope and bracket digits") \
    X(BranchDepth, "Maximum parenthesis nesting") \
    X(ShannonEntropy, "Base-two entropy of byte frequencies") \
    X(UniqueCharCount, "Number of distinct bytes") \
    X(StringLength, "SMILES length in bytes") \
    X(DJB2Hash, "64-bit DJB2 hash modulo 10000") \
    X(CharacterSum, "Sum of ASCII codes") \
    X(HeteroCharSum, "Sum of heteroatom symbol bytes with aromatic case") \
    X(CarbonCharRatio, "Carbon atoms per SMILES byte") \
    X(ENegPopcount, "Popcount of N,O,F,S symbols with aromatic case") \
    X(WeightedElemSum, "Sum of heavy-atom Pauling electronegativities") \
    X(MeanCharValue, "Mean ASCII code")

#define SLOT(name, text) name,
enum { BITSTRING_COLUMNS(SLOT) NUM_BITSTRING_DESCRIPTORS };
#undef SLOT

static double entropy(int count, size_t total) {
    if (!count) return 0;
    double p = (double)count / total;
    return -p * log2(p);
}

int descriptors_compute_bitstring_all(const molecule_t* mol, descriptor_value_t* v) {
    if (!mol || !v) return -1;
    char* generated = mol->original_smiles ? NULL : molecule_to_smiles(mol, NULL);
    const char* text = generated ? generated : mol->original_smiles;
    if (!text) return -1;
    size_t n = strlen(text);
    memset(v, 0, NUM_BITSTRING_DESCRIPTORS * sizeof(*v));
    if (!n) {
        free(generated);
        return NUM_BITSTRING_DESCRIPTORS;
    }
    int counts[256] = {0}, columns[8] = {0};
    int lower = 0, upper = 0, previous = 0, depth = 0, high = 0, low = 0;
    int total = 0, squares = 0, hamming = 0, chain = 0;
    uint64_t hash = 5381;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)text[i];
        counts[c]++;
        if (isalpha(c)) {
            int current = islower(c) ? -1 : 1;
            lower += current < 0;
            upper += current > 0;
            if (previous && previous != current) v[CaseAlternation].d++;
            previous = current;
        }
        if (isdigit(c)) v[DigitCount].d++;
        if (strchr("()[]=#@/\\", c)) v[StructureCharCount].d++;
        depth += (c == '(') - (c == ')');
        if (depth > v[BranchDepth].d) v[BranchDepth].d = depth;
        for (int bit = 0; bit < 8; bit++) columns[bit] += (c >> bit) & 1;
        high += c >> 4;
        low += c & 15;
        int pc = __builtin_popcount(c);
        total += pc;
        squares += pc * pc;
        if (i) hamming += __builtin_popcount(c ^ (unsigned char)text[i-1]);
        chain ^= c;
        hash = hash * 33 + c;
        v[CharacterSum].d += c;
    }
    free(generated);
    v[LowercaseRatio].d = (double)lower / n;
    v[Bit5Sum].d = columns[5];
    v[CaseEntropy].d = entropy(lower, lower+upper) + entropy(upper, lower+upper);
    v[BitColumnSum].d = total;
    for (int bit = 0; bit < 8; bit++) {
        double d = columns[bit] - total / 8.;
        v[BitColumnVariance].d += d*d / 8;
    }
    v[HighNibbleSum].d = high;
    v[LowNibbleSum].d = low;
    v[NibbleRatio].d = low ? (double)high / low : 0;
    v[HammingDistanceSum].d = v[BitTransitions].d = hamming;
    v[MeanHammingDistance].d = n > 1 ? (double)hamming / (n - 1) : 0;
    v[XORChainValue].d = chain;
    v[TotalPopcount].d = total;
    double mean = (double)total / n;
    v[MeanPopcount].d = mean;
    v[PopcountVariance].d = fmax(0.0, (double)squares / n - mean * mean);
    v[BitDensity].d = mean / 8;
    for (int i = 0; i < 256; i++) {
        if (counts[i]) v[UniqueCharCount].d++;
        v[ShannonEntropy].d += entropy(counts[i], n);
    }
    v[StringLength].d = (double)n;
    v[DJB2Hash].d = (double)(hash % 10000);
    v[MeanCharValue].d = v[CharacterSum].d / n;
    int carbons = 0;
    for (int i = 0; i < mol->num_atoms; i++) {
        const atom_t* a = &mol->atoms[i];
        element_t e = a->element;
        if (e == ELEM_H) continue;
        v[WeightedElemSum].d += get_elem_props(e)->en;
        if (e == ELEM_C) {
            carbons++;
            continue;
        }
        const char* sym = element_to_symbol(e);
        for (; sym && *sym; sym++) {
            unsigned char c = (unsigned char)(a->aromatic ? tolower((unsigned char)*sym) : *sym);
            v[HeteroCharSum].d += c;
            if (e == ELEM_N || e == ELEM_O || e == ELEM_F || e == ELEM_S)
                v[ENegPopcount].d += __builtin_popcount(c);
        }
    }
    v[CarbonCharRatio].d = (double)carbons / n;
    return NUM_BITSTRING_DESCRIPTORS;
}

DEFINE_DESCRIPTOR_CACHE(descriptors_compute_bitstring_all, NUM_BITSTRING_DESCRIPTORS)
#define ACCESSOR(name, text) \
static cchem_status_t bit_##name(const molecule_t* mol, descriptor_value_t* value) { \
    return cached_value(mol, name, value); \
}
BITSTRING_COLUMNS(ACCESSOR)

void descriptors_register_bitstring(void) {
#define DEF(key, text) { .name = #key, .description = text, .category = DESC_CATEGORY_BITSTRING, \
    .value_type = DESC_VALUE_DOUBLE, .compute = bit_##key },
    static const descriptor_def_t defs[] = { BITSTRING_COLUMNS(DEF) };
#undef DEF
    for (int i = 0; i < NUM_BITSTRING_DESCRIPTORS; i++) descriptor_register(&defs[i]);
}
