#ifndef CCHEM_DESCRIPTOR_CACHE_H
#define CCHEM_DESCRIPTOR_CACHE_H

#include "cchem/utils/descriptors.h"

/* Each module computes its own explicitly indexed group. A cache entry is
 * valid only during the batch that created it. The CLI reuses molecule_t
 * storage, and even separately allocated molecules may share an address. */
#define DEFINE_DESCRIPTOR_CACHE(compute_group, size)                              \
static cchem_status_t cached_value(const molecule_t* mol, int index,              \
                                   descriptor_value_t* value) {                  \
    static _Thread_local descriptor_value_t values[size];                         \
    static _Thread_local const molecule_t* owner;                                 \
    static _Thread_local uint64_t generation;                                     \
    uint64_t current = descriptor_cache_generation();                             \
    if (!mol || !value || index < 0 || index >= (size))                           \
        return CCHEM_ERROR_INVALID_INPUT;                                         \
    if (!current || generation != current || owner != mol) {                      \
        generation = 0;                                                           \
        if (compute_group(mol, values) != (size)) return CCHEM_ERROR_MEMORY;       \
        owner = mol;                                                              \
        generation = current;                                                     \
    }                                                                             \
    *value = values[index];                                                       \
    return CCHEM_OK;                                                              \
}

#endif
