/**
 * @file splitter.c
 * @brief Dataset splitting implementation for train/test/validation splits
 */

#include "cchem/compat.h"
#include <stdio.h>
#include <ctype.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#define usleep(us) Sleep((us) / 1000)
#else
#include <unistd.h>
#endif

#include "cchem/splitter/splitter.h"
#include "cchem/cchem.h"
#include "cchem/utils/csv.h"
#include "cchem/utils/threading.h"
#include "cchem/utils/progress.h"
#include "../utils/output.h"
#include "../canonicalizer/environment.h"
#include "../canonicalizer/canon_internal.h"
#include <stdatomic.h>

/* ========================================================================
 * Deterministic, thread-safe local PRNG (SplitMix64)
 * ======================================================================== */

typedef struct {
    uint64_t state;
} split_rng_t;

static void rng_seed(split_rng_t* rng, unsigned int seed) {
    uint64_t s = seed ? (uint64_t)seed : (uint64_t)time(NULL);
    rng->state = s ? s : UINT64_C(0x9e3779b97f4a7c15);
}

static uint64_t rng_next(split_rng_t* rng) {
    uint64_t z = (rng->state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

/* Unbiased uniform integer in [0, bound) */
static int rng_bound(split_rng_t* rng, int bound) {
    uint64_t ubound = (uint64_t)bound;
    uint64_t threshold = (-ubound) % ubound;
    for (;;) {
        uint64_t r = rng_next(rng);
        if (r >= threshold) return (int)(r % ubound);
    }
}

/* ========================================================================
 * Ratio parsing
 * ======================================================================== */

cchem_status_t splitter_parse_ratios(const char* ratio_str, double* ratios, int* num_ratios) {
    if (!ratio_str || !ratios || !num_ratios) {
        return CCHEM_ERROR_INVALID_INPUT;
    }

    int count = 0;
    double sum = 0.0;
    const char* token = ratio_str;
    for (;;) {
        if (count == SPLITTER_MAX_SPLITS) return CCHEM_ERROR_INVALID_INPUT;
        char* end;
        errno = 0;
        double val = strtod(token, &end);
        if (end == token || errno == ERANGE || !isfinite(val) || val <= 0)
            return CCHEM_ERROR_INVALID_INPUT;
        while (isspace((unsigned char)*end)) end++;
        ratios[count++] = val;
        sum += val;
        if (!*end) break;
        if (*end != ',') return CCHEM_ERROR_INVALID_INPUT;
        token = end + 1;
    }

    if (count < 2 || !isfinite(sum)) {
        return CCHEM_ERROR_INVALID_INPUT;
    }

    /* Normalize to sum to 1.0 */
    for (int i = 0; i < count; i++) {
        ratios[i] /= sum;
        if (!ratios[i]) return CCHEM_ERROR_INVALID_INPUT;
    }

    /* Zero out remaining slots */
    for (int i = count; i < SPLITTER_MAX_SPLITS; i++) {
        ratios[i] = 0.0;
    }

    *num_ratios = count;
    return CCHEM_OK;
}

static bool valid_split_options(const split_options_t* options) {
    if (!options || options->num_splits < 2 || options->num_splits > SPLITTER_MAX_SPLITS)
        return false;
    double sum = 0;
    for (int i = 0; i < options->num_splits; i++) {
        double ratio = options->ratios[i];
        if (!isfinite(ratio) || ratio < 0 || ratio > 1) return false;
        sum += ratio;
    }
    return fabs(sum - 1.0) < 1e-9;
}

/* ========================================================================
 * Murcko scaffold extraction
 * ======================================================================== */

/* Main-group covalent elements that replace pruned single bonds with H
 * in Murcko decomposition (matching RDKit's implicit-H valence table,
 * excluding transition metals and divalent-default heavy p-block metals Sn/Pb). */
static bool element_fills_pruned_h(element_t elem) {
    switch (elem) {
        case ELEM_B:  case ELEM_C:  case ELEM_N:  case ELEM_O:  case ELEM_F:
        case ELEM_Si: case ELEM_P:  case ELEM_S:  case ELEM_Cl:
        case ELEM_Ge: case ELEM_As: case ELEM_Se: case ELEM_Br:
        case ELEM_Sb: case ELEM_Te: case ELEM_I:
            return true;
        default:
            return false;
    }
}

/* Use the same heavy-atom core as the framework descriptors. Keep
 * exact hydrogen counts when pruning substituents (including charged
 * atoms like [n+]/[N+]/[S+]/[P+]/[B-]/[C-], non-organic atoms like
 * [Si]/[As], and radicals), strip stereo/isotopes, and canonicalize
 * in-place to avoid cloning. */
static cchem_status_t scaffold_smiles_reuse(const molecule_t* mol,
                                            molecule_t* work_scaffold,
                                            char** out) {
    *out = NULL;
    if (mol->rings_computed && !mol->num_rings) {
        *out = strdup("");
        return *out ? CCHEM_OK : CCHEM_ERROR_MEMORY;
    }

    int stack_buf[512];
    int n = mol->num_atoms;
    int* deg = (n <= 256) ? stack_buf : (int*)malloc((size_t)(2 * n) * sizeof(int));
    if (!deg) return CCHEM_ERROR_MEMORY;
    int* map = deg + n;

    int count = molecule_scaffold_degrees(mol, deg, map);
    if (!count) {
        if (deg != stack_buf) free(deg);
        *out = strdup("");
        return *out ? CCHEM_OK : CCHEM_ERROR_MEMORY;
    }

    cchem_status_t status = CCHEM_ERROR_MEMORY;
    bool owns_scaffold = (work_scaffold == NULL);
    molecule_t* scaffold = work_scaffold;
    if (scaffold) {
        molecule_reset(scaffold);
    } else {
        scaffold = molecule_create_with_capacity(n, mol->num_bonds);
        if (!scaffold) goto done;
    }

    for (int i = 0; i < n; i++) {
        if (!deg[i]) {
            map[i] = -1;
            continue;
        }
        const atom_t* atom = &mol->atoms[i];
        int idx = molecule_add_atom_full(scaffold, atom);
        if (idx < 0) goto done;
        atom_t* kept = &scaffold->atoms[idx];
        kept->chirality = CHIRALITY_NONE;
        kept->chirality_class = 0;
        kept->isotope = 0;
        kept->atom_class = 0;

        /* Count exact pruned heavy valence and explicit H neighbors */
        int orig_h = atom->implicit_h_count;
        int explicit_h = 0, pruned_heavy = 0, pruned_valence = 0;
        for (int k = 0; k < atom->num_neighbors; k++) {
            int j = atom->neighbors[k];
            if (mol->atoms[j].element == ELEM_H) {
                explicit_h++;
            } else if (!deg[j]) {
                pruned_heavy++;
                pruned_valence += bond_get_int_order(&mol->bonds[atom->neighbor_bonds[k]]);
            }
        }
        orig_h += explicit_h;

        bool is_exocyclic = (deg[i] == 1);
        if (!is_exocyclic) {
            if (pruned_heavy > 0 || explicit_h > 0) {
                /* Unbracketed neutral S/P/I fall back to lowest allowed valence */
                if (!atom->charge && atom->h_count < 0 && !atom->aromatic &&
                    (atom->element == ELEM_S || atom->element == ELEM_P || atom->element == ELEM_I)) {
                    kept->h_count = -1;
                } else if (element_fills_pruned_h(atom->element)) {
                    int new_h = orig_h + pruned_valence;
                    if (new_h > MAX_BRACKET_H) new_h = MAX_BRACKET_H;
                    kept->h_count = new_h;
                } else if (explicit_h > 0) {
                    kept->h_count = orig_h <= MAX_BRACKET_H ? orig_h : MAX_BRACKET_H;
                }
            } else if (atom->chirality != CHIRALITY_NONE && !atom->charge &&
                       element_is_organic_subset(atom->element)) {
                kept->h_count = orig_h <= MAX_BRACKET_H ? orig_h : MAX_BRACKET_H;
            }
        } else {
            /* Exocyclic =X atom */
            if ((pruned_heavy > 0 || explicit_h > 0 || atom->chirality != CHIRALITY_NONE) &&
                !atom->charge && element_is_organic_subset(atom->element)) {
                kept->h_count = -1;
            } else if (explicit_h > 0) {
                kept->h_count = orig_h <= MAX_BRACKET_H ? orig_h : MAX_BRACKET_H;
            }
        }

        map[i] = idx;
    }

    for (int i = 0; i < mol->num_bonds; i++) {
        const bond_t* bond = &mol->bonds[i];
        int a = map[bond->atom1], b = map[bond->atom2];
        if (a >= 0 && b >= 0 && molecule_add_bond(scaffold, a, b, bond_base_type(bond->type)) < 0)
            goto done;
    }

    status = molecule_perceive_aromaticity(scaffold);
    if (status != CCHEM_OK) goto done;
    molecule_calc_implicit_h(scaffold);

    /* Clear redundant explicit h_count on neutral organic atoms so output
     * avoids unnecessary brackets while preserving radicals accurately. */
    for (int i = 0; i < scaffold->num_atoms; i++) {
        atom_t* a = &scaffold->atoms[i];
        if (a->h_count >= 0 && !a->charge && element_is_organic_subset(a->element)) {
            int target_h = a->h_count;
            a->h_count = -1;
            if (atom_calc_implicit_h(a, scaffold) != target_h) {
                a->h_count = target_h;
            }
        }
    }

    *out = molecule_canonicalize_inplace_to_smiles(scaffold, &CANON_OPTIONS_MINIMAL);
    if (!*out) status = CCHEM_ERROR_INVALID_SMILES;
done:
    if (owns_scaffold) molecule_free(scaffold);
    if (deg != stack_buf) free(deg);
    return status;
}

static cchem_status_t scaffold_smiles(const molecule_t* mol, char** out) {
    return scaffold_smiles_reuse(mol, NULL, out);
}

cchem_status_t molecule_get_murcko_scaffold(const molecule_t* mol,
                                            char* scaffold_buf,
                                            size_t scaffold_buf_size) {
    if (!mol || !scaffold_buf || scaffold_buf_size < 2) return CCHEM_ERROR_INVALID_INPUT;
    scaffold_buf[0] = '\0';
    char* smiles;
    cchem_status_t status = scaffold_smiles(mol, &smiles);
    if (status != CCHEM_OK) return status;
    size_t len = strlen(smiles);
    if (len >= scaffold_buf_size) status = CCHEM_ERROR_INVALID_INPUT;
    else memcpy(scaffold_buf, smiles, len + 1);
    free(smiles);
    return status;
}

cchem_status_t smiles_get_murcko_scaffold(const char* smiles,
                                          char* scaffold_buf,
                                          size_t scaffold_buf_size,
                                          char* error_buf,
                                          size_t error_buf_size) {
    if (!smiles || !scaffold_buf) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Invalid input");
        return CCHEM_ERROR_INVALID_INPUT;
    }
    molecule_t* mol = smiles_to_molecule(smiles, error_buf, error_buf_size);
    if (!mol) return CCHEM_ERROR_PARSE;
    cchem_status_t status = molecule_get_murcko_scaffold(mol, scaffold_buf, scaffold_buf_size);
    molecule_free(mol);
    if (error_buf && status != CCHEM_OK)
        snprintf(error_buf, error_buf_size, "%s", status == CCHEM_ERROR_INVALID_INPUT ?
                 "Scaffold buffer too small" : "Could not compute scaffold");
    return status;
}

/* ========================================================================
 * Split result management
 * ======================================================================== */

split_result_t* split_result_create(int num_rows, int num_splits) {
    split_result_t* result = calloc(1, sizeof(split_result_t));
    if (!result) return NULL;

    result->assignments = calloc(num_rows, sizeof(split_assignment_t));
    result->split_counts = calloc(num_splits, sizeof(int));

    if (!result->assignments || !result->split_counts) {
        split_result_free(result);
        return NULL;
    }

    result->num_assignments = num_rows;
    result->num_splits = num_splits;
    return result;
}

void split_result_free(split_result_t* result) {
    if (result) {
        free(result->assignments);
        free(result->split_counts);
        free(result);
    }
}

/* ========================================================================
 * Random splitting
 * ======================================================================== */

/* Largest-remainder allocation. Independent rounding can exhaust all
 * rows before the last split, even for four equal parts of six rows. */
static void partition_sizes(int rows, const double* ratios, int n, int* sizes) {
    double remainder[SPLITTER_MAX_SPLITS];
    int left = rows;
    for (int i = 0; i < n; i++) {
        double exact = rows * ratios[i];
        sizes[i] = (int)exact;
        if (sizes[i] > left) sizes[i] = left;
        left -= sizes[i];
        remainder[i] = exact - sizes[i];
    }
    while (left-- > 0) {
        int best = 0;
        for (int i = 1; i < n; i++)
            if (remainder[i] > remainder[best]) best = i;
        sizes[best]++;
        remainder[best] -= 1;
    }
}

/* Fisher-Yates shuffle with thread-safe deterministic PRNG */
static void shuffle_indices(int* indices, int n, unsigned int seed) {
    split_rng_t rng;
    rng_seed(&rng, seed);

    for (int i = n - 1; i > 0; i--) {
        int j = rng_bound(&rng, i + 1);
        int tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
    }
}

split_result_t* splitter_random_split(int num_rows, const split_options_t* options) {
    if (num_rows <= 0 || !valid_split_options(options)) {
        return NULL;
    }

    split_result_t* result = split_result_create(num_rows, options->num_splits);
    if (!result) return NULL;

    /* Create and shuffle indices */
    int* indices = malloc(num_rows * sizeof(int));
    if (!indices) {
        split_result_free(result);
        return NULL;
    }

    for (int i = 0; i < num_rows; i++) {
        indices[i] = i;
    }

    shuffle_indices(indices, num_rows, options->seed);

    partition_sizes(num_rows, options->ratios, options->num_splits, result->split_counts);
    int assigned = 0;
    for (int split = 0; split < options->num_splits; split++) {
        for (int i = 0; i < result->split_counts[split]; i++) {
            int idx = indices[assigned++];
            result->assignments[idx] = (split_assignment_t){split, idx};
        }
    }

    free(indices);
    return result;
}

/* ========================================================================
 * Scaffold-based splitting
 * ======================================================================== */

typedef struct {
    const char* smiles;
    int row;
    char* scaffold;
    cchem_status_t status;
} scaffold_task_arg_t;

typedef struct {
    scaffold_task_arg_t* tasks;
    int num_molecules;
    atomic_int next_idx;
    atomic_int completed;
} scaffold_batch_t;

#define SCAFFOLD_CHUNK_SIZE 64

static void* scaffold_batch_worker(void* arg) {
    scaffold_batch_t* batch = (scaffold_batch_t*)arg;
    molecule_t* mol = molecule_create();
    molecule_t* work_scaffold = molecule_create();
    if (!mol || !work_scaffold) {
        molecule_free(mol);
        molecule_free(work_scaffold);
        int start;
        while ((start = atomic_fetch_add(&batch->next_idx, SCAFFOLD_CHUNK_SIZE)) < batch->num_molecules) {
            int end = start + SCAFFOLD_CHUNK_SIZE;
            if (end > batch->num_molecules) end = batch->num_molecules;
            for (int i = start; i < end; i++) batch->tasks[i].status = CCHEM_ERROR_MEMORY;
            atomic_fetch_add(&batch->completed, end - start);
        }
        return NULL;
    }

    int start;
    while ((start = atomic_fetch_add(&batch->next_idx, SCAFFOLD_CHUNK_SIZE)) < batch->num_molecules) {
        int end = start + SCAFFOLD_CHUNK_SIZE;
        if (end > batch->num_molecules) end = batch->num_molecules;
        for (int i = start; i < end; i++) {
            scaffold_task_arg_t* task = &batch->tasks[i];
            cchem_status_t st = smiles_to_molecule_reuse(mol, task->smiles, NULL, 0);
            task->status = (st == CCHEM_OK)
                ? scaffold_smiles_reuse(mol, work_scaffold, &task->scaffold)
                : CCHEM_ERROR_PARSE;
        }
        atomic_fetch_add(&batch->completed, end - start);
    }

    molecule_free(work_scaffold);
    molecule_free(mol);
    return NULL;
}

static void free_scaffold_tasks(scaffold_task_arg_t* tasks, int count) {
    for (int i = 0; i < count; i++) free(tasks[i].scaffold);
    free(tasks);
}

/* Groups are contiguous runs of equal scaffold keys in the sorted tasks. */
typedef struct {
    scaffold_task_arg_t* first;
    int count, order;
} scaffold_group_t;

static int compare_scaffolds(const void* a, const void* b) {
    const scaffold_task_arg_t* left = a;
    const scaffold_task_arg_t* right = b;
    int cmp = strcmp(left->scaffold, right->scaffold);
    return cmp ? cmp : left->row - right->row;
}

static int largest_group_first(const void* a, const void* b) {
    const scaffold_group_t* left = a;
    const scaffold_group_t* right = b;
    if (left->count != right->count) return right->count - left->count;
    return left->order - right->order;
}

static cchem_status_t scaffold_split(const char** smiles, int num_molecules,
                                     const split_options_t* options, split_result_t** output,
                                     char* error_buf, size_t error_buf_size) {
    if (!smiles || num_molecules <= 0 || !valid_split_options(options)) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Invalid input parameters");
        return CCHEM_ERROR_INVALID_INPUT;
    }

    int num_threads = options->num_threads > 0 ? options->num_threads : parallel_get_num_cores();
    if (num_threads > num_molecules) num_threads = num_molecules;

    /* Allocate task arguments */
    scaffold_task_arg_t* tasks = calloc(num_molecules, sizeof(scaffold_task_arg_t));
    if (!tasks) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Memory allocation failed");
        return CCHEM_ERROR_MEMORY;
    }
    for (int i = 0; i < num_molecules; i++) {
        tasks[i].row = i;
        tasks[i].smiles = smiles[i];
    }

    scaffold_batch_t batch = {
        .tasks = tasks,
        .num_molecules = num_molecules,
    };
    atomic_init(&batch.next_idx, 0);
    atomic_init(&batch.completed, 0);

    if (num_threads <= 1) {
        scaffold_batch_worker(&batch);
    } else {
        thread_pool_t* pool = thread_pool_create(num_threads);
        if (!pool) {
            free_scaffold_tasks(tasks, num_molecules);
            if (error_buf) snprintf(error_buf, error_buf_size, "Failed to create thread pool");
            return CCHEM_ERROR_THREAD;
        }

        progress_t* progress = NULL;
        if (options->verbose) {
            progress_config_t prog_config = PROGRESS_CONFIG_DEFAULT;
            prog_config.prefix = "Scaffolds";
            progress = progress_create(num_molecules, &prog_config);
        }

        for (int t = 0; t < num_threads; t++) {
            if (thread_pool_submit(pool, scaffold_batch_worker, &batch) < 0) {
                thread_pool_free(pool);
                progress_free(progress);
                free_scaffold_tasks(tasks, num_molecules);
                if (error_buf) snprintf(error_buf, error_buf_size, "Failed to submit scaffold task");
                return CCHEM_ERROR_THREAD;
            }
        }

        while (progress) {
            int done = atomic_load(&batch.completed);
            progress_update(progress, done);
            if (done >= num_molecules) break;
            usleep(50000);
        }
        thread_pool_wait_all(pool);
        thread_pool_free(pool);

        if (progress) {
            progress_finish(progress);
            progress_free(progress);
        }
    }

    /* A failed parse is not an acyclic molecule (valid empty scaffold). */
    for (int i = 0; i < num_molecules; i++) {
        cchem_status_t status = tasks[i].status;
        if (status == CCHEM_OK) continue;
        if (error_buf) snprintf(error_buf, error_buf_size, "%s at data row %d",
                                status == CCHEM_ERROR_PARSE ? "Invalid SMILES" : "Scaffold computation failed", i + 1);
        free_scaffold_tasks(tasks, num_molecules);
        return status;
    }

    int n = options->num_splits;
    split_result_t* result = split_result_create(num_molecules, n);
    scaffold_group_t* groups = calloc(num_molecules, sizeof(*groups));
    if (!result || !groups) {
        free_scaffold_tasks(tasks, num_molecules);
        free(groups);
        split_result_free(result);
        if (error_buf) snprintf(error_buf, error_buf_size, "Memory allocation failed");
        return CCHEM_ERROR_MEMORY;
    }

    qsort(tasks, num_molecules, sizeof(*tasks), compare_scaffolds);
    int num_groups = 0;
    for (int i = 0; i < num_molecules; i++) {
        if (!i || strcmp(tasks[i].scaffold, tasks[i-1].scaffold))
            groups[num_groups++].first = tasks + i;
        groups[num_groups-1].count++;
    }
    result->num_scaffolds = num_groups;
    if (options->verbose) printf("Found %d unique scaffolds\n", num_groups);

    /* Place the large groups first. Shuffle only to break ties in size. */
    split_rng_t rng;
    rng_seed(&rng, options->seed);
    for (int i = num_groups - 1; i > 0; i--) {
        int j = rng_bound(&rng, i + 1);
        scaffold_group_t tmp = groups[i];
        groups[i] = groups[j];
        groups[j] = tmp;
    }
    for (int i = 0; i < num_groups; i++) groups[i].order = i;
    qsort(groups, num_groups, sizeof(*groups), largest_group_first);

    int targets[SPLITTER_MAX_SPLITS];
    partition_sizes(num_molecules, options->ratios, n, targets);
    int remaining = num_molecules;
    for (int g = 0; g < num_groups; g++) {
        scaffold_task_arg_t* members = groups[g].first;
        int count = groups[g].count;
        int sizes[SPLITTER_MAX_SPLITS] = {0};
        if (options->stratified) {
            for (int i = count - 1; i > 0; i--) {
                int j = rng_bound(&rng, i + 1);
                int tmp = members[i].row;
                members[i].row = members[j].row;
                members[j].row = tmp;
            }
            /* Rebalance against unfilled slots. Rounding each singleton
             * with the original ratios would send them all to one file. */
            double ratios[SPLITTER_MAX_SPLITS];
            for (int s = 0; s < n; s++)
                ratios[s] = (double)(targets[s] - result->split_counts[s]) / remaining;
            partition_sizes(count, ratios, n, sizes);
        } else {
            int best = 0;
            for (int s = 1; s < n; s++)
                if (targets[s] - result->split_counts[s] > targets[best] - result->split_counts[best])
                    best = s;
            sizes[best] = count;
        }

        int assigned = 0;
        for (int s = 0; s < n; s++) {
            for (int i = 0; i < sizes[s]; i++) {
                int idx = members[assigned++].row;
                result->assignments[idx] = (split_assignment_t){s, idx};
            }
            result->split_counts[s] += sizes[s];
        }
        remaining -= count;
    }

    free(groups);
    free_scaffold_tasks(tasks, num_molecules);
    *output = result;
    return CCHEM_OK;
}

split_result_t* splitter_scaffold_split(const char** smiles, int num_molecules,
                                        const split_options_t* options,
                                        char* error_buf, size_t error_buf_size) {
    split_result_t* result = NULL;
    scaffold_split(smiles, num_molecules, options, &result, error_buf, error_buf_size);
    return result;
}

/* ========================================================================
 * Main CSV splitting function
 * ======================================================================== */

/* Keep existing files intact until every partition has been written and closed. */
static cchem_status_t write_splits(const csv_document_t* doc, const split_result_t* result,
                                   const char** paths, char* error_buf, size_t error_buf_size) {
    csv_writer_t* writers[SPLITTER_MAX_SPLITS] = {0};
    char* temporary[SPLITTER_MAX_SPLITS] = {0};
    int failed = -1;
    for (int i = 0; i < result->num_splits; i++) {
        if (output_prepare(paths[i], &temporary[i]))
            writers[i] = csv_writer_create(temporary[i] ? temporary[i] : paths[i]);
        if (!writers[i] || csv_writer_write_row(writers[i], &doc->header) != CSV_OK) {
            failed = i;
            break;
        }
    }
    for (int i = 0; failed < 0 && i < doc->num_rows; i++) {
        int split = result->assignments[i].split_idx;
        if (csv_writer_write_row(writers[split], &doc->rows[i]) != CSV_OK) failed = split;
    }
    for (int i = 0; i < result->num_splits; i++) {
        if (writers[i] && csv_writer_finish(writers[i]) != CSV_OK && failed < 0) failed = i;
    }
    for (int i = 0; i < result->num_splits; i++) {
        if (!output_finish(paths[i], temporary[i], failed < 0) && failed < 0) failed = i;
    }
    if (failed < 0) return CCHEM_OK;
    if (error_buf) snprintf(error_buf, error_buf_size, "Failed to write output file: %s", paths[failed]);
    return CCHEM_ERROR_FILE_IO;
}

cchem_status_t splitter_split_csv(const char* input_file,
                                  const char** output_files,
                                  int num_outputs,
                                  const char* smiles_col,
                                  const split_options_t* options,
                                  char* error_buf,
                                  size_t error_buf_size) {
    if (error_buf && error_buf_size) error_buf[0] = '\0';
    if (!input_file || !output_files || !smiles_col || !valid_split_options(options)) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Invalid input parameters");
        return CCHEM_ERROR_INVALID_INPUT;
    }

    if (num_outputs != options->num_splits) {
        if (error_buf) snprintf(error_buf, error_buf_size,
                               "Number of output files (%d) must match number of splits (%d)",
                               num_outputs, options->num_splits);
        return CCHEM_ERROR_INVALID_INPUT;
    }

    for (int i = 0; i < num_outputs; i++) {
        const char* path = output_files[i];
        if (!path || !*path || output_same_file(input_file, path)) {
            if (error_buf) snprintf(error_buf, error_buf_size, "Expected an output path distinct from the input");
            return CCHEM_ERROR_INVALID_INPUT;
        }
        for (int j = 0; j < i; j++) {
            if (output_same_file(path, output_files[j])) {
                if (error_buf) snprintf(error_buf, error_buf_size, "Duplicate output file: %s", path);
                return CCHEM_ERROR_INVALID_INPUT;
            }
        }
    }

    /* Read input CSV */
    csv_document_t* doc = csv_document_create();
    if (!doc) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Memory allocation failed");
        return CCHEM_ERROR_MEMORY;
    }

    if (csv_document_read(doc, input_file, true) != CSV_OK) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Failed to read input file: %s", input_file);
        csv_document_free(doc);
        return CCHEM_ERROR_FILE_IO;
    }

    /* Find SMILES column */
    int smiles_col_idx = csv_find_column(&doc->header, smiles_col);
    if (smiles_col_idx < 0) {
        if (error_buf) snprintf(error_buf, error_buf_size, "Column '%s' not found", smiles_col);
        csv_document_free(doc);
        return CCHEM_ERROR_INVALID_INPUT;
    }

    int num_rows = doc->num_rows;
    if (!num_rows) {
        if (error_buf) snprintf(error_buf, error_buf_size, "CSV contains no data rows");
        csv_document_free(doc);
        return CCHEM_ERROR_INVALID_INPUT;
    }
    for (int i = 0; i < num_rows; i++) {
        if (doc->rows[i].num_fields > doc->header.num_fields) {
            if (error_buf) snprintf(error_buf, error_buf_size, "Too many fields at data row %d", i + 1);
            csv_document_free(doc);
            return CCHEM_ERROR_INVALID_INPUT;
        }
    }

    if (options->verbose) {
        printf("Input file: %s\n", input_file);
        printf("Rows: %d\n", num_rows);
        printf("SMILES column: %s (index %d)\n", smiles_col, smiles_col_idx);
        printf("Split method: %s\n",
               options->method == SPLIT_METHOD_RANDOM ? "random" : "scaffold");
        printf("Split ratios:");
        for (int i = 0; i < options->num_splits; i++) {
            printf(" %.1f%%", options->ratios[i] * 100.0);
        }
        printf("\n\n");
    }

    /* Perform split */
    split_result_t* result = NULL;

    if (options->method == SPLIT_METHOD_RANDOM) {
        result = splitter_random_split(num_rows, options);
    } else {
        /* Extract SMILES strings for scaffold splitting */
        const char** smiles_arr = malloc(num_rows * sizeof(char*));
        if (!smiles_arr) {
            if (error_buf) snprintf(error_buf, error_buf_size, "Memory allocation failed");
            csv_document_free(doc);
            return CCHEM_ERROR_MEMORY;
        }

        for (int i = 0; i < num_rows; i++) {
            csv_row_t* row = &doc->rows[i];
            smiles_arr[i] = (smiles_col_idx < row->num_fields) ?
                            row->fields[smiles_col_idx] : "";
        }

        cchem_status_t status = scaffold_split(smiles_arr, num_rows, options, &result, error_buf, error_buf_size);
        free(smiles_arr);
        if (status != CCHEM_OK) {
            csv_document_free(doc);
            return status;
        }
    }

    if (!result) {
        if (error_buf && error_buf_size && error_buf[0] == '\0') {
            snprintf(error_buf, error_buf_size, "Split operation failed");
        }
        csv_document_free(doc);
        return CCHEM_ERROR_MEMORY;
    }

    cchem_status_t status = write_splits(doc, result, output_files, error_buf, error_buf_size);
    csv_document_free(doc);
    if (status != CCHEM_OK) {
        split_result_free(result);
        return status;
    }

    /* Print summary */
    if (options->verbose) {
        printf("\nSplit summary:\n");
        if (options->method == SPLIT_METHOD_SCAFFOLD) {
            printf("  Unique scaffolds: %d\n", result->num_scaffolds);
        }
    }

    for (int i = 0; i < num_outputs; i++) {
        double pct = num_rows > 0 ? (double)result->split_counts[i] / num_rows * 100.0 : 0.0;
        printf("  %s: %d rows (%.1f%%)\n", output_files[i], result->split_counts[i], pct);
    }

    split_result_free(result);
    return CCHEM_OK;
}
