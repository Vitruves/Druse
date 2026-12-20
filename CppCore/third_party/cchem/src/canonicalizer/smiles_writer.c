/**
 * @file smiles_writer.c
 * @brief Generate SMILES string from molecular graph
 */

#include "cchem/compat.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <ctype.h>
#include "cchem/canonicalizer/smiles_writer.h"
#include "cchem/canonicalizer/stereo.h"
#include "cchem/canonicalizer/sanitize.h"
#include "canon_internal.h"

/* Default output options */
const smiles_output_options_t SMILES_OUTPUT_DEFAULT = {
    .canonical = false,
    .kekulize = false,
    .show_explicit_h = false,
    .show_stereo = true,
    .show_isotopes = true,
    .show_charges = true,
    .show_atom_class = false,
    .aromatic_symbols = true,
    .use_brackets = false,
    .max_ring_num = 99
};

const smiles_output_options_t SMILES_OUTPUT_CANONICAL = {
    .canonical = true,
    .kekulize = false,
    .show_explicit_h = false,
    .show_stereo = true,
    .show_isotopes = true,
    .show_charges = true,
    .show_atom_class = false,
    .aromatic_symbols = true,
    .use_brackets = false,
    .max_ring_num = 99
};

#define INITIAL_BUFFER_SIZE 1024

static cchem_status_t buffer_ensure(smiles_writer_t* writer, size_t needed) {
    if (writer->buffer_pos + needed < writer->buffer_size) {
        return CCHEM_OK;
    }

    size_t new_size = writer->buffer_size * 2;
    while (writer->buffer_pos + needed >= new_size) {
        new_size *= 2;
    }

    char* new_buf = (char*)realloc(writer->buffer, new_size);
    if (!new_buf) {
        writer->has_error = true;
        return CCHEM_ERROR_MEMORY;
    }

    writer->buffer = new_buf;
    writer->buffer_size = new_size;
    return CCHEM_OK;
}

static void buffer_append_char(smiles_writer_t* writer, char c) {
    if (buffer_ensure(writer, 2) == CCHEM_OK) {
        writer->buffer[writer->buffer_pos++] = c;
        writer->buffer[writer->buffer_pos] = '\0';
    }
}

static void buffer_append_str(smiles_writer_t* writer, const char* str) {
    size_t len = strlen(str);
    if (buffer_ensure(writer, len + 1) == CCHEM_OK) {
        memcpy(writer->buffer + writer->buffer_pos, str, len);
        writer->buffer_pos += len;
        writer->buffer[writer->buffer_pos] = '\0';
    }
}

static void buffer_append_int(smiles_writer_t* writer, int val) {
    char buf[16];
    snprintf(buf, sizeof(buf), "%d", val);
    buffer_append_str(writer, buf);
}

smiles_writer_t* smiles_writer_create(const molecule_t* mol,
                                      const smiles_output_options_t* options) {
    if (!mol) return NULL;

    smiles_writer_t* writer = (smiles_writer_t*)calloc(1, sizeof(smiles_writer_t));
    if (!writer) return NULL;

    writer->mol = mol;
    writer->options = options ? *options : SMILES_OUTPUT_DEFAULT;
    writer->atom_order = NULL;

    writer->buffer_size = INITIAL_BUFFER_SIZE;
    writer->buffer = (char*)calloc(writer->buffer_size, sizeof(char));
    writer->buffer_pos = 0;

    writer->visited = (bool*)calloc(mol->num_atoms, sizeof(bool));
    writer->ring_closures = (int*)calloc(mol->num_atoms, sizeof(int));

    if (!writer->buffer || !writer->visited || !writer->ring_closures) {
        smiles_writer_free(writer);
        return NULL;
    }

    writer->buffer[0] = '\0';

    /* Initialize ring number stack */
    writer->next_ring_num = 1;
    writer->ring_num_stack_top = 0;
    for (int i = 1; i <= 99; i++) {
        writer->ring_num_stack[writer->ring_num_stack_top++] = 100 - i;
    }

    writer->num_pending = 0;
    writer->has_error = false;
    writer->error_msg[0] = '\0';

    return writer;
}

void smiles_writer_free(smiles_writer_t* writer) {
    if (!writer) return;

    if (writer->buffer) free(writer->buffer);
    if (writer->visited) free(writer->visited);
    if (writer->ring_closures) free(writer->ring_closures);

    free(writer);
}

void smiles_writer_set_order(smiles_writer_t* writer, const int* order) {
    if (writer) {
        writer->atom_order = order;
    }
}

/* Get lowest available ring number */
static int get_ring_num(smiles_writer_t* writer) {
    if (writer->ring_num_stack_top > 0) {
        return writer->ring_num_stack[--writer->ring_num_stack_top];
    }
    return writer->next_ring_num++;
}

/* Check if atom needs brackets */
bool smiles_atom_needs_brackets(const molecule_t* mol, int atom_idx,
                                const smiles_output_options_t* options) {
    const atom_t* atom = molecule_get_atom_const(mol, atom_idx);
    if (!atom) return true;

    if (options->use_brackets) return true;

    /* Organic subset atoms may not need brackets */
    bool organic_subset = element_is_organic_subset(atom->element);

    /* Needs brackets if not in organic subset */
    if (!organic_subset) return true;

    /* Needs brackets if has isotope */
    if (atom->isotope > 0 && options->show_isotopes) return true;

    /* Needs brackets if has non-default charge */
    if (atom->charge != 0 && options->show_charges) return true;

    /* Needs brackets if has explicit H count that differs from default organic valence */
    if (atom->h_count >= 0) {
        if (!options->canonical) return true;
        atom_t unbracketed = *atom;
        unbracketed.h_count = -1;
        if (atom_calc_implicit_h(&unbracketed, mol) != atom->h_count) return true;
    }

    /* Pyrrole and phosphole must retain their donor H on rereading. */
    if (atom->aromatic && atom->implicit_h_count > 0 && atom->element != ELEM_C)
        return true;

    /* Needs brackets if has chirality */
    if (atom->chirality != CHIRALITY_NONE && options->show_stereo) return true;

    /* Needs brackets if has atom class */
    if (atom->atom_class > 0 && options->show_atom_class) return true;

    return false;
}

/* Get element symbol (lowercase for aromatic) */
const char* smiles_get_element_symbol(element_t elem, bool aromatic) {
    /* Use thread-local storage to avoid race conditions in parallel processing */
    static _Thread_local char aromatic_symbol[4];

    const char* symbol = element_to_symbol(elem);

    if (aromatic && strlen(symbol) > 0) {
        aromatic_symbol[0] = tolower(symbol[0]);
        aromatic_symbol[1] = symbol[1];
        aromatic_symbol[2] = '\0';
        return aromatic_symbol;
    }

    return symbol;
}

void smiles_format_charge(int charge, char* buf, size_t buf_size) {
    if (charge == 0) {
        buf[0] = '\0';
        return;
    }

    if (charge == 1) {
        snprintf(buf, buf_size, "+");
    } else if (charge == -1) {
        snprintf(buf, buf_size, "-");
    } else if (charge > 0) {
        snprintf(buf, buf_size, "+%d", charge);
    } else {
        snprintf(buf, buf_size, "%d", charge);
    }
}

void smiles_format_h_count(int h_count, char* buf, size_t buf_size) {
    if (h_count <= 0) {
        buf[0] = '\0';
    } else if (h_count == 1) {
        snprintf(buf, buf_size, "H");
    } else {
        snprintf(buf, buf_size, "H%d", h_count);
    }
}

/* Write a single atom */
static cchem_status_t write_atom(smiles_writer_t* writer, int atom_idx, chirality_t chiral) {
    const atom_t* atom = molecule_get_atom_const(writer->mol, atom_idx);
    if (!atom) return CCHEM_ERROR_INVALID_INPUT;

    bool need_brackets = smiles_atom_needs_brackets(writer->mol, atom_idx, &writer->options);

    if (need_brackets) {
        buffer_append_char(writer, '[');

        /* Isotope */
        if (atom->isotope > 0 && writer->options.show_isotopes) {
            buffer_append_int(writer, atom->isotope);
        }

        /* Element symbol */
        const char* symbol = smiles_get_element_symbol(atom->element,
                              atom->aromatic && writer->options.aromatic_symbols);
        buffer_append_str(writer, symbol);

        /* Chirality */
        if (atom->chirality != CHIRALITY_NONE && writer->options.show_stereo) {
            switch (chiral) {
                case CHIRALITY_CW:  buffer_append_char(writer, '@'); break;
                case CHIRALITY_CCW: buffer_append_str(writer, "@@"); break;
                case CHIRALITY_TH1: buffer_append_str(writer, "@TH1"); break;
                case CHIRALITY_TH2: buffer_append_str(writer, "@TH2"); break;
                default: break;
            }
        }

        /* Hydrogen count */
        if (atom->h_count >= 0 || atom->implicit_h_count > 0) {
            int h = (atom->h_count >= 0) ? atom->h_count : atom->implicit_h_count;
            if (h > 0) {
                char h_buf[8];
                smiles_format_h_count(h, h_buf, sizeof(h_buf));
                buffer_append_str(writer, h_buf);
            }
        }

        /* Charge */
        if (atom->charge != 0 && writer->options.show_charges) {
            char charge_buf[8];
            smiles_format_charge(atom->charge, charge_buf, sizeof(charge_buf));
            buffer_append_str(writer, charge_buf);
        }

        /* Atom class */
        if (atom->atom_class > 0 && writer->options.show_atom_class) {
            buffer_append_char(writer, ':');
            buffer_append_int(writer, atom->atom_class);
        }

        buffer_append_char(writer, ']');
    } else {
        /* Simple organic subset atom */
        const char* symbol = smiles_get_element_symbol(atom->element,
                              atom->aromatic && writer->options.aromatic_symbols);
        buffer_append_str(writer, symbol);
    }

    return CCHEM_OK;
}

cchem_status_t smiles_write_atom(smiles_writer_t* writer, int atom_idx, int from_atom) {
    if (!writer) return CCHEM_ERROR_INVALID_INPUT;
    const atom_t* a = molecule_get_atom_const(writer->mol, atom_idx);
    if (!a) return CCHEM_ERROR_INVALID_INPUT;
    chirality_t ch = a->chirality;
    if (writer->mol->is_canonical && writer->options.show_stereo)
        ch = stereo_get_canonical_chirality(writer->mol, atom_idx, from_atom, writer->visited);
    return write_atom(writer, atom_idx, ch);
}

/* Write bond symbol */
cchem_status_t smiles_write_bond(smiles_writer_t* writer, bond_type_t type,
                                 bool aromatic_context) {
    /* Parsed slashes are stored in both type and stereo_type. */
    if (!writer->options.show_stereo) type = bond_base_type(type);

    /* Don't write single bonds in normal context */
    if (type == BOND_SINGLE && !aromatic_context) return CCHEM_OK;

    /* Don't write aromatic bonds between aromatic atoms */
    if (type == BOND_AROMATIC && aromatic_context) return CCHEM_OK;

    char c = bond_to_smiles_char(type);
    if (c != '\0') {
        buffer_append_char(writer, c);
    }

    return CCHEM_OK;
}

/* Write ring closure */
cchem_status_t smiles_write_ring_closure(smiles_writer_t* writer, int ring_num,
                                         bond_type_t bond_type) {
    /* Write bond type if not single/aromatic */
    if (bond_type == BOND_DOUBLE) {
        buffer_append_char(writer, '=');
    } else if (bond_type == BOND_TRIPLE) {
        buffer_append_char(writer, '#');
    }

    if (ring_num < 10) {
        buffer_append_char(writer, '0' + ring_num);
    } else {
        buffer_append_char(writer, '%');
        buffer_append_char(writer, '0' + (ring_num / 10));
        buffer_append_char(writer, '0' + (ring_num % 10));
    }

    return CCHEM_OK;
}

/* Check if we need to write ring opening at this atom */
static void write_ring_openings(smiles_writer_t* writer, int atom_idx) {
    for (int i = 0; i < writer->num_ring_info; i++) {
        if (writer->ring_info[i].atom_from == atom_idx && !writer->ring_info[i].written_from) {
            smiles_write_ring_closure(writer, writer->ring_info[i].ring_num, BOND_SINGLE);
            writer->ring_info[i].written_from = true;
        }
    }
}

/* Check if we need to write ring closing at this atom */
static void write_ring_closings(smiles_writer_t* writer, int atom_idx,
                                const int* ring_bond_idx, const int8_t* bond_dir) {
    for (int i = 0; i < writer->num_ring_info; i++) {
        if (writer->ring_info[i].atom_to == atom_idx && !writer->ring_info[i].written_to) {
            /* Write bond type only if not single/aromatic */
            bond_type_t bt = bond_base_type(writer->ring_info[i].bond_type);
            int8_t dir = (bond_dir && ring_bond_idx) ? bond_dir[ring_bond_idx[i]] : 0;
            bond_type_t st = BOND_NONE;
            if (bond_dir) {
                if (dir > 0) st = BOND_UP;
                else if (dir < 0) st = BOND_DOWN;
            } else if (writer->options.show_stereo) {
                st = writer->ring_info[i].stereo_type;
            }

            if (bt == BOND_DOUBLE) {
                buffer_append_char(writer, '=');
            } else if (bt == BOND_TRIPLE) {
                buffer_append_char(writer, '#');
            } else if (bt == BOND_SINGLE && st == BOND_NONE &&
                       writer->mol->atoms[atom_idx].aromatic &&
                       writer->mol->atoms[writer->ring_info[i].atom_from].aromatic) {
                buffer_append_char(writer, '-');
            }

            /* Write stereo marker for E/Z double bonds */
            if (st != BOND_NONE) {
                if (bond_dir) {
                    /* bond_dir is already oriented from atom_to -> atom_from */
                    buffer_append_char(writer, bond_to_smiles_char(st));
                } else if (writer->ring_info[i].stereo_atom == atom_idx) {
                    buffer_append_char(writer, bond_to_smiles_char(st));
                } else {
                    if (st == BOND_UP) {
                        buffer_append_char(writer, bond_to_smiles_char(BOND_DOWN));
                    } else if (st == BOND_DOWN) {
                        buffer_append_char(writer, bond_to_smiles_char(BOND_UP));
                    }
                }
            }

            smiles_write_ring_closure(writer, writer->ring_info[i].ring_num, BOND_SINGLE);
            writer->ring_info[i].written_to = true;
        }
    }
}

/* The first pass builds a spanning forest and records ring closures;
 * the second writes exactly that forest. Per-atom cursors avoid recursing
 * through a long SMILES on a worker thread's small stack. */
typedef struct {
    int position, parent, cursor, count, dfs_pos;
    int bonds[MAX_NEIGHBORS];
} traversal_t;

static bool neighbor_before(const molecule_t* mol, const traversal_t* tree, int a, int b) {
    int ra = mol->atoms[a].canon_rank, rb = mol->atoms[b].canon_rank;
    return ra != rb ? ra < rb : tree[a].position < tree[b].position;
}

static cchem_status_t visit_atom(smiles_writer_t* w, traversal_t* tree, int i, int parent,
                                 int* dfs_counter, int* ring_bond_idx) {
    const molecule_t* mol = w->mol;
    const atom_t* a = &mol->atoms[i];
    traversal_t* node = &tree[i];
    w->visited[i] = true;
    node->parent = parent;
    node->dfs_pos = (*dfs_counter)++;
    for (int k = 0; k < a->num_neighbors; k++) {
        int j = a->neighbors[k], edge = a->neighbor_bonds[k];
        if (j == parent) continue;
        int pos = node->count++;
        while (pos > 0) {
            int prev = bond_get_other_atom(&mol->bonds[node->bonds[pos - 1]], i);
            if (!neighbor_before(mol, tree, j, prev)) break;
            node->bonds[pos] = node->bonds[pos - 1];
            pos--;
        }
        node->bonds[pos] = edge;
    }
    int pending = 0;
    for (int k = 0; k < node->count; k++) {
        int edge = node->bonds[k];
        const bond_t* b = &mol->bonds[edge];
        int j = bond_get_other_atom(b, i);
        if (!w->visited[j]) {
            node->bonds[pending++] = edge;
            continue;
        }
        if (w->num_ring_info >= 99) return CCHEM_ERROR_RING_CLOSURE;
        int ridx = w->num_ring_info++;
        ring_closure_info_t* closure = &w->ring_info[ridx];
        *closure = (ring_closure_info_t){
            .atom_from = j, .atom_to = i, .ring_num = get_ring_num(w),
            .bond_type = b->type, .stereo_type = b->stereo_type, .stereo_atom = b->stereo_atom
        };
        if (ring_bond_idx) ring_bond_idx[ridx] = edge;
    }
    node->count = pending;
    return CCHEM_OK;
}

static cchem_status_t build_tree(smiles_writer_t* w, traversal_t* tree, int root,
                                 int* dfs_counter, int* ring_bond_idx) {
    int i = root;
    cchem_status_t status = visit_atom(w, tree, root, -1, dfs_counter, ring_bond_idx);
    while (i >= 0 && status == CCHEM_OK) {
        traversal_t* node = &tree[i];
        if (node->cursor == node->count) {
            node->cursor = 0;
            i = node->parent;
            continue;
        }
        const bond_t* b = &w->mol->bonds[node->bonds[node->cursor]];
        int child = bond_get_other_atom(b, i);
        if (w->visited[child]) {
            /* The edge was closed from a descendant. */
            node->count--;
            memmove(&node->bonds[node->cursor], &node->bonds[node->cursor + 1],
                    (size_t)(node->count - node->cursor) * sizeof(int));
            continue;
        }
        node->cursor++;
        status = visit_atom(w, tree, child, i, dfs_counter, ring_bond_idx);
        i = child;
    }
    return status;
}

/* ============================================================================
 * Canonical E/Z double-bond directional slash assignment on the DFS tree
 * ============================================================================ */

typedef struct {
    int u, v;          /* dfs_pos[u] < dfs_pos[v] */
    int un[2], ub[2], nu; /* single-bond neighbors/bonds of u, sorted by dfs_pos */
    int vn[2], vb[2], nv; /* single-bond neighbors/bonds of v, sorted by dfs_pos */
    int rel;           /* +1 = CIS (un[0], vn[0]), -1 = TRANS */
} writer_ez_t;

static int writer_ez_cmp(const void* a, const void* b) {
    const writer_ez_t* x = (const writer_ez_t*)a;
    const writer_ez_t* y = (const writer_ez_t*)b;
    /* Stored u/v already ordered; compare by u's then v's dfs_pos passed via rel?
     * We sort using insertion sort with access to tree->dfs_pos instead. */
    (void)x; (void)y;
    return 0;
}

static inline int ez_dir_from(const int8_t* bond_dir, const int* emit_from, int e, int x) {
    int d = bond_dir[e];
    return emit_from[e] == x ? d : -d;
}

static inline void ez_set_dir_from(int8_t* bond_dir, const int* emit_from, int e, int x, int sign) {
    bond_dir[e] = (int8_t)(emit_from[e] == x ? sign : -sign);
}

static int ez_pick_bond(int x, const int* nbrs, const int* bonds, int count,
                        const traversal_t* tree, const smiles_writer_t* w,
                        const int* ring_bond_idx, const bool* is_ring_edge,
                        const int* atom_db, const int8_t* bond_dir) {
    /* Priority 1: reuse an already-marked bond if present */
    for (int m = 0; m < count; m++) {
        if (bond_dir[bonds[m]] != 0) return m;
    }
    int best = 0;
    int best_score = 1000000000;
    for (int m = 0; m < count; m++) {
        int e = bonds[m];
        int nb = nbrs[m];
        int score = (atom_db[nb] >= 0) ? 0 : 100000;
        if (!is_ring_edge[e]) {
            if (nb == tree[x].parent) {
                score += 0;
            } else {
                int sub = 1;
                for (int p = 0; p < tree[x].count; p++) {
                    if (tree[x].bonds[p] == e) { sub = p + 1; break; }
                }
                score += sub;
            }
        } else {
            int sub = 0;
            for (int r = 0; r < w->num_ring_info; r++) {
                if (ring_bond_idx[r] == e) { sub = r; break; }
            }
            score += 10000 + sub;
        }
        if (score < best_score) {
            best_score = score;
            best = m;
        }
    }
    return best;
}

static bool ez_get_known_dir(int x, const int* nbrs, const int* bonds, int count,
                             const writer_ez_t* dbs, const int* atom_db,
                             const int8_t* atom_ref_dir, const int* emit_from,
                             int8_t* bond_dir, int* out_ref_dir) {
    /* Already-marked bond at x? */
    for (int m = 0; m < count; m++) {
        if (bond_dir[bonds[m]] != 0) {
            int d = ez_dir_from(bond_dir, emit_from, bonds[m], x);
            *out_ref_dir = (m == 0) ? d : -d;
            return true;
        }
    }
    /* Neighbor z belongs to an already-oriented stereo double bond? */
    for (int m = 0; m < count; m++) {
        int z = nbrs[m];
        int k2 = atom_db[z];
        if (k2 < 0 || atom_ref_dir[z] == 0) continue;
        const writer_ez_t* d2 = &dbs[k2];
        int z_nbr0 = (d2->u == z) ? d2->un[0] : d2->vn[0];
        int dir_z_to_x = (z_nbr0 == x) ? atom_ref_dir[z] : -atom_ref_dir[z];
        ez_set_dir_from(bond_dir, emit_from, bonds[m], z, dir_z_to_x);
        int dir_x_to_z = -dir_z_to_x;
        *out_ref_dir = (m == 0) ? dir_x_to_z : -dir_x_to_z;
        return true;
    }
    return false;
}

static void assign_canonical_ez(const smiles_writer_t* w, const traversal_t* tree,
                                const int* ring_bond_idx, const int* sym_classes,
                                int8_t* bond_dir) {
    const molecule_t* mol = w->mol;
    int n = mol->num_atoms;
    int m = mol->num_bonds;
    if (m <= 0) return;

    memset(bond_dir, 0, (size_t)m * sizeof(int8_t));

    int s_efrom[256], s_eto[256], s_adb[256], s_q[256];
    bool s_irc[256], s_done[256];
    int8_t s_aref[256];
    writer_ez_t s_dbs[128];

    int* emit_from = (m <= 256) ? s_efrom : (int*)malloc((size_t)m * sizeof(int));
    int* emit_to = (m <= 256) ? s_eto : (int*)malloc((size_t)m * sizeof(int));
    bool* is_ring_edge = (m <= 256) ? s_irc : (bool*)malloc((size_t)m * sizeof(bool));
    int* atom_db = (n <= 256) ? s_adb : (int*)malloc((size_t)n * sizeof(int));
    int8_t* atom_ref_dir = (n <= 256) ? s_aref : (int8_t*)malloc((size_t)n * sizeof(int8_t));
    writer_ez_t* dbs = (m <= 128) ? s_dbs : (writer_ez_t*)malloc((size_t)m * sizeof(writer_ez_t));
    bool* db_done = (m <= 256) ? s_done : (bool*)malloc((size_t)m * sizeof(bool));
    int* queue = (m <= 256) ? s_q : (int*)malloc((size_t)m * sizeof(int));

    if (!emit_from || !emit_to || !is_ring_edge || !atom_db || !atom_ref_dir ||
        !dbs || !db_done || !queue) {
        goto cleanup;
    }

    for (int i = 0; i < m; i++) {
        emit_from[i] = mol->bonds[i].atom1;
        emit_to[i] = mol->bonds[i].atom2;
        is_ring_edge[i] = false;
    }
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < tree[i].count; k++) {
            int e = tree[i].bonds[k];
            int child = bond_get_other_atom(&mol->bonds[e], i);
            emit_from[e] = i;
            emit_to[e] = child;
            is_ring_edge[e] = false;
        }
    }
    for (int r = 0; r < w->num_ring_info; r++) {
        int e = ring_bond_idx[r];
        emit_from[e] = w->ring_info[r].atom_to;
        emit_to[e] = w->ring_info[r].atom_from;
        is_ring_edge[e] = true;
    }

    /* Extract all specified stereo double bonds */
    int num_dbs = 0;
    for (int b = 0; b < m; b++) {
        const bond_t* bond = &mol->bonds[b];
        if (bond->type != BOND_DOUBLE) continue;
        int u = bond->atom1, v = bond->atom2;
        if (tree[v].dfs_pos < tree[u].dfs_pos) { int t = u; u = v; v = t; }

        const atom_t* au = &mol->atoms[u];
        const atom_t* av = &mol->atoms[v];
        int un[2], ub[2], nu = 0;
        int vn[2], vb[2], nv = 0;
        for (int j = 0; j < au->num_neighbors && nu < 2; j++) {
            int nb = au->neighbors[j];
            if (nb == v) continue;
            int eb = au->neighbor_bonds[j];
            bond_type_t sbt = bond_base_type(mol->bonds[eb].type);
            if (sbt != BOND_DOUBLE && sbt != BOND_TRIPLE) {
                un[nu] = nb; ub[nu] = eb; nu++;
            }
        }
        for (int j = 0; j < av->num_neighbors && nv < 2; j++) {
            int nb = av->neighbors[j];
            if (nb == u) continue;
            int eb = av->neighbor_bonds[j];
            bond_type_t sbt = bond_base_type(mol->bonds[eb].type);
            if (sbt != BOND_DOUBLE && sbt != BOND_TRIPLE) {
                vn[nv] = nb; vb[nv] = eb; nv++;
            }
        }
        if (nu < 1 || nv < 1) continue;

        /* Strip non-stereogenic double bonds with identical substituents on one end */
        if (sym_classes) {
            if (nu == 2 && sym_classes[un[0]] == sym_classes[un[1]]) continue;
            if (nv == 2 && sym_classes[vn[0]] == sym_classes[vn[1]]) continue;
        }

        /* Sort substituents by canonical dfs_pos */
        if (nu == 2 && tree[un[1]].dfs_pos < tree[un[0]].dfs_pos) {
            int tn = un[0]; un[0] = un[1]; un[1] = tn;
            int tb = ub[0]; ub[0] = ub[1]; ub[1] = tb;
        }
        if (nv == 2 && tree[vn[1]].dfs_pos < tree[vn[0]].dfs_pos) {
            int tn = vn[0]; vn[0] = vn[1]; vn[1] = tn;
            int tb = vb[0]; vb[0] = vb[1]; vb[1] = tb;
        }

        int r1 = (u == bond->atom1) ? un[0] : vn[0];
        int r2 = (u == bond->atom1) ? vn[0] : un[0];
        stereo_ez_t ez = stereo_calc_ez(mol, b, r1, r2);
        if (ez == STEREO_NONE) continue;

        dbs[num_dbs++] = (writer_ez_t){
            .u = u, .v = v,
            .un = {un[0], nu > 1 ? un[1] : -1},
            .ub = {ub[0], nu > 1 ? ub[1] : -1}, .nu = nu,
            .vn = {vn[0], nv > 1 ? vn[1] : -1},
            .vb = {vb[0], nv > 1 ? vb[1] : -1}, .nv = nv,
            .rel = (ez == STEREO_CIS) ? 1 : -1
        };
    }

    if (num_dbs == 0) goto cleanup;

    /* Sort stereo double bonds by (dfs_pos[u], dfs_pos[v]) ascending */
    for (int i = 1; i < num_dbs; i++) {
        writer_ez_t key = dbs[i];
        int j = i;
        while (j > 0 && (tree[dbs[j - 1].u].dfs_pos > tree[key.u].dfs_pos ||
                         (tree[dbs[j - 1].u].dfs_pos == tree[key.u].dfs_pos &&
                          tree[dbs[j - 1].v].dfs_pos > tree[key.v].dfs_pos))) {
            dbs[j] = dbs[j - 1];
            j--;
        }
        dbs[j] = key;
    }

    for (int i = 0; i < n; i++) {
        atom_db[i] = -1;
        atom_ref_dir[i] = 0;
    }
    for (int k = 0; k < num_dbs; k++) {
        atom_db[dbs[k].u] = k;
        atom_db[dbs[k].v] = k;
        db_done[k] = false;
    }

    /* Assign canonical slashes per coupled component */
    for (int root = 0; root < num_dbs; root++) {
        if (db_done[root]) continue;
        writer_ez_t* dr = &dbs[root];

        int mu = ez_pick_bond(dr->u, dr->un, dr->ub, dr->nu, tree, w,
                              ring_bond_idx, is_ring_edge, atom_db, bond_dir);
        /* First directional bond of each coupled component is always '/' in emission direction */
        bond_dir[dr->ub[mu]] = 1;
        int du_m = ez_dir_from(bond_dir, emit_from, dr->ub[mu], dr->u);
        int du_0 = (mu == 0) ? du_m : -du_m;
        int dv_0 = du_0 * dr->rel;
        atom_ref_dir[dr->u] = (int8_t)du_0;
        atom_ref_dir[dr->v] = (int8_t)dv_0;

        int mv = ez_pick_bond(dr->v, dr->vn, dr->vb, dr->nv, tree, w,
                              ring_bond_idx, is_ring_edge, atom_db, bond_dir);
        ez_set_dir_from(bond_dir, emit_from, dr->vb[mv], dr->v, (mv == 0) ? dv_0 : -dv_0);
        db_done[root] = true;

        int head = 0, tail = 0;
        for (int p = 0; p < dr->nu; p++) {
            int k2 = atom_db[dr->un[p]];
            if (k2 >= 0 && !db_done[k2]) queue[tail++] = k2;
        }
        for (int p = 0; p < dr->nv; p++) {
            int k2 = atom_db[dr->vn[p]];
            if (k2 >= 0 && !db_done[k2]) queue[tail++] = k2;
        }

        while (head < tail) {
            int curr = queue[head++];
            if (db_done[curr]) continue;
            writer_ez_t* dc = &dbs[curr];

            int cu_0 = 0, cv_0 = 0;
            bool has_u = ez_get_known_dir(dc->u, dc->un, dc->ub, dc->nu, dbs, atom_db,
                                          atom_ref_dir, emit_from, bond_dir, &cu_0);
            bool has_v = ez_get_known_dir(dc->v, dc->vn, dc->vb, dc->nv, dbs, atom_db,
                                          atom_ref_dir, emit_from, bond_dir, &cv_0);
            if (has_u && !has_v) {
                cv_0 = cu_0 * dc->rel;
                int m2 = ez_pick_bond(dc->v, dc->vn, dc->vb, dc->nv, tree, w,
                                      ring_bond_idx, is_ring_edge, atom_db, bond_dir);
                ez_set_dir_from(bond_dir, emit_from, dc->vb[m2], dc->v, (m2 == 0) ? cv_0 : -cv_0);
            } else if (has_v && !has_u) {
                cu_0 = cv_0 * dc->rel;
                int m2 = ez_pick_bond(dc->u, dc->un, dc->ub, dc->nu, tree, w,
                                      ring_bond_idx, is_ring_edge, atom_db, bond_dir);
                ez_set_dir_from(bond_dir, emit_from, dc->ub[m2], dc->u, (m2 == 0) ? cu_0 : -cu_0);
            } else if (!has_u && !has_v) {
                /* Fallback: should not occur for connected component */
                int m1 = ez_pick_bond(dc->u, dc->un, dc->ub, dc->nu, tree, w,
                                      ring_bond_idx, is_ring_edge, atom_db, bond_dir);
                bond_dir[dc->ub[m1]] = 1;
                int dm = ez_dir_from(bond_dir, emit_from, dc->ub[m1], dc->u);
                cu_0 = (m1 == 0) ? dm : -dm;
                cv_0 = cu_0 * dc->rel;
                int m2 = ez_pick_bond(dc->v, dc->vn, dc->vb, dc->nv, tree, w,
                                      ring_bond_idx, is_ring_edge, atom_db, bond_dir);
                ez_set_dir_from(bond_dir, emit_from, dc->vb[m2], dc->v, (m2 == 0) ? cv_0 : -cv_0);
            }
            atom_ref_dir[dc->u] = (int8_t)cu_0;
            atom_ref_dir[dc->v] = (int8_t)cv_0;
            db_done[curr] = true;

            for (int p = 0; p < dc->nu; p++) {
                int k2 = atom_db[dc->un[p]];
                if (k2 >= 0 && !db_done[k2]) queue[tail++] = k2;
            }
            for (int p = 0; p < dc->nv; p++) {
                int k2 = atom_db[dc->vn[p]];
                if (k2 >= 0 && !db_done[k2]) queue[tail++] = k2;
            }
        }
    }

cleanup:
    (void)writer_ez_cmp;
    if (emit_from != s_efrom) free(emit_from);
    if (emit_to != s_eto) free(emit_to);
    if (is_ring_edge != s_irc) free(is_ring_edge);
    if (atom_db != s_adb) free(atom_db);
    if (atom_ref_dir != s_aref) free(atom_ref_dir);
    if (dbs != s_dbs) free(dbs);
    if (db_done != s_done) free(db_done);
    if (queue != s_q) free(queue);
}

/* Use exactly the order that write_tree emits. The whole component
 * has already been visited during tree construction, so the visited
 * flags cannot distinguish ring closures from branches at this point. */
static chirality_t tree_chirality(const smiles_writer_t* w, const traversal_t* node, int i) {
    const atom_t* a = &w->mol->atoms[i];
    if (a->chirality == CHIRALITY_NONE || !w->options.show_stereo || atom_get_degree(a) > 4)
        return CHIRALITY_NONE;

    int emitted[4], count = 0;
    if (node->parent >= 0) emitted[count++] = node->parent;
    if (a->implicit_h_count) emitted[count++] = -1;
    for (int k = 0; k < w->num_ring_info; k++)
        if (w->ring_info[k].atom_from == i) emitted[count++] = w->ring_info[k].atom_to;
    for (int k = 0; k < w->num_ring_info; k++)
        if (w->ring_info[k].atom_to == i) emitted[count++] = w->ring_info[k].atom_from;
    for (int k = 0; k < node->count; k++)
        emitted[count++] = bond_get_other_atom(&w->mol->bonds[node->bonds[k]], i);
    return stereo_calc_chirality(w->mol, i, emitted, count);
}

static void write_tree(smiles_writer_t* w, traversal_t* tree, int root,
                       const int* ring_bond_idx, const int8_t* bond_dir) {
    int i = root;
    while (i >= 0) {
        traversal_t* node = &tree[i];
        if (node->cursor == 0) {
            write_atom(w, i, tree_chirality(w, node, i));
            write_ring_openings(w, i);
            write_ring_closings(w, i, ring_bond_idx, bond_dir);
        }
        if (node->cursor == node->count) {
            i = node->parent;
            if (i >= 0 && tree[i].cursor < tree[i].count) buffer_append_char(w, ')');
            continue;
        }
        int edge = node->bonds[node->cursor++];
        const bond_t* b = &w->mol->bonds[edge];
        int next = bond_get_other_atom(b, i);
        /* All but the last child are parenthesized branches. */
        if (node->cursor < node->count) buffer_append_char(w, '(');
        if (bond_dir) {
            if (bond_dir[edge] != 0) {
                buffer_append_char(w, bond_dir[edge] > 0 ? '/' : '\\');
            } else {
                bool aromatic = w->mol->atoms[i].aromatic && w->mol->atoms[next].aromatic;
                smiles_write_bond(w, bond_base_type(b->type), aromatic);
            }
        } else if (b->stereo_type != BOND_NONE && w->options.show_stereo) {
            bond_type_t type = b->stereo_type;
            if (b->stereo_atom != i) type = type == BOND_UP ? BOND_DOWN : BOND_UP;
            buffer_append_char(w, bond_to_smiles_char(type));
        } else {
            bool aromatic = w->mol->atoms[i].aromatic && w->mol->atoms[next].aromatic;
            smiles_write_bond(w, b->type, aromatic);
        }
        i = next;
    }
}

static cchem_status_t write_smiles_internal(smiles_writer_t* writer, const int* sym_classes) {
    writer->buffer_pos = 0;
    writer->buffer[0] = '\0';
    writer->num_pending = writer->num_ring_info = 0;
    writer->has_error = false;
    writer->ring_num_stack_top = 0;
    for (int i = 99; i >= 1; i--) writer->ring_num_stack[writer->ring_num_stack_top++] = i;
    int n = writer->mol->num_atoms;
    if (n <= 0) return CCHEM_OK;

    traversal_t stack_tree[256];
    int stack_roots[256];
    traversal_t* tree = (n <= 256) ? stack_tree : (traversal_t*)calloc((size_t)n, sizeof(*tree));
    int* roots = (n <= 256) ? stack_roots : (int*)malloc((size_t)n * sizeof(int));
    if (!tree || !roots) {
        if (tree != stack_tree) free(tree);
        if (roots != stack_roots) free(roots);
        return CCHEM_ERROR_MEMORY;
    }
    if (n <= 256) memset(tree, 0, (size_t)n * sizeof(*tree));

    const int* order = writer->atom_order;
    memset(writer->visited, 0, (size_t)n * sizeof(bool));
    for (int i = 0; i < n; i++) {
        int a = writer->mol->canon_order ? writer->mol->canon_order[i] : i;
        tree[a].position = i;
    }

    int ring_bond_idx[100];
    int dfs_counter = 0;
    int num_roots = 0;
    cchem_status_t status = CCHEM_OK;
    for (int i = 0; i < n; i++) {
        int root = order ? order[i] : i;
        if (root < 0 || root >= n) {
            status = CCHEM_ERROR_INVALID_INPUT;
            break;
        }
        if (writer->visited[root]) continue;
        roots[num_roots++] = root;
        status = build_tree(writer, tree, root, &dfs_counter, ring_bond_idx);
        if (status != CCHEM_OK) break;
    }

    int8_t stack_bdir[256];
    int8_t* bond_dir = NULL;
    if (status == CCHEM_OK && writer->options.canonical && writer->options.show_stereo) {
        bool has_dir = false;
        for (int b = 0; b < writer->mol->num_bonds; b++) {
            if (bond_is_stereo(writer->mol->bonds[b].stereo_type) ||
                bond_is_stereo(writer->mol->bonds[b].type)) {
                has_dir = true;
                break;
            }
        }
        if (has_dir) {
            int m = writer->mol->num_bonds;
            bond_dir = (m <= 256) ? stack_bdir : (int8_t*)malloc((size_t)m * sizeof(int8_t));
            if (!bond_dir) {
                status = CCHEM_ERROR_MEMORY;
            } else {
                assign_canonical_ez(writer, tree, ring_bond_idx, sym_classes, bond_dir);
            }
        }
    }

    if (status == CCHEM_OK) {
        for (int r = 0; r < num_roots; r++) {
            if (r > 0) buffer_append_char(writer, '.');
            write_tree(writer, tree, roots[r], ring_bond_idx, bond_dir);
        }
    }

    if (bond_dir && bond_dir != stack_bdir) free(bond_dir);
    if (tree != stack_tree) free(tree);
    if (roots != stack_roots) free(roots);
    return writer->has_error ? CCHEM_ERROR_MEMORY : status;
}

static cchem_status_t write_smiles(smiles_writer_t* writer) {
    return write_smiles_internal(writer, NULL);
}

cchem_status_t smiles_writer_write(smiles_writer_t* writer) {
    if (!writer || !writer->mol) return CCHEM_ERROR_INVALID_INPUT;
    if (!writer->options.kekulize) return write_smiles(writer);

    /* A request for Kekule output must not change subsequent descriptors
     * on the caller's aromatic molecule. */
    const molecule_t* original = writer->mol;
    molecule_t* copy = molecule_clone(original);
    if (!copy) return CCHEM_ERROR_MEMORY;
    cchem_status_t status = molecule_kekulize(copy);
    if (status == CCHEM_OK) {
        writer->mol = copy;
        status = write_smiles(writer);
        writer->mol = original;
    }
    molecule_free(copy);
    return status;
}

const char* smiles_writer_get_smiles(const smiles_writer_t* writer) {
    if (!writer) return NULL;
    return writer->buffer;
}

char* smiles_writer_get_smiles_copy(const smiles_writer_t* writer) {
    if (!writer || !writer->buffer) return NULL;
    return strdup(writer->buffer);
}

const char* smiles_writer_get_error(const smiles_writer_t* writer) {
    if (!writer) return "NULL writer";
    return writer->error_msg;
}

char* molecule_to_smiles_with_sym(const molecule_t* mol,
                                  const smiles_output_options_t* options,
                                  const int* sym_classes) {
    if (!mol) return NULL;

    smiles_writer_t writer;
    memset(&writer, 0, sizeof(writer));
    writer.mol = mol;
    writer.options = options ? *options : SMILES_OUTPUT_DEFAULT;
    if (mol->canon_order && options && options->canonical) {
        writer.atom_order = mol->canon_order;
    }

    size_t init_cap = (size_t)mol->num_atoms * 4 + 32;
    if (init_cap < 64) init_cap = 64;
    writer.buffer = (char*)malloc(init_cap);
    if (!writer.buffer) return NULL;
    writer.buffer_size = init_cap;
    writer.buffer[0] = '\0';

    bool stack_visited[256];
    writer.visited = (mol->num_atoms <= 256) ? stack_visited :
                     (bool*)malloc((size_t)mol->num_atoms * sizeof(bool));
    if (!writer.visited) {
        free(writer.buffer);
        return NULL;
    }

    cchem_status_t status;
    if (writer.options.kekulize) {
        const molecule_t* original = writer.mol;
        molecule_t* copy = molecule_clone(original);
        if (!copy) {
            if (writer.visited != stack_visited) free(writer.visited);
            free(writer.buffer);
            return NULL;
        }
        status = molecule_kekulize(copy);
        if (status == CCHEM_OK) {
            writer.mol = copy;
            status = write_smiles_internal(&writer, sym_classes);
            writer.mol = original;
        }
        molecule_free(copy);
    } else {
        status = write_smiles_internal(&writer, sym_classes);
    }

    if (writer.visited != stack_visited) free(writer.visited);
    if (status != CCHEM_OK) {
        free(writer.buffer);
        return NULL;
    }
    return writer.buffer;
}

/* High-level function */
char* molecule_to_smiles(const molecule_t* mol, const smiles_output_options_t* options) {
    return molecule_to_smiles_with_sym(mol, options, NULL);
}

char* molecule_to_canonical_smiles_str(const molecule_t* mol) {
    return molecule_to_smiles(mol, &SMILES_OUTPUT_CANONICAL);
}
