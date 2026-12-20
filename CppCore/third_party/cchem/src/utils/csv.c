/**
 * @file csv.c
 * @brief CSV file reading and writing implementation
 */

#include "cchem/compat.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <ctype.h>
#include <stdint.h>
#include <limits.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
/* Windows file operations */
#define open _open
#define close _close
#define fstat _fstat
#define stat _stat
#define O_RDONLY _O_RDONLY
/* Windows memory mapping */
static void* win_mmap(size_t length, int fd) {
    HANDLE hFile = (HANDLE)_get_osfhandle(fd);
    HANDLE hMapping = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapping) return NULL;
    void* ptr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, length);
    CloseHandle(hMapping);
    return ptr;
}
static void win_munmap(void* addr, size_t length) {
    (void)length;
    UnmapViewOfFile(addr);
}
#define mmap(addr, len, prot, flags, fd, off) win_mmap(len, fd)
#define munmap(addr, len) win_munmap(addr, len)
#define MAP_FAILED NULL
#define PROT_READ 0
#define MAP_PRIVATE 0
#else
#include <strings.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#endif

#include "cchem/utils/csv.h"

#define INITIAL_ROW_CAPACITY 16
#define INITIAL_LINE_BUFFER_SIZE 4096

csv_row_t* csv_row_create(void) {
    csv_row_t* row = (csv_row_t*)calloc(1, sizeof(csv_row_t));
    if (!row) return NULL;

    row->capacity = INITIAL_ROW_CAPACITY;
    row->fields = (char**)calloc(row->capacity, sizeof(char*));
    if (!row->fields) {
        free(row);
        return NULL;
    }

    row->num_fields = 0;
    return row;
}

void csv_row_free(csv_row_t* row) {
    if (!row) return;

    for (int i = 0; i < row->num_fields; i++) {
        if (row->fields[i]) free(row->fields[i]);
    }

    if (row->fields) free(row->fields);
    free(row);
}

static void csv_row_clear(csv_row_t* row) {
    if (!row) return;

    for (int i = 0; i < row->num_fields; i++) {
        if (row->fields[i]) {
            free(row->fields[i]);
            row->fields[i] = NULL;
        }
    }
    row->num_fields = 0;
}

csv_status_t csv_row_add_field(csv_row_t* row, const char* field) {
    if (!row) return CSV_ERROR_INVALID;

    if (row->num_fields >= row->capacity) {
        if (row->capacity > INT_MAX / 2) return CSV_ERROR_MEMORY;
        int new_cap = row->capacity ? row->capacity * 2 : INITIAL_ROW_CAPACITY;
        char** new_fields = (char**)realloc(row->fields, new_cap * sizeof(char*));
        if (!new_fields) return CSV_ERROR_MEMORY;
        row->fields = new_fields;
        row->capacity = new_cap;
    }

    row->fields[row->num_fields] = field ? strdup(field) : strdup("");
    if (!row->fields[row->num_fields]) return CSV_ERROR_MEMORY;

    row->num_fields++;
    return CSV_OK;
}

const char* csv_row_get_field(const csv_row_t* row, int idx) {
    if (!row || idx < 0 || idx >= row->num_fields) return NULL;
    return row->fields[idx];
}

const char* csv_row_get_field_by_name(const csv_row_t* row,
                                       const csv_row_t* header,
                                       const char* name) {
    int idx = csv_find_column(header, name);
    if (idx < 0) return NULL;
    return csv_row_get_field(row, idx);
}

int csv_find_column(const csv_row_t* header, const char* name) {
    if (!header || !name) return -1;

    for (int i = 0; i < header->num_fields; i++) {
        if (header->fields[i] && strcmp(header->fields[i], name) == 0) {
            return i;
        }
    }
    return -1;
}

csv_document_t* csv_document_create(void) {
    csv_document_t* doc = (csv_document_t*)calloc(1, sizeof(csv_document_t));
    if (!doc) return NULL;

    doc->rows_capacity = 64;
    doc->rows = (csv_row_t*)calloc(doc->rows_capacity, sizeof(csv_row_t));
    if (!doc->rows) {
        free(doc);
        return NULL;
    }

    doc->delimiter = ',';
    doc->quote_char = '"';
    doc->has_header = false;
    doc->num_rows = 0;

    memset(&doc->header, 0, sizeof(csv_row_t));

    return doc;
}

void csv_document_free(csv_document_t* doc) {
    if (!doc) return;

    /* Free header */
    for (int i = 0; i < doc->header.num_fields; i++) {
        if (doc->header.fields[i]) free(doc->header.fields[i]);
    }
    if (doc->header.fields) free(doc->header.fields);

    /* Free rows */
    for (int r = 0; r < doc->num_rows; r++) {
        for (int i = 0; i < doc->rows[r].num_fields; i++) {
            if (doc->rows[r].fields[i]) free(doc->rows[r].fields[i]);
        }
        if (doc->rows[r].fields) free(doc->rows[r].fields);
    }
    if (doc->rows) free(doc->rows);

    free(doc);
}

csv_reader_t* csv_reader_create(const char* filename) {
    if (!filename) return NULL;

    csv_reader_t* reader = (csv_reader_t*)calloc(1, sizeof(csv_reader_t));
    if (!reader) return NULL;

    reader->file = fopen(filename, "r");
    if (!reader->file) {
        snprintf(reader->error_msg, sizeof(reader->error_msg),
                "Failed to open file: %s", filename);
        free(reader);
        return NULL;
    }

    /* Use large buffer to reduce syscalls */
    setvbuf(reader->file, NULL, _IOFBF, 262144);  /* 256KB buffer */

    reader->line_buffer_size = INITIAL_LINE_BUFFER_SIZE;
    reader->line_buffer = (char*)calloc(reader->line_buffer_size, sizeof(char));
    if (!reader->line_buffer) {
        fclose(reader->file);
        free(reader);
        return NULL;
    }

    reader->delimiter = ',';
    reader->quote_char = '"';
    reader->current_line = 0;
    reader->at_eof = false;
    reader->error_msg[0] = '\0';

    return reader;
}

void csv_reader_free(csv_reader_t* reader) {
    if (!reader) return;

    if (reader->file) fclose(reader->file);
    if (reader->line_buffer) free(reader->line_buffer);

    free(reader);
}

/* Read a whole record, including embedded newlines inside quoted fields.
 * An escaped quote toggles the state twice. The parser below checks for
 * malformed quoting. Return CSV_ERROR_IO with at_eof only at a clean EOF. */
static csv_status_t read_record(csv_reader_t* reader, size_t* length) {
    size_t n = 0;
    bool quoted = false;
    for (;;) {
        int ch = getc(reader->file);
        if (ch == EOF) {
            if (ferror(reader->file)) return CSV_ERROR_IO;
            if (!n) {
                reader->at_eof = true;
                return CSV_ERROR_IO;
            }
            if (quoted) return CSV_ERROR_PARSE;
            break;
        }
        if (!ch) return CSV_ERROR_PARSE;
        if (ch == '\n' && !quoted) break;
        if (ch == reader->quote_char) quoted = !quoted;
        if (n + 1 >= reader->line_buffer_size) {
            if (reader->line_buffer_size > SIZE_MAX / 2) return CSV_ERROR_MEMORY;
            size_t size = reader->line_buffer_size * 2;
            char* next = realloc(reader->line_buffer, size);
            if (!next) return CSV_ERROR_MEMORY;
            reader->line_buffer = next;
            reader->line_buffer_size = size;
        }
        reader->line_buffer[n++] = (char)ch;
    }
    if (n && reader->line_buffer[n-1] == '\r') n--;
    reader->line_buffer[n] = '\0';
    if (!reader->current_line && n >= 3 && !memcmp(reader->line_buffer, "\xef\xbb\xbf", 3)) {
        memmove(reader->line_buffer, reader->line_buffer + 3, n - 2);
        n -= 3;
    }
    reader->current_line++;
    *length = n;
    return CSV_OK;
}

/* Decode one field in place. The read position always stays at or
 * ahead of the write position, even for doubled quotes. */
static csv_status_t next_field(char** cursor, char delimiter, char quote) {
    char* src = *cursor;
    char* dst = src;
    if (*src == quote) {
        src++;
        for (;;) {
            if (!*src) return CSV_ERROR_PARSE;
            if (*src == quote) {
                src++;
                if (*src != quote) break;
            }
            *dst++ = *src++;
        }
        if (*src && *src != delimiter) return CSV_ERROR_PARSE;
    } else {
        while (*src && *src != delimiter) {
            if (*src == quote) return CSV_ERROR_PARSE;
            src++;
        }
        dst = src;
    }
    *cursor = *src ? src + 1 : NULL;
    *dst = '\0';
    return CSV_OK;
}

csv_status_t csv_reader_next(csv_reader_t* reader, csv_row_t* row) {
    if (!reader || !row) return CSV_ERROR_INVALID;
    if (reader->at_eof || !reader->file) return CSV_ERROR_IO;
    csv_row_clear(row);
    size_t len;
    csv_status_t status = read_record(reader, &len);
    if (status != CSV_OK || !len) return status;
    char* cursor = reader->line_buffer;
    while (cursor) {
        const char* field = cursor;
        status = next_field(&cursor, reader->delimiter, reader->quote_char);
        if (status != CSV_OK) return status;
        status = csv_row_add_field(row, field);
        if (status != CSV_OK) return status;
    }
    return CSV_OK;
}

bool csv_reader_at_end(const csv_reader_t* reader) {
    if (!reader) return true;
    return reader->at_eof;
}

int csv_reader_get_line(const csv_reader_t* reader) {
    if (!reader) return 0;
    return reader->current_line;
}

const char* csv_reader_get_error(const csv_reader_t* reader) {
    if (!reader) return "NULL reader";
    return reader->error_msg;
}

csv_writer_t* csv_writer_create(const char* filename) {
    if (!filename) return NULL;

    csv_writer_t* writer = (csv_writer_t*)calloc(1, sizeof(csv_writer_t));
    if (!writer) return NULL;

    writer->file = fopen(filename, "w");
    if (!writer->file) {
        snprintf(writer->error_msg, sizeof(writer->error_msg),
                "Failed to create file: %s", filename);
        free(writer);
        return NULL;
    }

    /* Use large buffer to reduce syscalls */
    setvbuf(writer->file, NULL, _IOFBF, 262144);  /* 256KB buffer */

    writer->delimiter = ',';
    writer->quote_char = '"';
    writer->needs_quotes = true;
    writer->error_msg[0] = '\0';

    return writer;
}

csv_status_t csv_writer_finish(csv_writer_t* writer) {
    if (!writer) return CSV_ERROR_INVALID;
    csv_status_t status = CSV_OK;
    if (writer->file && fclose(writer->file) != 0) status = CSV_ERROR_IO;
    free(writer);
    return status;
}

void csv_writer_free(csv_writer_t* writer) {
    if (writer) csv_writer_finish(writer);
}

const char* csv_sanitize_numeric(const char* field) {
    /* Handle NULL or empty strings */
    if (!field || field[0] == '\0') {
        return "0";
    }

    /* Skip leading whitespace */
    const char* p = field;
    while (*p == ' ' || *p == '\t') p++;

    /* Check for empty after whitespace */
    if (*p == '\0') {
        return "0";
    }

    /* Check for valid numeric format:
     * [+-]?[0-9]*\.?[0-9]+([eE][+-]?[0-9]+)?
     * Also accepts: nan, inf, -inf
     */

    /* Handle special values - fast inline checks instead of strcasecmp */
    /* Check for nan/NaN/-nan (3-4 chars) */
    if ((p[0] == 'n' || p[0] == 'N') && (p[1] == 'a' || p[1] == 'A') &&
        (p[2] == 'n' || p[2] == 'N') && p[3] == '\0') {
        return "0";
    }
    if (p[0] == '-' && (p[1] == 'n' || p[1] == 'N') && (p[2] == 'a' || p[2] == 'A') &&
        (p[3] == 'n' || p[3] == 'N') && p[4] == '\0') {
        return "0";
    }
    /* Check for inf/Inf/+inf/-inf (3-4 chars) */
    const char* ip = p;
    if (*ip == '+' || *ip == '-') ip++;
    if ((ip[0] == 'i' || ip[0] == 'I') && (ip[1] == 'n' || ip[1] == 'N') &&
        (ip[2] == 'f' || ip[2] == 'F')) {
        if (ip[3] == '\0') return "0";  /* inf */
        /* Check for infinity */
        if ((ip[3] == 'i' || ip[3] == 'I') && (ip[4] == 'n' || ip[4] == 'N') &&
            (ip[5] == 'i' || ip[5] == 'I') && (ip[6] == 't' || ip[6] == 'T') &&
            (ip[7] == 'y' || ip[7] == 'Y') && ip[8] == '\0') {
            return "0";  /* infinity */
        }
    }

    /* Check for valid number format */
    bool has_digit = false;

    /* Optional sign */
    if (*p == '+' || *p == '-') p++;

    /* Integer part */
    while (*p >= '0' && *p <= '9') {
        has_digit = true;
        p++;
    }

    /* Optional decimal point and fractional part */
    if (*p == '.') {
        p++;
        while (*p >= '0' && *p <= '9') {
            has_digit = true;
            p++;
        }
    }

    /* Optional exponent */
    if (*p == 'e' || *p == 'E') {
        p++;
        /* Optional sign in exponent */
        if (*p == '+' || *p == '-') p++;
        /* Must have at least one digit in exponent */
        bool exp_digit = false;
        while (*p >= '0' && *p <= '9') {
            exp_digit = true;
            p++;
        }
        if (!exp_digit) {
            return "0";  /* Invalid: 'e' without digits */
        }
    }

    /* Skip trailing whitespace */
    while (*p == ' ' || *p == '\t') p++;

    /* Must be at end of string and have at least one digit */
    if (*p != '\0' || !has_digit) {
        return "0";
    }

    /* Valid numeric value - return original */
    return field;
}

/* One encoder for normal, bulk and header writes. A numeric-looking
 * string can still contain a delimiter, a quote or a line break. */
static csv_status_t format_line(csv_line_buffer_t* line, const char** fields, int count,
                                char delimiter, char quote) {
    if (count < 0 || (count && !fields)) return CSV_ERROR_INVALID;
    size_t pos = 0;
    for (int i = 0; i < count; i++) {
        const char* field = fields[i] ? fields[i] : "";
        size_t len = 0, escaped = 0;
        /* A lone empty field must remain distinct from a blank record. */
        bool quoted = count == 1 && !*field;
        for (; field[len]; len++) {
            char c = field[len];
            if (c == delimiter || c == quote || c == '\r' || c == '\n') quoted = true;
            if (c == quote) escaped++;
        }
        if (pos > SIZE_MAX - 5 || len > SIZE_MAX - 5 - pos ||
            escaped > SIZE_MAX - 5 - pos - len) return CSV_ERROR_MEMORY;
        size_t need = pos + len + escaped + 5;
        if (need > line->capacity) {
            size_t cap = line->capacity > SIZE_MAX / 2 ? need : line->capacity * 2;
            if (cap < 256) cap = 256;
            if (cap < need) cap = need;
            char* buf = realloc(line->data, cap);
            if (!buf) return CSV_ERROR_MEMORY;
            line->data = buf;
            line->capacity = cap;
        }
        if (i) line->data[pos++] = delimiter;
        if (quoted) line->data[pos++] = quote;
        if (!escaped) {
            memcpy(line->data + pos, field, len);
            pos += len;
        } else {
            for (size_t j = 0; j < len; j++) {
                if (field[j] == quote) line->data[pos++] = quote;
                line->data[pos++] = field[j];
            }
        }
        if (quoted) line->data[pos++] = quote;
    }
    if (!count && line->capacity < 2) {
        char* buf = realloc(line->data, 2);
        if (!buf) return CSV_ERROR_MEMORY;
        line->data = buf;
        line->capacity = 2;
    }
    line->data[pos++] = '\n';
    line->data[pos] = '\0';
    line->len = pos;
    return CSV_OK;
}

csv_status_t csv_writer_write_fields(csv_writer_t* writer, const char** fields, int num_fields) {
    if (!writer || !writer->file) return CSV_ERROR_INVALID;
    csv_line_buffer_t line = {0};
    csv_status_t status = format_line(&line, fields, num_fields, writer->delimiter, writer->quote_char);
    if (status == CSV_OK && fwrite(line.data, 1, line.len, writer->file) != line.len)
        status = CSV_ERROR_IO;
    free(line.data);
    return status;
}

csv_status_t csv_writer_write_row(csv_writer_t* writer, const csv_row_t* row) {
    if (!row) return CSV_ERROR_INVALID;
    return csv_writer_write_fields(writer, (const char**)row->fields, row->num_fields);
}

const char* csv_writer_get_error(const csv_writer_t* writer) {
    if (!writer) return "NULL writer";
    return writer->error_msg;
}

int csv_count_rows(const char* filename) {
    csv_reader_t* reader = csv_reader_create(filename);
    if (!reader) return 0;
    size_t len;
    int count = 0;
    while (read_record(reader, &len) == CSV_OK) {
        if (count == INT_MAX) break;
        if (len) count++;
    }
    if (!reader->at_eof) count = 0;
    csv_reader_free(reader);
    return count;
}

csv_status_t csv_document_read(csv_document_t* doc, const char* filename,
                               bool first_row_header) {
    if (!doc || !filename) return CSV_ERROR_INVALID;

    csv_reader_t* reader = csv_reader_create(filename);
    if (!reader) return CSV_ERROR_IO;

    csv_row_t row = {0};
    bool first = true;
    csv_status_t status;

    while ((status = csv_reader_next(reader, &row)) == CSV_OK) {
        if (!row.num_fields) continue;
        if (first && first_row_header) {
            csv_row_clear(&doc->header);
            free(doc->header.fields);
            doc->header = row;
            row = (csv_row_t){0};
            doc->has_header = true;
            first = false;
            continue;
        }
        first = false;

        /* Ensure capacity */
        if (doc->num_rows >= doc->rows_capacity) {
            if (doc->rows_capacity > INT_MAX / 2) {
                status = CSV_ERROR_MEMORY;
                break;
            }
            int new_cap = doc->rows_capacity * 2;
            csv_row_t* new_rows = (csv_row_t*)realloc(doc->rows, new_cap * sizeof(csv_row_t));
            if (!new_rows) {
                status = CSV_ERROR_MEMORY;
                break;
            }
            doc->rows = new_rows;
            doc->rows_capacity = new_cap;
        }

        /* Move row data */
        doc->rows[doc->num_rows++] = row;
        row = (csv_row_t){0};
    }

    /* A parse failure may leave a partially decoded row. Only a clean EOF
     * means the whole document was read. */
    csv_row_clear(&row);
    free(row.fields);
    if (csv_reader_at_end(reader)) status = CSV_OK;
    csv_reader_free(reader);
    return status;
}

csv_status_t csv_document_write(const csv_document_t* doc, const char* filename) {
    if (!doc || !filename) return CSV_ERROR_INVALID;

    csv_writer_t* writer = csv_writer_create(filename);
    if (!writer) return CSV_ERROR_IO;

    csv_status_t status;

    /* Write header if present */
    if (doc->has_header && doc->header.num_fields > 0) {
        status = csv_writer_write_row(writer, &doc->header);
        if (status != CSV_OK) {
            csv_writer_free(writer);
            return status;
        }
    }

    /* Write rows */
    for (int i = 0; i < doc->num_rows; i++) {
        status = csv_writer_write_row(writer, &doc->rows[i]);
        if (status != CSV_OK) {
            csv_writer_free(writer);
            return status;
        }
    }

    return csv_writer_finish(writer);
}

/* ============================================================================
 * Memory-Mapped CSV Reader Implementation
 * ============================================================================ */

csv_mmap_reader_t* csv_mmap_reader_create(const char* filename) {
    if (!filename) return NULL;

    csv_mmap_reader_t* reader = (csv_mmap_reader_t*)calloc(1, sizeof(csv_mmap_reader_t));
    if (!reader) return NULL;

    reader->fd = open(filename, O_RDONLY);
    if (reader->fd < 0) {
        snprintf(reader->error_msg, sizeof(reader->error_msg),
                "Failed to open file: %s", filename);
        free(reader);
        return NULL;
    }

    /* Get file size */
    struct stat st;
    if (fstat(reader->fd, &st) < 0) {
        snprintf(reader->error_msg, sizeof(reader->error_msg),
                "Failed to stat file: %s", filename);
        close(reader->fd);
        free(reader);
        return NULL;
    }

    reader->size = st.st_size;

    if (reader->size == 0) {
        /* Empty file - valid but nothing to read */
        reader->data = NULL;
        reader->at_eof = true;
    } else {
        /* Memory map the file */
        reader->data = mmap(NULL, reader->size, PROT_READ, MAP_PRIVATE, reader->fd, 0);
        if (reader->data == MAP_FAILED) {
            snprintf(reader->error_msg, sizeof(reader->error_msg),
                    "Failed to mmap file: %s", filename);
            close(reader->fd);
            free(reader);
            return NULL;
        }

        /* Advise kernel we'll read sequentially (Unix only) */
#ifndef _WIN32
        madvise(reader->data, reader->size, MADV_SEQUENTIAL);
#endif
    }

    reader->pos = 0;
    reader->delimiter = ',';
    reader->quote_char = '"';
    reader->current_line = 0;
    reader->at_eof = (reader->size == 0);
    reader->error_msg[0] = '\0';

    return reader;
}

void csv_mmap_reader_free(csv_mmap_reader_t* reader) {
    if (!reader) return;

    if (reader->data && reader->data != MAP_FAILED) {
        munmap(reader->data, reader->size);
    }
    if (reader->fd >= 0) {
        close(reader->fd);
    }
    free(reader);
}

const char* csv_mmap_reader_next_line(csv_mmap_reader_t* reader, size_t* len) {
    if (!reader || reader->at_eof || reader->pos >= reader->size) {
        if (reader) reader->at_eof = true;
        if (len) *len = 0;
        return NULL;
    }

    const char* start = reader->data + reader->pos;
    const char* end = reader->data + reader->size;
    const char* p = start;

    bool quoted = false;
    while (p < end && (quoted || *p != '\n')) {
        if (*p == '"') quoted = !quoted;
        p++;
    }

    /* Calculate line length (excluding \n but may include \r) */
    size_t line_len = p - start;

    /* Move position past newline */
    if (p < end) {
        reader->pos = (p - reader->data) + 1;  /* Skip \n */
    } else {
        reader->pos = reader->size;
        reader->at_eof = true;
    }

    reader->current_line++;

    /* Strip trailing \r if present */
    if (line_len > 0 && start[line_len - 1] == '\r') {
        line_len--;
    }

    if (len) *len = line_len;
    return start;
}

/* The mmap compatibility API returns pointers valid until the next
 * call in this thread. Reject an oversized row instead of truncating it. */
int csv_mmap_parse_line(const char* line, size_t len, char delimiter,
                        const char** fields, int max_fields) {
    static _Thread_local char buffer[65536];
    if (!line || !fields || max_fields <= 0 || len >= sizeof(buffer)) return -1;
    if (!len) return 0;
    if (memchr(line, '\0', len)) return -1;
    memcpy(buffer, line, len);
    buffer[len] = '\0';
    char* cursor = buffer;
    int count = 0;
    while (cursor) {
        if (count == max_fields) return -1;
        fields[count++] = cursor;
        if (next_field(&cursor, delimiter, '"') != CSV_OK) return -1;
    }
    return count;
}

bool csv_mmap_reader_at_end(const csv_mmap_reader_t* reader) {
    if (!reader) return true;
    return reader->at_eof;
}

int csv_mmap_reader_get_line(const csv_mmap_reader_t* reader) {
    if (!reader) return 0;
    return reader->current_line;
}

const char* csv_mmap_reader_get_error(const csv_mmap_reader_t* reader) {
    if (!reader) return "NULL reader";
    return reader->error_msg;
}

/* ============================================================================
 * Bulk CSV Writer Implementation
 * ============================================================================ */

FILE* csv_writer_get_file(csv_writer_t* writer) {
    return writer ? writer->file : NULL;
}

csv_bulk_writer_t* csv_bulk_writer_create(int num_rows, size_t avg_line_size) {
    if (num_rows <= 0) return NULL;

    csv_bulk_writer_t* bulk = (csv_bulk_writer_t*)calloc(1, sizeof(csv_bulk_writer_t));
    if (!bulk) return NULL;

    bulk->lines = (csv_line_buffer_t*)calloc(num_rows, sizeof(csv_line_buffer_t));
    if (!bulk->lines) {
        free(bulk);
        return NULL;
    }

    bulk->num_lines = num_rows;
    bulk->delimiter = ',';
    bulk->quote_char = '"';

    /* Pre-allocate each line buffer - use calloc to zero-initialize */
    size_t initial_cap = (avg_line_size > 0) ? avg_line_size : 1024;
    for (int i = 0; i < num_rows; i++) {
        bulk->lines[i].data = (char*)calloc(initial_cap, 1);
        if (!bulk->lines[i].data) {
            /* Cleanup on failure */
            for (int j = 0; j < i; j++) {
                free(bulk->lines[j].data);
            }
            free(bulk->lines);
            free(bulk);
            return NULL;
        }
        bulk->lines[i].capacity = initial_cap;
        bulk->lines[i].len = 0;
    }

    return bulk;
}

void csv_bulk_writer_free(csv_bulk_writer_t* bulk) {
    if (!bulk) return;

    if (bulk->lines) {
        for (int i = 0; i < bulk->num_lines; i++) {
            if (bulk->lines[i].data) {
                free(bulk->lines[i].data);
            }
        }
        free(bulk->lines);
    }
    free(bulk);
}

/* Thread-safe row formatting into pre-allocated buffer */
csv_status_t csv_bulk_format_row(csv_bulk_writer_t* bulk, int row_idx,
                                  const char** fields, int num_fields) {
    if (!bulk || row_idx < 0 || row_idx >= bulk->num_lines || !fields) {
        return CSV_ERROR_INVALID;
    }

    return format_line(&bulk->lines[row_idx], fields, num_fields, bulk->delimiter, bulk->quote_char);
}

/* Bulk write all formatted lines to file */
csv_status_t csv_bulk_write_all(csv_bulk_writer_t* bulk, FILE* file) {
    if (!bulk || !file) return CSV_ERROR_INVALID;

    /* Calculate total size for potential single write */
    size_t total_size = 0;
    for (int i = 0; i < bulk->num_lines; i++) {
        total_size += bulk->lines[i].len;
    }

    /* For large datasets, use chunked writing to avoid memory issues */
    const size_t CHUNK_SIZE = 64 * 1024 * 1024;  /* 64MB chunks */

    if (total_size < CHUNK_SIZE) {
        /* Small enough - allocate single buffer and write once */
        char* buffer = (char*)malloc(total_size);
        if (buffer) {
            char* p = buffer;
            for (int i = 0; i < bulk->num_lines; i++) {
                memcpy(p, bulk->lines[i].data, bulk->lines[i].len);
                p += bulk->lines[i].len;
            }
            size_t written = fwrite(buffer, 1, total_size, file);
            free(buffer);
            if (written != total_size) return CSV_ERROR_IO;
            return CSV_OK;
        }
        /* Fall through to chunked write if malloc fails */
    }

    /* Chunked writing for large files or if buffer allocation failed */
    char* chunk = (char*)malloc(CHUNK_SIZE);
    if (!chunk) {
        /* Last resort: write line by line */
        for (int i = 0; i < bulk->num_lines; i++) {
            if (fwrite(bulk->lines[i].data, 1, bulk->lines[i].len, file) != bulk->lines[i].len) {
                return CSV_ERROR_IO;
            }
        }
        return CSV_OK;
    }

    size_t chunk_pos = 0;
    for (int i = 0; i < bulk->num_lines; i++) {
        size_t line_len = bulk->lines[i].len;

        /* If line doesn't fit in remaining chunk, flush */
        if (chunk_pos + line_len > CHUNK_SIZE) {
            if (chunk_pos > 0) {
                if (fwrite(chunk, 1, chunk_pos, file) != chunk_pos) {
                    free(chunk);
                    return CSV_ERROR_IO;
                }
                chunk_pos = 0;
            }

            /* If single line > chunk size, write directly */
            if (line_len > CHUNK_SIZE) {
                if (fwrite(bulk->lines[i].data, 1, line_len, file) != line_len) {
                    free(chunk);
                    return CSV_ERROR_IO;
                }
                continue;
            }
        }

        memcpy(chunk + chunk_pos, bulk->lines[i].data, line_len);
        chunk_pos += line_len;
    }

    /* Flush remaining chunk */
    if (chunk_pos > 0) {
        if (fwrite(chunk, 1, chunk_pos, file) != chunk_pos) {
            free(chunk);
            return CSV_ERROR_IO;
        }
    }

    free(chunk);
    return CSV_OK;
}

/* Bulk write with ninja-style progress */
csv_status_t csv_bulk_write_all_progress(csv_bulk_writer_t* bulk, FILE* file) {
    if (!bulk || !file) return CSV_ERROR_INVALID;

    int total = bulk->num_lines;
    int update_interval = total > 1000 ? total / 100 : 10;  /* ~100 updates max */
    if (update_interval < 1) update_interval = 1;

    for (int i = 0; i < total; i++) {
        if (fwrite(bulk->lines[i].data, 1, bulk->lines[i].len, file) != bulk->lines[i].len) {
            fprintf(stderr, "\r\033[K");
            return CSV_ERROR_IO;
        }

        /* Unified progress: [current/total] Writing */
        if (i % update_interval == 0 || i == total - 1) {
            fprintf(stderr, "\r[%d/%d] Writing\033[K", i + 1, total);
            fflush(stderr);
        }
    }

    fprintf(stderr, "\r");  /* Return to start of line */
    fflush(stderr);
    return CSV_OK;
}

/* Write header line directly to file */
csv_status_t csv_write_header_line(FILE* file, const char** fields,
                                    int num_fields, char delimiter) {
    if (!file || !fields || num_fields <= 0) return CSV_ERROR_INVALID;

    csv_writer_t writer = {.file = file, .delimiter = delimiter, .quote_char = '"'};
    return csv_writer_write_fields(&writer, fields, num_fields);
}
