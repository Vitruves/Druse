/* Shared destination checks and staging for tabular data. */
#include "cchem/compat.h"
#include "output.h"
#include <stdio.h>
#include <errno.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef _WIN32
static bool same_inode(const struct stat* a, const struct stat* b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino;
}

static char* parent_directory(const char* path) {
    const char* slash = strrchr(path, '/');
    return slash ? strndup(path, slash - path + 1) : strdup(".");
}
#endif

bool output_same_file(const char* a, const char* b) {
    if (!strcmp(a, b)) return true;
#ifdef _WIN32
    char* left = _fullpath(NULL, a, 0);
    char* right = _fullpath(NULL, b, 0);
    bool same = !left || !right || !_stricmp(left, right);
#else
    struct stat sa, sb;
    bool exists_a = stat(a, &sa) == 0;
    bool exists_b = stat(b, &sb) == 0;
    if (exists_a || exists_b) return exists_a && exists_b && same_inode(&sa, &sb);

    /* Two new outputs can name the same file via different directory paths. */
    char* left = parent_directory(a);
    char* right = parent_directory(b);
    const char* name_a = strrchr(a, '/');
    const char* name_b = strrchr(b, '/');
    name_a = name_a ? name_a + 1 : a;
    name_b = name_b ? name_b + 1 : b;
    bool same = !left || !right;
    if (left && right && !stat(left, &sa) && !stat(right, &sb) && same_inode(&sa, &sb)) {
        same = !strcmp(name_a, name_b);
#ifdef _PC_CASE_SENSITIVE
        if (!same && pathconf(left, _PC_CASE_SENSITIVE) == 0) same = !strcasecmp(name_a, name_b);
#endif
    }
#endif
    free(left);
    free(right);
    return same;
}

/* Stage regular files in the destination directory. A malformed record
 * or a failed flush must not replace a previously useful feature table. */
static char* reserve_output(const char* destination) {
    size_t len = strlen(destination);
    char* path = malloc(len + sizeof(".XXXXXX"));
    if (!path) return NULL;
    memcpy(path, destination, len);
    memcpy(path + len, ".XXXXXX", sizeof(".XXXXXX"));
#ifdef _WIN32
    if (_mktemp_s(path, len + sizeof(".XXXXXX")) == 0) {
        FILE* file = fopen(path, "wbx");
        if (file) {
            fclose(file);
            return path;
        }
    }
#else
    int fd = mkstemp(path);
    if (fd >= 0) {
        close(fd);
        return path;
    }
#endif
    free(path);
    return NULL;
}

bool output_prepare(const char* destination, char** temporary) {
    *temporary = NULL;
    if (!destination || !*destination) return false;
#ifndef _WIN32
    struct stat dest;
    if (stat(destination, &dest) == 0) {
        if (S_ISDIR(dest.st_mode)) return false;
        if (!S_ISREG(dest.st_mode)) return true;  /* Pipes and devices */
    } else if (errno != ENOENT) {
        return false;
    }
#else
    DWORD attrs = GetFileAttributesA(destination);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) return false;
#endif
    *temporary = reserve_output(destination);
    return *temporary != NULL;
}

bool output_finish(const char* destination, char* temporary, bool ok) {
    if (!temporary) return ok;
#ifdef _WIN32
    if (ok) ok = MoveFileExA(temporary, destination, MOVEFILE_REPLACE_EXISTING) != 0;
#else
    if (ok) ok = rename(temporary, destination) == 0;
#endif
    if (!ok) remove(temporary);
    free(temporary);
    return ok;
}
