/* Private disk checkpoints for a model namespace prepared by the launcher.
 * Uses the segment adapter's checked span serialization, never pointer values. */
#ifndef COLI_PREFIX_DISK_H
#define COLI_PREFIX_DISK_H
#if defined(__linux__) || defined(__APPLE__)
#include "segment_adapter_internal.h"
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char name[64];
    size_t bytes;
    time_t used;
    int positions;
} ColiDiskPrefix;

static int coli_disk_write(void *file, const void *data, size_t bytes) {
    return fwrite(data, 1, bytes, file) == bytes ? 0 : -1;
}

static int coli_disk_read(void *file, void *data, size_t bytes) {
    return fread(data, 1, bytes, file) == bytes ? 0 : -1;
}

static int coli_disk_open(void) {
    const char *path = getenv("COLI_PREFIX_DISK_NAMESPACE");
    if (!path || !*path) return -1;
    int fd = open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    struct stat st;
    if (fd < 0) return -1;
    if (fstat(fd, &st) || st.st_uid != geteuid() || (st.st_mode & 077) ||
        flock(fd, LOCK_EX | LOCK_NB)) {
        close(fd);
        return -1;
    }
    return fd;
}

static size_t coli_disk_limit(void) {
    const char *setting = getenv("COLI_PREFIX_DISK_MB");
    char *end = NULL;
    unsigned long n = setting ? strtoul(setting, &end, 10) : 10240;
    if ((end && *end) || n < 1 || n > SIZE_MAX / 1048576) return 0;
    return (size_t)n * 1048576;
}

static size_t coli_disk_scan(int fd, ColiDiskPrefix *rows, size_t capacity, size_t *total) {
    int sub = openat(fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    DIR *dir = sub < 0 ? NULL : fdopendir(sub);
    if (!dir) { if (sub >= 0) close(sub); return 0; }
    size_t count = 0;
    struct dirent *entry;
    *total = 0;
    while ((entry = readdir(dir))) {
        struct stat st;
        if (fstatat(fd, entry->d_name, &st, AT_SYMLINK_NOFOLLOW) ||
            !S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077)) continue;
        if (!strncmp(entry->d_name, ".pending-", 9)) {
            unlinkat(fd, entry->d_name, 0);
            continue;
        }
        int n, consumed = 0;
        unsigned long long hash;
        if (strlen(entry->d_name) >= sizeof(rows[0].name) ||
            sscanf(entry->d_name, "%8d-%16llx.kv%n", &n, &hash, &consumed) != 2 ||
            consumed != (int)strlen(entry->d_name) || n < 1) continue;
        if (SIZE_MAX - *total < (size_t)st.st_size) *total = SIZE_MAX;
        else *total += (size_t)st.st_size;
        if (count == capacity) continue;
        ColiDiskPrefix *row = &rows[count++];
        strcpy(row->name, entry->d_name);
        row->positions = n;
        row->bytes = (size_t)st.st_size;
        row->used = st.st_mtime;
    }
    closedir(dir);
    return count;
}

static void coli_disk_name(char *name, size_t size, const int *ids, int positions) {
    uint64_t hash = coli_segment_hash_update(COLI_SEGMENT_HASH_INIT, ids, (size_t)positions * sizeof(*ids));
    snprintf(name, size, "%d-%016llx.kv", positions, (unsigned long long)hash);
}

static int coli_disk_save(int fd, const char *name, const ColiSegmentStateSpan *spans,
                          size_t count, int positions, int context, int layers) {
    size_t bytes, limit = coli_disk_limit();
    if (coli_segment_spans_size(spans, count, &bytes) || limit < sizeof(ColiSegmentSnapshotHeader) ||
        bytes > limit - sizeof(ColiSegmentSnapshotHeader)) return 0;
    bytes += sizeof(ColiSegmentSnapshotHeader);
    size_t total = 0;
    ColiDiskPrefix rows[256];
    size_t n = coli_disk_scan(fd, rows, 256, &total);
    /* Bound namespace cardinality as well as bytes. */
    while (n && (total > limit - bytes || n >= 255)) {
        size_t oldest = 0;
        for (size_t i = 1; i < n; i++) if (rows[i].used < rows[oldest].used) oldest = i;
        if (unlinkat(fd, rows[oldest].name, 0)) return 0;
        total -= rows[oldest].bytes;
        rows[oldest] = rows[--n];
    }
    if (total > limit - bytes) return 0;
    char temporary[64];
    snprintf(temporary, sizeof temporary, ".pending-%ld", (long)getpid());
    int out = openat(fd, temporary, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (out < 0) return 0;
    FILE *file = fdopen(out, "wb");
    if (!file) { close(out); unlinkat(fd, temporary, 0); return 0; }
    ColiSegmentSnapshotHeader header;
    coli_segment_snapshot_header_init(&header, "qwen36-disk", 0, layers, context, positions,
                                      bytes - sizeof(header), coli_segment_spans_hash(spans, count));
    int ok = !coli_disk_write(file, &header, sizeof header) &&
             !coli_segment_spans_write(spans, count, coli_disk_write, file, NULL, 0) &&
             !fflush(file) && !fsync(out);
    if (fclose(file)) ok = 0;
    if (ok && renameat(fd, temporary, fd, name)) ok = 0;
    if (ok) (void)fsync(fd);
    else unlinkat(fd, temporary, 0);
    return ok;
}
#endif
#endif
