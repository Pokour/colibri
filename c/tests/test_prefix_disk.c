#include "../prefix_disk.h"
#include <assert.h>

int main(void) {
#if defined(__linux__) || defined(__APPLE__)
    char path[] = "/tmp/colibri-prefix-test.XXXXXX";
    assert(mkdtemp(path));
    assert(setenv("COLI_PREFIX_DISK_NAMESPACE", path, 1) == 0);
    assert(setenv("COLI_PREFIX_DISK_MB", "1", 1) == 0);
    unsigned char *payload = malloc(600000);
    assert(payload);
    memset(payload, 42, 600000);
    ColiSegmentStateSpan span = {payload, 600000};
    int fd = coli_disk_open();
    assert(fd >= 0);
    assert(coli_disk_save(fd, "256-0123456789abcdef.kv", &span, 1, 256, 8192, 3));
    assert(coli_disk_save(fd, "512-0123456789abcdef.kv", &span, 1, 512, 8192, 3));
    assert(faccessat(fd, "256-0123456789abcdef.kv", F_OK, 0) == -1);
    close(fd);
    fd = coli_disk_open();
    assert(fd >= 0);
    int saved = openat(fd, "512-0123456789abcdef.kv", O_RDONLY | O_NOFOLLOW);
    assert(saved >= 0);
    FILE *file = fdopen(saved, "rb");
    assert(file);
    ColiSegmentSnapshotHeader header;
    assert(!coli_disk_read(file, &header, sizeof header));
    assert(header.position == 512);
    assert(!coli_segment_snapshot_header_valid(&header, "qwen36-disk", 0, 3, 8192, 600000, NULL, 0));
    memset(payload, 0, 600000);
    assert(!coli_segment_spans_restore(&span, 1, header.payload_hash, coli_disk_read, file, NULL, 0));
    assert(payload[0] == 42 && payload[599999] == 42);
    fclose(file);
    assert(!unlinkat(fd, "512-0123456789abcdef.kv", 0));
    close(fd);
    assert(!rmdir(path));
    free(payload);
#endif
    return 0;
}
