#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/acl.h>
#include <sys/event.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static int empty(int fd, const char *path) {
    struct stat s, p;
    if (fstat(fd, &s) || lstat(path, &p) || !S_ISDIR(s.st_mode) || s.st_uid != geteuid() ||
        (s.st_mode & 07777) != 0700 || s.st_dev != p.st_dev || s.st_ino != p.st_ino) return 0;
    errno = 0;
    acl_t acl = acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
    if (acl) {
        acl_entry_t entry;
        errno = 0;
        if (acl_get_entry(acl, ACL_FIRST_ENTRY, &entry) != -1 || errno != EINVAL) return 0;
        acl_free(acl);
    } else if (errno != ENOENT) return 0;
    DIR *d = fdopendir(dup(fd));
    if (!d) return 0;
    rewinddir(d);
    struct dirent *e;
    for (;;) {
        errno = 0;
        e = readdir(d);
        if (!e) break;
        if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) return 0;
    }
    return !errno && !closedir(d);
}

typedef unsigned long long Word;
typedef struct { Word tag, lo, epoch, hi, before[2], after[2]; } Reading;
_Static_assert(sizeof(Reading) == 64, "clock record");
static const Word second = 1000000000;
static Reading *logbook;
static unsigned records, ticks, cap;
static Word first, due;
static int events;
static mach_timebase_info_data_t scale;

static void boot(Word fields[2]) {
    struct timeval t;
    size_t n = sizeof t;
    if (sysctlbyname("kern.boottime", &t, &n, NULL, 0) || n != sizeof t ||
        t.tv_sec <= 0 || t.tv_usec < 0 || t.tv_usec >= 1000000) exit(11);
    fields[0] = t.tv_sec;
    fields[1] = t.tv_usec;
}

static Word observe(Word tag) {
    Reading *r = &logbook[++records];
    r->tag = tag;
    boot(r->before);
    r->lo = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    r->epoch = clock_gettime_nsec_np(CLOCK_REALTIME);
    r->hi = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    boot(r->after);
    if (!r->lo || !r->epoch || r->hi < r->lo || r->hi-r->lo > 100000 ||
        memcmp(r->before, logbook[1].before, sizeof r->before) ||
        memcmp(r->after, r->before, sizeof r->before)) exit(12);
    return r->lo + (r->hi-r->lo)/2;
}

static void arm(void) {
    Word delta = (ticks+1)*second;
    if (first > UINT64_MAX-delta) exit(13);
    due = first+delta;
    __uint128_t deadline = ((__uint128_t)due*scale.denom + scale.numer-1)/scale.numer;
    if (deadline > INT64_MAX) exit(13);
    struct kevent timer;
    EV_SET(&timer, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT,
           NOTE_ABSOLUTE | NOTE_MACHTIME | NOTE_CRITICAL, (intptr_t)deadline, NULL);
    if (kevent(events, &timer, 1, NULL, 0, NULL)) exit(13);
}

static void tick(void) {
    if (ticks >= cap) exit(14);
    Word t = observe((1ULL<<63) | ++ticks);
    if (t < due || t-due > second/2) exit(14);
}

int main(int argc, char **argv) {
    if (argc < 5 || argc > 8) return 1;
    unsigned long launches = strtoul(argv[1], NULL, 10), limit = strtoul(argv[2], NULL, 10);
    if (!launches || launches > 1024 || !limit || limit > 86400) return 1;
    cap = limit;
    size_t bytes = (1+2*launches+cap)*sizeof(Reading);
    logbook = malloc(bytes);
    if (!logbook || mach_timebase_info(&scale) || !scale.numer || !scale.denom) return 2;
    memset(logbook, 0xa5, bytes);
    events = kqueue();
    int q = kqueue(), fd[8];
    if (q < 0 || events < 0) return 2;
    struct kevent event;
    EV_SET(&event, STDIN_FILENO, EVFILT_READ, EV_ADD, 0, 0, NULL);
    if (kevent(events, &event, 1, NULL, 0, NULL)) return 2;
    for (int i=4; i<argc; i++) {
        fd[i] = open(argv[i], O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        if (fd[i] < 0) return 3;
        EV_SET(&event, fd[i], EVFILT_VNODE, EV_ADD | EV_ENABLE | EV_CLEAR,
               NOTE_WRITE | NOTE_DELETE | NOTE_ATTRIB | NOTE_RENAME | NOTE_LINK | NOTE_REVOKE, 0, NULL);
        if (kevent(q, &event, 1, NULL, 0, NULL)) return 4;
    }
    unsigned n = 0;
    Word last = 0;
    for (;;) {
        if (kevent(events, NULL, 0, &event, 1, NULL) != 1 || (event.flags & EV_ERROR)) return 5;
        if (event.filter == EVFILT_TIMER) {
            if (last) continue;
            if (event.data != 1) return 5;
            if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= due) tick();
            arm();
            continue;
        }
        if (event.filter != EVFILT_READ) return 5;
        char line[8];
        size_t len = last ? 7 : 5;
        if (read(STDIN_FILENO, line, len) != (ssize_t)len ||
            memcmp(line, last ? "finish\n" : "edge\n", len)) return 5;
        for (int i=4; i<argc; i++) if (!empty(fd[i], argv[i])) return 6;
        struct timespec zero = {0,0};
        int ready = kevent(q, NULL, 0, &event, 1, &zero);
        if (ready != 0) {
            if (ready != 1 || (event.flags & (EV_ERROR | EV_EOF)) ||
                event.filter != EVFILT_VNODE || !(event.fflags & NOTE_WRITE)) return 8;
            for (int i=4; i<argc; i++) if (event.ident == (uintptr_t)fd[i]) return 7;
            return 8;
        }
        if (last) break;
        if (first && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= due) {
            tick();
            arm();
        }
        Word mid = observe(++n);
        Reading *edge = &logbook[records];
        if (!first) { first = mid; arm(); }
        if (n == 2*launches) last = mid;
        if (mid >= due || (!last && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) >= due)) {
            tick();
            if (!last) arm();
        }
        if (printf("%u %llu %llu %llu\n", n, edge->lo, edge->epoch, edge->hi)<0 || fflush(stdout)) return 9;
    }
    Word header[8] = {0x33524b434f4c43ULL, getpid(), launches, ticks, records, first, last, 0};
    memcpy(logbook, header, sizeof header);
    size_t length = (1+records)*sizeof(Reading);
    int out = open(argv[3], O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (out < 0 || write(out, logbook, length) != (ssize_t)length || close(out)) return 10;
    if (printf("finish %u\n", n)<0 || fflush(stdout)) return 9;
    return 0;
}
