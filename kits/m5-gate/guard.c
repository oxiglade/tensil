#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/acl.h>
#include <sys/event.h>
#include <sys/stat.h>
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

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) return 1;
    int q = kqueue(), fd[3];
    if (q < 0) return 2;
    struct kevent event;
    for (int i=1; i<argc; i++) {
        fd[i] = open(argv[i], O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        if (fd[i] < 0) return 3;
        EV_SET(&event, fd[i], EVFILT_VNODE, EV_ADD | EV_ENABLE | EV_CLEAR,
               NOTE_WRITE | NOTE_DELETE | NOTE_ATTRIB | NOTE_RENAME | NOTE_LINK | NOTE_REVOKE, 0, NULL);
        if (kevent(q, &event, 1, NULL, 0, NULL)) return 4;
    }
    char line[64];
    unsigned n = 0;
    while (fgets(line, sizeof line, stdin)) {
        if (strcmp(line,"edge\n") && strcmp(line,"finish\n")) return 5;
        for (int i=1; i<argc; i++) if (!empty(fd[i], argv[i])) return 6;
        struct timespec zero = {0,0};
        if (kevent(q, NULL, 0, &event, 1, &zero) != 0) return 7;
        uint64_t a, b, c;
        for (unsigned attempt = 0; attempt < 4; ++attempt) {
            a = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            b = clock_gettime_nsec_np(CLOCK_REALTIME);
            c = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (!a || !b || c<a) return 8;
            if (c-a<=100000) break;
        }
        if (c-a>100000) return 8;
        if (printf("%u %llu %llu %llu\n", ++n, (unsigned long long)a, (unsigned long long)b,
                   (unsigned long long)c)<0 || fflush(stdout)) return 9;
        if (!strcmp(line,"finish\n")) return 0;
    }
    return 10;
}
