#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/acl.h>
#define st_mtim st_mtimespec
#define st_ctim st_ctimespec
#else
#include <sys/xattr.h>
#endif

#define require(ok) do { if (!(ok)) { fprintf(stderr, "snapshot: %s (%d)\n", #ok, errno); exit(2); } } while (0)

static void private_node(int fd, const char *name, int file) {
    struct stat s;
    require(fd >= 0 && !fstat(fd, &s));
    require(s.st_uid == geteuid() && (s.st_mode & 07777) == (file ? 0600 : 0700));
    require(file ? S_ISREG(s.st_mode) && s.st_nlink == 1 : S_ISDIR(s.st_mode));
#ifdef __APPLE__
    errno = 0;
    acl_t acl = acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
    acl_entry_t entry;
    if (acl) {
        errno = 0;
        require(acl_get_entry(acl, ACL_FIRST_ENTRY, &entry) == -1 && errno == EINVAL);
        acl_free(acl);
    } else require(errno == ENOENT);
#else
    require(fgetxattr(fd, "system.posix_acl_access", NULL, 0) < 0 && errno == ENODATA);
    if (!file) require(fgetxattr(fd, "system.posix_acl_default", NULL, 0) < 0 && errno == ENODATA);
#endif
    printf("%s\t%llu\t%llu\t%u\t%u\t%u\t%lld\t%lld.%09ld\t%lld.%09ld\tnoacl\n", name,
           (unsigned long long)s.st_dev, (unsigned long long)s.st_ino, (unsigned)s.st_uid,
           s.st_mode & 07777, (unsigned)s.st_nlink, (long long)s.st_size,
           (long long)s.st_mtim.tv_sec, s.st_mtim.tv_nsec, (long long)s.st_ctim.tv_sec, s.st_ctim.tv_nsec);
}

static void walk(int fd, int level) {
    const char *parts[] = {"home", "Library", "Caches", "tensil", "metal-source-v1"};
    private_node(fd, parts[level], 0);
    DIR *dir = fdopendir(fd);
    require(dir);
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(dir);
        if (!e) { require(!errno); break; }
        const char *name = e->d_name;
        if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
        if (level < 4) {
            require(!strcmp(name, parts[level+1]));
            walk(openat(fd, name, O_DIRECTORY | O_NOFOLLOW), level+1);
        } else {
            require(!strcmp(name, "reader") || !strcmp(name, "writer"));
            int f = openat(fd, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            private_node(f, name, 1);
            require(!close(f));
        }
    }
    require(!closedir(dir));
}

int main(int argc, char **argv) {
    require(argc == 3);
    for (int i = 1; i < 3; i++) {
        char *path = realpath(argv[i], NULL);
        require(path && !strcmp(path, argv[i]));
        free(path);
    }
    int cwd = open(argv[2], O_DIRECTORY | O_NOFOLLOW);
    private_node(cwd, "cwd", 0);
    require(!close(cwd));
    walk(open(argv[1], O_DIRECTORY | O_NOFOLLOW), 0);
    require(!fflush(stdout));
}
