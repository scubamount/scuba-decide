#include <curl/curl.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
// The macOS SDK exports these ICU functions but does not install the headers.
extern int8_t u_charType(int32_t);
extern void *ucasemap_open(const char *, uint32_t, int32_t *);
extern int32_t ucasemap_utf8FoldCase(const void *, char *, int32_t, const char *, int32_t, int32_t *);
extern void ucasemap_close(void *);
#else
#include <unicode/ucasemap.h>
#include <unicode/uchar.h>
#endif

int32_t sd_category(uint32_t c) { return u_charType(c); }

size_t sd_fold(const char *s, size_t n, char *dst, size_t cap) {
    if (n > INT_MAX) return 0;
    int32_t status = 0;
    void *map = ucasemap_open("", 0, &status);
    if (!map) return 0;
    int32_t len = ucasemap_utf8FoldCase(map, dst, cap > INT_MAX ? INT_MAX : cap, s, n, &status);
    ucasemap_close(map);
    return status > 0 ? 0 : len;
}

size_t sd_format(double value, const char *spec, size_t n, char *dst, size_t cap) {
    char format[16];
    if (n >= sizeof(format)) return 0;
    memcpy(format, spec, n);
    format[n] = 0;
    int len = snprintf(dst, cap, format, value);
    return len >= 0 && (size_t)len < cap ? len : 0;
}

size_t sd_date(char *dst, size_t cap) {
    time_t now = time(NULL);
    return strftime(dst, cap, "%Y-%m-%d", localtime(&now));
}

int32_t sd_writable(const char *path, size_t n) {
    char *name = strndup(path, n);
    if (!name) return 0;
    struct stat st;
    int ok = stat(name, &st) || !S_ISDIR(st.st_mode);
    char *slash = strrchr(name, '/');
    if (slash) slash[slash == name] = 0;
    ok = ok && !access(slash ? name : ".", W_OK);
    free(name);
    return ok;
}

static void stopped(int sig) {
    (void)sig;
    static const char msg[] = "scuba-decide: stopped\n";
    write(2, msg, sizeof(msg) - 1);
    _exit(2);
}

void sd_start(void) { signal(SIGINT, stopped); }

struct response { char *data; size_t len, cap; };

static size_t receive(char *p, size_t size, size_t count, void *user) {
    struct response *r = user;
    size_t n = size * count;
    if (SIZE_MAX - r->len < n) return 0;
    if (r->len + n > r->cap) {
        size_t cap = r->len + n;
        if (cap < SIZE_MAX / 2) cap *= 2;
        char *data = realloc(r->data, cap);
        if (!data) return 0;
        r->data = data;
        r->cap = cap;
    }
    if (n) memcpy(r->data + r->len, p, n);
    r->len += n;
    return n;
}

void sd_take(struct response *r, char *data, size_t n) {
    if (n && r->len == n) memcpy(data, r->data, n);
    free(r->data);
    *r = (struct response){0};
}

int32_t sd_http(const char *address, size_t len, const char *auth, size_t auth_len,
                const char *body, size_t n, double timeout, struct response *r) {
    CURL *c = curl_easy_init();
    if (!c) return -CURLE_FAILED_INIT;
    char *url = strndup(address, len);
    char *header = auth_len ? strndup(auth, auth_len) : NULL;
    struct curl_slist *headers = NULL;
    long status = -CURLE_OUT_OF_MEMORY;
    if (!url || (auth_len && !header)) goto end;
    const char *lines[] = {"Content-Type: application/json", "Connection: close",
                           "Accept-Encoding: identity", "Accept:", "Expect:", header, NULL};
    for (int i = 0; lines[i]; i++) {
        struct curl_slist *next = curl_slist_append(headers, lines[i]);
        if (!next) goto end;
        headers = next;
    }
#define SET(k,v) do { if (curl_easy_setopt(c, CURLOPT_##k, v)) goto end; } while (0)
    SET(PROXY, "");
    SET(FOLLOWLOCATION, 0L);
    SET(URL, url);
    SET(PATH_AS_IS, 1L);
    SET(HTTP_VERSION, (long)CURL_HTTP_VERSION_1_1);
    SET(HTTPHEADER, headers);
    SET(USERAGENT, "scuba-decide/1.0.1");
    SET(TIMEOUT_MS, timeout >= LONG_MAX / 1000.0 ? LONG_MAX : timeout < 0.001 ? 1L : (long)(timeout * 1000));
    SET(WRITEFUNCTION, receive);
    SET(WRITEDATA, r);
    if (n) {
        SET(POSTFIELDSIZE_LARGE, (curl_off_t)n);
        SET(POSTFIELDS, body);
    }
    CURLcode err = curl_easy_perform(c);
    if (err) status = -(long)err;
    else curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &status);
end:
    curl_easy_cleanup(c);
    curl_slist_free_all(headers);
    free(header);
    free(url);
    return (int32_t)status;
}
