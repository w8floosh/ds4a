/* ds4_tui.c — see ds4_tui.h.
 *
 * Rendering model: each pane owns a tui_doc (bytes + one style byte per byte).
 * Appends never fail the renderer; a frame re-wraps the doc to the pane width
 * and draws the visible window. That keeps chat, messages and profiler
 * independently scrollable without shared state.
 */
#include "ds4_tui.h"
#include "ds4_profiler.h"
#include "ds4_timeline.h"

#include <errno.h>
#include <fcntl.h>
#include <locale.h>
#include <poll.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>

#define TUI_HIST 256

static double tui_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* Style values; bit 0x80 marks a selected line (reverse video), 0x40 marks a
 * row that must keep its columns: such a row is never wrapped, it is clipped
 * at the pane edge and can be scrolled sideways by the row cursor. */
enum {
    ST_NORMAL = 0, ST_DIM, ST_BOLD, ST_CYAN, ST_GREEN, ST_YELLOW,
    ST_RED, ST_BLUE, ST_MAGENTA, ST_GRAY, ST_TITLE, ST_USER, ST_ASSISTANT,
    /* Extra hues for the device-composition bar. One color per allocation
     * class, so a segment and its table row always read as the same thing. */
    ST_ORANGE, ST_TEAL, ST_PINK, ST_LIME, ST_LAVENDER, ST_BROWN
};

#define ST_NOWRAP 0x40

static const char *k_sgr[] = {
    "\x1b[0m", "\x1b[90m", "\x1b[1m", "\x1b[36m", "\x1b[32m", "\x1b[33m",
    "\x1b[31m", "\x1b[34m", "\x1b[35m", "\x1b[37m", "\x1b[1;36m",
    "\x1b[1;36m", "\x1b[1;32m",
    "\x1b[38;5;208m", "\x1b[38;5;37m", "\x1b[38;5;213m",
    "\x1b[38;5;154m", "\x1b[38;5;141m", "\x1b[38;5;137m",
};

typedef struct {
    size_t off, len;
} vis_line;

typedef struct {
    char *s;
    size_t len, cap;
    unsigned char *st;
    size_t scap;
    /* Wrap cache: a frame redraws all visible panes, but the doc only grows,
     * so the line index is valid until the byte count or the width changes.
     * Without it every 100 ms frame re-scans the whole chat transcript. */
    int wrap_w;
    size_t wrap_len;
    vis_line *wrap;
    int wrap_n, wrap_cap, wrap_stale;
} tui_doc;

/* A profiler view fills blocks and doc_blocks() lays them out row by row, so a
 * wide pane puts two or three blocks beside each other instead of stacking one
 * narrow column against the left border. The pane still owns a single doc, so
 * one scroll position, one row cursor, one selection offset and the whole-view
 * copy keep addressing the merged layout exactly as they did before. */
typedef struct {
    tui_doc doc;
    int w;              /* column width the content was sized for */
} tui_block;

#define TUI_BLOCKS 16
#define TUI_BLOCK_GAP 2

typedef enum {
    K_NONE = 0, K_CHAR, K_ENTER, K_BACKSPACE, K_DELETE, K_LEFT, K_RIGHT,
    K_UP, K_DOWN, K_PGUP, K_PGDN, K_HOME, K_END, K_TAB, K_STAB, K_ESC,
    K_CTRL_A, K_CTRL_B, K_CTRL_C, K_CTRL_D, K_CTRL_E, K_CTRL_K, K_CTRL_L,
    K_CTRL_U, K_CTRL_W, K_CTRL_N, K_CTRL_P, K_CTRL_Y, K_ALT_1, K_ALT_2,
    K_ALT_3, K_ALT_4, K_PASTE
} tui_key;

typedef enum {
    PV_OVERVIEW = 0, PV_TOKENS, PV_DEVICES, PV_METRICS
} prof_view;

/* Profiling profiles: what is collected, not just shown. See the
 * ds4_prof_profile_level enum in ds4_profiler.h; the TUI caches the level in
 * t->profile and 'p' cycles basic -> advanced -> verbose. The default is
 * advanced: full detail without taxing the run it measures. */

/* One decode token records thousands of ordered events (a boundary per stage,
 * plus experts and transfers). The pane is a reader, not a dump, so it shows
 * the start of the list and says so; the full list is in --profile-dump. */
#define TUI_EVENT_ROWS 400

/* Cell grid + per-row diff. Drawing into a grid and writing only changed
 * rows is what keeps the bottom pane and the profiler from flickering: the
 * terminal never sees a full-screen clear during normal updates. */
#define CS_BOLD 0x80
#define CS_REV  0x40
#define CS_MASK 0x3f

typedef struct {
    uint32_t cp;
    uint8_t  style;
    uint8_t  cont;      /* second cell of a double-width glyph */
} screen_cell;

typedef struct {
    int rows, cols;
    screen_cell *cells;
    screen_cell *prev;      /* cells as last painted on the terminal */
    int prev_rows, prev_cols;
    int force_clear;
    int sync;               /* DS4_TUI_SYNC=1: wrap frames in ?2026 updates */
} screen;

struct ds4_tui {
    int active;
    int rows, cols;
    struct termios orig;
    int term_saved;
    int orig_flags;
    int saved_stderr;
    int pipe_r, pipe_w;

    tui_doc chat, msg, help, prof;
    int prof_scroll;
    int chat_top, msg_top, help_top;
    int chat_follow, msg_follow;
    /* Row cursor per pane (index into the wrapped visual lines, -1 = none).
     * A value wider than the pane is only readable if it can be scrolled, so
     * the cursor row alone is drawn with a horizontal offset that advances by
     * itself; every other row stays left aligned. */
    int cur_chat, cur_msg, cur_prof, cur_help;
    int hoff;                 /* columns shifted inside the cursor row      */
    double hoff_t;            /* last advance of hoff                       */
    size_t sel_off;           /* byte offset of the selected record's row   */
    int sel_off_valid;
    int slide;                /* cursor row is wider than its pane          */
    int reveal_cur;           /* a key moved the cursor: scroll it into view */
    int chat_cols, msg_cols, help_cols;  /* pane content widths, per frame */
    /* Tokens view filter: decode only by default, because a decode token is
     * what a latency question is about and prefill chunks drown it. */
    int kind_filter;
    screen scr;
    int prof_rows, prof_cols;
    tui_block blk[TUI_BLOCKS];  /* per-frame scratch for the profiler views */
    int blk_n;

    ds4_tui_focus focus;
    int readline;
    int submitted, eof;
    char *input;
    size_t input_len, input_cap, input_pos;
    char *history[TUI_HIST];
    int hist_n, hist_pos;
    char prompt[64];
    /* Bracketed paste: the terminal frames a paste with ESC[200~ .. ESC[201~,
     * so a pasted newline is data, not a keypress. The frame can arrive over
     * several reads, hence the buffer lives in the TUI. */
    int pasting;
    char *paste;
    size_t paste_len, paste_cap;
    int busy;
    char status[160];
    int dirty;
    double last_draw, last_refresh;
    double frame_iv;          /* minimum time between frames (DS4_TUI_FPS) */
    double last_size_check, resize_at;

    /* profiler state */
    ds4_prof_view *view;
    prof_view pv;
    int sel;                  /* index into view->records, newest last      */
    int have_sel;
    uint64_t sel_seq;
    uint64_t detail_seq;
    ds4_prof_record detail;
    int detail_ready;
    ds4_prof_event *detail_events;
    int detail_event_n, detail_event_cap;
    ds4_prof_expert_trace *detail_experts;
    int detail_expert_n, detail_expert_cap;
    int profile;                /* ds4_prof_profile_level as int */
    int breakpoints;
    int paused;
    int records_enabled;
    ds4_prof_record_meta list[DS4_PROF_REC_RING];
    int list_n;
    int list_valid;
    int list_frozen;
    int page;
    int token_follow;   /* token-detail pane tracks the newest record (arrows park it) */
    uint64_t list_newest_seq;
    int new_count;

    /* Token timeline: the open record's spans, split into lanes, plus what the
     * neighbouring records say about work that crosses a record boundary. */
    ds4_tl tl;
    uint32_t tl_wall_us;
    uint32_t tl_v0_us, tl_v_us;  /* the overlay's zoom window, 0 = whole token */
    ds4_tl_lane dev_idle[2][5];  /* each device's idle time, by cause */
    uint64_t tl_dma_bytes;       /* bytes the copy stream carried this record */
    int dev_attr[2];             /* 0 when that device has no window */
    uint64_t tl_built_seq;       /* record the lanes were built from */
    int tl_built_n;              /* its event count, so a reopen rebuilds */
    char tl_note[220];
    int detail_open_xfer;        /* spans still open when the record closed */
    int tl_open;                 /* full-width overlay on screen            */
    int tl_scroll;               /* first visible row of the overlay        */
    tui_doc tl_doc;              /* the overlay's own document              */

    /* live history */
    double h_tps[TUI_HIST], h_ms[TUI_HIST];
    double h_ssd[TUI_HIST], h_ram[TUI_HIST];
    uint8_t h_util[DS4_PROF_REC_MAX_DEV][TUI_HIST];
    int h_n, h_head;
    uint64_t last_ssd;
    double last_sample;
    int dev_n;

    int (*irq)(void *);
    void (*irq_clear)(void *);
    void *irq_ud;
};

/* ------------------------------------------------------------------ docs -- */

static void doc_reserve(tui_doc *d, size_t extra) {
    if (d->len + extra + 1 <= d->cap) return;
    size_t cap = d->cap ? d->cap : 4096;
    while (cap < d->len + extra + 1) cap *= 2;
    char *s = realloc(d->s, cap);
    unsigned char *st = realloc(d->st, cap);
    if (!s || !st) { free(s); free(st); return; }
    d->s = s; d->st = st; d->cap = cap;
}

static void doc_putn(tui_doc *d, const char *s, size_t n, unsigned char style) {
    if (!s || n == 0) return;
    doc_reserve(d, n);
    if (d->len + n + 1 > d->cap) return;
    memcpy(d->s + d->len, s, n);
    memset(d->st + d->len, style, n);
    d->len += n;
    d->s[d->len] = '\0';
}

static void doc_puts(tui_doc *d, const char *s, unsigned char style) {
    doc_putn(d, s, strlen(s), style);
}

static void doc_nl(tui_doc *d) {
    doc_putn(d, "\n", 1, ST_NORMAL);
}

static void doc_clear(tui_doc *d) {
    d->len = 0;
    if (d->s && d->cap) d->s[0] = '\0';
    d->wrap_stale = 1;      /* rebuilt text may keep the same length */
}

static void doc_printf(tui_doc *d, unsigned char style, const char *fmt, ...) {
    char tmp[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof(tmp)) n = (int)sizeof(tmp) - 1;
    doc_putn(d, tmp, (size_t)n, style);
}

static void doc_line(tui_doc *d, unsigned char style, const char *fmt, ...) {
    char tmp[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) n = 0;
    if ((size_t)n >= sizeof(tmp)) n = (int)sizeof(tmp) - 1;
    doc_putn(d, tmp, (size_t)n, style);
    doc_nl(d);
}


/* ----------------------------------------------------------------- width -- */

/* Locale-independent UTF-8 decoding. mbrtowc/wcwidth treat our box-drawing
 * bytes as invalid under LANG=C and turn every border into three glyphs,
 * which corrupts row widths and leaves ghosts when scrolling. */
static size_t utf8_decode(const char *s, size_t n, uint32_t *cp) {
    const unsigned char *p = (const unsigned char *)s;
    if (n == 0) { *cp = 0; return 0; }
    if (p[0] < 0x80) { *cp = p[0]; return 1; }
    if ((p[0] & 0xE0) == 0xC0 && n >= 2 && (p[1] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        return 2;
    }
    if ((p[0] & 0xF0) == 0xE0 && n >= 3 &&
        (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(p[0] & 0x0F) << 12) |
              ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
        return 3;
    }
    if ((p[0] & 0xF8) == 0xF0 && n >= 4 &&
        (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 &&
        (p[3] & 0xC0) == 0x80) {
        *cp = ((uint32_t)(p[0] & 0x07) << 18) |
              ((uint32_t)(p[1] & 0x3F) << 12) |
              ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        return 4;
    }
    *cp = p[0];
    return 1;
}

static int cp_wcwidth(uint32_t cp) {
    if (cp == 0 || cp < 0x20) return 0;
    if (cp < 0x7F) return 1;
    /* Box drawing, block elements, common punctuation. */
    if (cp >= 0x2500 && cp <= 0x25FF) return 1;
    /* Combining marks. */
    if ((cp >= 0x0300 && cp <= 0x036F) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE20 && cp <= 0xFE2F)) return 0;
    /* Wide East Asian / emoji ranges. */
    if ((cp >= 0x1100 && cp <= 0x115F) ||
        (cp >= 0x2E80 && cp <= 0xA4CF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) ||
        (cp >= 0x1F300 && cp <= 0x1FAFF)) return 2;
    return 1;
}

static int cp_width(const char *s, size_t n, size_t *used) {
    uint32_t cp = 0;
    size_t r = utf8_decode(s, n, &cp);
    if (r == 0) { *used = 1; return 1; }
    *used = r;
    int w = cp_wcwidth(cp);
    return w < 1 ? 1 : w;
}

/* Split a doc into visual lines at width `w`, preferring a word boundary in the
 * second half of the line so prose does not break mid-word. The result is
 * cached on the doc: text is append-only except after doc_clear(), and a resize
 * is the only thing that changes the width, so a streaming chat does not
 * re-wrap per frame. */
static const vis_line *doc_wrap(tui_doc *d, int w, int *out_n) {
    if (w < 1) w = 1;
    if (!d->wrap_stale && d->wrap && d->wrap_w == w && d->wrap_len == d->len) {
        *out_n = d->wrap_n;
        return d->wrap;
    }
    int cap = d->wrap_cap > 0 ? d->wrap_cap : 64;
    if (cap < 64) cap = 64;
    vis_line *v = realloc(d->wrap, (size_t)cap * sizeof(*v));
    if (!v) { *out_n = 0; return NULL; }
    d->wrap = v;
    d->wrap_cap = cap;
    int n = 0;
    size_t i = 0, start = 0;
    int col = 0;
    size_t brk = 0;       /* byte after the last space on this visual line */
    int brk_col = 0;      /* its column, so a wrapped tail keeps its width  */
    while (i < d->len) {
        unsigned char c = (unsigned char)d->s[i];
        if (c != '\n' && start == i && d->st && (d->st[i] & ST_NOWRAP)) {
            /* Column-critical row: one visual line, however wide it is. */
            while (i < d->len && d->s[i] != '\n') i++;
            if (n == d->wrap_cap) {
                d->wrap_cap *= 2;
                v = realloc(d->wrap, (size_t)d->wrap_cap * sizeof(*v));
                if (!v) { *out_n = 0; return NULL; }
                d->wrap = v;
            }
            v[n].off = start; v[n].len = i - start; n++;
            if (i < d->len) i++;
            start = i; col = 0; brk = 0;
            continue;
        }
        if (c == '\n') {
            if (n == d->wrap_cap) {
                d->wrap_cap *= 2;
                v = realloc(d->wrap, (size_t)d->wrap_cap * sizeof(*v));
                if (!v) { *out_n = 0; return NULL; }
                d->wrap = v;
            }
            v[n].off = start; v[n].len = i - start; n++;
            i++; start = i; col = 0; brk = 0;
            continue;
        }
        if (c == ' ') {
            brk = i + 1; brk_col = col + 1;
            col++; i++;
            continue;
        }
        if (c == '\t') {
            int adv = 4 - (col % 4);
            if (col + adv > w) {
                if (n == d->wrap_cap) {
                    d->wrap_cap *= 2;
                    v = realloc(d->wrap, (size_t)d->wrap_cap * sizeof(*v));
                    if (!v) { *out_n = 0; return NULL; }
                    d->wrap = v;
                }
                v[n].off = start; v[n].len = i - start; n++;
                start = i; col = 0; brk = 0;
                continue;
            }
            col += adv; i++;
            continue;
        }
        size_t used = 1;
        int cw = cp_width(d->s + i, d->len - i, &used);
        if (col + cw > w && col > 0) {
            size_t end = i;
            int tail = 0;
            /* Break at the last space when it is not so early that the line
             * would look ragged; the tail keeps its counted width so a word
             * longer than the pane still splits at the edge. */
            if (brk > start && brk_col * 2 >= w) {
                end = brk - 1;            /* the space is dropped */
                tail = col - brk_col;
            }
            if (n == d->wrap_cap) {
                d->wrap_cap *= 2;
                v = realloc(d->wrap, (size_t)d->wrap_cap * sizeof(*v));
                if (!v) { *out_n = 0; return NULL; }
                d->wrap = v;
            }
            v[n].off = start; v[n].len = end - start; n++;
            start = tail ? brk : i; col = tail; brk = 0;
            continue;
        }
        if (cw > w) cw = w;
        col += cw;
        i += used;
    }
    if (start < d->len || n == 0) {
        if (n == d->wrap_cap) {
            d->wrap_cap++;
            v = realloc(d->wrap, (size_t)d->wrap_cap * sizeof(*v));
            if (!v) { *out_n = 0; return NULL; }
            d->wrap = v;
        }
        v[n].off = start; v[n].len = d->len - start; n++;
    }
    d->wrap_n = n;
    d->wrap_w = w;
    d->wrap_len = d->len;
    d->wrap_stale = 0;
    *out_n = n;
    return d->wrap;
}

/* ---------------------------------------------------------------- blocks -- */

/* How many of n blocks fit beside each other in w columns while every column
 * keeps at least min_w. min_w is the width a block needs to be worth reading
 * (a table header, a bar, a stat line), so a narrow pane stacks the blocks and
 * a wide one puts them next to each other. */
static int block_cols(int w, int n, int min_w) {
    int k = 1;
    for (int i = 2; i <= n; i++)
        if ((w - TUI_BLOCK_GAP * (i - 1)) / i >= min_w) k = i;
    return k;
}

/* Width of block i of n. Blocks past the last full row start a new band, and a
 * short last row stretches: a lone block gets the whole pane instead of sitting
 * in a half-width column with empty space to its right. */
static int block_width(int w, int n, int min_w, int i) {
    const int k = block_cols(w, n, min_w);
    const int row = i / k;
    const int m = n - row * k < k ? n - row * k : k;
    const int c = i % k;
    const int base = (w - TUI_BLOCK_GAP * (m - 1)) / m;
    return c == m - 1 ? w - (base + TUI_BLOCK_GAP) * (m - 1) : base;
}

/* Take the next block of a band. `i` is the block's index in the band and n the
 * number of blocks in it, exactly as doc_blocks() will lay them out, so the
 * width stored here is the width the content is really drawn in. */
static tui_block *block_alloc(ds4_tui *t, int n, int min_w, int i) {
    if (t->blk_n >= TUI_BLOCKS) t->blk_n = TUI_BLOCKS - 1;
    tui_block *b = &t->blk[t->blk_n++];
    const int w = t->prof_cols > 0 ? t->prof_cols : 1;
    doc_clear(&b->doc);
    b->w = block_width(w, n, min_w, i);
    if (b->w < 1) b->w = 1;
    return b;
}

/* Copy one visual line of a block into a merged row, clipped and padded to the
 * column: the next block must start at the exact column the pane expects, and a
 * glyph that does not fit is left out rather than pushed into the gap. */
static void doc_put_cell(tui_doc *out, const tui_doc *src, const vis_line *l, int w) {
    size_t i = l->off, end = l->off + l->len;
    int col = 0;
    while (i < end) {
        size_t used = 1;
        int cw = cp_width(src->s + i, end - i, &used);
        if (cw < 1) cw = 1;
        if (col + cw > w) break;
        /* Selection and nowrap bits are per block; the merged row sets them. */
        doc_putn(out, src->s + i, used, (unsigned char)(src->st[i] & 0x3f));
        col += cw;
        i += used;
    }
    for (; col < w; col++) doc_putn(out, " ", 1, ST_NORMAL);
}

/* A row of a table block: prefix columns, filler, then the share column pinned
 * to the right edge of the block so a wide pane puts the number where a reader
 * looks for it instead of leaving the right half of the table empty. */
static void doc_share(tui_doc *d, unsigned char style, int w,
                      const char *head, const char *fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    int rest = w - (int)strlen(buf) - (int)strlen(head);
    if (rest < 0) rest = 0;
    doc_line(d, style, "%s%*s%s", buf, rest, "", head);
}

/* Lay the blocks of the last band out and append them to out. Each merged row
 * is exactly the pane width and is marked nowrap: it is a composed row, so the
 * pane must not re-wrap half of it into the next column. */
static void doc_blocks(ds4_tui *t, tui_doc *out, int n, int min_w) {
    const int w = t->prof_cols > 0 ? t->prof_cols : 1;
    if (n > t->blk_n) n = t->blk_n;
    if (n <= 0) { t->blk_n = 0; return; }
    const int k = block_cols(w, n, min_w);
    for (int row = 0; row * k < n; row++) {
        const int base = row * k;
        const int m = n - base < k ? n - base : k;
        int cw[TUI_BLOCKS], vn[TUI_BLOCKS];
        const vis_line *vl[TUI_BLOCKS];
        int h = 0;
        for (int c = 0; c < m; c++) {
            cw[c] = block_width(w, n, min_w, base + c);
            if (cw[c] < 1) cw[c] = 1;
            vl[c] = doc_wrap(&t->blk[base + c].doc, cw[c], &vn[c]);
            if (vn[c] > h) h = vn[c];
        }
        for (int r = 0; r < h; r++) {
            const size_t start = out->len;
            for (int c = 0; c < m; c++) {
                if (c)
                    for (int g = 0; g < TUI_BLOCK_GAP; g++)
                        doc_putn(out, " ", 1, ST_NORMAL);
                if (r < vn[c])
                    doc_put_cell(out, &t->blk[base + c].doc, &vl[c][r], cw[c]);
                else
                    for (int p = 0; p < cw[c]; p++) doc_putn(out, " ", 1, ST_NORMAL);
            }
            while (out->len > start && out->s[out->len - 1] == ' ') out->len--;
            out->s[out->len] = '\0';
            for (size_t i = start; i < out->len; i++) out->st[i] |= ST_NOWRAP;
            doc_nl(out);
        }
    }
    t->blk_n = 0;
}

/* ------------------------------------------------------------------ term -- */

static void term_size(ds4_tui *t) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 &&
        ws.ws_row > 0 && ws.ws_col > 0) {
        t->rows = ws.ws_row;
        t->cols = ws.ws_col;
    } else {
        t->rows = 24;
        t->cols = 80;
    }
}

static int term_init(ds4_tui *t) {
    if (tcgetattr(STDIN_FILENO, &t->orig) != 0) return 0;
    struct termios raw = t->orig;
    raw.c_lflag &= (tcflag_t)~(ICANON | ECHO | IEXTEN);
    raw.c_lflag |= ISIG;          /* Ctrl-C still reaches the CLI handler */
    raw.c_iflag &= (tcflag_t)~(IXON | ICRNL);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return 0;
    t->term_saved = 1;
    t->orig_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, t->orig_flags | O_NONBLOCK);
    /* The first frame clears; clearing twice at startup makes slow terminals
     * show a blank flash right before the UI appears. */
    fputs("\x1b[?1049h\x1b[?7l\x1b[?25l\x1b[?2004h\x1b[0m", stdout);
    fflush(stdout);
    return 1;
}

static void term_done(ds4_tui *t) {
    if (t->pipe_w >= 0) { close(t->pipe_w); t->pipe_w = -1; }
    if (t->saved_stderr >= 0) {
        dup2(t->saved_stderr, STDERR_FILENO);
        close(t->saved_stderr);
        t->saved_stderr = -1;
    }
    if (t->term_saved) {
        fcntl(STDIN_FILENO, F_SETFL, t->orig_flags);
        tcsetattr(STDIN_FILENO, TCSAFLUSH, &t->orig);
        t->term_saved = 0;
    }
    fputs("\x1b[0m\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[?1049l", stdout);
    fflush(stdout);
}

/* ---------------------------------------------------------------- output -- */

/* Small string builder, used for bars/sparklines and the final row image. */
typedef struct {
    char *s;
    size_t len, cap;
} sbuf;

static void sb_reserve(sbuf *b, size_t n) {
    if (b->len + n + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 8192;
    while (cap < b->len + n + 1) cap *= 2;
    char *s = realloc(b->s, cap);
    if (!s) return;
    b->s = s; b->cap = cap;
}

static void sb_add(sbuf *b, const char *s, size_t n) {
    sb_reserve(b, n);
    if (b->len + n + 1 > b->cap) return;
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = '\0';
}

static void sb_puts(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }
static void sb_printf(sbuf *b, const char *fmt, ...) {
    char tmp[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) sb_add(b, tmp, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1);
}

static void utf8_encode(uint32_t cp, char out[5]) {
    if (cp < 0x80) { out[0] = (char)cp; out[1] = 0; }
    else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = 0;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        out[3] = 0;
    } else {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        out[4] = 0;
    }
}

static void screen_drop_prev(screen *s) {
    free(s->prev);
    s->prev = NULL;
    s->prev_rows = s->prev_cols = 0;
}

static void screen_resize(screen *s, int rows, int cols) {
    if (rows == s->rows && cols == s->cols && s->cells) return;
    free(s->cells);
    screen_drop_prev(s);
    s->rows = rows;
    s->cols = cols;
    s->cells = calloc((size_t)rows * (size_t)cols, sizeof(*s->cells));
    s->prev = calloc((size_t)rows * (size_t)cols, sizeof(*s->prev));
    if (s->prev)
        memset(s->prev, 0xFF, (size_t)rows * (size_t)cols * sizeof(*s->prev));
    s->prev_rows = rows;
    s->prev_cols = cols;
    s->force_clear = 1;
}

static void screen_clear(screen *s) {
    if (!s->cells) return;
    for (int i = 0; i < s->rows * s->cols; i++) {
        s->cells[i].cp = ' ';
        s->cells[i].style = ST_NORMAL;
        s->cells[i].cont = 0;
    }
}


static void screen_put(screen *s, int row, int col, uint32_t cp,
                       uint8_t style, int width) {
    if (row < 0 || row >= s->rows || col < 0 || col >= s->cols) return;
    if (width < 1) width = 1;
    if (col + width > s->cols) return;
    screen_cell *c = &s->cells[row * s->cols + col];
    c->cp = cp;
    c->style = style;
    c->cont = 0;
    for (int i = 1; i < width; i++) {
        screen_cell *n = &s->cells[row * s->cols + col + i];
        n->cp = 0;
        n->style = style;
        n->cont = 1;
    }
}

/* Decode UTF-8 and place it. Tabs expand to 4 columns. */
static void screen_puts(screen *s, int row, int col, uint8_t style,
                        const char *text, size_t len) {
    size_t i = 0;
    while (i < len && col < s->cols) {
        unsigned char c = (unsigned char)text[i];
        if (c == '\t') {
            int adv = 4 - (col % 4);
            for (int k = 0; k < adv && col < s->cols; k++, col++)
                screen_put(s, row, col, ' ', style, 1);
            i++;
            continue;
        }
        if (c < 0x20) { i++; continue; }
        uint32_t wc = 0;
        size_t used = utf8_decode(text + i, len - i, &wc);
        if (used == 0) { i++; continue; }
        int cw = cp_wcwidth(wc);
        if (cw < 1) cw = 1;
        screen_put(s, row, col, wc, style, cw);
        col += cw;
        i += used;
    }
}

static void screen_printf(screen *s, int row, int col, uint8_t style,
                          const char *fmt, ...) {
    char tmp[2048];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n >= sizeof(tmp)) n = (int)sizeof(tmp) - 1;
    screen_puts(s, row, col, style, tmp, (size_t)n);
}

/* Write one whole frame. A frame must reach the terminal in full: the cell
 * diff afterwards trusts prev, so a half written frame would strand every row
 * behind the break until something happened to change it again (that is what
 * made panes look half painted until they were focused). EINTR is retried
 * outright; a non-blocking or backed up terminal gets a short wait instead of
 * a dropped frame. */
static int screen_write_all(const char *data, size_t len) {
    size_t off = 0;
    int waits = 0;
    while (off < len) {
        ssize_t n = write(STDOUT_FILENO, data + off, len - off);
        if (n > 0) { off += (size_t)n; continue; }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && waits < 50) {
            struct pollfd p = { STDOUT_FILENO, POLLOUT, 0 };
            waits++;
            (void)poll(&p, 1, 10);
            continue;
        }
        return 0;
    }
    return 1;
}

/* Paint the cells that differ from what the terminal already shows. Rows are
 * diffed cell by cell and each row is written from its first to its last
 * changed column, so a streaming token costs a few bytes at the end of one
 * line instead of a full-width row rewrite. That is what keeps a software
 * rendered terminal responsive. */
static void screen_flush(screen *s, int cur_row, int cur_col, int show_cursor) {
    if (!s->cells || s->rows <= 0 || s->cols <= 0) return;
    sbuf out;
    memset(&out, 0, sizeof(out));
    if (s->sync) sb_puts(&out, "\x1b[?2026h");   /* begin synchronized update */
    const size_t cells = (size_t)s->rows * (size_t)s->cols;
    /* A resize leaves reflowed rows no diff can reconcile, so the frame that
     * follows one homes and clears instead of trusting prev. */
    int full = s->force_clear || !s->prev ||
               s->prev_rows != s->rows || s->prev_cols != s->cols;
    if (full) {
        if (!s->prev || s->prev_rows != s->rows || s->prev_cols != s->cols) {
            screen_drop_prev(s);
            s->prev = calloc(cells, sizeof(*s->prev));
            s->prev_rows = s->rows;
            s->prev_cols = s->cols;
        }
        if (!s->prev) { free(out.s); return; }
        sb_puts(&out, "\x1b[0m\x1b[2J\x1b[H");
    }
    for (int r = 0; r < s->rows; r++) {
        const screen_cell *cur = s->cells + (size_t)r * s->cols;
        const screen_cell *old = s->prev + (size_t)r * s->cols;
        int first = -1, last = -1;
        for (int c = 0; c < s->cols; c++) {
            if (full || cur[c].cp != old[c].cp || cur[c].style != old[c].style ||
                cur[c].cont != old[c].cont) {
                if (first < 0) first = c;
                last = c;
            }
        }
        if (first < 0) continue;
        while (first > 0 && cur[first].cont) first--;
        sb_printf(&out, "\x1b[%d;%dH", r + 1, first + 1);
        int prevkey = -1;
        for (int c = first; c <= last; c++) {
            const screen_cell *cell = &cur[c];
            if (cell->cont) continue;
            int base = cell->style & CS_MASK;
            if (base >= (int)(sizeof(k_sgr) / sizeof(k_sgr[0]))) base = 0;
            int bold = (cell->style & CS_BOLD) != 0;
            int rev = (cell->style & CS_REV) != 0;
            int key = base | (bold ? 0x100 : 0) | (rev ? 0x200 : 0);
            if (key != prevkey) {
                sb_puts(&out, "\x1b[0m");
                if (bold) sb_puts(&out, "\x1b[1m");
                if (rev) sb_puts(&out, "\x1b[7m");
                if (base) sb_puts(&out, k_sgr[base]);
                prevkey = key;
            }
            char enc[5];
            utf8_encode(cell->cp ? cell->cp : ' ', enc);
            sb_puts(&out, enc);
        }
    }
    if (show_cursor && cur_row > 0 && cur_col > 0)
        sb_printf(&out, "\x1b[%d;%dH\x1b[?25h", cur_row, cur_col);
    else
        sb_puts(&out, "\x1b[?25l");
    if (s->sync) sb_puts(&out, "\x1b[?2026l");
    /* Commit prev only for a frame the terminal actually took: a dropped one
     * keeps its cells marked dirty, so the next flush replays them whole. */
    if (screen_write_all(out.s, out.len)) {
        memcpy(s->prev, s->cells, cells * sizeof(*s->prev));
        s->force_clear = 0;
    }
    free(out.s);
}

/* -------------------------------------------------------------- drawing -- */

/* Visual line that renders the given byte offset (the last line starting at or
 * before it). Used to point the cursor at a row the builder knows by offset. */
static int doc_visual_line(tui_doc *d, int w, size_t off) {
    int n = 0;
    const vis_line *lines = doc_wrap(d, w, &n);
    int best = -1;
    for (int i = 0; i < n; i++) {
        if (lines[i].off > off) break;
        best = i;
    }
    return best;
}

/* Display width of one visual line, tabs expanded like the renderer does. */
static int vis_line_width(const tui_doc *d, const vis_line *l) {
    const size_t end = l->off + l->len;
    int col = 0;
    size_t i = l->off;
    while (i < end) {
        if (d->s[i] == '\t') { col += 4 - (col % 4); i++; continue; }
        size_t used = 1;
        int cw = cp_width(d->s + i, end - i, &used);
        if (cw < 1) cw = 1;
        col += cw;
        i += used;
    }
    return col;
}

/* One pane's scroll position plus its row cursor. The cursor line is moved by
 * the arrow keys and the view then follows it once; scrolling keys move the
 * view alone and drag the cursor to the nearest visible row, so the two never
 * fight (a cursor pinned to the pane edge used to block scrolling entirely).
 * When the cursor row is wider than the pane it slides sideways by itself:
 * that is what makes a clipped table row readable without wrapping it
 * (wrapping loses the column alignment). */
typedef struct {
    int *top;
    int *follow;
    int *cur;         /* visual line index, -1 for none                   */
    int *hoff;        /* columns shifted inside the cursor row            */
    double *hoff_t;   /* when hoff last advanced, throttled by the caller  */
    int *slide;       /* set when the cursor row needs sliding             */
    double now;
    int reveal;       /* this frame came from a cursor key                 */
} pane_view;

#define HOFF_STEP 0.07        /* seconds per column while sliding         */

static void draw_doc(screen *s, tui_doc *d, int x, int y, int w, int h,
                     pane_view *pv) {
    if (w <= 0 || h <= 0) return;
    int n = 0;
    const vis_line *lines = doc_wrap(d, w, &n);
    const int max_first = n > h ? n - h : 0;
    int first = (pv->follow && *pv->follow) ? max_first : *pv->top;
    if (first < 0) first = 0;
    if (first > max_first) first = max_first;

    /* A cursor key scrolls the view to the cursor; any other scroll (PgUp,
     * PgDn, wheel) owns the viewport and the cursor rides along on the nearest
     * visible row. Without that split a cursor resting on the top or bottom
     * row kept snapping the pane back and scrolling stalled at the edges. */
    int cur = pv->cur ? *pv->cur : -1;
    if (n > 0 && cur >= n) cur = n - 1;
    if (cur < 0) cur = -1;
    if (cur >= 0 && pv->reveal) {
        if (cur < first) first = cur;
        if (cur >= first + h) first = cur - h + 1;
        if (first > max_first) first = max_first;
        if (first < 0) first = 0;
    } else if (cur >= 0) {
        if (cur < first) cur = first;
        else if (cur >= first + h) cur = first + h - 1;
        if (cur > n - 1) cur = n - 1;
    }
    if (pv->cur) *pv->cur = cur;
    if (pv->follow) *pv->follow = (first >= max_first);
    *pv->top = first;

    /* Slide only the cursor row, and only when it does not fit. */
    const int cur_seen = cur >= first && cur < first + h;
    int hoff = 0;
    int hmax = 0;
    if (cur_seen && cur < n && pv->hoff) {
        const int width = vis_line_width(d, &lines[cur]);
        hmax = width > w ? width - w : 0;
        hoff = *pv->hoff;
        if (hoff > hmax) hoff = 0;
        if (hmax > 0 && pv->hoff_t && pv->now - *pv->hoff_t >= HOFF_STEP) {
            hoff = hoff >= hmax ? 0 : hoff + 1;
            *pv->hoff_t = pv->now;
        }
        *pv->hoff = hoff;
    } else if (pv->hoff) {
        *pv->hoff = 0;
    }
    if (pv->slide) *pv->slide = hmax > 0;

    for (int row = 0; row < h; row++) {
        const int li = first + row;
        if (li < 0 || li >= n) break;
        const int is_cur = cur_seen && (li == cur);
        const int skip = is_cur ? hoff : 0;
        size_t i = lines[li].off, end = lines[li].off + lines[li].len;
        int col = 0, drawn = 0;
        while (i < end) {
            unsigned char st = d->st ? d->st[i] : 0;
            int sel = (st & 0x80) != 0 || is_cur;
            int base = st & 0x3f;
            if (base >= (int)(sizeof(k_sgr) / sizeof(k_sgr[0]))) base = 0;
            uint8_t style = (uint8_t)(base | (sel ? CS_REV : 0));
            if ((unsigned char)d->s[i] == '\t') {
                int adv = 4 - (col % 4);
                for (int k = 0; k < adv; k++, col++) {
                    if (col < skip) continue;
                    if (col - skip >= w) break;
                    screen_put(s, y + row, x + col - skip, ' ', style, 1);
                    drawn++;
                }
                i++;
                continue;
            }
            uint32_t wc = 0;
            size_t used = utf8_decode(d->s + i, end - i, &wc);
            if (used == 0) { i++; continue; }
            int cw = cp_wcwidth(wc);
            if (cw < 1) cw = 1;
            /* A shifted row still emits every glyph; the ones left of the
             * window are dropped instead of being clipped mid-glyph. */
            if (col < skip) { col += cw; i += used; continue; }
            if (col - skip + cw > w) break;
            screen_put(s, y + row, x + col - skip, wc, style, cw);
            col += cw;
            drawn += cw;
            i += used;
        }
        /* Reverse video spanning the whole row reads as a cursor, not as a
         * highlighted word that happens to be under it. */
        if (is_cur)
            for (; drawn < w; drawn++)
                screen_put(s, y + row, x + drawn, ' ', (uint8_t)(ST_NORMAL | CS_REV), 1);
    }
}

static uint8_t box_style(int focused) {
    return (uint8_t)(focused ? (ST_CYAN | CS_BOLD) : ST_GRAY);
}

static void draw_box_top(screen *s, int x, int y, int w, const char *title,
                         int focused) {
    uint8_t st = box_style(focused);
    if (w < 2) return;
    screen_put(s, y, x, 0x250C, st, 1);                 /* ┌ */
    for (int i = 1; i < w - 1; i++)
        screen_put(s, y, x + i, 0x2500, st, 1);         /* ─ */
    screen_put(s, y, x + w - 1, 0x2510, st, 1);         /* ┐ */
    if (title && title[0])
        screen_puts(s, y, x + 2, ST_CYAN | CS_BOLD, title, strlen(title));
}

static void draw_box_side(screen *s, int x, int y, int h) {
    for (int row = 0; row < h; row++)
        screen_put(s, y + row, x, 0x2502, ST_GRAY, 1);  /* │ */
}

static void draw_box_bottom(screen *s, int x, int y, int w, int focused) {
    uint8_t st = box_style(focused);
    if (w < 2) return;
    screen_put(s, y, x, 0x2514, st, 1);                 /* └ */
    for (int i = 1; i < w - 1; i++)
        screen_put(s, y, x + i, 0x2500, st, 1);         /* ─ */
    screen_put(s, y, x + w - 1, 0x2518, st, 1);         /* ┘ */
}

static void screen_fit(screen *s, int row, int col, uint8_t style,
                       const char *text, int w) {
    if (!text || w <= 0) return;
    size_t i = 0, n = strlen(text);
    int used_cols = 0;
    while (i < n) {
        size_t used = 1;
        int cw = cp_width(text + i, n - i, &used);
        if (used_cols + cw > w) {
            if (used_cols + 1 <= w) screen_put(s, row, col + used_cols, '~', style, 1);
            return;
        }
        screen_puts(s, row, col + used_cols, style, text + i, used);
        used_cols += cw;
        i += used;
    }
}

/* ------------------------------------------------------------- profiler -- */

static const char *view_name(prof_view v) {
    switch (v) {
    case PV_TOKENS: return "token detail";
    case PV_DEVICES: return "device usage";
    case PV_METRICS: return "expert locality";
    default: return "overview";
    }
}

static const char *profile_name(int level) {
    return ds4_profiler_profile_name((ds4_prof_profile_level)level);
}

static const char *kind_short(uint8_t k) {
    switch (k) {
    case DS4_PREC_PREFILL_CHUNK: return "prefill";
    case DS4_PREC_PREFILL_TOKEN: return "prefill-t";
    default: return "decode";
    }
}

static char kind_char(uint8_t k) {
    switch (k) {
    case DS4_PREC_PREFILL_CHUNK: return 'P';
    case DS4_PREC_PREFILL_TOKEN: return 'p';
    default: return 'D';
    }
}

/* Stage categories in the order the cost table prints them, with the section
 * title it uses. Every stage belongs to exactly one entry (anything the engine
 * registers under a name not listed here falls in the last bucket), which is
 * what makes the rows of a column add up to its total row. The gpu, transfer
 * and wait steps are listed too: they are stages like any other, and leaving
 * them out was what made the printed rows cover half the printed total. */
static const struct { const char *key, *title; } k_cost_cats[] = {
    {"attention", "attention"},
    {"routed", "routed"},
    {"shared", "shared"},
    {"router", "router"},
    {"indexer", "indexer"},
    {"norm and mixing", "norm and mixing"},
    {"output", "output"},
    {"sampling", "sampling"},
    {"device", "gpu steps (overlap the rows above)"},
    {"transfer", "transfers"},
    {"wait", "stalls and waits"},
    {"host", "host steps"},
    {"", "other"},
};
#define COST_CATS ((int)(sizeof(k_cost_cats) / sizeof(k_cost_cats[0])))

static int cost_cat(const char *category) {
    for (int i = 0; i + 1 < COST_CATS; i++)
        if (!strcmp(category, k_cost_cats[i].key)) return i;
    return COST_CATS - 1;
}

/* One row of the cost table: a stage with the time it took in the window being
 * described, already reduced to the window (a token, a chunk, or every counted
 * token). Rows are ordered by category index, which is what lets one renderer
 * print the section titles. */
typedef struct {
    int         cat;
    const char *label;
    double      total_ms, encode_ms, wait_ms;
    double      calls;
    uint64_t    bytes;
} cost_row;

/* The cost table, shared by the overview's aggregate and by a single record on
 * the detail page: same columns, same categories, same share column pinned to
 * the right edge, same total row, so a token reads like the average it is being
 * compared with. `units` is how many tokens the rows cover; every number is
 * printed per unit, which is why the share column and the total agree. */
static void cost_table(tui_block *b, const char *legend, const cost_row *rows,
                       int n_rows, double sum_ms, double units) {
    tui_doc *bd = &b->doc;
    const int wide = b->w >= 88;
    const int mid = b->w >= 74;
    /* A narrow column keeps the three numbers and drops the rest; the label
     * takes whatever is left so a row never wraps into the next one. */
    const int lw = b->w - 26 >= 18 ? 18 : (b->w - 26 >= 10 ? b->w - 26 : 10);
    doc_line(bd, ST_CYAN, " %s  (%.3f ms each, n=%.0f)", legend,
             units > 0 ? sum_ms / units : 0, units);
    if (wide)
        doc_share(bd, ST_GRAY | ST_NOWRAP, b->w, "   share",
                  "  stage                          total   launch"
                  "     wait  calls/tok   bytes/tok");
    else if (mid)
        doc_share(bd, ST_GRAY | ST_NOWRAP, b->w, "   share",
                  "  stage                          total   launch"
                  "     wait  calls/tok");
    else
        doc_line(bd, ST_GRAY, "  %-*.*s %5.5s %5.5s %5.5s",
                 lw, lw, "stage", "total", "laun", "wait");
    int shown = 0, last_cat = -1;
    for (int i = 0; i < n_rows; i++) {
        const cost_row *r = &rows[i];
        if (r->total_ms <= 0) continue;
        if (r->cat != last_cat) {
            last_cat = r->cat;
            doc_line(bd, ST_CYAN, "  %s", k_cost_cats[r->cat].title);
        }
        const double total = units > 0 ? r->total_ms / units : 0;
        const double enc = units > 0 ? r->encode_ms / units : 0;
        const double wait = units > 0 ? r->wait_ms / units : 0;
        const double calls = units > 0 ? r->calls / units : 0;
        char shr[24];
        snprintf(shr, sizeof(shr), "  %5.1f%%",
                 sum_ms > 0 ? 100.0 * r->total_ms / sum_ms : 0);
        if (wide) {
            char bs[24];
            ds4_profiler_format_bytes(bs, sizeof(bs),
                units >= 1 ? (uint64_t)((double)r->bytes / units) : 0);
            doc_share(bd, ST_NORMAL | ST_NOWRAP, b->w, shr,
                      "  %-28.28s %7.3f  %7.3f  %7.3f  %8.2f  %10s",
                      r->label, total, enc, wait, calls, bs);
        } else if (mid) {
            doc_share(bd, ST_NORMAL | ST_NOWRAP, b->w, shr,
                      "  %-28.28s %7.3f  %7.3f  %7.3f  %8.2f",
                      r->label, total, enc, wait, calls);
        } else {
            doc_share(bd, ST_NORMAL | ST_NOWRAP, b->w, shr,
                      "  %-*.*s %5.2f %5.2f %5.2f",
                      lw, lw, r->label, total, enc, wait);
        }
        shown++;
    }
    {
        const double tot = units > 0 ? sum_ms / units : 0;
        if (wide || mid)
            doc_share(bd, ST_NORMAL | ST_NOWRAP, b->w, "  100.0%",
                      "  %-28.28s %7.3f", "total", tot);
        else
            doc_share(bd, ST_NORMAL | ST_NOWRAP, b->w, "  100.0%",
                      "  %-*.*s %5.2f", lw, lw, "total", tot);
    }
    if (!shown)
        doc_line(bd, ST_YELLOW, "  no stage rows captured");
}

/* 8-level sparkline. Zero values render as a baseline dot. */
static void spark(sbuf *b, const double *v, int n, double max, const char *color) {
    static const char *blocks[] = {" ", ".", ":", "-", "=", "+", "*", "#"};
    (void)color;
    if (max <= 0) max = 1;
    for (int i = 0; i < n; i++) {
        double x = v[i];
        if (x < 0) x = 0;
        int lv = (int)(x / max * 7.0 + 0.5);
        if (lv < 0) lv = 0;
        if (lv > 7) lv = 7;
        sb_puts(b, blocks[lv]);
    }
}

static void hist_push(ds4_tui *t, const ds4_prof_view *v) {
    const int i = t->h_head % TUI_HIST;
    const double tps = ds4_prof_avg(&v->timing.tokens_per_s);
    t->h_tps[i] = tps;
    t->h_ms[i] = ds4_prof_avg(&v->timing.per_token_ms);
    double ssd = 0;
    const double now = tui_now();
    const double dt = now - t->last_sample;
    if (t->last_sample > 0 && dt > 1e-6 &&
        v->ssd_read_bytes >= t->last_ssd) {
        ssd = (double)(v->ssd_read_bytes - t->last_ssd) / dt;
    }
    t->h_ssd[i] = ssd;
    t->h_ram[i] = (double)v->host_ram_used;
    t->last_ssd = v->ssd_read_bytes;
    t->last_sample = now;
    for (int d = 0; d < DS4_PROF_REC_MAX_DEV; d++) {
        t->h_util[d][i] = d < v->dev_n ? (uint8_t)v->dev[d].util_pct : 0;
    }
    t->dev_n = v->dev_n;
    t->h_head = (t->h_head + 1) % TUI_HIST;
    if (t->h_n < TUI_HIST) t->h_n++;
}

static void hist_series(const ds4_tui *t, const double *src, double *out, int maxn) {
    int n = t->h_n < maxn ? t->h_n : maxn;
    const int start = (t->h_head - n + TUI_HIST) % TUI_HIST;
    for (int i = 0; i < n; i++) out[i] = src[(start + i) % TUI_HIST];
}

static double series_max(const double *v, int n) {
    double m = 0;
    for (int i = 0; i < n; i++) if (v[i] > m) m = v[i];
    return m > 0 ? m : 1;
}

static void hist_series_u8(const ds4_tui *t, const uint8_t *src, double *out, int maxn) {
    int n = t->h_n < maxn ? t->h_n : maxn;
    const int start = (t->h_head - n + TUI_HIST) % TUI_HIST;
    for (int i = 0; i < n; i++) out[i] = src[(start + i) % TUI_HIST];
}

/* A live strip: label, as much history as the column can hold, current value
 * right aligned. Every part is sized from the block width, so the row is
 * exactly as wide as the column: a long value like "2.243 GiB/s" takes room
 * from the history instead of moving itself to the next line and shifting
 * every row below it. */
static void spark_line(tui_block *b, const char *label, const double *v, int n,
                       double max, const char *value, const char *color) {
    int vw = (int)strlen(value);
    if (vw < 10) vw = 10;
    int sp = b->w - 16 - vw;
    if (sp < 4) sp = 4;
    if (sp > n) sp = n;
    const int skip = n - sp;
    sbuf s;
    memset(&s, 0, sizeof(s));
    spark(&s, v + skip, sp, max, color);
    doc_printf(&b->doc, ST_GRAY | ST_NOWRAP, "  %-12.12s ", label);
    doc_puts(&b->doc, s.s ? s.s : "", ST_GRAY | ST_NOWRAP);
    doc_printf(&b->doc, ST_GRAY | ST_NOWRAP, " %10s", value);
    free(s.s);
}

/* Which record kinds the records view shows. A decode token and a prefill
 * chunk are different measurements, so the list is filtered by kind instead of
 * interleaving them; decode is the default because that is the latency a
 * reader is usually chasing. */
static int rec_kind_match(const ds4_tui *t, int kind) {
    switch (t->kind_filter) {
    case 0: return kind == DS4_PREC_DECODE_TOKEN;
    case 1: return kind == DS4_PREC_PREFILL_CHUNK || kind == DS4_PREC_PREFILL_TOKEN;
    default: return 1;
    }
}

static const char *kind_filter_name(const ds4_tui *t) {
    switch (t->kind_filter) {
    case 0: return "decode";
    case 1: return "prefill";
    default: return "all";
    }
}

/* The list is a snapshot. While generation is running it deliberately does
 * not slide under the reader; new records are counted and appear when the
 * user presses u, or automatically when generation stops. */
static void list_refresh(ds4_tui *t, int force) {
    if (!t->view) return;
    const int n = t->view->n_records;
    if (n <= 0) { t->list_n = 0; t->list_valid = 1; t->new_count = 0; return; }
    const uint64_t newest = t->view->records[n - 1].seq;
    if (!force && t->busy && t->list_frozen && t->list_n > 0) {
        int fresh = 0;
        for (int i = n - 1; i >= 0 && t->view->records[i].seq > t->list_newest_seq; i--)
            if (rec_kind_match(t, (int)t->view->records[i].kind)) fresh++;
        t->new_count = fresh;
        return;
    }
    int kept = 0;
    for (int i = 0; i < n && kept < DS4_PROF_REC_RING; i++) {
        if (!rec_kind_match(t, (int)t->view->records[i].kind)) continue;
        t->list[kept++] = t->view->records[i];
    }
    t->list_n = kept;
    t->list_newest_seq = newest;
    t->new_count = 0;
    t->list_valid = 1;
    if (!t->busy) t->list_frozen = 0;
    if (t->sel >= t->list_n) t->sel = t->list_n - 1;
    if (t->sel < 0) t->sel = 0;
    if (t->have_sel) {
        int found = 0;
        for (int i = 0; i < t->list_n; i++)
            if (t->list[i].seq == t->sel_seq) { found = 1; t->sel = i; break; }
        if (!found) t->have_sel = 0;
    }
    if (!t->have_sel && t->list_n > 0) {
        t->sel = t->list_n - 1;
        t->sel_seq = t->list[t->sel].seq;
        t->have_sel = 1;
    }
    /* Live-follow: while the user is not walking history, the detail stays on
     * the newest filtered record as new ones stream in. */
    if (t->token_follow && t->list_n > 0) {
        int ni = 0;
        for (int i = 1; i < t->list_n; i++)
            if (t->list[i].seq > t->list[ni].seq) ni = i;
        t->sel = ni;
        t->sel_seq = t->list[ni].seq;
        t->have_sel = 1;
    }
}

static const ds4_prof_record_meta *sel_meta(ds4_tui *t) {
    if (t->list_n <= 0) return NULL;
    if (t->have_sel) {
        for (int i = 0; i < t->list_n; i++)
            if (t->list[i].seq == t->sel_seq) { t->sel = i; return &t->list[i]; }
    }
    if (t->sel < 0) t->sel = 0;
    if (t->sel >= t->list_n) t->sel = t->list_n - 1;
    t->sel_seq = t->list[t->sel].seq;
    t->have_sel = 1;
    return &t->list[t->sel];
}


static void detail_open(ds4_tui *t, uint64_t seq) {
    t->detail_ready = 0;
    if (!ds4_profiler_record_get(seq, &t->detail)) return;
    if (t->detail.event_n) {
        if ((int)t->detail.event_n > t->detail_event_cap) {
            ds4_prof_event *p = realloc(t->detail_events,
                                        (size_t)t->detail.event_n * sizeof(*p));
            if (p) { t->detail_events = p; t->detail_event_cap = (int)t->detail.event_n; }
        }
        t->detail_event_n = t->detail_events
            ? ds4_profiler_record_events(seq, t->detail_events, t->detail_event_cap) : 0;
    } else {
        t->detail_event_n = 0;
    }
    if (t->detail.expert_n) {
        if ((int)t->detail.expert_n > t->detail_expert_cap) {
            ds4_prof_expert_trace *p = realloc(t->detail_experts,
                                               (size_t)t->detail.expert_n * sizeof(*p));
            if (p) { t->detail_experts = p; t->detail_expert_cap = (int)t->detail.expert_n; }
        }
        t->detail_expert_n = t->detail_experts
            ? ds4_profiler_record_experts(seq, t->detail_experts, t->detail_expert_cap) : 0;
    } else {
        t->detail_expert_n = 0;
    }
    t->detail_seq = seq;
    t->detail_ready = 1;
    /* No view switch: the merged tokens view renders the detail under its
     * list; being idle here would jump the reader out of the view anyway. */
    t->prof_scroll = 0;
    t->dirty = 1;
}

static const ds4_prof_record_meta *latest_kind(const ds4_tui *t, int kind) {
    if (!t->view) return NULL;
    for (int i = t->view->n_records - 1; i >= 0; i--) {
        if ((int)t->view->records[i].kind == kind) return &t->view->records[i];
    }
    return NULL;
}

static void build_overview(ds4_tui *t) {
    tui_doc *d = &t->prof;
    doc_clear(d);
    ds4_prof_view *v = t->view;
    const ds4_profiler_timing *tm = &v->timing;
    /* One home per figure: the header carries the average rates, the averages
     * block below carries average latency and work. Printing both ms and t/s
     * for the same series here read as two different measurements. */
    doc_line(d, ST_TITLE, " D %.2f t/s  P %.2f t/s",
             ds4_prof_avg(&tm->tokens_per_s),
             ds4_prof_avg(&tm->prefill_tokens_per_s));
    doc_line(d, ST_GRAY, " profile %s  n=%llu tokens  (p: cycle the level; "
             "%s)", profile_name(t->profile),
             (unsigned long long)tm->tokens,
             t->profile == DS4_PROF_PROFILE_VERBOSE
                 ? "verbose times stageboundaries with device syncs"
                 : t->profile == DS4_PROF_PROFILE_BASIC
                     ? "record detail off"
                     : "full records without extra syncs");

    /* The newest decode token and the newest prefill chunk describe the same
     * moment, so they share a row as soon as the pane fits two columns; each
     * block drops fields its column cannot show instead of wrapping one value
     * onto its own line. These rows name the record the live strips are showing
     * at their right edge, so they repeat no timing: position and token are the
     * only things a strip cannot tell you. */
    {
        const ds4_prof_record_meta *ld = latest_kind(t, DS4_PREC_DECODE_TOKEN);
        const ds4_prof_record_meta *lp = latest_kind(t, DS4_PREC_PREFILL_CHUNK);
        if (!lp) lp = latest_kind(t, DS4_PREC_PREFILL_TOKEN);
        tui_block *bd = block_alloc(t, 2, 34, 0);
        tui_block *bp = block_alloc(t, 2, 34, 1);
        if (ld) {
            if (bd->w >= 34)
                doc_line(&bd->doc, ST_NORMAL, " newest D #%llu  pos %d  tok %u",
                         (unsigned long long)ld->seq, ld->pos,
                         ld->token == UINT32_MAX ? 0 : ld->token);
            else
                doc_line(&bd->doc, ST_NORMAL, " newest D #%llu  pos %d",
                         (unsigned long long)ld->seq, ld->pos);
        } else {
            doc_line(&bd->doc, ST_GRAY, " newest D none yet");
        }
        if (lp) {
            if (bp->w >= 34)
                doc_line(&bp->doc, ST_NORMAL, " newest P #%llu  %u tok  pos %d",
                         (unsigned long long)lp->seq, lp->n_tokens, lp->pos);
            else
                doc_line(&bp->doc, ST_NORMAL, " newest P #%llu  %u tok",
                         (unsigned long long)lp->seq, lp->n_tokens);
        } else {
            doc_line(&bp->doc, ST_GRAY, " newest P none yet");
        }
        doc_blocks(t, d, 2, 34);
    }

    /* Averages: how long one token or chunk really took (wall) against the sum
     * of every stage the engine measured. The second exceeds the first because
     * device, transfer and wait rows run concurrently with compute, so the two
     * are different quantities and each is printed once, named by what it is.
     * One block per kind, so decode and prefill are never averaged together. */
    doc_line(d, ST_TITLE, " Averages over all counted tokens");
    {
        double dsum = 0, psum = 0;
        uint64_t dbytes = 0, pbytes = 0;
        for (int i = 0; i < v->n_stages; i++) {
            dsum += v->stages[i].kind[DS4_PREC_DECODE_TOKEN].total_ms;
            psum += v->stages[i].kind[DS4_PREC_PREFILL_CHUNK].total_ms;
            dbytes += v->stages[i].kind[DS4_PREC_DECODE_TOKEN].bytes;
            pbytes += v->stages[i].kind[DS4_PREC_PREFILL_CHUNK].bytes;
        }
        const double dper = tm->tokens ? dsum / (double)tm->tokens : 0;
        const double wall = ds4_prof_avg(&tm->per_token_ms);
        const double pwall = tm->prefill_ms.n
            ? tm->prefill_ms.sum / (double)tm->prefill_ms.n : 0;
        const double pchunk = tm->prefill_ms.n ? psum / (double)tm->prefill_ms.n : 0;
        char bdt[24], bpt[24];
        ds4_profiler_format_bytes(bdt, sizeof(bdt),
            tm->tokens ? dbytes / tm->tokens : 0);
        ds4_profiler_format_bytes(bpt, sizeof(bpt),
            tm->prefill_tokens ? pbytes / tm->prefill_tokens : 0);
        tui_block *bd = block_alloc(t, 2, 52, 0);
        tui_block *bp = block_alloc(t, 2, 52, 1);
        tui_doc *dd = &bd->doc, *dp = &bp->doc;
        doc_line(dd, ST_CYAN, " decode");
        doc_line(dd, ST_NORMAL, "   wall %.2f ms/token", wall);
        doc_line(dd, ST_NORMAL, "   overlap spans sum %.2f ms — not additive:"
                 " stages run concurrently, so spans overcount the token",
                 dper);
        /* What the measurement costs: recording work plus the device sync at
         * every stage boundary. Stage capture is what makes the per-stage table
         * possible and what serialises the pipeline, so its price is named. */
        if (tm->profiler_ms.n) {
            const double pf = ds4_prof_avg(&tm->profiler_ms);
            doc_line(dd, ST_GRAY, "   profiler %.2f ms/token (%.1f%% of host)",
                     pf, ds4_prof_avg(&tm->host_ms) > 0.0
                         ? 100.0 * pf / ds4_prof_avg(&tm->host_ms) : 0.0);
        }
        if (tm->profiler_sync_ms.n) {
            const double ps = ds4_prof_avg(&tm->profiler_sync_ms);
            doc_line(dd, ps > 1.0 ? ST_YELLOW : ST_GRAY,
                     "   stage capture %.2f ms/token (%.1f%% of wall)", ps,
                     wall > 0.0 ? 100.0 * ps / wall : 0.0);
        }
        doc_line(dd, ST_GRAY, "   %s/token moved", bdt);
        doc_line(dd, ST_GRAY, "   %llu tokens counted",
                 (unsigned long long)tm->tokens);
        doc_line(dp, ST_CYAN, " prefill");
        if (tm->prefill_tokens) {
            doc_line(dp, ST_NORMAL, "   wall %.2f ms/chunk", pwall);
            doc_line(dp, ST_NORMAL, "   overlap spans sum %.2f ms/chunk — "
                     "not additive: stages run concurrently", pchunk);
            doc_line(dp, ST_GRAY, "   %s/token moved", bpt);
            doc_line(dp, ST_GRAY, "   %llu tokens in %llu chunks",
                     (unsigned long long)tm->prefill_tokens,
                     (unsigned long long)tm->prefill_ms.n);
        } else {
            doc_line(dp, ST_GRAY, "   no prefill measured yet");
        }
        doc_blocks(t, d, 2, 52);
    }

    /* Live strips come before the per-stage table: these are what changes every
     * tick, and the table below them is long enough to push them off the pane.
     * One block per series, so a wide pane shows several strips per row and
     * each strip shows as much history as its column holds. A strip carries
     * "now" at its right edge, which is the only place the newest instantaneous
     * rate and latency appear; the title stays short because a long one wraps
     * the pane it was meant to label. */
    doc_line(d, ST_TITLE, " Live history");
    {
        const int nb = 3 + v->dev_n;
        double series[TUI_HIST] = {0};
        for (int i = 0; i < nb; i++) {
            tui_block *b = block_alloc(t, nb, 40, i);
            int ns = b->w - 26;
            if (ns < 4) ns = 4;
            if (ns > t->h_n) ns = t->h_n;
            char val[64], lbl[24];
            if (i == 0) {
                hist_series(t, t->h_tps, series, ns);
                snprintf(val, sizeof(val), "%.0f t/s", ns ? series[ns - 1] : 0.0);
                spark_line(b, "decode tok/s", series, ns, series_max(series, ns),
                           val, "\x1b[32m");
            } else if (i == 1) {
                hist_series(t, t->h_ms, series, ns);
                snprintf(val, sizeof(val), "%.2f ms", ns ? series[ns - 1] : 0.0);
                spark_line(b, "token ms", series, ns, series_max(series, ns),
                           val, "\x1b[31m");
            } else if (i == 2) {
                hist_series(t, t->h_ssd, series, ns);
                char bs[32];
                ds4_profiler_format_bytes(bs, sizeof(bs),
                    (uint64_t)(ns ? series[ns - 1] : 0.0));
                snprintf(val, sizeof(val), "%s/s", bs);
                spark_line(b, "SSD read", series, ns, series_max(series, ns),
                           val, "\x1b[33m");
            } else {
                const int dv = i - 3;
                hist_series_u8(t, t->h_util[dv], series, ns);
                snprintf(val, sizeof(val), "%.0f%%", ns ? series[ns - 1] : 0.0);
                snprintf(lbl, sizeof(lbl), "GPU%d util", v->dev[dv].device);
                spark_line(b, lbl, series, ns, 100, val, "\x1b[36m");
            }
        }
        doc_blocks(t, d, nb, 40);
    }
    /* Cost per token by stage. Decode and prefill run the same stage boundaries
     * with wildly different durations, so each is tabulated on its own kind and
     * never averaged across kinds: that was what made two rows share a label
     * with two different values. Every stage the engine measured is printed
     * under its category, gpu steps and transfers included, so the rows of a
     * column add up to its total row and the shares to 100%: the gpu, transfer
     * and wait rows overlap the compute rows, so the column total is the sum of
     * measured stage time, not the wall time of the token. */
    doc_line(d, ST_TITLE, " Cost per token by stage");
    {
        static cost_row rows[DS4_PROF_MAX_STAGES];
        double sums[2] = {0, 0};
        for (int pass = 0; pass < 2; pass++) {
            const int kind = pass == 0 ? DS4_PREC_DECODE_TOKEN : DS4_PREC_PREFILL_CHUNK;
            for (int i = 0; i < v->n_stages; i++)
                sums[pass] += v->stages[i].kind[kind].total_ms;
        }
        const int pass_n = (sums[0] > 0 ? 1 : 0) + (sums[1] > 0 ? 1 : 0);
        int nblk = 0;
        for (int pass = 0; pass < 2; pass++) {
            if (sums[pass] <= 0) continue;
            const int kind = pass == 0 ? DS4_PREC_DECODE_TOKEN : DS4_PREC_PREFILL_CHUNK;
            const double units = pass == 0 ? (double)tm->tokens
                                           : (double)tm->prefill_tokens;
            int n = 0;
            /* Rows in category order: the renderer prints a section title when
             * the category changes, so the order is part of the struct. */
            for (int ci = 0; ci < COST_CATS; ci++)
                for (int i = 0; i < v->n_stages && n < DS4_PROF_MAX_STAGES; i++) {
                    const ds4_prof_stage_view *s = &v->stages[i];
                    const ds4_prof_stage_kind *k = &s->kind[kind];
                    if (cost_cat(s->category) != ci || k->total_ms <= 0) continue;
                    cost_row *r = &rows[n++];
                    r->cat = ci;
                    r->label = s->label;
                    r->total_ms = k->total_ms;
                    r->encode_ms = k->encode_ms;
                    r->wait_ms = k->wait_ms;
                    r->calls = (double)k->calls;
                    r->bytes = k->bytes;
                }
            tui_block *b = block_alloc(t, pass_n, 74, nblk++);
            cost_table(b, pass == 0 ? "decode token" : "prefill chunk",
                       rows, n, sums[pass], units);
        }
        if (pass_n == 0)
            doc_line(d, ST_YELLOW, "  no stage rows (verbose profile measures "
                     "them: p cycles the level)");
        doc_blocks(t, d, pass_n, 74);
    }

    /* Wall composition, computed from counters that exist at every profile
     * level, so the overview stays truthful while capture is off. Rows are
     * elapsed splits of the same wall clock: host and device-wait sum to the
     * wall exactly; the indented rows subdivide the row above them. The
     * transfer row is a reference, not part of the sum: link transfers run
     * concurrently with compute, so charging them would double-count. */
    doc_line(d, ST_TITLE, " Cost of one token (composes to 100%)");
    {
        const double ntok = tm->tokens ? (double)tm->tokens : 0.0;
        const double wall = ntok ? tm->per_token_ms.sum / ntok : 0.0;
        const double host = ntok ? tm->host_ms.sum / ntok : 0.0;
        const double dread = ntok ? tm->host_read_ms.sum / ntok : 0.0;
        const double dwait = ntok ? tm->device_wait_ms.sum / ntok : 0.0;
        const double upl = ntok ? tm->device_upload_ms.sum / ntok : 0.0;
        const double rb = ntok ? tm->device_readback_ms.sum / ntok : 0.0;
        const double sync = ntok ? tm->device_sync_ms.sum / ntok : 0.0;
        const double psync = ntok ? tm->profiler_sync_ms.sum / ntok : 0.0;
        tui_block *b = block_alloc(t, 1, 52, 0);
        doc_line(&b->doc, ST_NORMAL, "  wall                    %6.2f ms/t  100.0%%",
                 wall);
        doc_line(&b->doc, ST_NORMAL, "  host                    %6.2f ms/t  %5.1f%%",
                 host, wall ? 100.0 * host / wall : 0);
        if (dread > 0)
            doc_line(&b->doc, ST_GRAY, "    of which: reads/staging  %6.2f ms/t",
                     dread);
        doc_line(&b->doc, ST_NORMAL, "  device wait             %6.2f ms/t  %5.1f%%",
                 dwait, wall ? 100.0 * dwait / wall : 0);
        if (upl > 0)
            doc_line(&b->doc, ST_GRAY, "    of which: upload       %6.2f ms/t",
                     upl);
        if (rb > 0)
            doc_line(&b->doc, ST_GRAY, "    of which: readback     %6.2f ms/t",
                     rb);
        if (sync > 0)
            doc_line(&b->doc, ST_GRAY, "    of which: other sync   %6.2f ms/t",
                     sync);
        if (psync > 0 && t->profile == DS4_PROF_PROFILE_VERBOSE)
            doc_line(&b->doc, ST_YELLOW, "    profiler stage sync    %6.2f ms/t"
                     "  (verbose capture tax, p to lower)",
                     psync);
        if (ntok) {
            const double link =
                (tm->weight_transfer_ms.sum + tm->activation_transfer_ms.sum) / ntok;
            doc_line(&b->doc, ST_GRAY, "  transfers (reference)   %6.2f ms/t "
                     "   link time, concurrent with compute", link);
        }
        doc_blocks(t, d, 1, 52);
    }

    /* Live devices and the one speculative-decoding line: where experts live
     * belongs to the device-usage view, so the overview only watches whether
     * the hardware is keeping up right now. */
    {
        tui_block *bd = block_alloc(t, 1, 46, 0);
        doc_line(&bd->doc, ST_TITLE, " Devices (live)");
        for (int i = 0; i < v->dev_n; i++) {
            const ds4_prof_dev_state *dev = &v->dev[i];
            const char *name = dev->name;
            if (!strncmp(name, "NVIDIA GeForce ", 15)) name += 15;
            const double mem = dev->mem_total
                ? 100.0 * (double)dev->mem_used / (double)dev->mem_total : 0;
            char bu[24], bt[24];
            ds4_profiler_format_bytes(bu, sizeof(bu), dev->mem_used);
            ds4_profiler_format_bytes(bt, sizeof(bt), dev->mem_total);
            if (bd->w >= 60)
                doc_line(&bd->doc, ST_NORMAL, "  GPU%d %-16.16s %3u%%  %s/%s %3.0f%%",
                         dev->device, name, dev->util_pct, bu, bt, mem);
            else
                doc_line(&bd->doc, ST_NORMAL, "  GPU%d %3u%%  %s/%s %3.0f%%",
                         dev->device, dev->util_pct, bu, bt, mem);
        }
        if (!v->dev_n) doc_line(&bd->doc, ST_GRAY, "  no device state reported");
        const ds4_profiler_spec_stats *ss = ds4_profiler_speculation();
        if (ss->valid && ss->cycles) {
            const double acc = ss->proposed
                ? 100.0 * (double)ss->accepted / (double)ss->proposed : 0.0;
            const double per_cycle = (double)(ss->accepted + ss->cycles) /
                                     (double)ss->cycles;
            doc_line(&bd->doc, ST_GRAY,
                     "  %s x%u: %.2f tok/cycle, %.1f%% accepted",
                     ss->dspark ? "dspark" : "mtp", ss->draft_width,
                     per_cycle, acc);
        }
        doc_blocks(t, d, 1, 46);
    }

}


static void build_record_detail(ds4_tui *t, tui_doc *d);

static void build_tokens(ds4_tui *t) {
    tui_doc *d = &t->prof;
    doc_clear(d);
    if (t->list_n <= 0) {
        if (t->kind_filter != 2)
            doc_line(d, ST_GRAY, "  no %s records yet", kind_filter_name(t));
        else
            doc_line(d, ST_GRAY, "  no records yet");
        return;
    }
    (void)sel_meta(t);
    /* One record fills the pane: the newest by default, then the arrows walk
     * history. There is no list to get lost in — the only navigation state is
     * seq order, so the header computes distance from wherever the user is. */
    uint64_t newest = 0;
    int newest_i = -1;
    for (int i = 0; i < t->list_n; i++)
        if (t->list[i].seq > newest) { newest = t->list[i].seq; newest_i = i; }
    const ds4_prof_record_meta *r = NULL;
    int i = -1;
    if (t->have_sel) {
        for (int k = 0; k < t->list_n; k++)
            if (t->list[k].seq == t->sel_seq) { r = &t->list[k]; i = k; break; }
    }
    if (!r) { i = newest_i; r = &t->list[i]; t->sel = i; t->sel_seq = r->seq; t->have_sel = 1; }
    const int back = t->have_sel ? abs(i - newest_i) : 0;
    doc_line(d, ST_TITLE, "  token detail  %c #%llu  %d newer   "
             "\u2190/\u2192 walk  End newest  f filter:%s  u load",
             kind_char(r->kind), (unsigned long long)r->seq, back,
             kind_filter_name(t));
    if (t->have_sel && (!t->detail_ready || t->detail.seq != t->sel_seq))
        detail_open(t, t->sel_seq);
    build_record_detail(t, d);
}


/* ---------------------------------------------------------------- timeline -- */

/* The rows that are a measurement of their own. A device's row is written by
 * the renderer, because the causes of its idle time hang under it. */
static const struct {
    int lane;
    const char *name;
    unsigned char style;
} k_tl_lanes[] = {
    { DS4_TL_HOST, "host", ST_CYAN },
    { DS4_TL_XFER, "xfer", ST_YELLOW },
    { DS4_TL_DMA, "dma", ST_GREEN },
};

/* Why a device was not busy. The four are a partition of its idle time, in the
 * order they are taken out of it, and each one names a different fix: more
 * bandwidth, a faster host, a better split of the work, or nothing to fix. */
enum { TL_IDLE_BYTES, TL_IDLE_BUS, TL_IDLE_HOST, TL_IDLE_PEER, TL_IDLE_NONE,
       TL_IDLE_CAUSES };

static const struct {
    const char *name;
    unsigned char style;
} k_tl_cause[TL_IDLE_CAUSES] = {
    { "bytes", ST_YELLOW },    /* this card's own data was still in flight */
    { "bus",   ST_CYAN },      /* other traffic on the bus, this card uninvolved */
    { "host",  ST_CYAN },      /* the CPU had not launched the next stage yet */
    { "peer",  ST_MAGENTA },   /* the other device was computing */
    { "idle",  ST_GRAY },      /* nothing was outstanding: sampling, gaps */
};

static int tl_lane_for_category(const char *cat, uint8_t device) {
    if (cat && !strcmp(cat, "wait")) return DS4_TL_WAIT;
    if (cat && !strcmp(cat, "transfer")) return DS4_TL_XFER;
    if (cat && !strcmp(cat, "host")) return DS4_TL_HOST;
    return device == 1 ? DS4_TL_DEV1 : DS4_TL_DEV0;
}

/* Pair one START with the END that closes it: expert transfers are keyed by
 * layer+expert, activation copies and compute scopes by device (they never
 * nest more than one deep on a device). */
typedef struct {
    uint32_t t_us;
    uint16_t layer, expert;
    uint8_t dev;
    uint8_t used;
} tl_pending;

static void tl_pending_open(tl_pending *p, int n, uint32_t t_us,
                            uint16_t layer, uint16_t expert, uint8_t dev) {
    int slot = -1;
    for (int i = 0; i < n && slot < 0; i++) if (!p[i].used) slot = i;
    if (slot < 0) {                     /* full: retire the oldest start */
        slot = 0;
        for (int i = 1; i < n; i++) if (p[i].t_us < p[slot].t_us) slot = i;
    }
    p[slot].t_us = t_us;
    p[slot].layer = layer;
    p[slot].expert = expert;
    p[slot].dev = dev;
    p[slot].used = 1;
}

static int tl_pending_take(tl_pending *p, int n, uint16_t layer,
                           uint16_t expert, int match) {
    int best = -1;
    for (int i = 0; i < n; i++) {
        if (!p[i].used) continue;
        if (match && (p[i].layer != layer || p[i].expert != expert)) continue;
        if (best < 0 || p[i].t_us < p[best].t_us) best = i;
    }
    if (best < 0) return -1;
    p[best].used = 0;
    return (int)best;
}

/* Two records meet at their boundary, and a record's own events stop at its
 * close. Say what that means here: how long the previous record had been idle,
 * how long the next one waited, and whether anything of this record was still
 * in flight when it closed. A decode token is a synchronous loop, so the
 * honest expectation is a clean edge; a prefill chunk can hand work over. */
static void timeline_note_neighbours(ds4_tui *t) {
    char *out = t->tl_note;
    size_t cap = sizeof(t->tl_note);
    int w = 0;
    const ds4_prof_record *r = &t->detail;
    ds4_prof_record prev, next;
    const int has_prev = r->seq > 0 && ds4_profiler_record_get(r->seq - 1, &prev);
    const int has_next = ds4_profiler_record_get(r->seq + 1, &next);
    w += snprintf(out + w, cap - (size_t)w,
                  " boundary: this record runs %.1f ms; ", r->ms);
    if (has_prev) {
        const double gap = r->start_ns > prev.end_ns
            ? (double)(r->start_ns - prev.end_ns) / 1e6
            : -(double)(prev.end_ns - r->start_ns) / 1e6;
        w += snprintf(out + w, cap - (size_t)w,
                      "previous #%llu %s %.2f ms, ",
                      (unsigned long long)prev.seq,
                      gap >= 0 ? "closed" : "overran by", gap >= 0 ? gap : -gap);
    } else {
        w += snprintf(out + w, cap - (size_t)w, "no previous record, ");
    }
    if (has_next) {
        const double gap = next.start_ns > r->end_ns
            ? (double)(next.start_ns - r->end_ns) / 1e6
            : -(double)(r->end_ns - next.start_ns) / 1e6;
        w += snprintf(out + w, cap - (size_t)w,
                      "next #%llu %s %.2f ms",
                      (unsigned long long)next.seq,
                      gap >= 0 ? "started" : "overlapped by",
                      gap >= 0 ? gap : -gap);
    } else {
        w += snprintf(out + w, cap - (size_t)w, "no newer record yet");
    }
    if (w < (int)cap && t->detail_open_xfer > 0)
        snprintf(out + w, cap - (size_t)w,
                 "; %d transfer(s) were still in flight at the close",
                 t->detail_open_xfer);
}

/* Split each device's idle time by what it was waiting for. This is the number
 * that explains a token's rate: a device that is idle because its bytes are
 * in flight wants bandwidth, one that is idle because the CPU had not launched
 * yet has a host problem, one that is idle while its peer computes is an
 * imbalance, and the rest is time nothing was outstanding. */
static void timeline_attribute(ds4_tui *t) {
    const uint32_t wall = t->tl.wall_us;
    for (int di = 0; di < 2; di++) {
        const int lane = di == 0 ? DS4_TL_DEV0 : DS4_TL_DEV1;
        const int peer = di == 0 ? DS4_TL_DEV1 : DS4_TL_DEV0;
        for (int c = 0; c < TL_IDLE_CAUSES; c++)
            ds4_tl_lane_clear(&t->dev_idle[di][c]);
        t->dev_attr[di] = 0;
        if (!wall || ds4_tl_count(&t->tl, lane) == 0) continue;
        t->dev_attr[di] = 1;
        /* The card's own inbound bytes are a different fact from a busy bus:
         * a card that has no work assigned sits behind traffic it does not
         * wait for, and calling that "bytes" hid the imbalance. */
        ds4_tl_lane idle, rest, tmp;
        ds4_tl_lane_not(&idle, &t->tl.lane[lane], wall);
        const int in_lane = di == 0 ? DS4_TL_DEV0_IN : DS4_TL_DEV1_IN;
        ds4_tl_lane_and(&t->dev_idle[di][TL_IDLE_BYTES], &idle,
                        &t->tl.lane[in_lane]);
        ds4_tl_lane_sub(&rest, &idle, &t->dev_idle[di][TL_IDLE_BYTES]);
        ds4_tl_lane_and(&t->dev_idle[di][TL_IDLE_BUS], &rest,
                        &t->tl.lane[DS4_TL_XFER]);
        ds4_tl_lane_sub(&tmp, &rest, &t->dev_idle[di][TL_IDLE_BUS]);
        ds4_tl_lane_and(&t->dev_idle[di][TL_IDLE_PEER], &tmp,
                        &t->tl.lane[peer]);
        ds4_tl_lane_sub(&rest, &tmp, &t->dev_idle[di][TL_IDLE_PEER]);
        ds4_tl_lane_and(&t->dev_idle[di][TL_IDLE_HOST], &rest,
                        &t->tl.lane[DS4_TL_HOST]);
        ds4_tl_lane_sub(&t->dev_idle[di][TL_IDLE_NONE], &rest,
                        &t->dev_idle[di][TL_IDLE_HOST]);
    }
}

/* Turn the open record's events into lanes. A stage event carries both halves
 * of its span: the CPU launch (enc_ns, host lane) and the body it waited for
 * (device lane, transfer lane or wait lane, by category). Point events pair up
 * into in-flight windows so a transfer that started before the compute it feeds
 * shows as a bar under it instead of vanishing into a total. */
static void timeline_build(ds4_tui *t) {
    const ds4_prof_record *r = &t->detail;
    const uint32_t wall_us = r->ms > 0 ? (uint32_t)(r->ms * 1000.0 + 0.5) : 0;
    t->tl_wall_us = wall_us;
    ds4_tl_init(&t->tl, wall_us);
    t->detail_open_xfer = 0;
    t->tl_dma_bytes = 0;
    t->tl_note[0] = '\0';
    if (!t->detail_ready) return;

    tl_pending xfer[64], act[8], comp[8];
    memset(xfer, 0, sizeof(xfer));
    memset(act, 0, sizeof(act));
    memset(comp, 0, sizeof(comp));

    for (int i = 0; i < t->detail_event_n; i++) {
        const ds4_prof_event *e = &t->detail_events[i];
        switch (e->kind) {
        case DS4_PEV_STAGE: {
            const char *cat = "";
            if (t->view && e->stage < (uint16_t)t->view->n_stages)
                cat = t->view->stages[e->stage].category;
            const uint32_t dur = (uint32_t)(e->dur_ns / 1000u);
            uint32_t enc = (uint32_t)(e->enc_ns / 1000u);
            if (enc > dur) enc = dur;
            const uint32_t t1 = e->t_us;
            const uint32_t t0 = t1 > dur ? t1 - dur : 0;
            if (enc) ds4_tl_push(&t->tl, DS4_TL_HOST, t0, t0 + enc);
            if (dur > enc)
                ds4_tl_push(&t->tl, tl_lane_for_category(cat, e->device),
                            t0 + enc, t1);
            break;
        }
        case DS4_PEV_XFER_EXPERT_START:
            tl_pending_open(xfer, 64, e->t_us, e->layer, e->expert, e->device);
            break;
        case DS4_PEV_XFER_EXPERT_END: {
            const int slot = tl_pending_take(xfer, 64, e->layer, e->expert, 1);
            if (slot >= 0) {
                ds4_tl_push(&t->tl, DS4_TL_XFER, xfer[slot].t_us, e->t_us);
                ds4_tl_push(&t->tl, xfer[slot].dev == 1 ? DS4_TL_DEV1_IN
                                                        : DS4_TL_DEV0_IN,
                            xfer[slot].t_us, e->t_us);
            }
            break;
        }
        case DS4_PEV_XFER_ACT_START:
            tl_pending_open(act, 8, e->t_us, e->device, 0, e->device);
            break;
        case DS4_PEV_XFER_ACT_END: {
            const int slot = tl_pending_take(act, 8, 0, 0, 0);
            if (slot >= 0 && act[slot].t_us != e->t_us) {
                ds4_tl_push(&t->tl, DS4_TL_XFER, act[slot].t_us, e->t_us);
                ds4_tl_push(&t->tl, act[slot].dev == 1 ? DS4_TL_DEV1_IN
                                                       : DS4_TL_DEV0_IN,
                            act[slot].t_us, e->t_us);
            }
            break;
        }
        case DS4_PEV_DMA:
            /* The event carries its own measured duration, so the span is
             * exact: [end - dur, end] is when the link was copying. */
            if (e->dur_ns)
                ds4_tl_push(&t->tl, DS4_TL_DMA,
                            e->t_us > (uint32_t)(e->dur_ns / 1000u)
                                ? e->t_us - (uint32_t)(e->dur_ns / 1000u) : 0,
                            e->t_us);
            t->tl_dma_bytes += e->bytes;
            break;
        case DS4_PEV_COMPUTE_START:
            tl_pending_open(comp, 8, e->t_us, e->device, 0, e->device);
            break;
        case DS4_PEV_COMPUTE_END: {
            const int slot = tl_pending_take(comp, 8, 0, 0, 0);
            if (slot >= 0)
                ds4_tl_push(&t->tl, e->device == 1 ? DS4_TL_DEV1 : DS4_TL_DEV0,
                            comp[slot].t_us, e->t_us);
            break;
        }
        default:
            break;
        }
    }
    for (int i = 0; i < 64; i++) if (xfer[i].used) t->detail_open_xfer++;
    for (int i = 0; i < 8; i++) {
        if (act[i].used) t->detail_open_xfer++;
        if (comp[i].used) t->detail_open_xfer++;
    }
    ds4_tl_normalize(&t->tl);
    /* A stage's CPU window contains the read or sync that blocked it, and a
     * device window contains the stream sync that ended it: the same instant
     * seen by two measurements. Take the more specific one off the general one
     * so a lane does not claim time another lane already explains. Transfers
     * that run beside the compute stay in both, because that overlap is real. */
    ds4_tl_carve(&t->tl, DS4_TL_HOST, DS4_TL_XFER);
    ds4_tl_carve(&t->tl, DS4_TL_HOST, DS4_TL_WAIT);
    /* A stage window already ends in the sync that closed it, so the sync's own
     * row measures the same wall: it is dropped from the wait lane, not from
     * the device lane, which is the side that says what the GPU was doing. */
    ds4_tl_carve(&t->tl, DS4_TL_WAIT, DS4_TL_DEV0);
    ds4_tl_carve(&t->tl, DS4_TL_WAIT, DS4_TL_DEV1);
    ds4_tl_normalize(&t->tl);
    timeline_attribute(t);
    timeline_note_neighbours(t);
}

/* One glyph per column: four weights of the same bar. A column the lane does
 * not touch is a space, so a lane still reads as a bar chart rather than as
 * text, and its weight is the share of that column the lane was busy. */
static void tl_paint_lane_row(const ds4_tl_lane *l, uint32_t v0, uint32_t v_us,
                              int cols, char *out) {
    static const char *const lvl[4] = { " ", "\u2591", "\u2592", "\u2588" };
    unsigned char level[512];
    if (cols > 512) cols = 512;
    ds4_tl_lane_paint(l, v0, v_us, cols, level);
    int w = 0;
    for (int c = 0; c < cols; c++) {
        const char *g = lvl[level[c] <= 3 ? level[c] : 3];
        const size_t n = strlen(g);
        memcpy(out + w, g, n);
        w += (int)n;
    }
    out[w] = '\0';
}

/* A label row for the axis: tick times in milliseconds, placed under the
 * columns they belong to. Wide panes get more ticks instead of longer labels. */
static void tl_axis_row(uint32_t v0_us, uint32_t v_us, int cols, int wide,
                        char *out) {
    if (cols < 4) cols = 4;
    memset(out, ' ', (size_t)cols);
    out[cols] = '\0';
    const int ticks = wide ? 9 : 5;
    for (int k = 0; k < ticks; k++) {
        const double f = (double)k / (double)(ticks - 1);
        const uint32_t us = v0_us + (uint32_t)(f * (double)v_us + 0.5);
        char lbl[16];
        if (v_us >= 200000) snprintf(lbl, sizeof(lbl), "%.0f", (double)us / 1000.0);
        else snprintf(lbl, sizeof(lbl), "%.1f", (double)us / 1000.0);
        const int len = (int)strlen(lbl);
        int at = (int)(f * (double)(cols - 1)) - len / 2;
        if (at < 0) at = 0;
        if (at + len > cols) at = cols - len;
        if (at < 0) at = 0;
        memcpy(out + at, lbl, (size_t)len);
    }
}

/* A lane row: label, bar, and the lane's own time. `label` is pre-formatted so
 * a device's cause rows can be indented under it. */
static void tl_row(ds4_tui *t, tui_doc *d, int labelw, int cols,
                   const char *label, const ds4_tl_lane *l, unsigned char style,
                   int zoomed) {
    char bar[512 * 3 + 1];
    tl_paint_lane_row(l, t->tl.v0_us, t->tl.v_us ? t->tl.v_us : t->tl.wall_us,
                      cols, bar);
    doc_line(d, style, " %-*s %s %5.1fms%s", labelw, label, bar,
             ds4_tl_lane_busy_us(l) / 1000.0, zoomed ? " all" : "");
}

static void timeline_render(ds4_tui *t, tui_doc *d, int width, int wide) {
    const int labelw = 11;          /* "gpu0  bytes" */
    const int suffix = 13;          /* "  999.9ms all" */
    int cols = width - labelw - suffix;
    if (cols < 8) cols = 8;
    if (cols > 500) cols = 500;
    char axis[512];
    const uint32_t wall_us = t->tl_wall_us;

    if (t->detail_event_n == 0) {
        doc_line(d, ST_YELLOW,
                 " no events for this record: the timeline needs stage capture"
                 " (p) on while it ran");
        return;
    }
    if (wall_us == 0) {
        doc_line(d, ST_GRAY, " timeline needs a measured wall for this record");
        return;
    }

    ds4_tl_set_view(&t->tl, t->tl_v0_us, t->tl_v_us);
    const uint32_t v_us = t->tl.v_us ? t->tl.v_us : wall_us;
    const int zoomed = v_us < wall_us;
    const double wall_ms = (double)wall_us / 1000.0;
    tl_axis_row(t->tl.v0_us, v_us, cols, wide, axis);
    doc_line(d, ST_GRAY, "%*s %s  ms", labelw, "", axis);

    /* CPU, then each device with the causes of its idleness, then the bus.
     * Reading a device top-down answers "why was this card not working". */
    for (int i = 0; i < (int)(sizeof(k_tl_lanes) / sizeof(k_tl_lanes[0])); i++) {
        if (k_tl_lanes[i].lane != DS4_TL_HOST) continue;
        if (ds4_tl_count(&t->tl, DS4_TL_HOST) == 0) continue;
        tl_row(t, d, labelw, cols, k_tl_lanes[i].name,
               &t->tl.lane[DS4_TL_HOST], k_tl_lanes[i].style, zoomed);
    }
    for (int di = 0; di < 2; di++) {
        if (!t->dev_attr[di]) continue;
        const int lane = di == 0 ? DS4_TL_DEV0 : DS4_TL_DEV1;
        char label[32];
        snprintf(label, sizeof(label), "gpu%d", di);
        tl_row(t, d, labelw, cols, label, &t->tl.lane[lane],
               di == 0 ? ST_GREEN : ST_MAGENTA, zoomed);
        for (int c = 0; c < TL_IDLE_CAUSES; c++) {
            if (ds4_tl_lane_busy_us(&t->dev_idle[di][c]) < 50.0) continue;
            snprintf(label, sizeof(label), "  %s", k_tl_cause[c].name);
            tl_row(t, d, labelw, cols, label, &t->dev_idle[di][c],
                   k_tl_cause[c].style, zoomed);
        }
    }
    for (int i = 0; i < (int)(sizeof(k_tl_lanes) / sizeof(k_tl_lanes[0])); i++) {
        const int lane = k_tl_lanes[i].lane;
        if (lane != DS4_TL_XFER && lane != DS4_TL_DMA) continue;
        if (ds4_tl_count(&t->tl, lane) == 0) continue;
        tl_row(t, d, labelw, cols, k_tl_lanes[i].name, &t->tl.lane[lane],
               k_tl_lanes[i].style, zoomed);
    }

    /* The verdict in numbers: how much of the record the devices worked, and
     * for what they were idle. */
    {
        const double busy_us = ds4_tl_lane_us(&t->tl, DS4_TL_DEV0) +
                               ds4_tl_lane_us(&t->tl, DS4_TL_DEV1) -
                               ds4_tl_overlap_us(&t->tl, DS4_TL_DEV0,
                                                 DS4_TL_DEV1);
        const double busy_ms = busy_us / 1000.0;
        const double idle_ms = wall_ms > busy_ms ? wall_ms - busy_ms : 0.0;
        doc_line(d, ST_TITLE, " device efficiency %.0f%%: devices busy %.1f ms,"
                 " idle %.1f of %.1f ms%s",
                 wall_ms > 0 ? 100.0 * busy_ms / wall_ms : 0.0, busy_ms,
                 idle_ms, wall_ms, zoomed ? " (whole token)" : "");
        for (int di = 0; di < 2; di++) {
            if (!t->dev_attr[di]) continue;
            const double lane_ms =
                ds4_tl_lane_us(&t->tl, di == 0 ? DS4_TL_DEV0 : DS4_TL_DEV1) / 1000.0;
            const double idle = wall_ms > lane_ms ? wall_ms - lane_ms : 0.0;
            char line[240];
            int w = snprintf(line, sizeof(line), "  gpu%d idle %.1f ms:", di, idle);
            for (int c = 0; c < TL_IDLE_CAUSES; c++) {
                const double ms = ds4_tl_lane_busy_us(&t->dev_idle[di][c]) / 1000.0;
                if (ms < 0.05) continue;
                w += snprintf(line + w, sizeof(line) - (size_t)w, " %s %.1f (%.0f%%)",
                              k_tl_cause[c].name, ms,
                              idle > 0 ? 100.0 * ms / idle : 0.0);
            }
            doc_line(d, ST_GRAY, "%s", line);
        }
        const double dma_ms = ds4_tl_lane_us(&t->tl, DS4_TL_DMA) / 1000.0;
        if (dma_ms > 0.0) {
            const double demand_ms = ds4_tl_lane_us(&t->tl, DS4_TL_XFER) / 1000.0;
            const double dma_gib = (double)t->tl_dma_bytes / 1073741824.0;
            doc_line(d, ST_TITLE,
                     " copy stream %.1f ms of %.1f (%.0f%% busy), %.2f GiB at"
                     " %.2f GiB/s; demand spanned %.1f ms",
                     dma_ms, wall_ms, wall_ms > 0 ? 100.0 * dma_ms / wall_ms : 0.0,
                     dma_gib,
                     dma_ms > 0 ? dma_gib / (dma_ms / 1000.0) : 0.0,
                     demand_ms);
        }
        const double covered = ds4_tl_union_us(&t->tl) / 1000.0;
        doc_line(d, ST_GRAY,
                 " covered %.1f of %.1f ms (%.0f%%) by a measurement", covered,
                 wall_ms, wall_ms > 0 ? 100.0 * covered / wall_ms : 0.0);
    }
    doc_line(d, ST_GRAY, " host=CPU launching, gpuN=device busy, gpuN causes=what"
             " that card waited for while idle (bytes=its own data in flight,"
             " bus=other traffic, host=CPU not ready, peer=other card busy),"
             " xfer=all bytes in flight (demand), dma=the copy stream itself,"
             " measured");
    doc_line(d, ST_GRAY, " bar weight is the lane's duty in the column:"
             " \u2591 <25%%, \u2592 25-75%%, \u2588 >75%%; %.1f-%.1f ms of %.1f",
             (double)t->tl.v0_us / 1000.0,
             (double)(t->tl.v0_us + v_us) / 1000.0, wall_ms);
    if (t->tl_note[0]) doc_line(d, ST_GRAY, "%s", t->tl_note);
    if (wide && t->detail_open_xfer)
        doc_line(d, ST_YELLOW,
                 " %d span(s) never closed inside this record: they belong to the"
                 " window of the next one", t->detail_open_xfer);
}

/* The overlay shows the same lanes at the full terminal width: on a 200-column
 * screen one millisecond is nearly two columns, which is where the overlap
 * between a transfer and the compute that waits for it becomes readable. */
static void timeline_overlay_build(ds4_tui *t) {
    doc_clear(&t->tl_doc);
    const int inner = t->scr.cols - 2;
    const ds4_prof_record *r = &t->detail;
    doc_line(&t->tl_doc, ST_TITLE,
             " timeline of record #%llu - %s - %.1f ms of wall, %d events",
             (unsigned long long)r->seq,
             r->kind == DS4_PREC_DECODE_TOKEN ? "decode" :
             r->kind == DS4_PREC_PREFILL_CHUNK ? "prefill chunk" : "prefill token",
             r->ms, t->detail_event_n);
    timeline_render(t, &t->tl_doc, inner, 1);
    doc_line(&t->tl_doc, ST_GRAY,
             " Esc/t closes, PgUp/PgDn scrolls, Ctrl-Y copies;"
             " +/- zooms the window, Left/Right pans it, 0 fits the token again");
}

/* The record-detail body, rendered by the tokens view under its list (the
 * former detail view merged there) and by `detail_open`-style selection. It
 * writes into whatever doc it is given: the tokens view appends a separator
 * band first, so it never clears the screen here. */
static void build_record_detail(ds4_tui *t, tui_doc *d) {
    if (!t->detail_ready) {
        doc_line(d, ST_GRAY, " no record selected (Up/Down or Left/Right walks "
                 "the list)");
        return;
    }
    ds4_prof_record r = t->detail;
    doc_line(d, ST_TITLE, " %s #%llu pos %d tok %u %.2f/%.2fms",
             ds4_profiler_record_kind_name(r.kind), (unsigned long long)r.seq,
             r.pos, r.n_tokens, r.ms, r.n_tokens ? r.ms / r.n_tokens : r.ms);
    doc_line(d, ST_GRAY, " text: %s", r.text[0] ? r.text : "(none)");
    {
        char bssd[24], bram[24];
        ds4_profiler_format_bytes(bssd, sizeof(bssd), r.ssd_read_bytes);
        ds4_profiler_format_bytes(bram, sizeof(bram), r.host_ram_used);
        doc_line(d, ST_GRAY, " cpu %.2fms sys %.0f%% ssd %s ram %s",
                 (double)r.proc_cpu_ns / 1e6,
                 r.sys_cpu_total_ns ? 100.0 * (double)r.sys_cpu_busy_ns / (double)r.sys_cpu_total_ns : 0,
                 bssd, bram);
    }

    /* Totals for this record, in the same shape as the overview's averages:
     * the same four quantities, in the same words, so one token can be read
     * against the run it belongs to instead of in a format of its own. */
    double sum_ms = 0, moved = 0;
    for (uint32_t i = 0; i < r.stage_n; i++) {
        sum_ms += (double)r.stages[i].total_ns / 1e6;
        moved += (double)r.stages[i].bytes;
    }
    const double units = r.n_tokens ? (double)r.n_tokens : 1.0;
    const double wall = r.ms / units;
    const int dwide = t->prof_cols >= 88;
    doc_line(d, ST_TITLE, " This record");
    {
        char bm[24];
        ds4_profiler_format_bytes(bm, sizeof(bm), (uint64_t)(moved / units));
        tui_block *b = block_alloc(t, 1, 52, 0);
        const double stages = sum_ms / units;
        doc_line(&b->doc, ST_CYAN, " %s", ds4_profiler_record_kind_name(r.kind));
        doc_line(&b->doc, ST_NORMAL, "   wall %.2f ms/token", wall);
        /* Same two numbers as the overview's averages; the share only makes
         * sense against a wall that was measured, and a record can be opened
         * from a burst that lasted under a millisecond. */
        if (wall > 0.01)
            doc_line(&b->doc, ST_NORMAL, "   stage sum %.2f ms (%.0f%% of wall)",
                     stages, 100.0 * stages / wall);
        else
            doc_line(&b->doc, ST_NORMAL, "   stage sum %.2f ms (no wall measured)",
                     stages);
        doc_line(&b->doc, ST_GRAY, "   %s/token moved", bm);
        doc_line(&b->doc, ST_GRAY, "   %llu tokens counted",
                 (unsigned long long)r.n_tokens);
        doc_blocks(t, d, 1, 52);
    }

    /* The timeline sits under the counters: the numbers say how much, this
     * says when, and which parts ran at the same time. `t` opens it whole. */
    if (t->tl_built_seq != t->detail.seq || t->tl_built_n != t->detail_event_n) {
        timeline_build(t);
        t->tl_built_seq = t->detail.seq;
        t->tl_built_n = t->detail_event_n;
    }
    doc_line(d, ST_TITLE, " Timeline%s", t->tl_open ? " (open: t)" : "  (t: full width)");
    timeline_render(t, d, t->prof_cols, 0);

    /* The same table as the overview, filled from this record: one token's
     * stages against the same categories, with the share of this record. */
    doc_line(d, ST_TITLE, " Cost per token by stage");
    {
        static cost_row rows[DS4_PROF_REC_MAX_STAGES];
        int n = 0;
        for (int ci = 0; ci < COST_CATS; ci++)
            for (uint32_t i = 0; i < r.stage_n && n < DS4_PROF_REC_MAX_STAGES; i++) {
                const ds4_prof_stage_use *u = &r.stages[i];
                const char *label = "stage";
                const char *category = "";
                if (t->view && u->id < (uint16_t)t->view->n_stages) {
                    label = t->view->stages[u->id].label;
                    category = t->view->stages[u->id].category;
                }
                if (cost_cat(category) != ci) continue;
                cost_row *row = &rows[n++];
                row->cat = ci;
                row->label = label;
                row->total_ms = (double)u->total_ns / 1e6;
                row->encode_ms = (double)u->encode_ns / 1e6;
                row->wait_ms = (double)u->wait_ns / 1e6;
                row->calls = (double)u->count;
                row->bytes = u->bytes;
            }
        tui_block *b = block_alloc(t, 1, 74, 0);
        cost_table(b, ds4_profiler_record_kind_name(r.kind), rows, n,
                   sum_ms, units);
        doc_blocks(t, d, 1, 74);
    }

    /* Device state and link traffic are two short tables about the same record,
     * so they share a row when both columns stay readable. */
    {
        tui_block *bd = block_alloc(t, 2, 42, 0);
        tui_block *bl = block_alloc(t, 2, 42, 1);
        doc_line(&bd->doc, ST_TITLE, " Devices at record start / end");
        for (uint32_t i = 0; i < r.dev_n; i++) {
            const ds4_prof_rec_dev *dv = &r.dev[i];
            char b0[24], b1[24], bt[24];
            ds4_profiler_format_bytes(b0, sizeof(b0), dv->mem_start);
            ds4_profiler_format_bytes(b1, sizeof(b1), dv->mem_end);
            ds4_profiler_format_bytes(bt, sizeof(bt), dv->mem_total);
            if (bd->w >= 62)
                doc_line(&bd->doc, ST_NORMAL,
                         "  GPU%d util %3u%% -> %3u%%   vram %s -> %s of %s",
                         dv->device, dv->util_start, dv->util_end, b0, b1, bt);
            else
                doc_line(&bd->doc, ST_NORMAL, "  GPU%d %3u%%->%3u%% %s->%s",
                         dv->device, dv->util_start, dv->util_end, b0, b1);
        }
        if (!r.dev_n) doc_line(&bd->doc, ST_GRAY, "  no device state recorded");
        doc_line(&bl->doc, ST_TITLE, " Link traffic for this record");
        int tiers = 0;
        for (int tier = 0; tier < DS4_PROF_MACHINE_TIERS; tier++) {
            if (!r.tier_weight_bytes[tier] && !r.tier_activation_bytes[tier] &&
                !r.tier_tx_bytes[tier] && !r.tier_rx_bytes[tier]) continue;
            char bw[24], ba2[24], btx[24], brx[24];
            ds4_profiler_format_bytes(bw, sizeof(bw), r.tier_weight_bytes[tier]);
            ds4_profiler_format_bytes(ba2, sizeof(ba2), r.tier_activation_bytes[tier]);
            ds4_profiler_format_bytes(btx, sizeof(btx), r.tier_tx_bytes[tier]);
            ds4_profiler_format_bytes(brx, sizeof(brx), r.tier_rx_bytes[tier]);
            if (bl->w >= 62)
                doc_line(&bl->doc, ST_NORMAL,
                         "  tier %d  weights %s  activations %s  into %s  out %s",
                         tier, bw, ba2, btx, brx);
            else {
                doc_line(&bl->doc, ST_NORMAL, "  tier %d  weights %s  act %s",
                         tier, bw, ba2);
                doc_line(&bl->doc, ST_GRAY, "     into %s  out %s", btx, brx);
            }
            tiers++;
        }
        if (!tiers) doc_line(&bl->doc, ST_GRAY, "  no link traffic recorded");
        doc_blocks(t, d, 2, 42);
    }

    const ds4_prof_expert_trace *ex = t->detail_experts;
    const int exn = t->detail_expert_n;
    doc_line(d, ST_TITLE, " Expert uses (%d)", exn);
    if (exn) {
        /* Recency coloring: how many rows back this layer asked for the same
         * expert (decoder rows = tokens; prefill rows = chunk positions).
         * Grep-safety first, colour otherwise: capture may be off. */
        const int rec_on = ds4_profiler_locality_enabled();
        int lok = DS4_LOK_DECODE;
        if (r.kind == DS4_PREC_PREFILL_CHUNK || r.kind == DS4_PREC_PREFILL_TOKEN)
            lok = DS4_LOK_PREFILL;
        unsigned bucket[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < exn && rec_on; i++) {
            const unsigned age =
                (unsigned)ds4_profiler_locality_recency(lok, ex[i].layer,
                                                        ex[i].expert);
            if (age == 1) bucket[1]++;
            else if (age == 2) bucket[2]++;
            else if (age == 3) bucket[3]++;
            else if (age == 4) bucket[4]++;
            else if (age == 5) bucket[5]++;
        }
        doc_line(d, ST_GRAY,
                 "  layer expert source          from -> to        bytes");
        doc_line(d, ST_GRAY,
                 "  row color = how many rows back this layer asked for the "
                 "same expert");
        doc_line(d, ST_GRAY,
                 "  recency: cyan 1 | green 2 | yellow 3 | magenta 4 | blue 5 |"
                 " plain older |");
        doc_line(d, ST_GRAY,
                 "  red = not reused recently (a fresh pick = likely cold "
                 "fetch)");
        for (int i = 0; i < exn; i++) {
            static const char *src[] = {"VRAM", "host RAM", "SSD", "CPU"};
            unsigned char st = ST_NORMAL;
            if (rec_on) {
                const int age = ds4_profiler_locality_recency(
                    lok, ex[i].layer, ex[i].expert);
                st = age == 1 ? ST_CYAN : age == 2 ? ST_GREEN
                   : age == 3 ? ST_YELLOW : age == 4 ? ST_MAGENTA
                   : age == 5 ? ST_BLUE : age == 0 ? ST_RED : ST_NORMAL;
            }
            doc_line(d, st, "  %5u %6u %-14s %4u -> %-3u %10u",
                     (unsigned)ex[i].layer, (unsigned)ex[i].expert,
                     ex[i].source < 4 ? src[ex[i].source] : "?",
                     ex[i].src_gpu, ex[i].dest_gpu, ex[i].bytes);
        }
        if (rec_on) {
            doc_line(d, ST_GRAY,
                     "  counts: 1 back %u, 2 %u, 3 %u, 4 %u, 5 %u",
                     bucket[1], bucket[2], bucket[3], bucket[4], bucket[5]);
        }
    } else {
        doc_line(d, ST_GRAY, "  none recorded (streaming load did not trace this record)");
    }
    const ds4_prof_event *ev = t->detail_events;
    const int evn = t->detail_event_n;
    /* The ring keeps a bounded history, and a record can outlive it: say which
     * of the two empty cases this is instead of printing a bare zero. */
    if (evn < (int)r.event_n)
        doc_line(d, ST_TITLE, " Ordered events (%d of %u)", evn, r.event_n);
    else
        doc_line(d, ST_TITLE, " Ordered events (%d)", evn);
    if (evn == 0 && r.event_n) {
        doc_line(d, ST_YELLOW,
                 "  %u events were recorded, but newer tokens overwrote them: the"
                 " ordered list follows the newest part of the history only",
                 r.event_n);
    } else if (evn == 0) {
        doc_line(d, ST_GRAY,
                 "  none recorded (stage capture was off when this record ran)");
    }
    if (evn > TUI_EVENT_ROWS) {
        doc_line(d, ST_GRAY, "  showing the first %d; the rest are in the dump"
                 " (--profile-dump)", TUI_EVENT_ROWS);
    }
    const int shown = evn > TUI_EVENT_ROWS ? TUI_EVENT_ROWS : evn;
    if (shown > 0 && dwide)
        doc_line(d, ST_GRAY, "      us   duration  event                      layer expert dev      bytes");
    if (shown > 0 && !dwide)
        doc_line(d, ST_GRAY, "      us  dur.ms event      lay exp dv   bytes");
    for (int i = 0; i < shown; i++) {
        const char *name = ds4_profiler_event_kind(ev[i].kind);
        if (ev[i].kind == DS4_PEV_STAGE && t->view &&
            ev[i].stage < (uint16_t)t->view->n_stages)
            name = t->view->stages[ev[i].stage].label;
        if (dwide)
            doc_line(d, ST_NORMAL, "  %8u %8.3fms  %-25.25s %5u %6u %3u %10u",
                     ev[i].t_us, (double)ev[i].dur_ns / 1e6,
                     name, ev[i].layer,
                     ev[i].expert, ev[i].device, ev[i].bytes);
        else
            doc_line(d, ST_NORMAL, "  %8u %6.2f %-10.10s %3u %3u %2u %7u",
                     ev[i].t_us, (double)ev[i].dur_ns / 1e6,
                     name, ev[i].layer,
                     ev[i].expert, ev[i].device, ev[i].bytes);
    }
}

/* One row of the VRAM composition graph. Every row is a named allocation
 * purpose; the backend publishes graph categories and its own slabs, so there
 * is no catch-all row. The device card draws a stacked bar from these rows and
 * then lists them in the same color, so a segment can be read back to its row
 * without a legend. */
typedef struct {
    const char *label;
    uint64_t    bytes;
    uint8_t     style;
} vram_row;

static void vram_bytes(char *out, size_t cap, uint64_t bytes) {
    ds4_profiler_format_bytes(out, cap, bytes);
}

/* One row: label, bytes, share of the card. No per-row bar: the single
 * stacked bar above is the picture, and repeating it row by row was both
 * noisy and less precise than the full-width summary. */
static void vram_graph_row(tui_doc *d, const vram_row *r, uint64_t total) {
    char bytes[24];
    vram_bytes(bytes, sizeof(bytes), r->bytes);
    const double pct = total ? 100.0 * (double)r->bytes / (double)total : 0.0;
    doc_line(d, r->style, "  %-26.26s %8s %5.1f%%",
             r->label, bytes, pct);
}

/* Stacked occupancy bar. The cumulative rounding keeps the segments exact:
 * every segment starts where the previous one ended, so a tiny component is
 * never rounded into a gap. Free VRAM closes the bar in dim shade. */
static void vram_stack_bar(tui_doc *d, const vram_row *rows, int n,
                           uint64_t total, int barw) {
    if (barw <= 0) return;
    uint64_t cum = 0;
    int col = 0;
    for (int i = 0; i < n; i++) {
        cum += rows[i].bytes;
        int end = total
            ? (int)((double)cum * (double)barw / (double)total + 0.5)
            : 0;
        if (end > barw) end = barw;
        const char *glyph = strcmp(rows[i].label, "free") == 0
            ? "\u2591" : "\u2588";
        for (; col < end; col++) doc_putn(d, glyph, 3, rows[i].style);
    }
    for (; col < barw; col++) doc_putn(d, "\u2591", 3, ST_DIM);
}

static uint64_t vram_host_cat(const ds4_prof_view *v, const char *name) {
    uint64_t b = 0;
    for (int i = 0; i < v->host.dense_n; i++) {
        if (strcmp(v->host.dense[i].name, name) == 0) b += v->host.dense[i].bytes;
    }
    return b;
}

static void build_devices(ds4_tui *t) {
    tui_doc *d = &t->prof;
    doc_clear(d);
    ds4_prof_view *v = t->view;
    const ds4_profiler_stats *st = &v->stats;
    doc_line(d, ST_TITLE, " VRAM occupation by device");
    if (st->n_devices == 0) {
        doc_line(d, ST_GRAY, "  no CUDA device state reported");
        return;
    }
    /* One card per device, stacked at the full pane width. The stacked bar
     * and the table below it then use every column the pane has. */
    tui_block *b = block_alloc(t, 1, 42, 0);
    for (int i = 0; i < st->n_devices; i++) {
        const ds4_profiler_device *dev = &st->dev[i];
        const char *name = dev->name[0] ? dev->name : "device";
        if (!strncmp(name, "NVIDIA GeForce ", 15)) name += 15;
        if (i) doc_line(&b->doc, ST_NORMAL, "");
        /* The list is in tier order; device_id is the physical CUDA index.
         * They need not agree, so name both instead of calling tier i GPU i. */
        doc_line(&b->doc, ST_TITLE, " Tier %d · GPU%d  %s", i,
                 dev->nvml_index, name);

        const uint64_t total = dev->vram_total_bytes;
        const uint64_t free_bytes = total > dev->vram_used_bytes
            ? total - dev->vram_used_bytes : 0;
        char bu[24], bt[24];
        vram_bytes(bu, sizeof(bu), dev->vram_used_bytes);
        vram_bytes(bt, sizeof(bt), total);

        /* Dense weights live on tier 0. Split them into the categories the
         * engine already tracks by tensor name; everything else is the
         * non-routed/always-resident remainder. A cache tier reports only
         * its own dense slab, if any. */
        uint64_t emb = 0, attn = 0, norm = 0, head = 0;
        if (i == 0) {
            emb  = vram_host_cat(v, "emb");
            attn = vram_host_cat(v, "attn");
            norm = vram_host_cat(v, "norm");
            head = vram_host_cat(v, "out");
        }
        const uint64_t split = emb + attn + norm + head;
        const uint64_t dense_other =
            i == 0 ? (dev->dense_bytes > split ? dev->dense_bytes - split : 0)
                   : dev->dense_bytes;

        const vram_row rows[] = {
            { "dense & non-routed weights", dense_other,       ST_CYAN     },
            { "KV cache",            dev->graph_kv_raw_bytes +
                                     dev->graph_kv_comp_bytes +
                                     dev->graph_kv_state_bytes, ST_RED    },
            { "attention",           attn,                      ST_GREEN    },
            { "norm",                norm,                      ST_YELLOW   },
            { "output head",         head,                      ST_BLUE     },
            { "embedding",           emb,                       ST_MAGENTA  },
            { "expert pool",         dev->expert_bytes +
                                     dev->staging_bytes,       ST_PINK     },
            { "CUDA graphs",         dev->graph_aux_bytes,      ST_TEAL     },
            { "scratch & temp",      dev->graph_prefill_bytes +
                                     dev->graph_decode_bytes +
                                     dev->scratch_bytes +
                                     dev->temp_bytes +
                                     dev->token_tile_bytes +
                                     dev->mempool_bytes,        ST_ORANGE   },
            { "CUDA context",        dev->context_bytes,        ST_GRAY     },
            { "desktop apps",        dev->desktop_bytes,        ST_BROWN    },
            { "free",                free_bytes,                ST_DIM      },
        };
        const int nr = (int)(sizeof(rows) / sizeof(rows[0]));

        char prefix[64];
        snprintf(prefix, sizeof(prefix), "  %s / %s ", bu, bt);
        int barw = b->w - (int)strlen(prefix);
        if (barw < 4) barw = 4;
        doc_puts(&b->doc, prefix, ST_NORMAL);
        vram_stack_bar(&b->doc, rows, nr, total, barw);
        doc_nl(&b->doc);

        for (int r = 0; r < nr; r++)
            vram_graph_row(&b->doc, &rows[r], total);
    }
    doc_blocks(t, d, 1, 42);

    /* Expert residency and routing: where the experts live right now and which
     * ones the selected token fetched. Both numbers decide whether the next
     * token pays a transfer, so they live beside the memory they run against.
     * This used to be a separate view; it duplicated the overview and left
     * the device summary without its working set. */
    const ds4_profiler_host_stats *hs = &v->host;
    uint64_t gpu_exp = 0;
    for (int i = 0; i < st->n_devices; i++) gpu_exp += st->dev[i].expert_count;
    const uint64_t ram_exp = st->host_arena_capacity_bytes
        ? st->host_arena_experts : st->host_experts_resident;
    const uint64_t total = hs->total_experts;
    const uint64_t ssd = total > gpu_exp + ram_exp ? total - gpu_exp - ram_exp : 0;
    tui_block *br = block_alloc(t, 2, 46, 0);
    tui_block *bq = block_alloc(t, 2, 46, 1);
    doc_line(&br->doc, ST_TITLE, " Expert residency");
    doc_line(&br->doc, ST_NORMAL, "  %llu experts: %llu GPU, %llu RAM, %llu SSD",
             (unsigned long long)total, (unsigned long long)gpu_exp,
             (unsigned long long)ram_exp, (unsigned long long)ssd);
    for (int i = 0; i < st->n_devices; i++) {
        const ds4_profiler_device *dev = &st->dev[i];
        char bb[24];
        ds4_profiler_format_bytes(bb, sizeof(bb), dev->expert_bytes);
        doc_line(&br->doc, ST_NORMAL, "  tier %d  %-24.24s residents %u  %s%s%s",
                 i, dev->name, dev->expert_count, bb,
                 dev->expert_type[0] ? "  type " : "",
                 dev->expert_type[0] ? dev->expert_type : "");
    }
    if (st->host_arena_capacity_bytes) {
        /* Pinned memory cannot be reclaimed, so the pin is sized once up
         * front and filled lazily: "reserved" and "filled" are different
         * numbers. Zero admissions next to free slots reads as a stuck arena,
         * so name the one intended case: a full preload leaves no room. */
        char bu[24], bc[24];
        ds4_profiler_format_bytes(bu, sizeof(bu), st->host_arena_used_bytes);
        ds4_profiler_format_bytes(bc, sizeof(bc), st->host_arena_capacity_bytes);
        doc_line(&br->doc, ST_NORMAL, "  pinned host arena %s reserved", bc);
        doc_line(&br->doc, ST_NORMAL, "  filled %s, %llu experts", bu,
                 (unsigned long long)st->host_arena_experts);
        doc_line(&br->doc, ST_GRAY,
                 "  hits %llu  misses %llu  admissions %llu  evictions %llu",
                 (unsigned long long)st->host_arena_hits,
                 (unsigned long long)st->host_arena_misses,
                 (unsigned long long)st->host_arena_admissions,
                 (unsigned long long)st->host_arena_evictions);
        if (!st->host_arena_admission)
            doc_line(&br->doc, ST_GRAY,
                     "  admission off: the preload filled the pin");
    }
    /* The VRAM expert pool holds what the router actually selects; its fill
     * and cascade counters are the live answer to "is the pool paying off". */
    {
        const ds4_profiler_pool_stats *ps = ds4_profiler_expert_pool();
        if (ps->valid) {
            char pb[24];
            ds4_profiler_format_bytes(pb, sizeof(pb), ps->bytes);
            const double hit = ps->hit_lookups
                ? 100.0 * (double)ps->hit_hits / (double)ps->hit_lookups
                : 0.0;
            doc_line(&br->doc, ST_NORMAL, "  vram pool %u/%u slots, %s, admit x%u",
                     ps->slots_used, ps->slots_cap, pb, ps->admit_streak);
            doc_line(&br->doc, ST_GRAY,
                     "  hit %.1f%%, %llu admissions, %llu evictions",
                     hit, (unsigned long long)ps->admissions,
                     (unsigned long long)ps->evictions);
            doc_line(&br->doc, ST_GRAY,
                     "  ladder victims 3-idle %llu, 2-idle %llu, 1-idle %llu"
                     " (refusals %llu)",
                     (unsigned long long)ps->evictions_idle3,
                     (unsigned long long)ps->evictions_idle2,
                     (unsigned long long)ps->evictions_idle1,
                     (unsigned long long)ps->ladder_refused);
            doc_line(&br->doc, ST_GRAY,
                     "  %llu 3-idle demoted, %llu deferred firsts",
                     (unsigned long long)ps->idle_demotions,
                     (unsigned long long)ps->deferred_first_sightings);
        }
    }
    doc_line(&bq->doc, ST_TITLE, " Routing in the selected token");
    const ds4_prof_record_meta *m = sel_meta(t);
    if (!m) {
        doc_line(&bq->doc, ST_GRAY,
                 "  select a token in the tokens view (keys 1..3, then arrows)");
    } else {
        ds4_prof_expert_trace *ex =
            m->experts ? malloc((size_t)m->experts * sizeof(*ex)) : NULL;
        const int exn =
            ex ? ds4_profiler_record_experts(m->seq, ex, (int)m->experts) : 0;
        doc_line(&bq->doc, ST_GRAY, "  %s #%llu, %d expert uses",
                 kind_short(m->kind), (unsigned long long)m->seq, exn);
        for (int i = 0; i < exn; i++) {
            static const char *src[] = {"VRAM", "host RAM", "SSD", "CPU"};
            char bb[24];
            ds4_profiler_format_bytes(bb, sizeof(bb), ex[i].bytes);
            if (bq->w >= 56)
                doc_line(&bq->doc, ST_NORMAL,
                         "  layer %3u expert %3u  %-8s  tier %u -> %u  %s",
                         (unsigned)ex[i].layer, (unsigned)ex[i].expert,
                         ex[i].source < 4 ? src[ex[i].source] : "?",
                         ex[i].src_gpu, ex[i].dest_gpu, bb);
            else
                doc_line(&bq->doc, ST_NORMAL, "  L%u e%u %-8s tier %u -> %u %s",
                         (unsigned)ex[i].layer, (unsigned)ex[i].expert,
                         ex[i].source < 4 ? src[ex[i].source] : "?",
                         ex[i].src_gpu, ex[i].dest_gpu, bb);
        }
        free(ex);
    }
    doc_blocks(t, d, 2, 46);
}

static void build_metrics(ds4_tui *t) {
    tui_doc *d = &t->prof;
    doc_clear(d);
    if (!ds4_profiler_locality_enabled()) {
        doc_line(d, ST_TITLE, " expert traffic");
        doc_line(d, ST_NORMAL, "  capture is off this run.");
        doc_line(d, ST_GRAY,
                 "  restart with DS4_EXPERT_METRICS=1 to record router picks");
        return;
    }
    /* Novice-first: one paragraph of context, then every block carries its
     * own plain-language reading. Jargon stays only where it names a knob. */
    doc_line(d, ST_TITLE, " expert traffic — would a small cache help?");
    doc_line(d, ST_GRAY,
             "  How the model works: every token, at every layer, routes work "
             "to 6 of 256 expert modules. A module's ~6.75 MiB of weights must "
             "be in memory before its work runs; if it is not, it is fetched "
             "over the card link. This section asks: if we cached the experts "
             "used by recent tokens, how many of those fetches disappear?");
    static const struct { int kind; const char *name; const char *why; } kinds[3] = {
        { DS4_LOK_DECODE,  "decode",  "each token answers: how often do nearby "
                                   "tokens ask for the same experts?" },
        { DS4_LOK_PREFILL, "prefill", "each prompt chunk answers the same "
                                      "question, row by row" },
        { DS4_LOK_VERIFY,  "verify",  "the same, for draft-verify batches" },
    };
    for (int i = 0; i < 3; i++) {
        ds4_prof_locality L;
        ds4_profiler_locality_stats(kinds[i].kind, &L);
        if (i) doc_line(d, ST_NORMAL, "");
        if (L.selections == 0) {
            if (i == 0) doc_line(d, ST_GRAY, "  (waiting for the first token...)");
            else doc_line(d, ST_GRAY, "  %s: no rows this run", kinds[i].name);
            continue;
        }
        doc_line(d, ST_NORMAL, "  %s — %u picks so far", kinds[i].name,
                 (unsigned)L.selections);
        /* Repeat rate: the core stickiness fact, no cache vocabulary. */
        doc_line(d, ST_GRAY, "  1. how often a token repeats its neighbour's experts "
                 "(all 43 layers together):");
        for (int k = 0; k < 5; k++) {
            const double v = L.lk[k];
            char bar[21];
            const int fill = (int)(v * 20.0 + 0.5);
            for (int b = 0; b < 20; b++) bar[b] = b < fill ? '#' : '.';
            bar[20] = 0;
            doc_line(d, ST_NORMAL, "    vs %d token%s back   %s %5.1f%%",
                     k + 1, k ? "s" : "", bar, v);
        }
        doc_line(d, ST_GRAY,
                 "  2. hit rate a per-layer cache would actually get: the share "
                 "of picks it could serve without a fetch. The two sizes: %u = "
                 "the size the engine's GPU hot-cache uses today (14%% of 256); "
                 "%u = a 20%%-of-pool 'what if we spent more' point",
                 (unsigned)L.caps[0], (unsigned)L.caps[1]);
        doc_line(d, ST_NORMAL, "    cache the %u most-used        %5.1f%%",
                 (unsigned)L.caps[0], L.hits_static);
        doc_line(d, ST_GRAY, "      (fixed list, rebuilt slowly as counts change)");
        doc_line(d, ST_NORMAL, "    cache the %u most-recent      %5.1f%%",
                 (unsigned)L.caps[0], L.hits_lru[0]);
        doc_line(d, ST_NORMAL, "    cache the %u most-recent      %5.1f%%",
                 (unsigned)L.caps[1], L.hits_lru[1]);
        doc_line(d, ST_GRAY,
                 "      (a sliding window: keeps what recent tokens used, evicts "
                 "the stale; in this run it needed to load %.1f expert%s per "
                 "100 picks at size %u)",
                 L.admissions_lru[1],
                 L.admissions_lru[1] >= 2.0 ? "s" : "", (unsigned)L.caps[1]);
        doc_line(d, ST_NORMAL, "    never cacheable           %5.1f%%   "
                 "<- experts nobody's list helped; always fetched",
                 L.pct_neither);
        doc_line(d, ST_GRAY,
                 "  reading: the top-%u list alone serves %.1f%% of all picks; "
                 "following recency instead is close (%.1f%%) but doubles as "
                 "churn; bigger recency cache (%u) beats it by %.1f points — "
                 "worth it only where expert fashion changes a lot.",
                 (unsigned)L.caps[0], L.hits_static, L.hits_lru[0],
                 (unsigned)L.caps[1],
                 L.hits_lru[1] > L.hits_static
                     ? L.hits_lru[1] - L.hits_static : 0.0);
    }
    doc_line(d, ST_NORMAL, "");
    doc_line(d, ST_GRAY,
             "  decode and prefill disagree on purpose: decode drifts as the "
             "conversation evolves (recency wins), a prompt chunk's picks are "
             "stable (the fixed most-used list wins).");
}

static void build_profiler(ds4_tui *t) {
    t->blk_n = 0;   /* blocks are per-frame scratch; a view may return early */
    switch (t->pv) {
    case PV_TOKENS: build_tokens(t); break;
    case PV_DEVICES: build_devices(t); break;
    case PV_METRICS: build_metrics(t); break;
    default: build_overview(t); break;
    }
}

/* The help card next to the console. Everything that used to be a hint or an
 * explanation inside the profiler pane lives here instead: the pane needs its
 * columns for numbers, and this card can follow whichever view is on screen.
 * It is rebuilt per frame, which is cheap because it is a few dozen lines. */
/* One paragraph, wrapped by the help pane rather than by hand: the card is as
 * wide as the terminal, and text pre-split at 70 columns left its right half
 * empty on every wide window. */
static void para_put(tui_doc *d, uint8_t style, const char *text) {
    doc_line(d, style, "%s", text);
}

static void build_help(ds4_tui *t) {
    tui_doc *d = &t->help;
    doc_clear(d);
    doc_line(d, ST_TITLE, "profiler: %s", view_name(t->pv));
    switch (t->pv) {
    case PV_TOKENS:
        para_put(d, ST_GRAY,
                 "One record per decoded token (D) or prefill chunk (P). This "
                 "view is a single detail page: it always holds one record — "
                 "the newest by default — and shows that record's counters, "
                 "timeline, per-stage cost, devices, expert uses and events. "
                 "Left/Right step one record older/newer (the page then stops "
                 "following the run); End resumes following the newest; Enter "
                 "re-opens the current record with fresh events and a cleared "
                 "scroll; Esc/Esc without a selection goes back to the "
                 "overview. Hot stage is the largest measured stage of the "
                 "shown record, not a measurement of its own.");
        para_put(d, ST_GRAY,
                 "The detail numbers follow the overview's shape: wall, stage "
                 "sum and share, then the cost table with the same categories and columns,"
                 " every number per token, and each row's "
                 "share of this record. Total = CPU launch time + device wait, "
                 "so a stage never hides what its own launch cost. Stage times "
                 "are per-device wall clock and one record runs on two GPUs at "
                 "once, so their sum can exceed the record wall; the residual is "
                 "sampling, detokenising and the gaps between stages. Expert uses "
                 "show where a weight lived (source) and the device that ran it "
                 "(from -> to). Per-stage rows exist only in the verbose "
                 "profile (p).");
        para_put(d, ST_GRAY,
                 "The timeline is the same record as a picture. host is the CPU "
                 "launching a stage, gpuN is a device window the host waited "
                 "for, xfer is bytes in flight: an expert was wanted until the "
                 "layer that needed it could read it, which spans the compute "
                 "behind it. dma is the copy stream itself, measured with an "
                 "event pair around the H2D copies, so it is the only row that "
                 "says how much of the token the link was working: when it sits "
                 "at its peak rate the remaining idle is the serial chain "
                 "attention, router, upload, MoE, not a slow link. Each device's idle time is then "
                 "split by what it waited for: bytes (its own data still in flight: "
                 "bandwidth), bus (other traffic on the bus, so this card had no "
                 "work while bytes moved), host (the CPU had not launched the next "
                 "stage), peer (the other card was computing, so the work did not "
                 "keep both busy), idle (nothing outstanding: sampling, gaps). "
                 "Those five "
                 "sum to the card's idle time, and device efficiency is the "
                 "complement of it against the record wall. A CPU blocked inside "
                 "a sync it just issued is overlap, not loss, so it is not a "
                 "cause: what a faster token needs is the biggest cause to "
                 "shrink. In the verbose profile every stage boundary "
                 "syncs, so the figures are a floor; the device window also ends "
                 "with any copy queued before it, which is why a transfer-bound "
                 "token still shows device busy time. t opens it full width, "
                 "where +/- zoom to single stages and Left/Right pan.");
        break;
    case PV_DEVICES:
        para_put(d, ST_GRAY,
                 "Each device card is one stacked bar plus the same rows in the "
                 "same colors. Every row is a single allocation class, never a sum "
                 "of unrelated things. dense & non-routed weights: shared experts, "
                 "router, compressor, hyper-connections and the other always-"
                 "resident transformer weights. embedding: the token embedding "
                 "table. attention: attention Q/K/V, output projection and indexer "
                 "weights. norm: normalization, sink and bias tensors. output head: "
                 "the final projection and logits. KV cache: raw and compressed KV "
                 "rows plus per-layer attention and indexer state. expert pool: "
                 "routed experts resident on this device plus the phase-owned "
                 "prefill staging prefix that becomes the decode pool at handover "
                 "(257 whole-expert records = 1734.75 MiB on tier 0 for this 256-routed "
                 "model); decode and prefill share one pool, so there is no "
                 "separate prefill pool row. Every size is printed in GiB or "
                 "MiB. CUDA graphs: "
                 "graph allocator bookkeeping, slot tables and padding outside the "
                 "named graph buffers. scratch & temp: prefill and decode "
                 "workspaces, per-device kernel scratch, token-tile scratch and "
                 "the cudaMallocAsync reservation. CUDA context: the "
                 "driver/runtime context and its mappings left after every named "
                 "allocation. desktop apps: VRAM held by other processes, read "
                 "from NVML's process lists (the display and its compositor "
                 "usually live here). free: unallocated device VRAM.");
        para_put(d, ST_GRAY,
                 "The bar is scaled to the device's total VRAM and uses the full "
                 "pane width, so a small KV block stays visible next to the "
                 "weights. Cards follow tier order: tier 0 is the compute card, "
                 "later tiers are caches. The GPU number is the nvidia-smi/NVML "
                 "index (PCI bus order), so it need not match the tier number or "
                 "the CUDA ordinal used internally.");
        para_put(d, ST_GRAY,
                 "Under the memory bands: expert residency and routing. Every "
                 "expert lives in exactly one tier: VRAM on a GPU, the pinned "
                 "host arena in RAM, or the SSD. Arena hits were served from "
                 "RAM, admissions are misses that took an empty slot, evictions "
                 "reclaim a slot when full. The pin is reserved once at "
                 "start-up and filled from the preload and from live misses "
                 "until it is full; admission off means the preload already "
                 "filled it, so free slots only remain when nothing missed both "
                 "VRAM and the arena. The routing side follows the token "
                 "selected in the tokens view: where each expert was read from "
                 "and where it ran.");
        break;
    default:
        para_put(d, ST_GRAY,
                 "D/P are average rates since the last reset (r). The decode and "
                 "prefill blocks give each kind's wall time, the real elapsed time "
                 "of one token or chunk, and the stage sum, the total of every "
                 "measured stage. The stage sum can exceed the wall because the GPU, "
                 "transfer and wait rows run at the same time as the compute rows, "
                 "so it measures work done, not time waited; every share below is "
                 "of its own kind's stage sum, and a column never adds up to the "
                 "wall. The cost-of-one-token block is different: it is built "
                 "from counters that exist at every profile level, its rows sum "
                 "to the wall exactly (host + device wait), the indented rows "
                 "subdivide the row above, and the transfer row is a reference "
                 "because link time overlaps compute. Per-stage tables need the "
                 "verbose profile, which pays a device sync per boundary; p "
                 "cycles basic (rates only), advanced (full records, no stage "
                 "syncs) and verbose.");
        break;
    case PV_METRICS:
        para_put(d, ST_GRAY,
                 "Routing facts in plain words: the router's own picks, recorded ""where the engine reads them, before any cache plays a role. The "
                 "view answers one question: if the engine cached the experts "
                 "a few recent tokens used (36 of 256 per layer, or 51), what "
                 "share of its fetches would disappear, and should that small "
                 "cache be a fixed most-used list or a moving recently-used "
                 "window? Block 1 (repeat rate) is stickiness: how often "
                 "consecutive tokens reuse each other's experts, per layer. "
                 "Block 2 (hit rate) is what a small cache would actually "
                 "cover. Never cacheable is what no list of this size can "
                 "cover - it must always be fetched. Decode and prefill are "
                 "shown separately because they disagree: decode drifts with "
                 "the conversation, a prompt chunk is stable, so the recency "
                 "cache pays off only on decode. The simulator is an upper "
                 "bound: it ignores tiers, weights and timing, so compare "
                 "with the engine's own pool hit numbers before claiming a "
                 "win. Capture is env-gated (DS4_EXPERT_METRICS=1) and "
                 "resets with the profiler (r).");
        break;
    }
    doc_line(d, ST_NORMAL, "");
    doc_line(d, ST_TITLE, "keys");
    doc_line(d, ST_GRAY, "profiler keys need the profiler pane focused (Alt-2).");
    doc_line(d, ST_NORMAL, "Tab / Shift-Tab   cycle the four panes");
    doc_line(d, ST_NORMAL, "Alt-1 .. Alt-4    chat, profiler, console, help");
    doc_line(d, ST_NORMAL, "Up / Down  PgUp/PgDn  scroll the pane");
    doc_line(d, ST_NORMAL, "Home / End        top of the view; tokens view resumes newest");
    doc_line(d, ST_NORMAL, "1 .. 4            overview, tokens+detail, device usage, expert locality");
    doc_line(d, ST_NORMAL, "Left / Right      older / newer record in the tokens view");
    doc_line(d, ST_NORMAL, "Enter             re-open the selected record (tokens view)");
    doc_line(d, ST_NORMAL, "Esc               back to the overview; leave help/console");
    doc_line(d, ST_NORMAL, "t (tokens)        floating timeline: full width, Esc closes");
    doc_line(d, ST_NORMAL, "  + / - / arrows  zoom the timeline window, 0 fits it again");
    doc_line(d, ST_NORMAL, "f                 record filter: decode, prefill, all");
    doc_line(d, ST_NORMAL, "[ / ]             newer / older page of records");
    doc_line(d, ST_NORMAL, "u                 load records created while generating");
    doc_line(d, ST_NORMAL, "g / G             jump to the start / end");
    doc_line(d, ST_NORMAL, "p                 profile level: basic / advanced / verbose");
    doc_line(d, ST_NORMAL, "r                 reset the profiler aggregates");
    doc_line(d, ST_NORMAL, "Ctrl-B            breakpoints: pause after each token/chunk");
    doc_line(d, ST_NORMAL, "Space / c / b     continue; b also drops breakpoints");
    doc_line(d, ST_NORMAL, "?                 this card, from any pane");
    doc_line(d, ST_NORMAL, "Ctrl-Y            copy the focused pane to the clipboard");
    doc_line(d, ST_NORMAL, "Y (profiler)      copy the whole view, all pages, one text");
    para_put(d, ST_NORMAL,
             " chat: Enter sends, Ctrl-P/N move in the transcript, Ctrl-U pages it, "
             "Ctrl-C clears the line, Ctrl-D exits.");
    para_put(d, ST_GRAY,
             " Chat takes bracketed pastes: multi-line text arrives as one line, so "
             "a paste never runs the UI's keys.");
    para_put(d, ST_GRAY,
             " A row wider than its pane slides sideways while it is the selected "
             "row, and returns to column 0 when it is not.");
    if (t->pv == PV_TOKENS && t->view && t->detail_ready && t->detail.stage_n) {
        doc_line(d, ST_NORMAL, "");
        doc_line(d, ST_TITLE, " what each recorded operation means");
        for (uint32_t i = 0; i < t->detail.stage_n; i++) {
            const int id = t->detail.stages[i].id;
            if (id >= t->view->n_stages) continue;
            doc_line(d, ST_GRAY, "  %s: %s", t->view->stages[id].label,
                     t->view->stages[id].hint);
        }
    }
}

static void prof_refresh(ds4_tui *t, int force) {
    const double now = tui_now();
    if (!force && now - t->last_refresh < 0.50) return;
    t->last_refresh = now;
    if (!t->view) t->view = calloc(1, sizeof(*t->view));
    if (!t->view) return;
    ds4_profiler_view(t->view);
    list_refresh(t, 0);
    hist_push(t, t->view);
}

/* ----------------------------------------------------------------- frame -- */

static void drain_stderr(ds4_tui *t) {
    if (t->pipe_r < 0) return;
    char buf[4096];
    for (;;) {
        ssize_t n = read(t->pipe_r, buf, sizeof(buf) - 1);
        if (n <= 0) break;
        buf[n] = '\0';
        char *line = buf;
        for (char *p = buf; *p; p++) {
            if (*p == '\r') *p = '\n';
        }
        /* Add the whole chunk; append keeps embedded newlines. */
        (void)line;
        ds4_tui_log(t, 0, "%s", buf);
    }
}

void ds4_tui_redraw(ds4_tui *t) {
    if (!t || !t->active) return;
    term_size(t);
    const int rows = t->rows, cols = t->cols;
    screen_resize(&t->scr, rows, cols);
    screen_clear(&t->scr);
    if (rows < 16 || cols < 60) {
        screen_puts(&t->scr, 0, 0, ST_YELLOW,
                    "terminal too small: need at least 60x16", 38);
        screen_flush(&t->scr, 0, 0, 0);
        t->dirty = 0;
        t->last_draw = tui_now();
        return;
    }
    /* Top: chat over the left half, profiler over the right half. Bottom: the
     * console and the help card, aligned under those same two halves and each
     * in its own box. The bottom strip is about a third shorter than the old
     * single messages pane, so the panes that carry the numbers get the rows;
     * the help text wraps and scrolls, it does not need them all. */
    int top_h = (rows - 2) * 11 / 15;
    if (top_h < 8) top_h = 8;
    if (top_h > rows - 6) top_h = rows - 6;
    int msg_h = rows - 2 - top_h;
    if (msg_h < 4) msg_h = 4;
    const int chat_w = cols / 2;
    const int prof_x = chat_w + 1;
    const int prof_w = cols - chat_w - 1;
    const int msg_y = top_h;
    t->prof_rows = top_h - 2;
    t->prof_cols = prof_w - 2;

    prof_refresh(t, 0);
    build_profiler(t);
    build_help(t);

    draw_box_top(&t->scr, 0, 0, chat_w, "chat  [1]", t->focus == DS4_TUI_CHAT);
    char ptitle[80];
    snprintf(ptitle, sizeof(ptitle), "profiler [2] %s · %s%s%s", view_name(t->pv),
             profile_name(t->profile),
             t->breakpoints ? " BP" : "",
             t->new_count ? " +" : "");
    draw_box_top(&t->scr, prof_x, 0, prof_w, ptitle, t->focus == DS4_TUI_PROFILER);
    draw_box_side(&t->scr, 0, 1, top_h - 2);
    draw_box_side(&t->scr, chat_w - 1, 1, top_h - 2);
    draw_box_side(&t->scr, prof_x, 1, top_h - 2);
    draw_box_side(&t->scr, cols - 1, 1, top_h - 2);
    draw_box_bottom(&t->scr, 0, top_h - 1, chat_w, t->focus == DS4_TUI_CHAT);
    draw_box_bottom(&t->scr, prof_x, top_h - 1, prof_w, t->focus == DS4_TUI_PROFILER);

    /* Only the focused pane shows a cursor; the others keep their scroll
     * position and stay plain so the eye knows where the keys act. */
    const double now = tui_now();
    const int reveal_cur = t->reveal_cur;
    t->reveal_cur = 0;
    int prof_cur = -1;
    if (t->pv == PV_TOKENS && t->sel_off_valid)
        prof_cur = doc_visual_line(&t->prof, prof_w - 2, t->sel_off);
    else if (t->pv != PV_TOKENS)
        prof_cur = t->cur_prof;
    t->chat_cols = chat_w - 2;
    t->msg_cols = chat_w - 2;
    t->help_cols = prof_w - 2;
    t->slide = 0;
    int chat_slide = 0, prof_slide = 0, msg_slide = 0, help_slide = 0;
    pane_view chat_pv = { &t->chat_top, &t->chat_follow,
                          t->focus == DS4_TUI_CHAT ? &t->cur_chat : NULL,
                          &t->hoff, &t->hoff_t, &chat_slide, now,
                          t->focus == DS4_TUI_CHAT && reveal_cur };
    /* In the token list the selection is the cursor and is always brought into
     * view; that view pages instead of scrolling freely, so it asks for the
     * reveal every frame and never drags the selection along with a scroll. */
    pane_view prof_pv = { &t->prof_scroll, NULL,
                          t->focus == DS4_TUI_PROFILER ? &prof_cur : NULL,
                          &t->hoff, &t->hoff_t, &prof_slide, now,
                          t->focus == DS4_TUI_PROFILER &&
                              (t->pv == PV_TOKENS || reveal_cur) };
    draw_doc(&t->scr, &t->chat, 1, 1, chat_w - 2, top_h - 2, &chat_pv);
    draw_doc(&t->scr, &t->prof, prof_x + 1, 1, prof_w - 2, top_h - 2, &prof_pv);
    if (t->focus == DS4_TUI_PROFILER && prof_cur >= 0) t->cur_prof = prof_cur;

    draw_box_top(&t->scr, 0, msg_y, chat_w, "console  [3]",
                 t->focus == DS4_TUI_MESSAGES);
    draw_box_top(&t->scr, prof_x, msg_y, prof_w, "help  [4]",
                 t->focus == DS4_TUI_HELP);
    draw_box_side(&t->scr, 0, msg_y + 1, msg_h - 2);
    draw_box_side(&t->scr, chat_w - 1, msg_y + 1, msg_h - 2);
    draw_box_side(&t->scr, prof_x, msg_y + 1, msg_h - 2);
    draw_box_side(&t->scr, cols - 1, msg_y + 1, msg_h - 2);
    draw_box_bottom(&t->scr, 0, msg_y + msg_h - 1, chat_w,
                    t->focus == DS4_TUI_MESSAGES);
    draw_box_bottom(&t->scr, prof_x, msg_y + msg_h - 1, prof_w,
                    t->focus == DS4_TUI_HELP);
    pane_view msg_pv = { &t->msg_top, &t->msg_follow,
                         t->focus == DS4_TUI_MESSAGES ? &t->cur_msg : NULL,
                         &t->hoff, &t->hoff_t, &msg_slide, now,
                         t->focus == DS4_TUI_MESSAGES && reveal_cur };
    pane_view help_pv = { &t->help_top, NULL,
                          t->focus == DS4_TUI_HELP ? &t->cur_help : NULL,
                          &t->hoff, &t->hoff_t, &help_slide, now,
                          t->focus == DS4_TUI_HELP && reveal_cur };
    draw_doc(&t->scr, &t->msg, 1, msg_y + 1, chat_w - 2, msg_h - 2, &msg_pv);
    /* The help card is inset by one column on each side and its rows carry no
     * leading space: wrapped prose cannot indent its continuations, so the
     * gutter has to come from the draw, not from the text. */
    draw_doc(&t->scr, &t->help, prof_x + 2, msg_y + 1, prof_w - 4, msg_h - 2,
             &help_pv);
    t->slide = chat_slide || prof_slide || msg_slide || help_slide;

    /* The timeline overlay covers the panes, never the input or hint rows: a
     * floating pane the size of the terminal, closed with Esc or t. */
    if (t->tl_open) {
        timeline_overlay_build(t);
        const int ow = cols, oh = rows - 2;
        for (int y = 1; y < oh - 1; y++)
            for (int x = 1; x < ow - 1; x++)
                screen_put(&t->scr, y, x, ' ', ST_NORMAL, 1);
        draw_box_top(&t->scr, 0, 0, ow, "timeline  (t/Esc closes)", 1);
        draw_box_side(&t->scr, 0, 1, oh - 2);
        draw_box_side(&t->scr, ow - 1, 1, oh - 2);
        draw_box_bottom(&t->scr, 0, oh - 1, ow, 1);
        int tl_top = t->tl_scroll;
        pane_view tl_pv = { &tl_top, NULL, NULL, &t->hoff, &t->hoff_t, &t->slide,
                            now, 0 };
        draw_doc(&t->scr, &t->tl_doc, 1, 1, ow - 2, oh - 2, &tl_pv);
        t->tl_scroll = tl_top;
    }

    /* Input + status share one stable row; the hint row never changes. */
    const int input_y = rows - 2;
    int cursor_col = 0;
    if (!t->busy && t->focus == DS4_TUI_CHAT) {
        const char *prompt = t->prompt[0] ? t->prompt : "ds4> ";
        screen_puts(&t->scr, input_y, 0, ST_CYAN | CS_BOLD, prompt, strlen(prompt));
        int avail = cols - (int)strlen(prompt) - 1;
        if (avail < 8) avail = 8;
        const char *start = t->input ? t->input : "";
        int skip = 0;
        if (t->input_pos > (size_t)avail) skip = (int)t->input_pos - avail;
        if (skip > 0) start += skip;
        screen_fit(&t->scr, input_y, (int)strlen(prompt), ST_NORMAL, start, avail);
        cursor_col = 1 + (int)strlen(prompt) + (int)t->input_pos - skip;
        if (cursor_col > cols) cursor_col = cols;
    } else if (t->busy) {
        screen_puts(&t->scr, input_y, 0, ST_YELLOW | CS_BOLD,
                    t->status[0] ? t->status : "working", strlen(t->status[0] ? t->status : "working"));
    } else {
        screen_puts(&t->scr, input_y, 0, ST_GRAY,
                    "(chat pane not focused - Alt-1 or Tab returns)", 45);
    }
    if (t->status[0] && !t->busy && t->focus == DS4_TUI_CHAT) {
        int sl = (int)strlen(t->status);
        if (sl < cols - 20)
            screen_puts(&t->scr, input_y, cols - sl, ST_YELLOW, t->status, (size_t)sl);
    }

    screen_printf(&t->scr, rows - 1, 0, ST_GRAY,
                  " Tab/Shift-Tab pane | PgUp/PgDn scroll | 1-4 views | Ctrl-B BP %s | p level | ? help",
                  t->breakpoints ? "ON" : "off");

    screen_flush(&t->scr, input_y + 1,
                 cursor_col > 0 ? cursor_col : 0,
                 cursor_col > 0);
    t->dirty = 0;
    t->last_draw = tui_now();
}

/* --------------------------------------------------------------- history -- */

static void hist_file(char *buf, size_t cap) {
    const char *h = getenv("HOME");
    snprintf(buf, cap, "%s/.ds4_history", h && h[0] ? h : ".");
}

static void tui_hist_load(ds4_tui *t) {
    char path[512];
    hist_file(path, sizeof(path));
    FILE *fp = fopen(path, "r");
    if (!fp) return;
    char line[4096];
    while (fgets(line, sizeof(line), fp) && t->hist_n < TUI_HIST) {
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n) t->history[t->hist_n++] = strdup(line);
    }
    fclose(fp);
}

static void tui_hist_add(ds4_tui *t, const char *s) {
    if (!s || !s[0]) return;
    if (t->hist_n > 0 && !strcmp(t->history[t->hist_n - 1], s)) return;
    if (t->hist_n == TUI_HIST) {
        free(t->history[0]);
        memmove(t->history, t->history + 1, sizeof(t->history[0]) * (TUI_HIST - 1));
        t->hist_n--;
    }
    t->history[t->hist_n++] = strdup(s);
    char path[512];
    hist_file(path, sizeof(path));
    FILE *fp = fopen(path, "a");
    if (fp) { fprintf(fp, "%s\n", s); fclose(fp); }
}

/* ----------------------------------------------------------------- input -- */

static void input_ensure(ds4_tui *t, size_t n) {
    if (n + 1 <= t->input_cap) return;
    size_t cap = t->input_cap ? t->input_cap : 256;
    while (cap < n + 1) cap *= 2;
    char *p = realloc(t->input, cap);
    if (!p) return;
    t->input = p;
    t->input_cap = cap;
}

static void input_insert(ds4_tui *t, const char *s, size_t n) {
    input_ensure(t, t->input_len + n);
    if (t->input_len + n + 1 > t->input_cap) return;
    memmove(t->input + t->input_pos + n, t->input + t->input_pos,
            t->input_len - t->input_pos + 1);
    memcpy(t->input + t->input_pos, s, n);
    t->input_len += n;
    t->input_pos += n;
    t->dirty = 1;
}

static void input_backspace(ds4_tui *t) {
    if (t->input_pos == 0) return;
    memmove(t->input + t->input_pos - 1, t->input + t->input_pos,
            t->input_len - t->input_pos + 1);
    t->input_pos--;
    t->input_len--;
    t->dirty = 1;
}

static void input_delete(ds4_tui *t) {
    if (t->input_pos >= t->input_len) return;
    memmove(t->input + t->input_pos, t->input + t->input_pos + 1,
            t->input_len - t->input_pos);
    t->input_len--;
    t->dirty = 1;
}

static void input_set(ds4_tui *t, const char *s) {
    size_t n = s ? strlen(s) : 0;
    input_ensure(t, n);
    if (n + 1 <= t->input_cap && s) memcpy(t->input, s, n + 1);
    else if (t->input_cap) t->input[0] = '\0';
    t->input_len = n;
    t->input_pos = n;
    t->dirty = 1;
}

static int read_byte(ds4_tui *t) {
    unsigned char c;
    (void)t;
    ssize_t n = read(STDIN_FILENO, &c, 1);
    if (n == 1) return c;
    return -1;
}

/* Escape sequences and bracketed pastes arrive as one write, but stdin is
 * nonblocking: without the wait, a lone ESC byte would split ESC[200~ into
 * ESC followed by typed text. The wait is short enough to keep the key path
 * responsive. */
static int read_byte_wait(ds4_tui *t, int ms) {
    for (int waited = 0; waited <= ms; waited++) {
        int c = read_byte(t);
        if (c >= 0) return c;
        struct timespec ts = { 0, 1000000L };
        nanosleep(&ts, NULL);
    }
    return -1;
}

static tui_key read_key(ds4_tui *t, char *utf8, size_t *ulen) {
    int c = read_byte(t);
    *ulen = 0;
    if (c < 0) return K_NONE;
    if (c == 3) return K_CTRL_C;
    if (c == 4) return K_CTRL_D;
    if (c == 1) return K_CTRL_A;
    if (c == 2) return K_CTRL_B;
    if (c == 5) return K_CTRL_E;
    if (c == 11) return K_CTRL_K;
    if (c == 12) return K_CTRL_L;
    if (c == 21) return K_CTRL_U;
    if (c == 23) return K_CTRL_W;
    if (c == 14) return K_CTRL_N;
    if (c == 16) return K_CTRL_P;
    if (c == 25) return K_CTRL_Y;
    if (c == 9) return K_TAB;
    if (c == 13 || c == 10) return K_ENTER;
    if (c == 127 || c == 8) return K_BACKSPACE;
    if (c == 27) {
        int c2 = read_byte_wait(t, 25);
        if (c2 < 0) return K_ESC;
        if (c2 == '[') {
            int c3 = read_byte_wait(t, 25);
            if (c3 < 0) return K_ESC;
            if (c3 == 'A') return K_UP;
            if (c3 == 'B') return K_DOWN;
            if (c3 == 'C') return K_RIGHT;
            if (c3 == 'D') return K_LEFT;
            if (c3 == 'H') return K_HOME;
            if (c3 == 'F') return K_END;
            if (c3 == 'Z') return K_STAB;
            if (c3 >= '0' && c3 <= '9') {
                int c4 = read_byte_wait(t, 25);
                if (c4 == '~') {
                    if (c3 == '1' || c3 == '7') return K_HOME;
                    if (c3 == '3') return K_DELETE;
                    if (c3 == '4' || c3 == '8') return K_END;
                    if (c3 == '5') return K_PGUP;
                    if (c3 == '6') return K_PGDN;
                } else if (c3 == '2' && c4 == '0') {
                    /* ESC [ 2 0 0 ~ starts a paste, ESC [ 2 0 1 ~ ends one;
                     * a stray end marker is dropped. */
                    int c5 = read_byte_wait(t, 25);
                    if (c5 == '0' || c5 == '1') {
                        if (read_byte_wait(t, 25) == '~')
                            return c5 == '0' ? K_PASTE : K_NONE;
                    }
                    return K_NONE;
                } else if (c4 == ';') {
                    /* Modifier sequences: ESC [ 1 ; 5 A etc. Consume the
                     * final byte and treat as the base key. */
                    int c5 = read_byte_wait(t, 25);
                    (void)c5;
                }
            }
            return K_NONE;
        }
        if (c2 == '1') return K_ALT_1;
        if (c2 == '2') return K_ALT_2;
        if (c2 == '3') return K_ALT_3;
        if (c2 == '4') return K_ALT_4;
        return K_ESC;
    }
    utf8[0] = (char)c;
    *ulen = 1;
    if (c >= 0x80) {
        int need = 0;
        if (c >= 0xC2 && c <= 0xDF) need = 1;
        else if (c >= 0xE0 && c <= 0xEF) need = 2;
        else if (c >= 0xF0 && c <= 0xF4) need = 3;
        for (int i = 0; i < need && *ulen < 8; i++) {
            int r = read_byte(t);
            if (r < 0) break;
            utf8[(*ulen)++] = (char)r;
        }
    }
    return K_CHAR;
}

static void scroll_focus(ds4_tui *t, int delta) {
    if (t->focus == DS4_TUI_CHAT) {
        t->chat_follow = 0;
        t->chat_top += delta;
        if (t->chat_top < 0) t->chat_top = 0;
    } else if (t->focus == DS4_TUI_MESSAGES) {
        t->msg_follow = 0;
        t->msg_top += delta;
        if (t->msg_top < 0) t->msg_top = 0;
    } else if (t->focus == DS4_TUI_HELP) {
        t->help_top += delta;
        if (t->help_top < 0) t->help_top = 0;
    } else {
        t->prof_scroll += delta;
        if (t->prof_scroll < 0) t->prof_scroll = 0;
    }
    t->dirty = 1;
}



/* The focused pane's document, cursor and width. The profiler in the tokens
 * view has no free cursor: its rows are records and Up/Down pick one, so the
 * highlight follows the selection instead. */
static tui_doc *cur_doc(ds4_tui *t) {
    switch (t->focus) {
    case DS4_TUI_PROFILER: return &t->prof;
    case DS4_TUI_MESSAGES: return &t->msg;
    case DS4_TUI_HELP: return &t->help;
    default: return &t->chat;
    }
}

static int *cur_line(ds4_tui *t) {
    switch (t->focus) {
    case DS4_TUI_PROFILER: return &t->cur_prof;
    case DS4_TUI_MESSAGES: return &t->cur_msg;
    case DS4_TUI_HELP: return &t->cur_help;
    default: return &t->cur_chat;
    }
}

static int cur_cols(const ds4_tui *t) {
    switch (t->focus) {
    case DS4_TUI_PROFILER: return t->prof_cols;
    case DS4_TUI_MESSAGES: return t->msg_cols;
    case DS4_TUI_HELP: return t->help_cols;
    default: return t->chat_cols;
    }
}

/* In the tokens view the record selection is the cursor, so the arrow keys
 * keep their meaning there and only the highlight scrolls sideways. */
static int cur_visible(ds4_tui *t) {
    return !(t->focus == DS4_TUI_PROFILER && t->pv == PV_TOKENS);
}

static void cursor_move(ds4_tui *t, int delta) {
    if (!cur_visible(t)) return;
    tui_doc *d = cur_doc(t);
    int *c = cur_line(t);
    const int w = cur_cols(t);
    if (!d || w <= 0) return;
    int n = 0;
    (void)doc_wrap(d, w, &n);
    if (n <= 0) { *c = -1; return; }
    if (*c < 0) *c = delta < 0 ? n - 1 : 0;
    else *c += delta;
    if (*c < 0) *c = 0;
    if (*c > n - 1) *c = n - 1;
    t->reveal_cur = 1;
    t->hoff = 0;
    t->hoff_t = 0;
    t->dirty = 1;
}

static void cursor_edge(ds4_tui *t, int last) {
    if (!cur_visible(t)) return;
    tui_doc *d = cur_doc(t);
    int *c = cur_line(t);
    const int w = cur_cols(t);
    if (!d || w <= 0) return;
    int n = 0;
    (void)doc_wrap(d, w, &n);
    *c = n > 0 ? (last ? n - 1 : 0) : -1;
    t->reveal_cur = 1;
    t->hoff = 0;
    t->hoff_t = 0;
    t->dirty = 1;
}

/* A paste is text, never keystrokes: newlines inside it become spaces, so a
 * multi-line paste lands on one chat line instead of submitting on its first
 * newline and spraying the rest into the next prompt. Control bytes are
 * dropped. */
static void paste_flush(ds4_tui *t) {
    t->pasting = 0;
    if (t->paste_len == 0) {
        free(t->paste);
        t->paste = NULL;
        t->paste_cap = 0;
        return;
    }
    sbuf text;
    memset(&text, 0, sizeof(text));
    for (size_t i = 0; i < t->paste_len; i++) {
        unsigned char c = (unsigned char)t->paste[i];
        if (c == '\r' || c == '\n' || c == '\t') { sb_add(&text, " ", 1); continue; }
        if (c < 0x20 || c == 0x7f) continue;
        sb_add(&text, (const char *)&c, 1);
    }
    if (text.len == 0) {
        ds4_tui_log(t, 0, "paste held no text (%zu bytes dropped)", t->paste_len);
    } else if (t->busy || (t->focus != DS4_TUI_CHAT && !t->readline)) {
        ds4_tui_log(t, 1, "paste of %zu bytes ignored: chat pane is not taking input",
                    text.len);
    } else {
        input_insert(t, text.s, text.len);
        ds4_tui_log(t, 0, "pasted %zu bytes into the chat line", text.len);
    }
    free(text.s);
    free(t->paste);
    t->paste = NULL;
    t->paste_len = 0;
    t->paste_cap = 0;
    t->dirty = 1;
}

/* One byte of a bracketed paste; returns 0 when the input has nothing more to
 * give right now, so a large paste can span several pumps. */
static int paste_step(ds4_tui *t) {
    int c = read_byte_wait(t, 5);
    if (c < 0) return 0;
    if (t->paste_len + 8 > t->paste_cap) {
        size_t cap = t->paste_cap ? t->paste_cap * 2 : 4096;
        char *p = realloc(t->paste, cap);
        if (!p) { t->pasting = 0; return 0; }
        t->paste = p;
        t->paste_cap = cap;
    }
    t->paste[t->paste_len++] = (char)c;
    if (t->paste_len > 262144) {          /* a paste, not a stream */
        paste_flush(t);
        return 0;
    }
    static const char end[] = "\x1b[201~";
    const size_t elen = sizeof(end) - 1;
    if (t->paste_len >= elen && memcmp(t->paste + t->paste_len - elen, end, elen) == 0) {
        t->paste_len -= elen;
        paste_flush(t);
    }
    return 1;
}

static void b64_add(sbuf *b, const char *s, size_t n) {
    static const char tab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = (unsigned)(unsigned char)s[i] << 16;
        if (i + 1 < n) v |= (unsigned)(unsigned char)s[i + 1] << 8;
        if (i + 2 < n) v |= (unsigned char)s[i + 2];
        char out[4];
        out[0] = tab[(v >> 18) & 63];
        out[1] = tab[(v >> 12) & 63];
        out[2] = (char)(i + 1 < n ? tab[(v >> 6) & 63] : '=');
        out[3] = (char)(i + 2 < n ? tab[v & 63] : '=');
        sb_add(b, out, 4);
    }
}

/* OSC 52 rides on one escape sequence, so a copy stays bounded. The caller
 * picks the cap: a pane is a screenful, a whole view can be thousands of rows. */
static void copy_emit(ds4_tui *t, const char *name, const char *data, size_t len,
                      size_t cap) {
    if (len == 0) {
        ds4_tui_log(t, 1, "nothing to copy in the %s", name);
        return;
    }
    size_t n = len;
    const int cut = n > cap;
    if (cut) n = cap;
    sbuf b64;
    memset(&b64, 0, sizeof(b64));
    b64_add(&b64, data, n);
    fputs("\x1b]52;c;", stdout);
    fwrite(b64.s, 1, b64.len, stdout);
    fputc('\a', stdout);
    fflush(stdout);
    ds4_tui_log(t, 0, "copied %s to the clipboard (%zu bytes%s)", name, n,
                cut ? ", truncated" : "");
    ds4_tui_status(t, "copied %s to the clipboard", name);
    free(b64.s);
}

/* Ctrl-Y hands the focused pane to the terminal clipboard over OSC 52. Mouse
 * selection only ever sees the cells currently on screen and loses them as the
 * panes repaint, and the alternate screen never reaches the scrollback, so
 * this is the way to take text out of the UI (tmux needs set-clipboard on). */
static void copy_focused(ds4_tui *t) {
    const char *name = t->focus == DS4_TUI_CHAT ? "chat pane" :
                       t->focus == DS4_TUI_PROFILER ? "profiler pane" :
                       t->focus == DS4_TUI_MESSAGES ? "console pane" : "help pane";
    sbuf text;
    memset(&text, 0, sizeof(text));
    if (t->focus == DS4_TUI_PROFILER) {
        /* The profiler scrolls a wrapped doc, so copy what is on screen. */
        int n = 0;
        const int w = t->prof_cols > 0 ? t->prof_cols : 1;
        const vis_line *lines = doc_wrap(&t->prof, w, &n);
        int first = t->prof_scroll;
        if (first > n - 1) first = n - 1;
        if (first < 0) first = 0;
        for (int i = first; i < first + t->prof_rows && i < n; i++) {
            sb_add(&text, t->prof.s + lines[i].off, lines[i].len);
            sb_add(&text, "\n", 1);
        }
    } else {
        tui_doc *d = t->focus == DS4_TUI_CHAT ? &t->chat :
                     t->focus == DS4_TUI_MESSAGES ? &t->msg : &t->help;
        size_t take = d->len < 131072 ? d->len : 131072;   /* OSC 52 is small */
        if (take) sb_add(&text, d->s, take);
    }
    copy_emit(t, name, text.s, text.len, 131072);
    free(text.s);
}

/* 'Y' takes the whole view rather than the window: the tokens view is paged and
 * every view is clipped to the pane height, so a visible copy loses records.
 * Render the view once into a scratch doc with a viewport tall enough to hold
 * all of it, then hand the live doc back untouched. */
static void copy_prof_all(ds4_tui *t) {
    tui_doc live = t->prof;
    const int live_rows = t->prof_rows;
    const int live_page = t->page;
    memset(&t->prof, 0, sizeof(t->prof));
    t->prof_rows = t->list_n + 16;   /* now one page holds every record */
    t->page = 0;
    build_profiler(t);
    tui_doc full = t->prof;
    t->prof = live;
    t->prof_rows = live_rows;
    t->page = live_page;
    t->sel_off_valid = 0;    /* the offset pointed into the scratch doc */
    copy_emit(t, "whole profiler view", full.s, full.len, 1 << 20);
    free(full.s);
    free(full.st);
    free(full.wrap);
}

/* Walk the token-detail record by adjacency in seq order: the pointer moved
 * sel without moving sel_seq before, so sel_meta() resolved the new index
 * right back — the arrows were navigating nothing. Direction is derived from
 * the neighbours' seqs, so no list-ordering assumption is needed. */
static void tokens_step(ds4_tui *t, int older) {
    if (t->list_n <= 0 || !t->have_sel) { list_refresh(t, 1); if (t->list_n <= 0) return; }
    uint64_t cur = t->sel_seq;
    uint64_t want = 0;
    int found = 0;
    for (int i = 0; i < t->list_n; i++) {
        const uint64_t s = t->list[i].seq;
        if (older) {
            if (s >= cur) continue;
            if (!found || s > want) { want = s; found = 1; }
        } else {
            if (s <= cur) continue;
            if (!found || s < want) { want = s; found = 1; }
        }
    }
    if (!found) {
        if (!older) t->token_follow = 1;   /* already at the newest: resume live */
        return;
    }
    t->token_follow = older ? 0 : t->token_follow;
    t->sel_seq = want;
    t->have_sel = 1;
    t->dirty = 1;
}

static void handle_key(ds4_tui *t, tui_key k, const char *utf8, size_t ulen) {
    /* Global pane switching. */
    if (k == K_TAB || k == K_STAB) {
        int f = (int)t->focus + (k == K_TAB ? 1 : -1);
        if (f < 0) f = DS4_TUI_PANE_COUNT - 1;
        if (f >= DS4_TUI_PANE_COUNT) f = 0;
        t->focus = (ds4_tui_focus)f;
        t->hoff = 0;
        t->hoff_t = 0;
        t->dirty = 1;
        return;
    }
    if (k == K_ALT_1) { t->focus = DS4_TUI_CHAT; t->dirty = 1; return; }
    if (k == K_ALT_2) { t->focus = DS4_TUI_PROFILER; t->dirty = 1; return; }
    if (k == K_ALT_3) { t->focus = DS4_TUI_MESSAGES; t->dirty = 1; return; }
    if (k == K_ALT_4) { t->focus = DS4_TUI_HELP; t->dirty = 1; return; }
    if (k == K_CTRL_L) { t->dirty = 1; return; }
    if (k == K_CTRL_Y) { copy_focused(t); return; }
    if (k == K_CTRL_B) {
        t->breakpoints = !t->breakpoints;
        if (t->paused) t->paused = 0;
        ds4_tui_status(t, t->breakpoints
                       ? "breakpoints on: pauses after each token/chunk"
                       : "breakpoints off");
        ds4_tui_log(t, 0, "breakpoints %s", t->breakpoints ? "on" : "off");
        return;
    }
    if (t->paused && k == K_CHAR && ulen == 1) {
        char c = utf8[0];
        if (c == ' ' || c == 'c') { t->paused = 0; t->status[0] = '\0'; t->dirty = 1; return; }
        if (c == 'b') {
            t->breakpoints = 0;
            t->paused = 0;
            t->status[0] = '\0';
            t->dirty = 1;
            return;
        }
    }

    /* The floating timeline owns the keyboard while it is up: scrolling the
     * pane behind it would look like the overlay is moving. */
    if (t->tl_open) {
        const int page = t->scr.rows > 8 ? t->scr.rows - 6 : 4;
        const int ch = (k == K_CHAR && ulen == 1) ? (unsigned char)utf8[0] : 0;
        if (k == K_ESC || ch == 't' || ch == 'q') {
            t->tl_open = 0;
        } else if (k == K_PGUP) {
            t->tl_scroll -= page;
            if (t->tl_scroll < 0) t->tl_scroll = 0;
        } else if (k == K_PGDN) {
            t->tl_scroll += page;
        } else if (k == K_UP) {
            if (t->tl_scroll > 0) t->tl_scroll--;
        } else if (k == K_DOWN) {
            t->tl_scroll++;
        } else if (k == K_HOME) {
            t->tl_scroll = 0;
        } else if (k == K_END) {
            t->tl_scroll = 1 << 20;
        } else if (k == K_LEFT || k == K_RIGHT || ch == '+' || ch == '=' ||
                   ch == '-' || ch == '_' || ch == '0' || ch == 'g') {
            const uint32_t wall = t->tl.wall_us ? t->tl.wall_us : 1u;
            uint32_t v = t->tl_v_us ? t->tl_v_us : wall;
            uint32_t v0 = t->tl_v0_us;
            if (k == K_LEFT || k == K_RIGHT) {
                const uint32_t step = v / 4 ? v / 4 : 1u;
                if (k == K_LEFT) v0 = v0 > step ? v0 - step : 0;
                else v0 = v0 + step;
            } else if (ch == '0' || ch == 'g') {
                v = wall;
                v0 = 0;
            } else if (ch == '+' || ch == '=') {
                const uint32_t nv = v / 2 > 500u ? v / 2 : 500u;
                v0 = v0 + (v - nv) / 2;
                v = nv;
            } else {
                v = v > wall / 2 ? wall : v * 2;
                v0 = v0 > (v - (v / 2)) / 2 ? v0 - (v - v / 2) / 4 : 0;
            }
            if (v > wall) v = wall;
            if (v0 + v > wall) v0 = wall - v;
            t->tl_v0_us = v0;
            t->tl_v_us = v;
        } else if (k == K_CTRL_Y) {
            copy_emit(t, "token timeline", t->tl_doc.s, t->tl_doc.len, 1 << 20);
        }
        t->dirty = 1;
        return;
    }

    if (t->focus == DS4_TUI_PROFILER) {
        if (k == K_LEFT || k == K_ESC) {
            if (t->pv == PV_TOKENS) {
                tokens_step(t, 1);   /* one record older; the detail follows */
                if (k == K_ESC && !t->token_follow) return;
                if (k == K_ESC) { t->pv = PV_OVERVIEW; t->dirty = 1; }
            } else if (t->pv != PV_OVERVIEW) {
                t->pv = PV_OVERVIEW;
                t->dirty = 1;
            }
            return;
        }
        if (k == K_RIGHT) {
            if (t->pv == PV_TOKENS) tokens_step(t, 0);
            return;
        }
        if (k == K_END) {
            if (t->pv == PV_TOKENS) {
                t->token_follow = 1;   /* snap live to the newest record */
                t->dirty = 1;
            }
            return;
        }
        if (k == K_ENTER) {
            if (t->pv == PV_TOKENS) {
                /* Enter re-opens the selected record: fresh events/experts
                 * snapshot, reset scroll. Same key the old detail view used,
                 * now meaning "reload this one". */
                const ds4_prof_record_meta *m = sel_meta(t);
                if (m) detail_open(t, m->seq);
            }
            return;
        }
        if (k >= K_CHAR && ulen == 1) {
            char c = utf8[0];
            if (c >= '1' && c <= '4') {
                t->pv = (prof_view)(c - '1');
                t->prof_scroll = 0;
                t->cur_prof = -1;
                t->hoff = 0;
                t->hoff_t = 0;
                t->cur_help = -1;   /* the card now explains another view */
                t->help_top = 0;
                if (t->pv == PV_TOKENS) {
                    t->token_follow = 1;   /* entering the view: newest record */
                    list_refresh(t, 1);
                }
                t->dirty = 1;
                return;
            }
            if (c == 'f') {
                t->kind_filter = (t->kind_filter + 1) % 3;
                t->list_n = 0;
                t->list_frozen = 1;
                list_refresh(t, 1);
                t->page = 0;
                t->prof_scroll = 0;
                t->cur_prof = -1;
                t->cur_help = -1;
                t->help_top = 0;
                ds4_tui_log(t, 0, "records filter: %s only (%d shown)",
                            kind_filter_name(t), t->list_n);
                t->dirty = 1;
                return;
            }
            if (c == 'u') {
                list_refresh(t, 1);
                ds4_tui_log(t, 0, "records refreshed (%d shown)", t->list_n);
                t->dirty = 1;
                return;
            }
            if (c == '[') { scroll_focus(t, -10); return; }
            if (c == ']') { scroll_focus(t, 10); return; }
            if (c == 'p') {
                ds4_prof_profile_level lv = (ds4_prof_profile_level)(t->profile + 1);
                if (lv > DS4_PROF_PROFILE_VERBOSE) lv = DS4_PROF_PROFILE_BASIC;
                ds4_tui_set_profile(t, lv);
                t->dirty = 1;
                return;
            }
            if (c == 'r') {
                ds4_profiler_reset_timing();
                ds4_profiler_reset_locality();
                t->h_n = 0;
                t->h_head = 0;
                ds4_tui_log(t, 0, "profiler aggregates reset");
                t->dirty = 1;
                return;
            }
            if (c == 't' && t->pv == PV_TOKENS) {
                t->tl_open = 1;
                t->tl_scroll = 0;
                t->tl_v0_us = 0;
                t->tl_v_us = 0;
                t->dirty = 1;
                return;
            }
            if (c == 'g') { t->prof_scroll = 0; t->dirty = 1; return; }
            if (c == 'G') { t->prof_scroll = 1 << 20; t->dirty = 1; return; }
            if (c == 'Y') { copy_prof_all(t); return; }
            if (c == '?') {     /* the help card holds the key map */
                t->focus = DS4_TUI_HELP;
                t->dirty = 1;
                return;
            }
        }
        /* One detail page at a time now: the pane has no record cursor, so
         * every scroll-ish key scrolls and record walking stays on Left/Right,
         * where it belongs. */
        if (k == K_UP) { scroll_focus(t, -1); return; }
        if (k == K_DOWN) { scroll_focus(t, 1); return; }
        if (k == K_PGUP) { scroll_focus(t, -10); return; }
        if (k == K_PGDN) { scroll_focus(t, 10); return; }
        if (k == K_HOME) { t->prof_scroll = 0; t->dirty = 1; return; }
        if (k == K_END) {
            if (t->pv == PV_TOKENS) t->token_follow = 1;
            else t->prof_scroll = 1 << 20;
            t->dirty = 1;
            return;
        }
        return;
    }
    if (t->focus == DS4_TUI_MESSAGES) {
        if (k == K_UP) cursor_move(t, -1);
        else if (k == K_DOWN) cursor_move(t, 1);
        else if (k == K_PGUP) scroll_focus(t, -10);
        else if (k == K_PGDN) scroll_focus(t, 10);
        else if (k == K_HOME) cursor_edge(t, 0);
        else if (k == K_END) cursor_edge(t, 1);
        else if (k == K_LEFT || k == K_ESC) { t->focus = DS4_TUI_CHAT; t->dirty = 1; }
        else if (k == K_CHAR && ulen == 1 && utf8[0] == '?') {
            t->focus = DS4_TUI_HELP;
            t->dirty = 1;
        }
        return;
    }
    if (t->focus == DS4_TUI_HELP) {
        if (k == K_UP) cursor_move(t, -1);
        else if (k == K_DOWN) cursor_move(t, 1);
        else if (k == K_PGUP) scroll_focus(t, -10);
        else if (k == K_PGDN) scroll_focus(t, 10);
        else if (k == K_HOME) cursor_edge(t, 0);
        else if (k == K_END) cursor_edge(t, 1);
        else if (k == K_LEFT || k == K_ESC) { t->focus = DS4_TUI_CHAT; t->dirty = 1; }
        return;
    }

    /* Chat pane. */
    if (k == K_PGUP) { scroll_focus(t, -10); return; }
    if (k == K_PGDN) { scroll_focus(t, 10); return; }
    if (k == K_CTRL_P) { cursor_move(t, -1); return; }
    if (k == K_CTRL_N) { cursor_move(t, 1); return; }
    if (k == K_HOME) { cursor_edge(t, 0); return; }
    if (k == K_END) { cursor_edge(t, 1); return; }
    if (k == K_CTRL_U) { scroll_focus(t, -10); return; }
    if (k == K_CTRL_D) {
        if (!t->readline || t->input_len == 0) { t->eof = 1; return; }
        input_delete(t);
        return;
    }
    if (t->busy) return;

    if (k == K_CHAR) { input_insert(t, utf8, ulen); return; }
    if (k == K_BACKSPACE) { input_backspace(t); return; }
    if (k == K_DELETE) { input_delete(t); return; }
    if (k == K_LEFT) { if (t->input_pos) t->input_pos--; t->dirty = 1; return; }
    if (k == K_RIGHT) { if (t->input_pos < t->input_len) t->input_pos++; t->dirty = 1; return; }
    if (k == K_CTRL_A) { t->input_pos = 0; t->dirty = 1; return; }
    if (k == K_CTRL_E) { t->input_pos = t->input_len; t->dirty = 1; return; }
    if (k == K_CTRL_K) {
        t->input_len = t->input_pos;
        if (t->input) t->input[t->input_len] = '\0';
        t->dirty = 1;
        return;
    }
    if (k == K_CTRL_W) {
        while (t->input_pos > 0 && t->input[t->input_pos - 1] == ' ') input_backspace(t);
        while (t->input_pos > 0 && t->input[t->input_pos - 1] != ' ') input_backspace(t);
        return;
    }
    if (k == K_UP || k == K_DOWN) {
        if (t->hist_n == 0) return;
        if (k == K_UP) {
            if (t->hist_pos < t->hist_n) t->hist_pos++;
            input_set(t, t->history[t->hist_n - t->hist_pos]);
        } else {
            if (t->hist_pos > 0) t->hist_pos--;
            input_set(t, t->hist_pos ? t->history[t->hist_n - t->hist_pos] : "");
        }
        return;
    }
    if (k == K_ENTER) {
        if (t->readline) t->submitted = 1;
        return;
    }
    if (k == K_ESC) return;
}

/* ---------------------------------------------------------------- public -- */


/* Synthetic rows for smoke tests (DS4_TUI_FAKE=1). They exercise the same
 * record/stage/event APIs the engine uses, so view bugs show up without a
 * model load. */
static void tui_fake_feed(ds4_tui *t) {
    ds4_tui_chat_role(t, 2, "system");
    ds4_tui_chat_append(t, "fake feed: no model loaded; profiler data is synthetic", strlen("fake feed: no model loaded; profiler data is synthetic"), 0);
    ds4_tui_chat_newline(t);
    ds4_tui_chat_role(t, 0, "you");
    ds4_tui_chat_append(t, "show me where the token time goes", strlen("show me where the token time goes"), 0);
    ds4_tui_chat_newline(t);
    ds4_tui_chat_role(t, 1, "assistant");
    ds4_tui_chat_append(t, "Looking at the stage rows: ", strlen("Looking at the stage rows: "), 1);
    ds4_tui_chat_append(t, "attention and routed experts dominate.", strlen("attention and routed experts dominate."), 0);
    ds4_tui_chat_newline(t);
    for (int i = 0; i < 24; i++) {
        const int n = 60 + (i % 5) * 4;
        const int refill = (i % 3) == 0;
        ds4_profiler_token_begin_ex(DS4_PREC_DECODE_TOKEN, 100 + i, n, 1);
        ds4_profiler_note_stage("decode", "router", 1, n, 1,
                                (2 + i % 3) * 100000ull, 30000, 0, 0);
        ds4_profiler_note_stage("decode", "q_path", 1, n, 1,
                                (4 + i % 4) * 100000ull, 50000, 0, 0);
        ds4_profiler_note_stage("decode", "kv_path", 1, n, 1,
                                (3 + i % 3) * 100000ull, 40000, 0, 0);
        ds4_profiler_note_stage("decode", "attn_output", 1, n, 1,
                                (5 + i % 6) * 100000ull, 60000, 0, 0);
        ds4_profiler_note_stage("decode", "shared_gate_up", 1, n, 1,
                                (6 + i % 5) * 100000ull, 70000, 0, 0);
        ds4_profiler_note_stage("decode", "routed_moe", 1, n, 1,
                                (refill ? 45 : 18 + i % 9) * 100000ull,
                                (refill ? 8 : 3) * 100000ull,
                                (refill ? 30 : 10) * 100000ull,
                                refill ? 137000000ull : 0);
        ds4_profiler_note_stage("decode", "shared_down", 1, n, 1,
                                (4 + i % 4) * 100000ull, 50000, 0, 0);
        ds4_profiler_note_stage("decode", "attn_hc_post", 1, n, 1,
                                (2 + i % 2) * 100000ull, 20000, 0, 0);
        ds4_profiler_note_stage("decode", "ffn_hc_post", 1, n, 1,
                                (2 + i % 2) * 100000ull, 20000, 0, 0);
        /* One stage from each remaining category through the same step path the
         * engine uses, so the fake capture exercises every row the cost table
         * can print: gpu, transfer, wait and host. */
        ds4_profiler_note_step(DS4_PSTEP_DEV_ATTN_SCORE,
                               (7 + i % 3) * 100000ull, 1, 0);
        ds4_profiler_note_step(DS4_PSTEP_XFER_EXPERT_SSD,
                               (refill ? 6 : 1) * 100000ull, 1,
                               refill ? 137000000ull : 0);
        ds4_profiler_note_step(DS4_PSTEP_WAIT_UPLOAD,
                               (refill ? 9 : 2) * 100000ull, 1, 0);
        ds4_profiler_note_step(DS4_PSTEP_HOST_SAMPLE,
                               (1 + i % 2) * 100000ull, 1, 0);
        for (int e = 0; e < 6; e++) {
            ds4_profiler_trace_event(DS4_PEV_ROUTE, 1, (uint16_t)((i * 6 + e) % 256), 0, 0);
            ds4_profiler_trace_expert(1, (uint16_t)((i * 6 + e) % 256),
                                      refill && e == 0 ? DS4_PTRACE_SRC_SSD : DS4_PTRACE_SRC_POOL,
                                      0xFF, 0, refill && e == 0 ? 6750000u : 0);
        }
        ds4_profiler_trace_event(DS4_PEV_XFER_EXPERT_START, 1, (uint16_t)(i % 256), 0, 6750000);
        ds4_profiler_trace_event(DS4_PEV_XFER_EXPERT_END, 1, (uint16_t)(i % 256), 0, 6750000);
        ds4_profiler_trace_event(DS4_PEV_SAMPLE, 0, (uint16_t)(100 + i), 0, 0);
        ds4_profiler_token_end(1);
        char line[64];
        snprintf(line, sizeof(line), "token %d", i);
        ds4_tui_chat_append(t, line, strlen(line), 0);
        ds4_tui_chat_newline(t);
    }
    /* Wide and combining glyphs must not shift the right border. */
    static const char wide[] = "wide glyphs: \xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c"
                               " \xe2\x86\x92 ok \xe2\x9c\x93 e\xcc\x81";
    ds4_tui_chat_append(t, wide, sizeof(wide) - 1, 0);
    ds4_tui_chat_newline(t);
    ds4_tui_log(t, 0, "fake feed: 24 decode records with 9 stages and 6 experts each");
}

static int env_int(const char *name, int def, int lo, int hi) {
    const char *v = getenv(name);
    if (!v || !v[0]) return def;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    if (end == v) return def;
    if (n < lo) n = lo;
    if (n > hi) n = hi;
    return (int)n;
}

ds4_tui *ds4_tui_create(void) {
    if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) return 0;
    const char *env = getenv("DS4_TUI");
    if (env && (env[0] == '0' || !strcmp(env, "off"))) return 0;
    setlocale(LC_CTYPE, "");
    ds4_tui *t = calloc(1, sizeof(*t));
    if (!t) return 0;
    t->saved_stderr = dup(STDERR_FILENO);
    t->pipe_r = t->pipe_w = -1;
    int pfd[2];
    if (pipe(pfd) == 0) {
        t->pipe_r = pfd[0];
        t->pipe_w = pfd[1];
        fcntl(t->pipe_r, F_SETFL, fcntl(t->pipe_r, F_GETFL, 0) | O_NONBLOCK);
#if defined(F_SETPIPE_SZ)
        fcntl(t->pipe_w, F_SETPIPE_SZ, 1 << 20);
#endif
        dup2(t->pipe_w, STDERR_FILENO);
    }
    if (!term_init(t)) {
        if (t->pipe_w >= 0) close(t->pipe_w);
        if (t->pipe_r >= 0) close(t->pipe_r);
        if (t->saved_stderr >= 0) close(t->saved_stderr);
        free(t);
        return 0;
    }
    t->active = 1;
    t->focus = DS4_TUI_CHAT;
    t->chat_follow = 1;
    t->msg_follow = 1;
    t->profile = DS4_PROF_PROFILE_ADVANCED;
    ds4_profiler_set_profile(DS4_PROF_PROFILE_ADVANCED);
    t->pv = PV_OVERVIEW;
    /* A slow software-rendered terminal wants fewer full frames; the frame
     * diff makes each one cheap, but the emulator still pays per frame. */
    t->frame_iv = 1.0 / (double)env_int("DS4_TUI_FPS", 10, 1, 60);
    t->scr.sync = env_int("DS4_TUI_SYNC", 0, 0, 1);
    t->sel = 0;
    t->kind_filter = 0;      /* decode only until the reader asks for more */
    snprintf(t->prompt, sizeof(t->prompt), "ds4> ");
    tui_hist_load(t);
    ds4_profiler_set_record_enabled(1);
    ds4_profiler_set_stage_capture(1);
    t->records_enabled = 1;
    term_size(t);
    ds4_tui_log(t, 3, "ds4 terminal UI: chat, live profiler, console and help. Tab cycles panes, Alt-1..4 jumps, ? opens help.");
    if (getenv("DS4_TUI_FAKE")) tui_fake_feed(t);
    ds4_tui_redraw(t);
    return t;
}

void ds4_tui_destroy(ds4_tui *t) {
    if (!t) return;
    drain_stderr(t);
    term_done(t);
    t->active = 0;
    free(t->chat.s); free(t->chat.st); free(t->chat.wrap);
    free(t->msg.s); free(t->msg.st); free(t->msg.wrap);
    free(t->help.s); free(t->help.st); free(t->help.wrap);
    free(t->prof.s); free(t->prof.st); free(t->prof.wrap);
    free(t->detail_events);
    free(t->detail_experts);
    screen_drop_prev(&t->scr);
    free(t->scr.cells);
    free(t->input);
    free(t->paste);
    free(t->view);
    for (int i = 0; i < t->hist_n; i++) free(t->history[i]);
    if (t->pipe_r >= 0) close(t->pipe_r);
    free(t);
}

int ds4_tui_active(const ds4_tui *t) { return t && t->active; }

void ds4_tui_chat_role(ds4_tui *t, int role, const char *label) {
    if (!t) return;
    if (role == 0) t->chat_follow = 1;
    if (t->chat.len && t->chat.s[t->chat.len - 1] != '\n') doc_nl(&t->chat);
    unsigned char st = role == 0 ? ST_USER : role == 1 ? ST_ASSISTANT : ST_YELLOW;
    doc_puts(&t->chat, label ? label : (role == 0 ? "you" : role == 1 ? "assistant" : "system"), st);
    doc_puts(&t->chat, "\n", ST_NORMAL);
    t->dirty = 1;
}

void ds4_tui_chat_append(ds4_tui *t, const char *text, size_t len, int think) {
    if (!t || !text || len == 0) return;
    doc_putn(&t->chat, text, len, think ? ST_DIM : ST_NORMAL);
    t->dirty = 1;
}

void ds4_tui_chat_newline(ds4_tui *t) {
    if (!t) return;
    if (t->chat.len && t->chat.s[t->chat.len - 1] != '\n') doc_nl(&t->chat);
    t->dirty = 1;
}

static void msg_add(ds4_tui *t, int level, const char *text) {
    static const unsigned char st[] = {ST_GRAY, ST_YELLOW, ST_RED, ST_CYAN};
    char stamp[16];
    time_t now = time(NULL);
    struct tm tmv;
    localtime_r(&now, &tmv);
    strftime(stamp, sizeof(stamp), "%H:%M:%S", &tmv);
    doc_printf(&t->msg, ST_GRAY, "%s ", stamp);
    doc_puts(&t->msg, text, st[level < 0 ? 0 : (level > 3 ? 3 : level)]);
    if (!text[0] || text[strlen(text) - 1] != '\n') doc_nl(&t->msg);
    t->dirty = 1;
}

void ds4_tui_log(ds4_tui *t, int level, const char *fmt, ...) {
    if (!t) return;
    char tmp[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    /* Captured stderr may contain embedded newlines: keep each line. */
    char *save = NULL;
    for (char *line = strtok_r(tmp, "\n", &save); line; line = strtok_r(NULL, "\n", &save))
        msg_add(t, level, line);
    if (!tmp[0]) msg_add(t, level, "");
}

void ds4_tui_status(ds4_tui *t, const char *fmt, ...) {
    if (!t) return;
    char next[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(next, sizeof(next), fmt, ap);
    va_end(ap);
    if (strcmp(next, t->status) != 0) {
        memcpy(t->status, next, sizeof(t->status));
        t->dirty = 1;
    }
}

void ds4_tui_set_busy(ds4_tui *t, int busy, const char *what) {
    if (!t) return;
    const int was = t->busy;
    t->busy = busy ? 1 : 0;
    if (!busy) t->list_frozen = 0;
    if (busy) ds4_tui_status(t, "working: %s  (Ctrl-C stops)", what ? what : "generation");
    else t->status[0] = '\0';
    t->dirty = 1;
    /* A turn boundary is a discrete user action, and the first engine progress
     * event can be seconds away (first prefill chunk: layer reads, graph
     * warm-up). Draw it now, otherwise the pane keeps showing the prompt the
     * user just typed and the UI reads as hung. */
    if (t->busy != was) ds4_tui_redraw(t);
}

void ds4_tui_pump(ds4_tui *t) {
    if (!t || !t->active) return;
    drain_stderr(t);
    if (t->irq && t->irq(t->irq_ud)) {
        if (t->readline) {
            if (t->irq_clear) t->irq_clear(t->irq_ud);
            input_set(t, "");
            t->hist_pos = 0;
            ds4_tui_status(t, "interrupted");
        } else {
            /* Busy: leave the flag set so the generation loop sees it. */
            ds4_tui_status(t, "stopping generation (Ctrl-C)");
        }
    }
    int keys = 0;
    for (int guard = 0; guard < 64; guard++) {
        char utf8[8];
        size_t ul = 0;
        tui_key k = read_key(t, utf8, &ul);
        if (k == K_NONE) break;
        keys++;
        if (k == K_CTRL_C) {
            /* With ISIG the signal also arrives; clearing here makes the idle
             * prompt behave like the classic REPL. */
            if (t->readline) { input_set(t, ""); t->hist_pos = 0; }
            continue;
        }
        if (k == K_PASTE) {
            /* The bytes after the marker are text, not keys: stop decoding
             * and let the drain below take them. */
            t->pasting = 1;
            t->paste_len = 0;
            break;
        }
        handle_key(t, k, utf8, ul);
        if (t->submitted || t->eof) break;
    }
    /* A paste is drained outside the key loop: the bytes are text, and a big
     * one can arrive over several pumps. */
    while (t->pasting && paste_step(t)) { }
    const double now = tui_now();
    if (now - t->last_size_check >= 0.10) {
        t->last_size_check = now;
        struct winsize ws;
        if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
            if ((int)ws.ws_row != t->rows || (int)ws.ws_col != t->cols) {
                t->rows = ws.ws_row;
                t->cols = ws.ws_col;
                t->resize_at = now;
                t->dirty = 1;
            }
        }
    }
    if (now - t->last_refresh >= 0.50) t->dirty = 1;   /* profiler tick */
    if (t->slide) t->dirty = 1;                       /* cursor row slides */
    if (!t->dirty) return;
    /* The terminal reflows rows on resize; painting while it settles leaves a
     * half-cleared screen, so skip frames for a beat after the size changed. */
    if (now - t->resize_at < 0.06 && keys == 0) return;
    /* Keystrokes draw at once (that is what "reactive" means); streaming data
     * is capped so the terminal is not asked for more frames than it can show. */
    if (keys == 0 && now - t->last_draw < t->frame_iv) return;
    ds4_tui_redraw(t);
}

void ds4_tui_set_interrupt(ds4_tui *t, int (*requested)(void *),
                           void (*clear)(void *), void *ud) {
    if (!t) return;
    t->irq = requested;
    t->irq_clear = clear;
    t->irq_ud = ud;
}

void ds4_tui_set_profile(ds4_tui *t, ds4_prof_profile_level lv) {
    if (!t) return;
    if (lv < DS4_PROF_PROFILE_BASIC || lv > DS4_PROF_PROFILE_VERBOSE) return;
    t->profile = (int)lv;
    ds4_profiler_set_profile(lv);
    ds4_tui_log(t, 1, "profile %s: %s", ds4_profiler_profile_name(lv),
                lv == DS4_PROF_PROFILE_VERBOSE
                    ? "per-stage boundaries measured (their device syncs inflate times)"
                    : lv == DS4_PROF_PROFILE_BASIC
                        ? "rates only: token list, wall clock, no per-record sweeps"
                        : "full records: devices, counters, experts, no stage syncs");
}

ds4_prof_profile_level ds4_tui_get_profile(const ds4_tui *t) {
    return t ? (ds4_prof_profile_level)t->profile : DS4_PROF_PROFILE_ADVANCED;
}

void ds4_tui_set_breakpoints(ds4_tui *t, int on) {
    if (!t) return;
    t->breakpoints = on ? 1 : 0;
    if (t->breakpoints)
        ds4_tui_log(t, 1, "breakpoints on: pauses after each token/chunk (Ctrl-B toggles)");
}

int ds4_tui_breakpoints(const ds4_tui *t) { return t && t->breakpoints; }

void ds4_tui_breakpoint(ds4_tui *t, const char *label) {
    if (!t || !t->active || !t->breakpoints || t->paused) return;
    t->paused = 1;
    ds4_tui_status(t, "BREAKPOINT %s - Space continue, b off, Ctrl-C stop",
                   label ? label : "");
    t->dirty = 1;
    while (t->active && t->paused) {
        ds4_tui_pump(t);
        if (t->irq && t->irq(t->irq_ud)) break;
        struct pollfd p = { STDIN_FILENO, POLLIN, 0 };
        (void)poll(&p, 1, 50);
    }
    t->paused = 0;
    t->status[0] = '\0';
    t->dirty = 1;
}

char *ds4_tui_readline(ds4_tui *t, const char *prompt) {
    if (!t) return NULL;
    t->readline = 1;
    t->submitted = 0;
    t->eof = 0;
    t->focus = DS4_TUI_CHAT;
    t->hist_pos = 0;
    input_set(t, "");
    if (prompt) snprintf(t->prompt, sizeof(t->prompt), "%s", prompt);
    t->status[0] = '\0';
    t->dirty = 1;
    for (;;) {
        ds4_tui_pump(t);
        if (t->submitted) {
            t->submitted = 0;
            t->readline = 0;
            char *out = strdup(t->input ? t->input : "");
            tui_hist_add(t, out);
            input_set(t, "");
            return out;
        }
        if (t->eof) {
            t->eof = 0;
            t->readline = 0;
            return NULL;
        }
        struct pollfd p = { STDIN_FILENO, POLLIN, 0 };
        (void)poll(&p, 1, 100);
    }
}
