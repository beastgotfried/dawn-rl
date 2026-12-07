/*
 * dawn_fast.c — Unified Apple Silicon (BNNS AMX/SME2 + ARM64 NEON) native accelerator
 * for the Dawn-RL 20 Hz HCR1 live decision pipeline.
 *
 * Provides:
 *   1. Direct-to-Model BNNS FP32 inference for HudImpalaActorCritic (~340-410 us, <1e-6 parity)
 *   2. Single-pass NEON separable-tent HUD preprocessing (1200x540 RGB888 -> scene/fuel/rpm CHW)
 *   3. Fast C/NEON RaceVision state patch L1 matching with early exit + packed glyph OCR
 *   4. Fast C/NEON Pose + Wheel + Ground visual reward measurement
 *   5. Direct zero-copy raw-frame -> history ring -> BNNS forward pipeline
 */

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Separable Bilinear / Antialiased Tent Resampler (matches Pillow BILINEAR)
 * ============================================================================ */

typedef struct {
    int out_len;
    int in_len;
    int max_taps;
    int *starts;     /* [out_len] */
    int *counts;     /* [out_len] */
    float *weights;  /* [out_len * max_taps] */
} ResamplePlan;

static void resample_plan_free(ResamplePlan *p) {
    if (!p) return;
    free(p->starts);
    free(p->counts);
    free(p->weights);
    memset(p, 0, sizeof(*p));
}

/* Exact Pillow ImagingResampleHorizontal/Vertical tent filter (support = 1.0) */
static int resample_plan_init(ResamplePlan *p, int in_len, int out_len) {
    memset(p, 0, sizeof(*p));
    p->in_len = in_len;
    p->out_len = out_len;
    double scale = (double)in_len / (double)out_len;
    double filter_scale = scale > 1.0 ? scale : 1.0;
    double support = 1.0 * filter_scale;
    int max_taps = (int)ceil(support) * 2 + 2;
    p->max_taps = max_taps;
    p->starts = (int *)malloc((size_t)out_len * sizeof(int));
    p->counts = (int *)malloc((size_t)out_len * sizeof(int));
    p->weights = (float *)calloc((size_t)out_len * (size_t)max_taps, sizeof(float));
    if (!p->starts || !p->counts || !p->weights) {
        resample_plan_free(p);
        return -1;
    }
    double inv_fscale = 1.0 / filter_scale;
    for (int i = 0; i < out_len; ++i) {
        double center = (i + 0.5) * scale;
        int xmin = (int)floor(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)floor(center + support + 0.5);
        if (xmax > in_len) xmax = in_len;
        int count = xmax - xmin;
        if (count < 1) {
            xmin = xmin >= in_len ? in_len - 1 : xmin;
            count = 1;
        }
        p->starts[i] = xmin;
        p->counts[i] = count;
        float *w = p->weights + (size_t)i * (size_t)max_taps;
        double wsum = 0.0;
        for (int k = 0; k < count; ++k) {
            double x = fabs(((xmin + k) + 0.5 - center) * inv_fscale);
            double wt = x < 1.0 ? (1.0 - x) : 0.0;
            w[k] = (float)wt;
            wsum += wt;
        }
        if (wsum > 0.0) {
            float inv_sum = (float)(1.0 / wsum);
            for (int k = 0; k < count; ++k) w[k] *= inv_sum;
        } else {
            w[0] = 1.0f;
            p->counts[i] = 1;
        }
    }
    return 0;
}

static inline uint8_t clamp_u8(float v) {
    int iv = (int)(v + 0.5f);
    if (iv < 0) return 0;
    if (iv > 255) return 255;
    return (uint8_t)iv;
}

/* Resample RGB888 ROI [src_y0..src_y0+in_h, src_x0..src_x0+in_w] from full frame
 * (stride src_stride bytes) to planar CHW uint8 [3, out_h, out_w] OR packed HWC. */
static void resample_rgb_roi(
    const uint8_t *restrict src_full,
    int src_stride,
    int src_x0, int src_y0,
    const ResamplePlan *px,
    const ResamplePlan *py,
    float *restrict tmp_f32, /* size >= in_h * out_w * 3 */
    uint8_t *restrict dst,
    int planar_chw
) {
    const int in_h = py->in_len;
    const int out_w = px->out_len;
    const int out_h = py->out_len;
    const int max_tx = px->max_taps;
    const int max_ty = py->max_taps;

    /* Horizontal pass: RGB u8 -> RGB f32 [in_h, out_w, 3] */
    for (int y = 0; y < in_h; ++y) {
        const uint8_t *srow = src_full + (size_t)(src_y0 + y) * (size_t)src_stride + (size_t)src_x0 * 3;
        float *trow = tmp_f32 + (size_t)y * (size_t)out_w * 3;
        for (int ox = 0; ox < out_w; ++ox) {
            int sx0 = px->starts[ox];
            int cnt = px->counts[ox];
            const float *wx = px->weights + (size_t)ox * (size_t)max_tx;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const uint8_t *sp = srow + sx0 * 3;
            for (int k = 0; k < cnt; ++k) {
                float w = wx[k];
                r += sp[0] * w;
                g += sp[1] * w;
                b += sp[2] * w;
                sp += 3;
            }
            trow[0] = r;
            trow[1] = g;
            trow[2] = b;
            trow += 3;
        }
    }

    /* Vertical pass -> CHW or HWC uint8 */
    const int row_floats = out_w * 3;
    const int plane_size = out_h * out_w;
    if (planar_chw) {
        uint8_t *dr_base = dst;
        uint8_t *dg_base = dst + plane_size;
        uint8_t *db_base = dst + 2 * plane_size;
        for (int oy = 0; oy < out_h; ++oy) {
            int sy0 = py->starts[oy];
            int cnt = py->counts[oy];
            const float *wy = py->weights + (size_t)oy * (size_t)max_ty;
            uint8_t *dr = dr_base + oy * out_w;
            uint8_t *dg = dg_base + oy * out_w;
            uint8_t *db = db_base + oy * out_w;
            for (int ox = 0; ox < out_w; ++ox) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                const float *tp = tmp_f32 + (size_t)sy0 * (size_t)row_floats + (size_t)ox * 3;
                for (int k = 0; k < cnt; ++k) {
                    float w = wy[k];
                    r += tp[0] * w;
                    g += tp[1] * w;
                    b += tp[2] * w;
                    tp += row_floats;
                }
                dr[ox] = clamp_u8(r);
                dg[ox] = clamp_u8(g);
                db[ox] = clamp_u8(b);
            }
        }
    } else {
        for (int oy = 0; oy < out_h; ++oy) {
            int sy0 = py->starts[oy];
            int cnt = py->counts[oy];
            const float *wy = py->weights + (size_t)oy * (size_t)max_ty;
            uint8_t *drow = dst + (size_t)oy * (size_t)out_w * 3;
            for (int ox = 0; ox < out_w; ++ox) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                const float *tp = tmp_f32 + (size_t)sy0 * (size_t)row_floats + (size_t)ox * 3;
                for (int k = 0; k < cnt; ++k) {
                    float w = wy[k];
                    r += tp[0] * w;
                    g += tp[1] * w;
                    b += tp[2] * w;
                    tp += row_floats;
                }
                drow[0] = clamp_u8(r);
                drow[1] = clamp_u8(g);
                drow[2] = clamp_u8(b);
                drow += 3;
            }
        }
    }
}

/* Fast NEON 2x2 box decimation: RGB888 [H, W, 3] -> RGB888 [H/2, W/2, 3] */
static void decimate_2x2_rgb_neon(const uint8_t *restrict src, int H, int W, uint8_t *restrict dst) {
    const int OH = H >> 1;
    const int OW = W >> 1;
    const int stride = W * 3;
    const int dstride = OW * 3;
    for (int oy = 0; oy < OH; ++oy) {
        const uint8_t *r0 = src + (size_t)(oy * 2) * (size_t)stride;
        const uint8_t *r1 = r0 + stride;
        uint8_t *drow = dst + (size_t)oy * (size_t)dstride;
        int ox = 0;
        for (; ox + 8 <= OW; ox += 8) {
            /* Load 16 RGB pixels from row 0 and row 1 (8 pairs of 2) */
            uint8x16x3_t a0 = vld3q_u8(r0 + ox * 6);
            uint8x16x3_t a1 = vld3q_u8(r1 + ox * 6);
            uint8x8x3_t out;
            for (int c = 0; c < 3; ++c) {
                uint16x8_t s0 = vpaddlq_u8(a0.val[c]);
                uint16x8_t s1 = vpaddlq_u8(a1.val[c]);
                uint16x8_t sum = vaddq_u16(s0, s1);
                out.val[c] = vrshrn_n_u16(sum, 2);
            }
            vst3_u8(drow + ox * 3, out);
        }
        for (; ox < OW; ++ox) {
            const uint8_t *p0 = r0 + ox * 6;
            const uint8_t *p1 = r1 + ox * 6;
            drow[ox * 3 + 0] = (uint8_t)((p0[0] + p0[3] + p1[0] + p1[3] + 2) >> 2);
            drow[ox * 3 + 1] = (uint8_t)((p0[1] + p0[4] + p1[1] + p1[4] + 2) >> 2);
            drow[ox * 3 + 2] = (uint8_t)((p0[2] + p0[5] + p1[2] + p1[5] + 2) >> 2);
        }
    }
}

/* Cached HUD preprocessor handle */
typedef struct {
    int src_w, src_h;
    int use_half;
    int fuel_roi[4]; /* l, t, r, b */
    int rpm_roi[4];
    int scene_w, scene_h;
    int scene_rw, scene_rh; /* aspect-preserving resized dims inside scene canvas */
    int scene_pad_x, scene_pad_y;
    ResamplePlan scene_x, scene_y;
    ResamplePlan fuel_x, fuel_y;
    ResamplePlan rpm_x, rpm_y;
    float *tmp_buf;
    uint8_t *half_buf;
    uint8_t *scene_tmp;
} DawnHudPrep;

DawnHudPrep *dawn_hud_prep_create(
    int src_w, int src_h,
    int fuel_l, int fuel_t, int fuel_r, int fuel_b,
    int rpm_l, int rpm_t, int rpm_r, int rpm_b,
    int scene_w, int scene_h,
    int fuel_w, int fuel_h,
    int rpm_w, int rpm_h
) {
    DawnHudPrep *p = (DawnHudPrep *)calloc(1, sizeof(DawnHudPrep));
    if (!p) return NULL;
    p->src_w = src_w;
    p->src_h = src_h;
    p->use_half = (src_w >= scene_w * 4 && src_h >= scene_h * 4 && (src_w & 1) == 0 && (src_h & 1) == 0) ? 1 : 0;
    p->fuel_roi[0] = fuel_l; p->fuel_roi[1] = fuel_t; p->fuel_roi[2] = fuel_r; p->fuel_roi[3] = fuel_b;
    p->rpm_roi[0] = rpm_l;   p->rpm_roi[1] = rpm_t;   p->rpm_roi[2] = rpm_r;   p->rpm_roi[3] = rpm_b;
    p->scene_w = scene_w;
    p->scene_h = scene_h;

    int eff_w = p->use_half ? (src_w >> 1) : src_w;
    int eff_h = p->use_half ? (src_h >> 1) : src_h;

    double sx = (double)scene_w / (double)eff_w;
    double sy = (double)scene_h / (double)eff_h;
    double scale = sx < sy ? sx : sy;
    int rw = (int)llround((double)eff_w * scale);
    int rh = (int)llround((double)eff_h * scale);
    if (rw < 1) rw = 1;
    if (rw > scene_w) rw = scene_w;
    if (rh < 1) rh = 1;
    if (rh > scene_h) rh = scene_h;
    p->scene_rw = rw;
    p->scene_rh = rh;
    p->scene_pad_x = (scene_w - rw) / 2;
    p->scene_pad_y = (scene_h - rh) / 2;

    if (resample_plan_init(&p->scene_x, eff_w, rw) != 0 ||
        resample_plan_init(&p->scene_y, eff_h, rh) != 0 ||
        resample_plan_init(&p->fuel_x, fuel_r - fuel_l, fuel_w) != 0 ||
        resample_plan_init(&p->fuel_y, fuel_b - fuel_t, fuel_h) != 0 ||
        resample_plan_init(&p->rpm_x, rpm_r - rpm_l, rpm_w) != 0 ||
        resample_plan_init(&p->rpm_y, rpm_b - rpm_t, rpm_h) != 0) {
        goto fail;
    }

    size_t max_tmp = (size_t)eff_h * (size_t)rw * 3;
    size_t fuel_tmp = (size_t)(fuel_b - fuel_t) * (size_t)fuel_w * 3;
    size_t rpm_tmp = (size_t)(rpm_b - rpm_t) * (size_t)rpm_w * 3;
    if (fuel_tmp > max_tmp) max_tmp = fuel_tmp;
    if (rpm_tmp > max_tmp) max_tmp = rpm_tmp;
    if (posix_memalign((void **)&p->tmp_buf, 64, max_tmp * sizeof(float)) != 0) goto fail;
    if (p->use_half) {
        if (posix_memalign((void **)&p->half_buf, 64, (size_t)eff_h * (size_t)eff_w * 3) != 0) goto fail;
    }
    if (rw != scene_w || rh != scene_h) {
        if (posix_memalign((void **)&p->scene_tmp, 64, (size_t)3 * (size_t)rw * (size_t)rh) != 0) goto fail;
    }
    return p;

fail:
    resample_plan_free(&p->scene_x); resample_plan_free(&p->scene_y);
    resample_plan_free(&p->fuel_x);  resample_plan_free(&p->fuel_y);
    resample_plan_free(&p->rpm_x);   resample_plan_free(&p->rpm_y);
    free(p->tmp_buf);
    free(p->half_buf);
    free(p->scene_tmp);
    free(p);
    return NULL;
}

void dawn_hud_prep_free(DawnHudPrep *p) {
    if (!p) return;
    resample_plan_free(&p->scene_x); resample_plan_free(&p->scene_y);
    resample_plan_free(&p->fuel_x);  resample_plan_free(&p->fuel_y);
    resample_plan_free(&p->rpm_x);   resample_plan_free(&p->rpm_y);
    free(p->tmp_buf);
    free(p->half_buf);
    free(p->scene_tmp);
    free(p);
}

void dawn_hud_prep_run(
    DawnHudPrep *p,
    const uint8_t *restrict rgb_hwc,
    uint8_t *restrict out_scene_chw,
    uint8_t *restrict out_fuel_chw,
    uint8_t *restrict out_rpm_chw
) {
    const int stride = p->src_w * 3;
    resample_rgb_roi(rgb_hwc, stride, p->fuel_roi[0], p->fuel_roi[1],
                     &p->fuel_x, &p->fuel_y, p->tmp_buf, out_fuel_chw, 1);
    resample_rgb_roi(rgb_hwc, stride, p->rpm_roi[0], p->rpm_roi[1],
                     &p->rpm_x, &p->rpm_y, p->tmp_buf, out_rpm_chw, 1);
    const uint8_t *scene_src = rgb_hwc;
    int scene_stride = stride;
    if (p->use_half) {
        decimate_2x2_rgb_neon(rgb_hwc, p->src_h, p->src_w, p->half_buf);
        scene_src = p->half_buf;
        scene_stride = (p->src_w >> 1) * 3;
    }
    if (p->scene_rw == p->scene_w && p->scene_rh == p->scene_h) {
        resample_rgb_roi(scene_src, scene_stride, 0, 0,
                         &p->scene_x, &p->scene_y, p->tmp_buf, out_scene_chw, 1);
    } else {
        resample_rgb_roi(scene_src, scene_stride, 0, 0,
                         &p->scene_x, &p->scene_y, p->tmp_buf, p->scene_tmp, 1);
        memset(out_scene_chw, 0, (size_t)3 * (size_t)p->scene_w * (size_t)p->scene_h);
        int rw = p->scene_rw, rh = p->scene_rh;
        int sw = p->scene_w, sh = p->scene_h;
        int px = p->scene_pad_x, py = p->scene_pad_y;
        for (int c = 0; c < 3; ++c) {
            const uint8_t *src_c = p->scene_tmp + (size_t)c * (size_t)rw * (size_t)rh;
            uint8_t *dst_c = out_scene_chw + (size_t)c * (size_t)sw * (size_t)sh;
            for (int y = 0; y < rh; ++y) {
                memcpy(dst_c + (size_t)(py + y) * (size_t)sw + (size_t)px,
                       src_c + (size_t)y * (size_t)rw, (size_t)rw);
            }
        }
    }
}

/* ============================================================================
 * 2. Fast RaceVision State Patch Matcher & Distance Glyph Segmenter/Matcher
 * ============================================================================ */

typedef struct {
    int roi[4];
    ResamplePlan px;
    ResamplePlan py;
    float *tmp_buf;
    uint8_t patch_u8[16 * 32 * 3];
    int computed_epoch;
} UniquePatchCache;

typedef struct {
    int patch_idx;
    uint8_t ref_u8[16 * 32 * 3];
} TemplatePatchRef;

typedef struct {
    int template_id;
    int num_patches;
    int max_sum;
    TemplatePatchRef *patches;
} CompiledStateTemplate;

typedef struct {
    int frame_w;
    int frame_h;
    int num_unique_patches;
    UniquePatchCache *unique_patches;
    int num_templates;
    CompiledStateTemplate *templates;
    int epoch;
} DawnStateMatcher;

DawnStateMatcher *dawn_state_matcher_create(
    int frame_w, int frame_h,
    int num_unique_patches, const int *unique_rois_4,
    int num_templates, const int *tmpl_patch_counts, const int *tmpl_max_sums,
    const int *all_patch_indices, const uint8_t *all_ref_pixels
) {
    DawnStateMatcher *m = (DawnStateMatcher *)calloc(1, sizeof(DawnStateMatcher));
    if (!m) return NULL;
    m->frame_w = frame_w;
    m->frame_h = frame_h;
    m->num_unique_patches = num_unique_patches;
    m->unique_patches = (UniquePatchCache *)calloc((size_t)num_unique_patches, sizeof(UniquePatchCache));
    for (int i = 0; i < num_unique_patches; ++i) {
        int l = unique_rois_4[i * 4 + 0];
        int t = unique_rois_4[i * 4 + 1];
        int r = unique_rois_4[i * 4 + 2];
        int b = unique_rois_4[i * 4 + 3];
        m->unique_patches[i].roi[0] = l;
        m->unique_patches[i].roi[1] = t;
        m->unique_patches[i].roi[2] = r;
        m->unique_patches[i].roi[3] = b;
        resample_plan_init(&m->unique_patches[i].px, r - l, 32);
        resample_plan_init(&m->unique_patches[i].py, b - t, 16);
        m->unique_patches[i].tmp_buf = (float *)malloc((size_t)(b - t) * 32 * 3 * sizeof(float));
        m->unique_patches[i].computed_epoch = -1;
    }
    m->num_templates = num_templates;
    m->templates = (CompiledStateTemplate *)calloc((size_t)num_templates, sizeof(CompiledStateTemplate));
    int offset = 0;
    for (int t = 0; t < num_templates; ++t) {
        int cnt = tmpl_patch_counts[t];
        m->templates[t].template_id = t;
        m->templates[t].num_patches = cnt;
        m->templates[t].max_sum = tmpl_max_sums[t];
        m->templates[t].patches = (TemplatePatchRef *)calloc((size_t)cnt, sizeof(TemplatePatchRef));
        for (int j = 0; j < cnt; ++j) {
            m->templates[t].patches[j].patch_idx = all_patch_indices[offset + j];
            memcpy(m->templates[t].patches[j].ref_u8,
                   all_ref_pixels + (size_t)(offset + j) * (16 * 32 * 3), 16 * 32 * 3);
        }
        offset += cnt;
    }
    return m;
}

void dawn_state_matcher_free(DawnStateMatcher *m) {
    if (!m) return;
    for (int i = 0; i < m->num_unique_patches; ++i) {
        resample_plan_free(&m->unique_patches[i].px);
        resample_plan_free(&m->unique_patches[i].py);
        free(m->unique_patches[i].tmp_buf);
    }
    free(m->unique_patches);
    for (int t = 0; t < m->num_templates; ++t) {
        free(m->templates[t].patches);
    }
    free(m->templates);
    free(m);
}

static inline int l1_diff_u8_1536(const uint8_t *restrict a, const uint8_t *restrict b) {
    uint32x4_t acc = vdupq_n_u32(0);
    for (int i = 0; i < 1536; i += 16) {
        uint8x16_t d = vabdq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
        uint16x8_t s16 = vpaddlq_u8(d);
        acc = vpadalq_u16(acc, s16);
    }
    return (int)vaddvq_u32(acc);
}

/* Evaluates all state templates; writes out_max_err[t] = max patch error or -1.0 if rejected */
void dawn_state_matcher_run(
    DawnStateMatcher *m,
    const uint8_t *restrict rgb_hwc,
    float *restrict out_max_err
) {
    m->epoch += 1;
    const int epoch = m->epoch;
    const int stride = m->frame_w * 3;
    const float inv_scale = 1.0f / (float)(255 * 32 * 16 * 3);

    for (int t = 0; t < m->num_templates; ++t) {
        const CompiledStateTemplate *tmpl = &m->templates[t];
        int max_diff = 0;
        int matched = 1;
        for (int j = 0; j < tmpl->num_patches; ++j) {
            int pidx = tmpl->patches[j].patch_idx;
            UniquePatchCache *uc = &m->unique_patches[pidx];
            if (uc->computed_epoch != epoch) {
                resample_rgb_roi(rgb_hwc, stride, uc->roi[0], uc->roi[1],
                                 &uc->px, &uc->py, uc->tmp_buf, uc->patch_u8, 0);
                uc->computed_epoch = epoch;
            }
            int d = l1_diff_u8_1536(uc->patch_u8, tmpl->patches[j].ref_u8);
            if (d > tmpl->max_sum) {
                matched = 0;
                break;
            }
            if (d > max_diff) max_diff = d;
        }
        out_max_err[t] = matched ? ((float)max_diff * inv_scale) : -1.0f;
    }
}

/* Fast 4-connected white glyph extraction + nearest-neighbor 20x32 packing (80 bytes/glyph) */
int dawn_extract_distance_glyphs(
    const uint8_t *restrict rgb_hwc,
    int frame_w,
    int roi_l, int roi_t, int roi_r, int roi_b,
    int white_threshold,
    int minimum_area,
    int max_glyphs,
    int *restrict out_boxes_4,      /* [max_glyphs * 4]: l, t, r, b */
    float *restrict out_aspects,    /* [max_glyphs] */
    uint8_t *restrict out_packed_80 /* [max_glyphs * 80] big-endian bitorder matching np.packbits */
) {
    const int w = roi_r - roi_l;
    const int h = roi_b - roi_t;
    if (w <= 0 || h <= 0 || w > 1024 || h > 256) return -1;

    uint8_t mask[256 * 1024];
    int stride = frame_w * 3;
    for (int y = 0; y < h; ++y) {
        const uint8_t *row = rgb_hwc + (size_t)(roi_t + y) * (size_t)stride + (size_t)roi_l * 3;
        uint8_t *mrow = mask + y * w;
        for (int x = 0; x < w; ++x) {
            uint8_t r = row[x * 3 + 0];
            uint8_t g = row[x * 3 + 1];
            uint8_t b = row[x * 3 + 2];
            uint8_t mn = r < g ? r : g;
            if (b < mn) mn = b;
            mrow[x] = mn > white_threshold ? 1 : 0;
        }
    }

    int qx[65536], qy[65536];
    int px_list[65536], py_list[65536];

    typedef struct {
        int l, t, r, b;
        float aspect;
        uint8_t packed[80];
    } GlyphOut;

    GlyphOut found[32];
    int n_found = 0;
    uint8_t comp_grid[256 * 1024];

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (!mask[y * w + x]) continue;
            int head = 0, tail = 0;
            mask[y * w + x] = 0;
            qx[tail] = x; qy[tail] = y; tail++;
            int cnt = 0;
            int minx = x, maxx = x, miny = y, maxy = y;
            while (head < tail) {
                int cx = qx[head], cy = qy[head]; head++;
                if (cnt < 65536) {
                    px_list[cnt] = cx; py_list[cnt] = cy;
                }
                cnt++;
                if (cx < minx) minx = cx;
                if (cx > maxx) maxx = cx;
                if (cy < miny) miny = cy;
                if (cy > maxy) maxy = cy;
                if (cx > 0 && mask[cy * w + (cx - 1)]) {
                    mask[cy * w + (cx - 1)] = 0; qx[tail] = cx - 1; qy[tail] = cy; tail++;
                }
                if (cx + 1 < w && mask[cy * w + (cx + 1)]) {
                    mask[cy * w + (cx + 1)] = 0; qx[tail] = cx + 1; qy[tail] = cy; tail++;
                }
                if (cy > 0 && mask[(cy - 1) * w + cx]) {
                    mask[(cy - 1) * w + cx] = 0; qx[tail] = cx; qy[tail] = cy - 1; tail++;
                }
                if (cy + 1 < h && mask[(cy + 1) * w + cx]) {
                    mask[(cy + 1) * w + cx] = 0; qx[tail] = cx; qy[tail] = cy + 1; tail++;
                }
            }
            if (cnt < minimum_area) continue;
            if (n_found >= 32) continue;

            int bw = maxx - minx + 1;
            int bh = maxy - miny + 1;
            memset(comp_grid, 0, (size_t)bw * (size_t)bh);
            for (int k = 0; k < cnt && k < 65536; ++k) {
                comp_grid[(py_list[k] - miny) * bw + (px_list[k] - minx)] = 1;
            }
            GlyphOut *go = &found[n_found++];
            go->l = minx;
            go->t = miny;
            go->r = maxx + 1;
            go->b = maxy + 1;
            go->aspect = (float)bw / (float)bh;
            memset(go->packed, 0, 80);

            /* Match Pillow Image.Resampling.NEAREST mapping:
             * src = floor((dst + 0.5) * in_len / out_len) */
            for (int dy = 0; dy < 32; ++dy) {
                int sy = (int)(((dy + 0.5) * (double)bh) / 32.0);
                if (sy >= bh) sy = bh - 1;
                for (int dx = 0; dx < 20; ++dx) {
                    int sx = (int)(((dx + 0.5) * (double)bw) / 20.0);
                    if (sx >= bw) sx = bw - 1;
                    if (comp_grid[sy * bw + sx]) {
                        int bit_idx = dy * 20 + dx;
                        go->packed[bit_idx >> 3] |= (uint8_t)(0x80u >> (bit_idx & 7));
                    }
                }
            }
        }
    }

    /* Sort left-to-right by l (stable insertion sort) */
    for (int i = 1; i < n_found; ++i) {
        GlyphOut key = found[i];
        int j = i - 1;
        while (j >= 0 && found[j].l > key.l) {
            found[j + 1] = found[j];
            j--;
        }
        found[j + 1] = key;
    }

    int emit = n_found < max_glyphs ? n_found : max_glyphs;
    for (int i = 0; i < emit; ++i) {
        out_boxes_4[i * 4 + 0] = found[i].l;
        out_boxes_4[i * 4 + 1] = found[i].t;
        out_boxes_4[i * 4 + 2] = found[i].r;
        out_boxes_4[i * 4 + 3] = found[i].b;
        out_aspects[i] = found[i].aspect;
        memcpy(out_packed_80 + i * 80, found[i].packed, 80);
    }
    return n_found;
}

/* Hardware __builtin_popcountll Jaccard distance matching for 80-byte (10 x u64) masks */
void dawn_match_glyph_bank(
    const uint8_t *restrict glyph_packed_80,
    const uint8_t *restrict bank_packed_80,
    int num_templates,
    float *restrict out_errors
) {
    uint64_t g[10];
    memcpy(g, glyph_packed_80, 80);
    for (int t = 0; t < num_templates; ++t) {
        uint64_t b[10];
        memcpy(b, bank_packed_80 + (size_t)t * 80, 80);
        int uni = 0, diff = 0;
        for (int k = 0; k < 10; ++k) {
            uni += __builtin_popcountll(g[k] | b[k]);
            diff += __builtin_popcountll(g[k] ^ b[k]);
        }
        out_errors[t] = (float)diff / (float)(uni > 1 ? uni : 1);
    }
}

/* ============================================================================
 * 3. Fast C/NEON Pose + Wheel + Ground Estimator (exact pose_vision.py logic)
 * ============================================================================ */

static const float POSE_COS[20] = {
    1.0f, 0.9510565163f, 0.8090169944f, 0.5877852523f, 0.3090169944f,
    0.0f, -0.3090169944f, -0.5877852523f, -0.8090169944f, -0.9510565163f,
    -1.0f, -0.9510565163f, -0.8090169944f, -0.5877852523f, -0.3090169944f,
    0.0f, 0.3090169944f, 0.5877852523f, 0.8090169944f, 0.9510565163f
};
static const float POSE_SIN[20] = {
    0.0f, 0.3090169944f, 0.5877852523f, 0.8090169944f, 0.9510565163f,
    1.0f, 0.9510565163f, 0.8090169944f, 0.5877852523f, 0.3090169944f,
    0.0f, -0.3090169944f, -0.5877852523f, -0.8090169944f, -0.9510565163f,
    -1.0f, -0.9510565163f, -0.8090169944f, -0.5877852523f, -0.3090169944f
};

static inline float sample_ring(const uint8_t *restrict mask, int h, int w, float cx, float cy, float rad) {
    int hits = 0;
    float32x4_t vcx = vdupq_n_f32(cx);
    float32x4_t vcy = vdupq_n_f32(cy);
    float32x4_t vrad = vdupq_n_f32(rad);
    for (int k = 0; k < 20; k += 4) {
        int32x4_t vx = vcvtnq_s32_f32(vfmaq_f32(vcx, vrad, vld1q_f32(POSE_COS + k)));
        int32x4_t vy = vcvtnq_s32_f32(vfmaq_f32(vcy, vrad, vld1q_f32(POSE_SIN + k)));
        int xs[4], ys[4];
        vst1q_s32(xs, vx);
        vst1q_s32(ys, vy);
        for (int j = 0; j < 4; ++j) {
            if ((unsigned)xs[j] < (unsigned)w && (unsigned)ys[j] < (unsigned)h) {
                hits += mask[ys[j] * w + xs[j]];
            }
        }
    }
    return (float)hits * 0.05f;
}

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

typedef struct {
    int status; /* 0 = accepted, 1 = no body, 2 = clipped, 3 = bad shape, 4 = weak wheels */
    float body_cx, body_cy, body_length, body_ratio;
    int body_area;
    int body_bbox[4];
    float wheel_cx[4], wheel_cy[4], wheel_r[4], wheel_ring[4], wheel_out[4], wheel_score[4];
    int wheel_axial[4], wheel_normal[4];
    int winner_side;
    float body_angle_deg;
    float sem_ax, sem_ay;
    /* Ground estimates */
    int ground_valid;
    int has_rear_clr, has_front_clr;
    float rear_clr, front_clr;
    int has_slope_under, has_slope_ahead;
    float slope_under_deg, slope_ahead_deg;
    float valid_terrain_fraction;
} DawnPoseResult;

static void _dawn_eval_pose_pass(
    const uint8_t *restrict src_mask,
    const uint8_t *restrict neutral,
    int x0, int y0, int w, int h,
    uint8_t *restrict dil,
    uint8_t *restrict closed,
    int *restrict qx, int *restrict qy,
    int *restrict best_x, int *restrict best_y,
    int *restrict cur_x, int *restrict cur_y,
    float *restrict proj,
    int extended_tires,
    DawnPoseResult *out
) {
    memset(out, 0, sizeof(*out));
    /* 3x3 morphological close (dilate then erode, constant border 0) */
    for (int y = 0; y < h; ++y) {
        int ya = y > 0 ? y - 1 : 0;
        int yb = y + 1 < h ? y + 1 : h - 1;
        for (int x = 0; x < w; ++x) {
            int xa = x > 0 ? x - 1 : 0;
            int xb = x + 1 < w ? x + 1 : w - 1;
            uint8_t v = 0;
            for (int yy = ya; yy <= yb && !v; ++yy) {
                for (int xx = xa; xx <= xb; ++xx) {
                    if (src_mask[yy * w + xx]) { v = 1; break; }
                }
            }
            dil[y * w + x] = v;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (y == 0 || y == h - 1 || x == 0 || x == w - 1) {
                closed[y * w + x] = 0;
                continue;
            }
            uint8_t v = 1;
            for (int dy = -1; dy <= 1 && v; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (!dil[(y + dy) * w + (x + dx)]) { v = 0; break; }
                }
            }
            closed[y * w + x] = v;
        }
    }

    int best_cnt = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (!closed[y * w + x]) continue;
            int head = 0, tail = 0, cnt = 0;
            closed[y * w + x] = 0;
            qx[tail] = x; qy[tail] = y; tail++;
            while (head < tail) {
                int cx = qx[head], cy = qy[head]; head++;
                cur_x[cnt] = cx; cur_y[cnt] = cy; cnt++;
                for (int dy = -1; dy <= 1; ++dy) {
                    int ny = cy + dy;
                    if (ny < 0 || ny >= h) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int nx = cx + dx;
                        if (nx < 0 || nx >= w) continue;
                        if (closed[ny * w + nx]) {
                            closed[ny * w + nx] = 0;
                            qx[tail] = nx; qy[tail] = ny; tail++;
                        }
                    }
                }
            }
            if (cnt > best_cnt) {
                best_cnt = cnt;
                memcpy(best_x, cur_x, (size_t)cnt * sizeof(int));
                memcpy(best_y, cur_y, (size_t)cnt * sizeof(int));
            }
        }
    }

    if (best_cnt == 0) {
        out->status = 1;
        return;
    }

    double sum_x = 0.0, sum_y = 0.0;
    int min_xx = best_x[0], max_xx = best_x[0], min_yy = best_y[0], max_yy = best_y[0];
    for (int i = 0; i < best_cnt; ++i) {
        int bx = best_x[i], by = best_y[i];
        if (bx < min_xx) min_xx = bx;
        if (bx > max_xx) max_xx = bx;
        if (by < min_yy) min_yy = by;
        if (by > max_yy) max_yy = by;
        sum_x += (double)(bx * 2 + x0);
        sum_y += (double)(by * 2 + y0);
    }
    double cx = sum_x / best_cnt;
    double cy = sum_y / best_cnt;
    double c00 = 0.0, c01 = 0.0, c11 = 0.0;
    double denom = best_cnt > 1 ? (double)(best_cnt - 1) : 1.0;
    for (int i = 0; i < best_cnt; ++i) {
        double dx = (double)(best_x[i] * 2 + x0) - cx;
        double dy = (double)(best_y[i] * 2 + y0) - cy;
        c00 += dx * dx; c01 += dx * dy; c11 += dy * dy;
    }
    c00 /= denom; c01 /= denom; c11 /= denom;

    /* 2x2 symmetric eigendecomposition */
    double tr = c00 + c11;
    double det_term = sqrt(fmax(0.0, (c00 - c11) * (c00 - c11) + 4.0 * c01 * c01));
    double eval_hi = 0.5 * (tr + det_term);
    double eval_lo = 0.5 * (tr - det_term);
    double ax, ay;
    if (fabs(c01) > 1e-12) {
        ax = eval_hi - c11;
        ay = c01;
    } else if (c00 >= c11) {
        ax = 1.0; ay = 0.0;
    } else {
        ax = 0.0; ay = 1.0;
    }
    double alen = hypot(ax, ay);
    ax /= alen; ay /= alen;
    if (ax < 0.0) { ax = -ax; ay = -ay; }

    for (int i = 0; i < best_cnt; ++i) {
        double dx = (double)(best_x[i] * 2 + x0) - cx;
        double dy = (double)(best_y[i] * 2 + y0) - cy;
        proj[i] = (float)(dx * ax + dy * ay);
    }
    qsort(proj, (size_t)best_cnt, sizeof(float), cmp_float);
    double p2_idx = 0.02 * (best_cnt - 1);
    double p98_idx = 0.98 * (best_cnt - 1);
    int i2 = (int)floor(p2_idx), i98 = (int)floor(p98_idx);
    double p2 = proj[i2] + (p2_idx - i2) * (proj[i2 + 1 < best_cnt ? i2 + 1 : i2] - proj[i2]);
    double p98 = proj[i98] + (p98_idx - i98) * (proj[i98 + 1 < best_cnt ? i98 + 1 : i98] - proj[i98]);
    double body_length = p98 - p2;
    double ratio = eval_hi / (eval_lo > 1.0 ? eval_lo : 1.0);
    int body_area = best_cnt * 4;

    out->body_cx = (float)cx;
    out->body_cy = (float)cy;
    out->body_length = (float)body_length;
    out->body_ratio = (float)ratio;
    out->body_area = body_area;
    out->body_bbox[0] = min_xx * 2 + x0;
    out->body_bbox[1] = min_yy * 2 + y0;
    out->body_bbox[2] = max_xx * 2 + x0;
    out->body_bbox[3] = max_yy * 2 + y0;

    if (min_xx <= 1 || min_yy <= 1 || max_xx >= w - 2 || max_yy >= h - 2) {
        out->status = 2;
        return;
    }
    if (!(body_area >= 900 && body_area <= 20000 && body_length >= 80.0 && body_length <= 300.0 && ratio >= 3.0)) {
        out->status = 3;
        return;
    }

    /* Wheel search: 4 sides: [-1,-1], [1,-1], [-1,1], [1,1] */
    const int side_pairs[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    const float nx = (float)(-ay), ny = (float)ax;
    const float fax = (float)ax, fay = (float)ay;
    const float blen = (float)body_length;

    const int n_ni = extended_tires ? 10 : 9;
    const float noff_max = extended_tires ? 0.38f : 0.34f;
    const int n_ri = extended_tires ? 8 : 5;
    const float r_max = extended_tires ? 0.245f : 0.165f;
    for (int s = 0; s < 4; ++s) {
        int as = side_pairs[s][0], ns = side_pairs[s][1];
        float best_sc = -1e9f;
        float best_wcx = 0.0f, best_wcy = 0.0f, best_wr = 5.0f;
        for (int ni = 0; ni < n_ni; ++ni) {
            float noff = (0.13f + (noff_max - 0.13f) * ((float)ni / (float)(n_ni - 1))) * blen * (float)ns;
            for (int ai = 0; ai < 9; ++ai) {
                float aoff = (0.26f + (0.50f - 0.26f) * (ai / 8.0f)) * blen * (float)as;
                float wcx = (float)cx + aoff * fax + noff * nx;
                float wcy = (float)cy + aoff * fay + noff * ny;
                float mx = (wcx - x0) * 0.5f;
                float my = (wcy - y0) * 0.5f;
                for (int ri = 0; ri < n_ri; ++ri) {
                    float wr = (0.105f + (r_max - 0.105f) * ((float)ri / (float)(n_ri - 1))) * blen;
                    float mr = wr * 0.5f;
                    float ring = 0.5f * (sample_ring(neutral, h, w, mx, my, mr * 0.74f) +
                                         sample_ring(neutral, h, w, mx, my, mr * 0.94f));
                    float outs = sample_ring(neutral, h, w, mx, my, mr * 1.20f);
                    float sc = ring - 0.55f * outs;
                    if (sc > best_sc) {
                        best_sc = sc; best_wcx = wcx; best_wcy = wcy; best_wr = wr;
                    }
                }
            }
        }
        /* Refine 5x5x3 around best */
        float ref_sc = -1e9f, ref_cx = best_wcx, ref_cy = best_wcy, ref_r = best_wr;
        float ref_ring = 0.0f, ref_out = 0.0f;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                float wcx = best_wcx + (float)dx;
                float wcy = best_wcy + (float)dy;
                float mx = (wcx - x0) * 0.5f;
                float my = (wcy - y0) * 0.5f;
                for (int dr = -1; dr <= 1; ++dr) {
                    float wr = best_wr + (float)dr;
                    if (wr < 5.0f) wr = 5.0f;
                    float mr = wr * 0.5f;
                    float ring = 0.5f * (sample_ring(neutral, h, w, mx, my, mr * 0.74f) +
                                         sample_ring(neutral, h, w, mx, my, mr * 0.94f));
                    float outs = sample_ring(neutral, h, w, mx, my, mr * 1.20f);
                    float sc = ring - 0.55f * outs;
                    if (sc > ref_sc) {
                        ref_sc = sc; ref_cx = wcx; ref_cy = wcy; ref_r = wr;
                        ref_ring = ring; ref_out = outs;
                    }
                }
            }
        }
        out->wheel_cx[s] = ref_cx;
        out->wheel_cy[s] = ref_cy;
        out->wheel_r[s] = ref_r;
        out->wheel_ring[s] = ref_ring;
        out->wheel_out[s] = ref_out;
        out->wheel_score[s] = ref_sc;
        out->wheel_axial[s] = as;
        out->wheel_normal[s] = ns;
    }

    float score_neg = 0.0f, score_pos = 0.0f;
    int cnt_neg = 0, cnt_pos = 0;
    for (int s = 0; s < 4; ++s) {
        if (out->wheel_score[s] >= 0.62f && out->wheel_ring[s] >= 0.72f) {
            if (out->wheel_normal[s] == -1) { score_neg += out->wheel_score[s]; cnt_neg++; }
            else { score_pos += out->wheel_score[s]; cnt_pos++; }
        }
    }
    int winner = score_pos > score_neg ? 1 : -1;
    int win_cnt = winner == 1 ? cnt_pos : cnt_neg;
    float win_sc = winner == 1 ? score_pos : score_neg;
    float opp_sc = winner == 1 ? score_neg : score_pos;
    if (win_cnt == 0 || win_sc < opp_sc + 0.35f) {
        out->status = 4;
        return;
    }

    out->status = 0;
    out->winner_side = winner;
    float sax = fax * (float)winner;
    float say = fay * (float)winner;
    out->sem_ax = sax;
    out->sem_ay = say;
    out->body_angle_deg = (float)(atan2(-(double)say, (double)sax) * (180.0 / M_PI));
}

void dawn_estimate_pose_and_ground(const uint8_t *restrict rgb_1200x540, DawnPoseResult *out) {
    memset(out, 0, sizeof(*out));
    /* SCENE = (64, 90, 600, 386), step 2 => w = 268, h = 148 */
    const int x0 = 64, y0 = 90, w = 268, h = 148;
    uint8_t red[148 * 268];
    uint8_t cyan[148 * 268];
    uint8_t dil[148 * 268];
    uint8_t closed[148 * 268];
    uint8_t neutral_std[148 * 268];
    uint8_t neutral_cyan[148 * 268];

    for (int y = 0; y < h; ++y) {
        const uint8_t *row = rgb_1200x540 + (size_t)(y0 + y * 2) * (1200 * 3) + (size_t)x0 * 3;
        uint8_t *rrow = red + y * w;
        uint8_t *crow = cyan + y * w;
        uint8_t *nrow = neutral_std + y * w;
        uint8_t *ncrow = neutral_cyan + y * w;
        for (int x = 0; x < w; ++x) {
            int r = row[x * 6 + 0];
            int g = row[x * 6 + 1];
            int b = row[x * 6 + 2];
            rrow[x] = (r > 90 && r * 5 > g * 8 && r * 2 > b * 3) ? 1 : 0;
            crow[x] = (r < 75 && g > 110 && b > 145 && b > r + 90 && g > r + 65) ? 1 : 0;
            int mx = r > g ? r : g; if (b > mx) mx = b;
            int mn = r < g ? r : g; if (b < mn) mn = b;
            int sat = mx - mn;
            nrow[x] = (r > 60 && r < 185 && sat < 60 && (b + 10) >= r) ? 1 : 0;
            /* Light-blue Garage car uses darker charcoal tires (R down to ~16). */
            ncrow[x] = (r > 15 && r < 185 && sat < 60 && (b + 20) >= r) ? 1 : 0;
        }
    }

    int qx[148 * 268], qy[148 * 268];
    int best_x[148 * 268], best_y[148 * 268];
    int cur_x[148 * 268], cur_y[148 * 268];
    float proj[148 * 268];

    /* Try classic red Hill Climber first; if red does not yield an accepted pose
     * (including when a red fuel canister/sign enters SCENE), fall back to the
     * light-blue Garage Hill Climber pass with its dark-tire neutral mask. */
    DawnPoseResult res_red;
    _dawn_eval_pose_pass(red, neutral_std, x0, y0, w, h, dil, closed, qx, qy, best_x, best_y, cur_x, cur_y, proj, 0, &res_red);
    if (res_red.status == 0) {
        *out = res_red;
    } else {
        DawnPoseResult res_cyan;
        _dawn_eval_pose_pass(cyan, neutral_cyan, x0, y0, w, h, dil, closed, qx, qy, best_x, best_y, cur_x, cur_y, proj, 1, &res_cyan);
        if (res_cyan.status == 0) {
            *out = res_cyan;
        } else if (res_cyan.body_area >= 900 && (res_red.body_area < 900 || res_cyan.body_area > res_red.body_area)) {
            *out = res_cyan;
        } else {
            *out = res_red;
        }
    }

    if (out->status != 0) {
        return;
    }

    double cx = (double)out->body_cx;
    double cy = (double)out->body_cy;
    int winner = out->winner_side;
    float sax = out->sem_ax;
    float say = out->sem_ay;

    /* Ground estimation: GROUND_SCENE = (64, 90, 900, 440), step 2 => gw=418, gh=175 */
    const int gx0 = 64, gy0 = 90, gw = 418, gh = 175;
    float terrain_y[418];
    uint8_t sky_col[175 * 418];
    int valid_cols = 0;
    const float body_top_y = (float)out->body_bbox[1];

    for (int col = 0; col < gw; ++col) {
        int first_grass = -1, first_plank = -1;
        uint8_t dirt_c[175], sky_c[175];
        int dirt_run = 0, sky_run = 0;
        int dcsum[175], scsum[175];
        for (int row_i = 0; row_i < gh; ++row_i) {
            const uint8_t *p = rgb_1200x540 + (size_t)(gy0 + row_i * 2) * (1200 * 3) + (size_t)(gx0 + col * 2) * 3;
            int r = p[0], g = p[1], b = p[2];
            int is_grass = (g >= 140 && g > r + 12 && g > b + 60 && r >= 60 && b <= 130);
            int is_dirt  = (r >= 50 && r <= 160 && g >= 35 && g <= 130 && b >= 10 && b <= 90 && r > g + 6 && g > b + 10);
            int is_sky   = (b >= 180 && g >= 175 && b > r + 25);
            int is_plank = (row_i >= 55 && r >= 115 && r <= 210 && g >= 80 && g <= 170 && b >= 40 && b <= 120 && r > g + 10 && g > b + 15);
            if (is_grass && first_grass < 0) first_grass = row_i;
            if (is_plank && first_plank < 0) first_plank = row_i;
            dirt_run += is_dirt;
            sky_run += is_sky;
            dcsum[row_i] = dirt_run;
            scsum[row_i] = sky_run;
            sky_col[row_i * gw + col] = (uint8_t)is_sky;
            (void)dirt_c; (void)sky_c;
        }
        int valid_grass = 0;
        if (first_grass >= 0) {
            int ylo = first_grass + 1 < gh ? first_grass + 1 : gh - 1;
            int yhi = first_grass + 18 < gh ? first_grass + 18 : gh - 1;
            if ((dcsum[yhi] - dcsum[ylo]) >= 2) valid_grass = 1;
        }
        int valid_plank = 0;
        if (!valid_grass && first_plank >= 0) {
            int plo = first_plank + 3 < gh ? first_plank + 3 : gh - 1;
            int phi = first_plank + 20 < gh ? first_plank + 20 : gh - 1;
            if ((scsum[phi] - scsum[plo]) >= 5 && ((float)gy0 + first_plank * 2.0f) > body_top_y + 20.0f) {
                valid_plank = 1;
            }
        }
        if (valid_grass) {
            terrain_y[col] = (float)gy0 + first_grass * 2.0f;
            valid_cols++;
        } else if (valid_plank) {
            terrain_y[col] = (float)gy0 + first_plank * 2.0f;
            valid_cols++;
        } else {
            terrain_y[col] = NAN;
        }
    }
    out->valid_terrain_fraction = (float)valid_cols / (float)gw;

    /* Wheel clearances (share larger confident outer tire radius across symmetric wheel pair
     * so rear exhaust smoke never shrinks rear wheel radius to its inner rim) */
    float shared_wr = 5.0f;
    for (int s = 0; s < 4; ++s) {
        if (out->wheel_normal[s] != winner) continue;
        if (out->wheel_score[s] >= 0.72f && out->wheel_ring[s] >= 0.72f && out->wheel_r[s] > shared_wr) {
            shared_wr = out->wheel_r[s];
        }
    }
    for (int s = 0; s < 4; ++s) {
        if (out->wheel_normal[s] != winner) continue;
        if (!(out->wheel_score[s] >= 0.62f && out->wheel_ring[s] >= 0.72f)) continue;
        float wx = out->wheel_cx[s], wy = out->wheel_cy[s];
        float wr = out->wheel_r[s] > 5.0f ? out->wheel_r[s] : 5.0f;
        if (shared_wr >= 1.25f * wr) {
            wr = shared_wr;
            out->wheel_r[s] = shared_wr;
        }
        int is_front = ((wx - (float)cx) * sax + (wy - (float)cy) * say) > 0.0f;
        int col_c = (int)llroundf((wx - (float)gx0) * 0.5f);
        int ca = col_c - 6; if (ca < 0) ca = 0;
        int cb = col_c + 7; if (cb > gw) cb = gw;
        float sl[16]; int sl_n = 0;
        for (int c = ca; c < cb; ++c) {
            if (!isnan(terrain_y[c])) sl[sl_n++] = terrain_y[c];
        }
        int has_clr = 0;
        float clr = 0.0f;
        if (sl_n >= 3) {
            qsort(sl, (size_t)sl_n, sizeof(float), cmp_float);
            float gy = (sl_n & 1) ? sl[sl_n / 2] : 0.5f * (sl[sl_n / 2 - 1] + sl[sl_n / 2]);
            clr = (gy - (wy + wr)) / wr;
            if (clr < -0.5f) clr = 0.0f;
            has_clr = 1;
        } else {
            int rs = (int)llroundf((wy + wr - (float)gy0) * 0.5f) + 1;
            if (rs < 0) rs = 0;
            if (rs >= gh) rs = gh - 1;
            int re = (int)llroundf((370.0f - (float)gy0) * 0.5f);
            if (re > gh) re = gh;
            int c0 = col_c - 4; if (c0 < 0) c0 = 0;
            int c1 = col_c + 5; if (c1 > gw) c1 = gw;
            int total = (re > rs && c1 > c0) ? (re - rs) * (c1 - c0) : 0;
            if (total >= 12) {
                int sh = 0;
                for (int r_i = rs; r_i < re; ++r_i)
                    for (int c_i = c0; c_i < c1; ++c_i) sh += sky_col[r_i * gw + c_i];
                if ((float)sh / (float)total >= 0.65f) {
                    clr = (370.0f - (wy + wr)) / wr;
                    has_clr = 1;
                }
            }
        }
        if (has_clr) {
            if (is_front) { out->has_front_clr = 1; out->front_clr = clr; }
            else { out->has_rear_clr = 1; out->rear_clr = clr; }
        }
    }
    out->ground_valid = (out->has_rear_clr || out->has_front_clr) ? 1 : 0;

    /* Slope fits */
    float bx = (float)cx;
    for (int which = 0; which < 2; ++which) {
        float xa = which == 0 ? (bx - 70.0f) : (bx + 60.0f);
        float xb = which == 0 ? (bx + 70.0f) : (bx + 240.0f);
        int ca = (int)((xa - (float)gx0) * 0.5f); if (ca < 0) ca = 0;
        int cb = (int)((xb - (float)gx0) * 0.5f); if (cb > gw) cb = gw;
        if (cb - ca < 10) continue;
        double sx_v = 0.0, sy_v = 0.0; int n = 0;
        for (int c = ca; c < cb; ++c) {
            if (!isnan(terrain_y[c])) {
                sx_v += (double)gx0 + c * 2.0;
                sy_v += (double)terrain_y[c];
                n++;
            }
        }
        if (n < 10) continue;
        double mx = sx_v / n, my = sy_v / n;
        double num = 0.0, den = 0.0;
        for (int c = ca; c < cb; ++c) {
            if (!isnan(terrain_y[c])) {
                double dx = ((double)gx0 + c * 2.0) - mx;
                double dy = (double)terrain_y[c] - my;
                num += dx * dy; den += dx * dx;
            }
        }
        if (den < 1e-6) continue;
        float deg = (float)(atan(-num / den) * (180.0 / M_PI));
        if (which == 0) { out->has_slope_under = 1; out->slope_under_deg = deg; }
        else { out->has_slope_ahead = 1; out->slope_ahead_deg = deg; }
    }
}

/* ============================================================================
 * 4. Native Apple BNNS FP32 Engine for HudImpalaActorCritic
 * ============================================================================ */

typedef struct {
    int in_c, in_h, in_w;
    int fuel_h, fuel_w, rpm_h, rpm_w;
    int depths[3];
    int emb_dim, hid_dim, hud_dim;
    int has_tel, tel_dim, tel_hid;
    int flat_dim;
    int st_oh[3], st_ow[3];
    int fuel_c1_h, fuel_c1_w, rpm_c1_h, rpm_c1_w;

    BNNSFilter st_conv[3][5];
    BNNSFilter emb_fc;
    BNNSFilter fuel_conv[2];
    BNNSFilter fuel_fc;
    BNNSFilter rpm_conv[2];
    BNNSFilter rpm_fc;
    BNNSFilter mlp_fc;
    BNNSFilter tel_fc[2];
    BNNSFilter pol_fc;
    BNNSFilter val_fc;

    float *in_scr, *in_fuel, *in_rpm;
    float *buf_a, *buf_b, *buf_c;
    float *fused, *feat, *thid, *tres;
} DawnBnnsPolicy;

static BNNSFilter _make_conv_f32(
    int C_in, int H_in, int W_in, int C_out, int H_out, int W_out,
    int stride, const float *w, const float *b, BNNSActivationFunction act
) {
    BNNSLayerParametersConvolution p;
    memset(&p, 0, sizeof(p));
    p.i_desc = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutImageCHW,
        .size = {(size_t)W_in, (size_t)H_in, (size_t)C_in},
        .data_type = BNNSDataTypeFloat32,
    };
    p.o_desc = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutImageCHW,
        .size = {(size_t)W_out, (size_t)H_out, (size_t)C_out},
        .data_type = BNNSDataTypeFloat32,
    };
    p.w_desc = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutConvolutionWeightsOIHW,
        .size = {3, 3, (size_t)C_in, (size_t)C_out},
        .data = (void *)w,
        .data_type = BNNSDataTypeFloat32,
    };
    p.bias = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutVector,
        .size = {(size_t)C_out},
        .data = (void *)b,
        .data_type = BNNSDataTypeFloat32,
    };
    p.x_stride = stride;
    p.y_stride = stride;
    p.x_padding = 1;
    p.y_padding = 1;
    p.activation.function = act;
    BNNSFilterParameters fp;
    memset(&fp, 0, sizeof(fp));
    fp.n_threads = 1;
    return BNNSFilterCreateLayerConvolution(&p, &fp);
}

static BNNSFilter _make_fc_f32(
    int in_f, int out_f, const float *w, const float *b, BNNSActivationFunction act
) {
    BNNSLayerParametersFullyConnected p;
    memset(&p, 0, sizeof(p));
    p.i_desc = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutVector,
        .size = {(size_t)in_f},
        .data_type = BNNSDataTypeFloat32,
    };
    p.o_desc = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutVector,
        .size = {(size_t)out_f},
        .data_type = BNNSDataTypeFloat32,
    };
    p.w_desc = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutRowMajorMatrix,
        .size = {(size_t)in_f, (size_t)out_f},
        .data = (void *)w,
        .data_type = BNNSDataTypeFloat32,
    };
    p.bias = (BNNSNDArrayDescriptor){
        .layout = BNNSDataLayoutVector,
        .size = {(size_t)out_f},
        .data = (void *)b,
        .data_type = BNNSDataTypeFloat32,
    };
    p.activation.function = act;
    BNNSFilterParameters fp;
    memset(&fp, 0, sizeof(fp));
    fp.n_threads = 1;
    return BNNSFilterCreateLayerFullyConnected(&p, &fp);
}

/* Fast NEON MaxPool3x3 stride 2 pad 1 (-inf padded boundary) */
static void maxpool3x3_s2p1_neon(const float *restrict src, int C, int H, int W, float *restrict dst) {
    const int OH = (H + 1) / 2;
    const int OW = (W + 1) / 2;
    for (int c = 0; c < C; ++c) {
        const float *sc = src + (size_t)c * (size_t)H * (size_t)W;
        float *dc = dst + (size_t)c * (size_t)OH * (size_t)OW;
        for (int oy = 0; oy < OH; ++oy) {
            int y0 = oy * 2 - 1;
            int y1 = y0 + 3;
            if (y0 < 0) y0 = 0;
            if (y1 > H) y1 = H;
            float *drow = dc + oy * OW;
            /* ox = 0 (left border) */
            {
                float m = -INFINITY;
                int x1 = 2 < W ? 2 : W;
                for (int y = y0; y < y1; ++y)
                    for (int x = 0; x < x1; ++x)
                        if (sc[y * W + x] > m) m = sc[y * W + x];
                drow[0] = m;
            }
            /* interior ox = 1 .. OW-2: guaranteed x0 = 2*ox-1 >= 1 and x0+2 <= W-1 */
            int ox = 1;
            int ox_end = (W - 2) / 2;
            if (ox_end > OW - 1) ox_end = OW - 1;
            if (y1 - y0 == 3) {
                const float *r0 = sc + y0 * W;
                const float *r1 = r0 + W;
                const float *r2 = r1 + W;
                for (; ox + 4 <= ox_end; ox += 4) {
                    int x = ox * 2 - 1;
                    float32x4x2_t a0 = vld2q_f32(r0 + x);
                    float32x4x2_t a1 = vld2q_f32(r1 + x);
                    float32x4x2_t a2 = vld2q_f32(r2 + x);
                    float32x4_t m01 = vmaxq_f32(vmaxq_f32(a0.val[0], a0.val[1]),
                                                vmaxq_f32(a1.val[0], a1.val[1]));
                    m01 = vmaxq_f32(m01, vmaxq_f32(a2.val[0], a2.val[1]));
                    float32x4x2_t b0 = vld2q_f32(r0 + x + 2);
                    float32x4x2_t b1 = vld2q_f32(r1 + x + 2);
                    float32x4x2_t b2 = vld2q_f32(r2 + x + 2);
                    float32x4_t m2 = vmaxq_f32(vmaxq_f32(b0.val[0], b1.val[0]), b2.val[0]);
                    vst1q_f32(drow + ox, vmaxq_f32(m01, m2));
                }
            }
            for (; ox < OW; ++ox) {
                int x0 = ox * 2 - 1;
                int x1 = x0 + 3;
                if (x0 < 0) x0 = 0;
                if (x1 > W) x1 = W;
                float m = -INFINITY;
                for (int y = y0; y < y1; ++y) {
                    const float *row = sc + y * W;
                    for (int x = x0; x < x1; ++x)
                        if (row[x] > m) m = row[x];
                }
                drow[ox] = m;
            }
        }
    }
}

static inline void u8_to_f32_neon(const uint8_t *restrict src, float *restrict dst, int n) {
    float32x4_t vs = vdupq_n_f32(1.0f / 255.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t u = vld1q_u8(src + i);
        uint16x8_t u0 = vmovl_u8(vget_low_u8(u));
        uint16x8_t u1 = vmovl_u8(vget_high_u8(u));
        vst1q_f32(dst + i + 0,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vs));
        vst1q_f32(dst + i + 4,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vs));
        vst1q_f32(dst + i + 8,  vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vs));
        vst1q_f32(dst + i + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vs));
    }
    for (; i < n; ++i) dst[i] = src[i] * (1.0f / 255.0f);
}

static inline void relu_f32_neon(const float *restrict src, float *restrict dst, int n) {
    float32x4_t z = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i + 0,  vmaxq_f32(vld1q_f32(src + i + 0),  z));
        vst1q_f32(dst + i + 4,  vmaxq_f32(vld1q_f32(src + i + 4),  z));
        vst1q_f32(dst + i + 8,  vmaxq_f32(vld1q_f32(src + i + 8),  z));
        vst1q_f32(dst + i + 12, vmaxq_f32(vld1q_f32(src + i + 12), z));
    }
    for (; i < n; ++i) dst[i] = src[i] > 0.0f ? src[i] : 0.0f;
}

static inline void add_f32_neon(float *restrict dst, const float *restrict src, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(dst + i + 0,  vaddq_f32(vld1q_f32(dst + i + 0),  vld1q_f32(src + i + 0)));
        vst1q_f32(dst + i + 4,  vaddq_f32(vld1q_f32(dst + i + 4),  vld1q_f32(src + i + 4)));
        vst1q_f32(dst + i + 8,  vaddq_f32(vld1q_f32(dst + i + 8),  vld1q_f32(src + i + 8)));
        vst1q_f32(dst + i + 12, vaddq_f32(vld1q_f32(dst + i + 12), vld1q_f32(src + i + 12)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

/* Exact PyTorch AdaptiveAvgPool2d((2, 4)) for any H >= 2, W >= 4 */
static void adaptive_avgpool_2x4_f32(const float *restrict src, int C, int H, int W, float *restrict dst) {
    for (int c = 0; c < C; ++c) {
        const float *sc = src + (size_t)c * (size_t)H * (size_t)W;
        float *dc = dst + c * 8;
        for (int oh = 0; oh < 2; ++oh) {
            int y0 = (oh * H) / 2;
            int y1 = ((oh + 1) * H + 1) / 2;
            for (int ow = 0; ow < 4; ++ow) {
                int x0 = (ow * W) / 4;
                int x1 = ((ow + 1) * W + 3) / 4;
                float s = 0.0f;
                int cnt = (y1 - y0) * (x1 - x0);
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x) s += sc[y * W + x];
                dc[oh * 4 + ow] = s / (float)cnt;
            }
        }
    }
}

void dawn_bnns_free(DawnBnnsPolicy *m) {
    if (!m) return;
    for (int s = 0; s < 3; ++s)
        for (int i = 0; i < 5; ++i)
            if (m->st_conv[s][i]) BNNSFilterDestroy(m->st_conv[s][i]);
    if (m->emb_fc) BNNSFilterDestroy(m->emb_fc);
    for (int i = 0; i < 2; ++i) {
        if (m->fuel_conv[i]) BNNSFilterDestroy(m->fuel_conv[i]);
        if (m->rpm_conv[i]) BNNSFilterDestroy(m->rpm_conv[i]);
        if (m->tel_fc[i]) BNNSFilterDestroy(m->tel_fc[i]);
    }
    if (m->fuel_fc) BNNSFilterDestroy(m->fuel_fc);
    if (m->rpm_fc) BNNSFilterDestroy(m->rpm_fc);
    if (m->mlp_fc) BNNSFilterDestroy(m->mlp_fc);
    if (m->pol_fc) BNNSFilterDestroy(m->pol_fc);
    if (m->val_fc) BNNSFilterDestroy(m->val_fc);
    free(m->in_scr); free(m->in_fuel); free(m->in_rpm);
    free(m->buf_a); free(m->buf_b); free(m->buf_c);
    free(m->fused); free(m->feat); free(m->thid); free(m->tres);
    free(m);
}

DawnBnnsPolicy *dawn_bnns_create(
    int in_c, int in_h, int in_w,
    int fuel_h, int fuel_w, int rpm_h, int rpm_w,
    int d0, int d1, int d2,
    int emb_dim, int hid_dim, int hud_dim,
    int has_tel, int tel_dim, int tel_hid,
    const float **st_w, const float **st_b,
    const float *emb_w, const float *emb_b,
    const float **fuel_weights, const float **fuel_biases,
    const float **rpm_weights, const float **rpm_biases,
    const float *mlp_w, const float *mlp_b,
    const float **tel_w, const float **tel_b,
    const float *pol_w, const float *pol_b,
    const float *val_w, const float *val_b
) {
    DawnBnnsPolicy *m = (DawnBnnsPolicy *)calloc(1, sizeof(DawnBnnsPolicy));
    if (!m) return NULL;
    m->in_c = in_c; m->in_h = in_h; m->in_w = in_w;
    m->fuel_h = fuel_h; m->fuel_w = fuel_w;
    m->rpm_h = rpm_h; m->rpm_w = rpm_w;
    m->depths[0] = d0; m->depths[1] = d1; m->depths[2] = d2;
    m->emb_dim = emb_dim; m->hid_dim = hid_dim; m->hud_dim = hud_dim;
    m->has_tel = has_tel; m->tel_dim = tel_dim; m->tel_hid = tel_hid;

    int H = in_h, W = in_w, C_in = in_c;
    size_t max_buf = (size_t)in_c * (size_t)in_h * (size_t)in_w;
    for (int s = 0; s < 3; ++s) {
        int C_out = m->depths[s];
        int OH = (H + 1) / 2, OW = (W + 1) / 2;
        m->st_oh[s] = OH; m->st_ow[s] = OW;
        size_t sz = (size_t)C_out * (size_t)H * (size_t)W;
        if (sz > max_buf) max_buf = sz;
        m->st_conv[s][0] = _make_conv_f32(C_in, H, W, C_out, H, W, 1, st_w[s*5+0], st_b[s*5+0], BNNSActivationFunctionIdentity);
        m->st_conv[s][1] = _make_conv_f32(C_out, OH, OW, C_out, OH, OW, 1, st_w[s*5+1], st_b[s*5+1], BNNSActivationFunctionRectifiedLinear);
        m->st_conv[s][2] = _make_conv_f32(C_out, OH, OW, C_out, OH, OW, 1, st_w[s*5+2], st_b[s*5+2], BNNSActivationFunctionIdentity);
        m->st_conv[s][3] = _make_conv_f32(C_out, OH, OW, C_out, OH, OW, 1, st_w[s*5+3], st_b[s*5+3], BNNSActivationFunctionRectifiedLinear);
        m->st_conv[s][4] = _make_conv_f32(C_out, OH, OW, C_out, OH, OW, 1, st_w[s*5+4], st_b[s*5+4], BNNSActivationFunctionIdentity);
        for (int i = 0; i < 5; ++i) if (!m->st_conv[s][i]) goto fail;
        C_in = C_out; H = OH; W = OW;
    }
    m->flat_dim = C_in * H * W;
    m->emb_fc = _make_fc_f32(m->flat_dim, emb_dim, emb_w, emb_b, BNNSActivationFunctionRectifiedLinear);

    int fh1 = (fuel_h + 1) / 2, fw1 = (fuel_w + 1) / 2;
    int fh2 = (fh1 + 1) / 2, fw2 = (fw1 + 1) / 2;
    m->fuel_c1_h = fh2; m->fuel_c1_w = fw2;
    m->fuel_conv[0] = _make_conv_f32(3, fuel_h, fuel_w, 8, fh1, fw1, 2, fuel_weights[0], fuel_biases[0], BNNSActivationFunctionRectifiedLinear);
    m->fuel_conv[1] = _make_conv_f32(8, fh1, fw1, 16, fh2, fw2, 2, fuel_weights[1], fuel_biases[1], BNNSActivationFunctionRectifiedLinear);
    m->fuel_fc = _make_fc_f32(128, hud_dim, fuel_weights[2], fuel_biases[2], BNNSActivationFunctionRectifiedLinear);

    int rh1 = (rpm_h + 1) / 2, rw1 = (rpm_w + 1) / 2;
    int rh2 = (rh1 + 1) / 2, rw2 = (rw1 + 1) / 2;
    m->rpm_c1_h = rh2; m->rpm_c1_w = rw2;
    m->rpm_conv[0] = _make_conv_f32(3, rpm_h, rpm_w, 8, rh1, rw1, 2, rpm_weights[0], rpm_biases[0], BNNSActivationFunctionRectifiedLinear);
    m->rpm_conv[1] = _make_conv_f32(8, rh1, rw1, 16, rh2, rw2, 2, rpm_weights[1], rpm_biases[1], BNNSActivationFunctionRectifiedLinear);
    m->rpm_fc = _make_fc_f32(128, hud_dim, rpm_weights[2], rpm_biases[2], BNNSActivationFunctionRectifiedLinear);

    m->mlp_fc = _make_fc_f32(emb_dim + 2 * hud_dim, hid_dim, mlp_w, mlp_b, BNNSActivationFunctionRectifiedLinear);
    if (has_tel) {
        m->tel_fc[0] = _make_fc_f32(tel_dim, tel_hid, tel_w[0], tel_b[0], BNNSActivationFunctionRectifiedLinear);
        m->tel_fc[1] = _make_fc_f32(tel_hid, hid_dim, tel_w[1], tel_b[1], BNNSActivationFunctionIdentity);
        if (!m->tel_fc[0] || !m->tel_fc[1]) goto fail;
    }
    m->pol_fc = _make_fc_f32(hid_dim, 3, pol_w, pol_b, BNNSActivationFunctionIdentity);
    m->val_fc = _make_fc_f32(hid_dim, 1, val_w, val_b, BNNSActivationFunctionIdentity);
    if (!m->emb_fc || !m->fuel_conv[0] || !m->fuel_conv[1] || !m->fuel_fc ||
        !m->rpm_conv[0] || !m->rpm_conv[1] || !m->rpm_fc || !m->mlp_fc || !m->pol_fc || !m->val_fc) {
        goto fail;
    }

    size_t hud_max = (size_t)16 * (size_t)rh1 * (size_t)rw1;
    if (hud_max > max_buf) max_buf = hud_max;
    if (posix_memalign((void **)&m->in_scr, 64, (size_t)in_c * (size_t)in_h * (size_t)in_w * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->in_fuel, 64, (size_t)3 * (size_t)fuel_h * (size_t)fuel_w * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->in_rpm, 64, (size_t)3 * (size_t)rpm_h * (size_t)rpm_w * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->buf_a, 64, max_buf * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->buf_b, 64, max_buf * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->buf_c, 64, max_buf * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->fused, 64, (size_t)(emb_dim + 2 * hud_dim) * sizeof(float)) != 0) goto fail;
    if (posix_memalign((void **)&m->feat, 64, (size_t)hid_dim * sizeof(float)) != 0) goto fail;
    if (has_tel) {
        if (posix_memalign((void **)&m->thid, 64, (size_t)tel_hid * sizeof(float)) != 0) goto fail;
        if (posix_memalign((void **)&m->tres, 64, (size_t)hid_dim * sizeof(float)) != 0) goto fail;
    }
    return m;

fail:
    dawn_bnns_free(m);
    return NULL;
}

void dawn_bnns_forward(
    DawnBnnsPolicy *m,
    const uint8_t *restrict scr_u8,
    const uint8_t *restrict fuel_u8,
    const uint8_t *restrict rpm_u8,
    const float *restrict tel_f32,
    float *restrict out_logits_3,
    float *restrict out_value_1
) {
    u8_to_f32_neon(scr_u8, m->in_scr, m->in_c * m->in_h * m->in_w);
    u8_to_f32_neon(fuel_u8, m->in_fuel, 3 * m->fuel_h * m->fuel_w);
    u8_to_f32_neon(rpm_u8, m->in_rpm, 3 * m->rpm_h * m->rpm_w);

    float *cur = m->buf_a, *tmp = m->buf_b, *tmp2 = m->buf_c;
    int H = m->in_h, W = m->in_w;
    for (int s = 0; s < 3; ++s) {
        int C = m->depths[s];
        int OH = m->st_oh[s], OW = m->st_ow[s];
        BNNSFilterApply(m->st_conv[s][0], s == 0 ? m->in_scr : cur, tmp);
        maxpool3x3_s2p1_neon(tmp, C, H, W, cur);
        int N = C * OH * OW;
        for (int r = 0; r < 2; ++r) {
            relu_f32_neon(cur, tmp, N);
            BNNSFilterApply(m->st_conv[s][1 + r * 2], tmp, tmp2);
            BNNSFilterApply(m->st_conv[s][2 + r * 2], tmp2, tmp);
            add_f32_neon(cur, tmp, N);
        }
        H = OH; W = OW;
    }
    relu_f32_neon(cur, tmp, m->flat_dim);
    BNNSFilterApply(m->emb_fc, tmp, m->fused);

    float pbuf[128];
    BNNSFilterApply(m->fuel_conv[0], m->in_fuel, tmp);
    BNNSFilterApply(m->fuel_conv[1], tmp, tmp2);
    adaptive_avgpool_2x4_f32(tmp2, 16, m->fuel_c1_h, m->fuel_c1_w, pbuf);
    BNNSFilterApply(m->fuel_fc, pbuf, m->fused + m->emb_dim);

    BNNSFilterApply(m->rpm_conv[0], m->in_rpm, tmp);
    BNNSFilterApply(m->rpm_conv[1], tmp, tmp2);
    adaptive_avgpool_2x4_f32(tmp2, 16, m->rpm_c1_h, m->rpm_c1_w, pbuf);
    BNNSFilterApply(m->rpm_fc, pbuf, m->fused + m->emb_dim + m->hud_dim);

    BNNSFilterApply(m->mlp_fc, m->fused, m->feat);
    if (m->has_tel && tel_f32) {
        BNNSFilterApply(m->tel_fc[0], tel_f32, m->thid);
        BNNSFilterApply(m->tel_fc[1], m->thid, m->tres);
        add_f32_neon(m->feat, m->tres, m->hid_dim);
    }
    BNNSFilterApply(m->pol_fc, m->feat, out_logits_3);
    BNNSFilterApply(m->val_fc, m->feat, out_value_1);
}

/* ============================================================================
 * 5. Direct Raw-Frame -> HUD Prep -> Model Forward (Zero Intermediate Python!)
 * ============================================================================ */

void dawn_direct_prep_and_infer(
    DawnHudPrep *prep,
    DawnBnnsPolicy *policy,
    const uint8_t *restrict rgb_hwc,
    uint8_t *restrict screen_stack_12chw, /* caller maintains 4-frame history ring; newest slot written at offset 9*H*W */
    uint8_t *restrict fuel_chw,
    uint8_t *restrict rpm_chw,
    const float *restrict tel_f32,
    float *restrict out_logits_3,
    float *restrict out_value_1
) {
    size_t frame_bytes = (size_t)3 * (size_t)prep->scene_h * (size_t)prep->scene_w;
    /* Shift oldest 3 frames forward by one slot and write newest into slot 3 */
    memmove(screen_stack_12chw, screen_stack_12chw + frame_bytes, frame_bytes * 3);
    dawn_hud_prep_run(prep, rgb_hwc, screen_stack_12chw + frame_bytes * 3, fuel_chw, rpm_chw);
    dawn_bnns_forward(policy, screen_stack_12chw, fuel_chw, rpm_chw, tel_f32, out_logits_3, out_value_1);
}
