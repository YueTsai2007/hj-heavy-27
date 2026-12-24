/* Rasterize screen-space triangles into a packed reciprocal-depth buffer. */
#include <math.h>
#include <stdint.h>

void rasterize(
    int width, int height, int count, const float *triangles,
    const float *depths, const uint8_t *codes, int64_t *buffer
) {
    for (int index = 0; index < count; ++index) {
        const float *xy = triangles + 6 * index;
        const float *z = depths + 3 * index;
        if (z[0] <= 1.0f || z[1] <= 1.0f || z[2] <= 1.0f) {
            continue;
        }
        const float ab_x = xy[2] - xy[0], ab_y = xy[3] - xy[1];
        const float ac_x = xy[4] - xy[0], ac_y = xy[5] - xy[1];
        const float det = ab_x * ac_y - ab_y * ac_x;
        if (fabsf(det) < 1e-6f) {
            continue;
        }
        const int first_row = (int)ceilf(fmaxf(0.0f, fminf(xy[1], fminf(xy[3], xy[5]))));
        const int last_row = (int)floorf(fminf(height - 1.0f, fmaxf(xy[1], fmaxf(xy[3], xy[5]))));
        const float inv0 = 1.0f / z[0], inv1 = 1.0f / z[1], inv2 = 1.0f / z[2];
        const float gradient_x = ((inv1 - inv0) * ac_y - (inv2 - inv0) * ab_y) / det;
        const float gradient_y = ((inv2 - inv0) * ab_x - (inv1 - inv0) * ac_x) / det;
        for (int row = first_row; row <= last_row; ++row) {
            float lower = (float)width, upper = -1.0f;
            for (int edge = 0; edge < 3; ++edge) {
                const int begin = 2 * edge, end = 2 * ((edge + 1) % 3);
                if (xy[begin + 1] == xy[end + 1] ||
                    row < fminf(xy[begin + 1], xy[end + 1]) ||
                    row > fmaxf(xy[begin + 1], xy[end + 1])) {
                    continue;
                }
                const float fraction = (row - xy[begin + 1]) / (xy[end + 1] - xy[begin + 1]);
                const float x = xy[begin] + fraction * (xy[end] - xy[begin]);
                lower = fminf(lower, x);
                upper = fmaxf(upper, x);
            }
            const int first = (int)ceilf(fmaxf(0.0f, lower));
            const int last = (int)floorf(fminf(width - 1.0f, upper));
            const float line_depth = inv0 + (row - xy[1]) * gradient_y;
            for (int col = first; col <= last; ++col) {
                const float depth = line_depth + (col - xy[0]) * gradient_x;
                const int64_t packed = ((int64_t)(depth * 1.e9f + 0.5f) << 5) | codes[index];
                int64_t *target = buffer + row * width + col;
                if (*target < packed) {
                    *target = packed;
                }
            }
        }
    }
}
