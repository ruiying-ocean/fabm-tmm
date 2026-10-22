#include <cstdint>
#include <cstring>

// Rows hold every tracer together, so each matrix entry is read once for the batch.
template<int Tracers>
static void product(std::int64_t rows, int tracers, const std::int64_t* offsets,
                    const std::int32_t* columns, const double* a0, const double* a1,
                    double weight, const double* __restrict__ x, double* __restrict__ y)
{
    const int width = Tracers ? Tracers : tracers;
    for (std::int64_t row = 0; row < rows; ++row) {
        double* out = y + row * width;
        for (int tracer = 0; tracer < width; ++tracer) out[tracer] = 0.0;
        for (std::int64_t k = offsets[row]; k < offsets[row + 1]; ++k) {
            const double value = (1.0 - weight) * a0[k] + weight * a1[k];
            const double* in = x + std::int64_t(columns[k]) * width;
            for (int tracer = 0; tracer < width; ++tracer) out[tracer] += value * in[tracer];
        }
    }
}

extern "C" {

void tmm_product(std::int64_t rows, int tracers, const std::int64_t* offsets,
                 const std::int32_t* columns, const double* a0, const double* a1,
                 double weight, const double* x, double* y)
{
    if (tracers == 43) product<43>(rows, tracers, offsets, columns, a0, a1, weight, x, y);
    else product<0>(rows, tracers, offsets, columns, a0, a1, weight, x, y);
}

void tmm_pack_rows(std::int64_t rows, int tracers, const std::int64_t* indices,
                   const double* x, double* packed)
{
    for (std::int64_t row = 0; row < rows; ++row)
        std::memcpy(packed + row * tracers, x + indices[row] * tracers, tracers * sizeof(double));
}

void tmm_to_fabm(std::int64_t rows, int tracers, std::int64_t stride, const std::int64_t* wet,
                 const double* packed, double* fabm)
{
    for (std::int64_t row = 0; row < rows; ++row)
        for (int tracer = 0; tracer < tracers; ++tracer)
            fabm[tracer * stride + wet[row]] = packed[row * tracers + tracer];
}

void tmm_add_biology(std::int64_t rows, int tracers, std::int64_t stride, const std::int64_t* wet,
                     const double* fabm, const double* old, double* transported)
{
    for (std::int64_t row = 0; row < rows; ++row)
        for (int tracer = 0; tracer < tracers; ++tracer) {
            const std::int64_t i = row * tracers + tracer;
            transported[i] += fabm[tracer * stride + wet[row]] - old[i];
        }
}

void tmm_prepare_repair(std::int64_t rows, int tracers, std::int64_t stride, const std::int64_t* wet,
                        const double* volume, const double* packed, double* fabm, double* weighted)
{
    for (std::int64_t row = 0; row < rows; ++row)
        for (int tracer = 0; tracer < tracers; ++tracer) {
            const double value = packed[row * tracers + tracer];
            fabm[tracer * stride + wet[row]] = value;
            weighted[tracer * rows + row] = volume[row] * value;
        }
}

void tmm_finish_repair(std::int64_t rows, int tracers, std::int64_t stride, const std::int64_t* wet,
                       const double* volume, const double* fabm, double* packed, double* weighted)
{
    for (std::int64_t row = 0; row < rows; ++row)
        for (int tracer = 0; tracer < tracers; ++tracer) {
            const double value = fabm[tracer * stride + wet[row]];
            packed[row * tracers + tracer] = value;
            weighted[tracer * rows + row] = volume[row] * value;
        }
}

void tmm_scale(std::int64_t rows, int tracers, const double* scale, double* packed)
{
    for (std::int64_t row = 0; row < rows; ++row)
        for (int tracer = 0; tracer < tracers; ++tracer)
            packed[row * tracers + tracer] *= scale[tracer];
}

}
