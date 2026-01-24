/**
 * @file dtype.h
 * @brief Numeric type configuration for TinyRL.
 * 
 * Default is float32, which provides good balance of precision and speed.
 * For microcontrollers with limited memory, float32 is optimal.
 * 
 * To use float64, define AG_USE_DOUBLE before including TinyRL headers.
 */

#pragma once

namespace ag {

#ifdef AG_USE_DOUBLE
    using Float = double;
#else
    using Float = float;
#endif

/// Epsilon for numerical stability (1e-7 for float, 1e-15 for double)
constexpr Float kEpsilon = sizeof(Float) == 4 ? 1e-7f : 1e-15;

} // namespace ag
