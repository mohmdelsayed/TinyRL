#pragma once
/**
 * @file matrix.h
 * @brief TinyGrad-inspired Matrix class - ergonomic wrapper over simd kernels.
 * 
 * ARCHITECTURE:
 * ┌──────────────────────────────────────────────────────────────────────────┐
 * │ kernel_ops.h - Pure operation definitions (kops::Add, kops::Relu, etc.)  │
 * ├──────────────────────────────────────────────────────────────────────────┤
 * │ simd.h - Array kernels using kops:: (simd::add, simd::relu, etc.)        │
 * ├──────────────────────────────────────────────────────────────────────────┤
 * │ matrix.h (THIS FILE) - Dense storage + simd:: calls                      │
 * │   • Shape management (always 4D: N,C,H,W)                                │
 * │   • Broadcasting logic for mismatched shapes                             │
 * │   • Gradient accumulation helpers (for autograd.h)                       │
 * └──────────────────────────────────────────────────────────────────────────┘
 * 
 * DESIGN: Thin wrapper with no math logic - everything delegates to simd::.
 * Shape is always 4D (N,C,H,W). Unused dimensions are 1.
 */

#include <array>
#include <vector>
#include <initializer_list>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#ifndef AG_NO_STRINGSTREAM
#include <sstream>  // Only for to_string() debug utility
#endif
#include "dtype.h"
#include "rng.h"
#include "simd.h"

namespace ag {

class Matrix {
public:
    using Shape = std::array<int, 4>;  // {N, C, H, W}
    
private:
    Shape shape_{1, 1, 1, 1};
    std::vector<Float> data_;
    
public:
    // =========================================================================
    // CONSTRUCTORS
    // =========================================================================
    
    Matrix() = default;
    Matrix(int rows, int cols) : shape_{rows, cols, 1, 1}, data_(numel(shape_), Float(0)) {}
    Matrix(int rows, int cols, Float val) : shape_{rows, cols, 1, 1}, data_(numel(shape_), val) {}
    explicit Matrix(Shape s) : shape_(s), data_(numel(s), Float(0)) {}
    Matrix(Shape s, Float val) : shape_(s), data_(numel(s), val) {}
    Matrix(Shape s, const Float* ptr) : shape_(s), data_(ptr, ptr + numel(s)) {}

    Matrix(std::initializer_list<std::initializer_list<Float>> values) {
        if (values.size() == 0) {
            shape_ = {0, 0, 1, 1};
            return;
        }
        int rows = static_cast<int>(values.size());
        int cols = static_cast<int>(values.begin()->size());
        if (cols == 0) throw std::runtime_error("Matrix initializer has empty rows");
        for (const auto& row : values) {
            if (static_cast<int>(row.size()) != cols)
                throw std::runtime_error("Matrix initializer has inconsistent row sizes");
        }
        shape_ = {rows, cols, 1, 1};
        data_.reserve(rows * cols);
        for (const auto& row : values) {
            for (Float v : row) data_.push_back(v);
        }
    }
    
    static int numel(Shape s) { return s[0] * s[1] * s[2] * s[3]; }
    
    // =========================================================================
    // FACTORY METHODS
    // =========================================================================
    
    static Matrix Zeros(Shape s) { return Matrix(s); }
    static Matrix Ones(Shape s) { return Matrix(s, Float(1)); }
    static Matrix Constant(Shape s, Float val) { return Matrix(s, val); }

    static Matrix Zeros(int rows, int cols) { return Matrix(rows, cols); }
    static Matrix Zeros(int n, int c, int h, int w) { return Matrix(Shape{n, c, h, w}); }
    static Matrix Ones(int rows, int cols) { return Matrix(rows, cols, Float(1)); }
    static Matrix Ones(int n, int c, int h, int w) { return Matrix(Shape{n, c, h, w}, Float(1)); }
    static Matrix Constant(int rows, int cols, Float val) { return Matrix(rows, cols, val); }
    static Matrix Constant(int n, int c, int h, int w, Float val) { return Matrix(Shape{n, c, h, w}, val); }
    
    static Matrix Random(Shape s, Float lo = -1, Float hi = 1) {
        Matrix m(s);
        auto& gen = get_default_generator();
        std::uniform_real_distribution<Float> dist(lo, hi);
        for (auto& v : m.data_) v = dist(gen);
        return m;
    }

    static Matrix Random(int rows, int cols, Float lo = -1, Float hi = 1) {
        return Random(Shape{rows, cols, 1, 1}, lo, hi);
    }

    static Matrix Random(int n, int c, int h, int w, Float lo = -1, Float hi = 1) {
        return Random(Shape{n, c, h, w}, lo, hi);
    }
    
    static Matrix Randn(Shape s, Float mean = 0, Float std = 1) {
        Matrix m(s);
        auto& gen = get_default_generator();
        std::normal_distribution<Float> dist(mean, std);
        for (auto& v : m.data_) v = dist(gen);
        return m;
    }

    static Matrix Randn(int rows, int cols, Float mean = 0, Float std = 1) {
        return Randn(Shape{rows, cols, 1, 1}, mean, std);
    }

    static Matrix Randn(int n, int c, int h, int w, Float mean = 0, Float std = 1) {
        return Randn(Shape{n, c, h, w}, mean, std);
    }
        
    // =========================================================================
    // ACCESSORS
    // =========================================================================
    
    const Shape& shape() const { return shape_; }
    int dim(int i) const { return shape_[i]; }
    int rows() const { return shape_[0]; }
    int cols() const { return shape_[1]; }
    size_t size() const { return data_.size(); }
    int numel() const { return static_cast<int>(data_.size()); }
    bool empty() const { return data_.empty(); }
    
    Float* data() { return data_.data(); }
    const Float* data() const { return data_.data(); }
    
    Float& operator[](size_t i) { return data_[i]; }
    Float operator[](size_t i) const { return data_[i]; }
    
    Float& operator()(int i, int j) { return data_[i * shape_[1] + j]; }
    Float operator()(int i, int j) const { return data_[i * shape_[1] + j]; }
    Float& operator()(int n, int c, int h, int w) { 
        return data_[((n * shape_[1] + c) * shape_[2] + h) * shape_[3] + w]; 
    }
    Float operator()(int n, int c, int h, int w) const { 
        return data_[((n * shape_[1] + c) * shape_[2] + h) * shape_[3] + w]; 
    }
    
    // =========================================================================
    // SHAPE OPERATIONS
    // =========================================================================
    
    Matrix& reshape(Shape s) {
        if (numel(s) != static_cast<int>(data_.size()))
            throw std::runtime_error("Reshape size mismatch");
        shape_ = s;
        return *this;
    }
    
    Matrix flatten() const {
        Matrix out({numel(), 1, 1, 1});
        std::memcpy(out.data(), data(), size() * sizeof(Float));
        return out;
    }
    
    Matrix transpose() const {
        Matrix out({shape_[1], shape_[0], 1, 1});
        const int rows = shape_[0], cols = shape_[1];
        constexpr int BLOCK = 16;  // Cache line friendly block size
        
        // Blocked transpose for cache efficiency
        for (int i = 0; i < rows; i += BLOCK) {
            for (int j = 0; j < cols; j += BLOCK) {
                const int imax = std::min(i + BLOCK, rows);
                const int jmax = std::min(j + BLOCK, cols);
                for (int ii = i; ii < imax; ++ii) {
                    for (int jj = j; jj < jmax; ++jj) {
                        out.data_[jj * rows + ii] = data_[ii * cols + jj];
                    }
                }
            }
        }
        return out;
    }

    Matrix block(int row, int col, int row_count, int col_count) const {
        if (shape_[2] != 1 || shape_[3] != 1)
            throw std::runtime_error("block() is only supported for 2D matrices");
        if (row < 0 || col < 0 || row_count < 0 || col_count < 0)
            throw std::runtime_error("block() received negative indices/sizes");
        if (row + row_count > shape_[0] || col + col_count > shape_[1])
            throw std::runtime_error("block() out of bounds");

        Matrix out(row_count, col_count);
        for (int i = 0; i < row_count; ++i) {
            for (int j = 0; j < col_count; ++j) {
                out(i, j) = (*this)(row + i, col + j);
            }
        }
        return out;
    }
    
    // =========================================================================
    // ELEMENTWISE BINARY OPS → simd::
    // =========================================================================
    
    Matrix operator+(const Matrix& b) const { return binary_op(b, simd::add<Float>); }
    Matrix operator-(const Matrix& b) const { return binary_op(b, simd::sub<Float>); }
    Matrix operator*(const Matrix& b) const { return binary_op(b, simd::mul<Float>); }
    Matrix operator/(const Matrix& b) const { return binary_op(b, simd::div<Float>); }
    
    Matrix max(const Matrix& b) const {
        return broadcast_op(b, [](Float x, Float y) { return kops::Max::forward(x, y); });
    }
    Matrix min(const Matrix& b) const {
        return broadcast_op(b, [](Float x, Float y) { return kops::Min::forward(x, y); });
    }
    
    // Scalar ops
    Matrix operator*(Float s) const { Matrix out(shape_); simd::mul_scalar(data(), s, out.data(), size()); return out; }
    Matrix operator/(Float s) const { return (*this) * (Float(1) / s); }
    Matrix operator-() const { return (*this) * Float(-1); }
    Matrix operator+(Float s) const { Matrix out = clone(); for (auto& v : out.data_) v += s; return out; }
    Matrix operator-(Float s) const { return (*this) + (-s); }
    
    // In-place
    Matrix& operator+=(const Matrix& b) { simd::acc_add(b.data(), data(), size()); return *this; }
    Matrix& operator-=(const Matrix& b) { simd::acc_sub(b.data(), data(), size()); return *this; }
    Matrix& operator*=(Float s) { simd::mul_scalar(data(), s, data(), size()); return *this; }
    Matrix& operator+=(Float s) { for (auto& v : data_) v += s; return *this; }
    Matrix& operator-=(Float s) { for (auto& v : data_) v -= s; return *this; }
    
    Matrix cwiseProduct(const Matrix& b) const { return (*this) * b; }
    
    // =========================================================================
    // UNARY MATH OPS → simd:: (using kops::)
    // =========================================================================
    
    Matrix relu() const       { return unary_op(simd::relu<Float>); }
    Matrix sigmoid() const    { return unary_op(simd::sigmoid<Float>); }
    Matrix tanh() const       { return unary_op(simd::tanh<Float>); }
    Matrix exp() const        { return unary_op(simd::exp_forward<Float>); }
    Matrix log() const        { return unary_op(simd::log_forward<Float>); }
    Matrix sqrt() const       { return unary_op(simd::sqrt_forward<Float>); }
    Matrix square() const     { return unary_op(simd::square<Float>); }
    Matrix abs() const        { return unary_op(simd::abs<Float>); }
    
    Matrix leaky_relu(Float slope = 0.01f) const {
        Matrix out(shape_);
        simd::leaky_relu(data(), slope, out.data(), size());
        return out;
    }
    
    Matrix softmax() const {
        Matrix out(shape_);
        simd::softmax(data(), out.data(), size());
        return out;
    }
    
    Matrix softplus() const {
        Matrix out(shape_);
        simd::softplus(data(), Float(1), Float(20), out.data(), size());
        return out;
    }
    
    Matrix pow(Float e) const {
        Matrix out(shape_);
        simd::pow(data(), e, out.data(), size());
        return out;
    }
    
    // =========================================================================
    // REDUCTIONS → simd::
    // =========================================================================
    
    Float sum() const { return simd::sum(data(), size()); }
    Matrix reduce_sum() const { Matrix out(1, 1); out[0] = sum(); return out; }
    Float mean() const { return sum() / size(); }
    Float max() const { return simd::max_elem(data(), size()); }
    Float dot(const Matrix& b) const { return simd::dot(data(), b.data(), size()); }
    
    Matrix rowwiseSum() const {
        int rows = shape_[0], cols = shape_[1];
        Matrix out(rows, 1);
        for (int i = 0; i < rows; ++i) {
            Float s = 0;
            for (int j = 0; j < cols; ++j) s += (*this)(i, j);
            out[i] = s;
        }
        return out;
    }
    
    Matrix colwiseSum() const {
        int rows = shape_[0], cols = shape_[1];
        Matrix out(1, cols);
        for (int j = 0; j < cols; ++j) {
            Float s = 0;
            for (int i = 0; i < rows; ++i) s += (*this)(i, j);
            out[j] = s;
        }
        return out;
    }
    
    // =========================================================================
    // MATMUL → simd::matmul
    // =========================================================================
    
    Matrix matmul(const Matrix& b) const {
        if (shape_[1] != b.shape_[0])
            throw std::runtime_error("Matmul shape mismatch");
        Matrix out({shape_[0], b.shape_[1], 1, 1});
        simd::matmul(data(), b.data(), out.data(), shape_[0], shape_[1], b.shape_[1]);
        return out;
    }
    
    // =========================================================================
    // CONV2D → simd::conv2d_forward/backward (im2col + GEMM)
    // =========================================================================
    
    /// Conv2D forward: input(N,C,H,W), kernel(OC,C,kH,kW) -> output(N,OC,oH,oW)
    static Matrix conv2d_forward(const Matrix& input, const Matrix& kernel, 
                                  int stride, int pad) {
        const auto& is = input.shape();
        const auto& ks = kernel.shape();
        int N = is[0], C = is[1], H = is[2], W = is[3];
        int OC = ks[0], kH = ks[2], kW = ks[3];
        int oH = (H + 2*pad - kH) / stride + 1;
        int oW = (W + 2*pad - kW) / stride + 1;
        
        Matrix out({N, OC, oH, oW});
        int col_size = C * kH * kW * oH * oW;
        std::vector<Float> col(col_size);
        
        // Process each batch element
        for (int n = 0; n < N; ++n) {
            simd::conv2d_forward(input.data() + n * C * H * W,
                                 kernel.data(), 
                                 out.data() + n * OC * oH * oW,
                                 col.data(), C, H, W, OC, kH, kW, stride, pad, oH, oW);
        }
        return out;
    }
    
    /// Conv2D backward: computes grad_input and grad_kernel
    static void conv2d_backward(const Matrix& input, const Matrix& kernel,
                                const Matrix& grad_out, Matrix& grad_input, 
                                Matrix& grad_kernel, int stride, int pad) {
        const auto& is = input.shape();
        const auto& ks = kernel.shape();
        int N = is[0], C = is[1], H = is[2], W = is[3];
        int OC = ks[0], kH = ks[2], kW = ks[3];
        int oH = grad_out.shape()[2], oW = grad_out.shape()[3];
        
        int col_size = C * kH * kW * oH * oW;
        std::vector<Float> col(col_size);
        
        // Zero grad_input (will be accumulated into by col2im)
        grad_input.zero();
        
        // Process each batch element
        for (int n = 0; n < N; ++n) {
            simd::conv2d_backward(input.data() + n * C * H * W,
                                  kernel.data(),
                                  grad_out.data() + n * OC * oH * oW,
                                  grad_input.data() + n * C * H * W,
                                  grad_kernel.data(),
                                  col.data(), C, H, W, OC, kH, kW, stride, pad, oH, oW);
        }
    }
    
    // =========================================================================
    // GRADIENT ACCUMULATION → simd:: backward kernels
    // =========================================================================
    // These are used by autograd.h for backward pass
    
    void accumulate_grad(const Matrix& grad) {
        if (shape_ == grad.shape_) {
            simd::acc_add(grad.data(), data(), size());
        } else if (numel() == 1) {
            (*this)[0] += grad.sum();
        } else if (shape_[0] == 1 && grad.shape_[0] > 1) {
            int outer = grad.shape_[0], inner = numel();
            if (inner * outer == grad.numel())
                for (int i = 0; i < outer; ++i)
                    simd::acc_add(grad.data() + i*inner, data(), inner);
        }
    }
    
    void accumulate_product(const Matrix& a, const Matrix& b) {
        simd::acc_mul(a.data(), b.data(), data(), size());
    }
    
    void accumulate_div(const Matrix& a, const Matrix& b) {
        simd::acc_div(a.data(), b.data(), data(), size());
    }
    
    void accumulate_div_backward_b(const Matrix& grad, const Matrix& y, const Matrix& b) {
        simd::div_backward_b_acc(grad.data(), y.data(), b.data(), data(), size());
    }
    
    /// Accumulate negated gradient: this += -grad (no allocation)
    void accumulate_grad_neg(const Matrix& grad) {
        if (shape_ == grad.shape_) {
            simd::acc_add_neg(grad.data(), data(), size());
        } else if (numel() == 1) {
            (*this)[0] -= grad.sum();
        } else if (shape_[0] == 1 && grad.shape_[0] > 1) {
            int outer = grad.shape_[0], inner = numel();
            if (inner * outer == grad.numel())
                for (int i = 0; i < outer; ++i)
                    simd::acc_add_neg(grad.data() + i*inner, data(), inner);
        }
    }
    
    // Activation backwards → simd:: (which use kops::)
    void accumulate_relu_backward(const Matrix& x, const Matrix& grad) {
        simd::relu_backward_acc(x.data(), grad.data(), data(), size());
    }
    
    void accumulate_sigmoid_backward(const Matrix& y, const Matrix& grad) {
        simd::sigmoid_backward_acc(y.data(), grad.data(), data(), size());
    }
    
    void accumulate_tanh_backward(const Matrix& y, const Matrix& grad) {
        simd::tanh_backward_acc(y.data(), grad.data(), data(), size());
    }
    
    void accumulate_leaky_relu_backward(const Matrix& x, const Matrix& grad, Float slope) {
        simd::leaky_relu_backward_acc(x.data(), grad.data(), slope, data(), size());
    }
    
    void accumulate_softmax_backward(const Matrix& y, const Matrix& grad) {
        simd::softmax_backward_acc(y.data(), grad.data(), data(), size());
    }
    
    void accumulate_softplus_backward(const Matrix& x, const Matrix& grad) {
        simd::softplus_backward_acc(x.data(), grad.data(), Float(1), Float(20), data(), size());
    }
    
    // Math backwards → simd::
    void accumulate_exp_backward(const Matrix& y, const Matrix& grad) {
        simd::exp_backward_acc(y.data(), grad.data(), data(), size());
    }
    
    void accumulate_log_backward(const Matrix& x, const Matrix& grad) {
        simd::log_backward_acc(x.data(), grad.data(), data(), size());
    }
    
    void accumulate_pow_backward(const Matrix& x, Float e, const Matrix& grad) {
        simd::pow_backward_acc(x.data(), e, grad.data(), data(), size());
    }
    
    // =========================================================================
    // LAYERNORM → simd::
    // =========================================================================
    
    static Matrix layernorm(const Matrix& x, Float eps) {
        Matrix out(x.shape());
        simd::layernorm_forward(x.data(), out.data(), x.size(), eps);
        return out;
    }
    
    static void layernorm_backward(const Matrix& x, const Matrix& grad, Matrix& dx, Float eps) {
        simd::layernorm_backward(x.data(), grad.data(), dx.data(), x.size(), eps);
    }
    
    // =========================================================================
    // HUBER LOSS (special case - no simd kernel yet)
    // =========================================================================
    
    static Matrix huber_loss(const Matrix& pred, const Matrix& target, Float delta) {
        Matrix diff = pred - target;
        Matrix out(pred.shape());
        const Float* d = diff.data();
        Float* y = out.data();
        for (size_t i = 0; i < pred.size(); ++i) {
            Float val = std::abs(d[i]);
            y[i] = val <= delta ? 0.5f * d[i] * d[i] : delta * (val - 0.5f * delta);
        }
        return out;
    }
    
    static Matrix broadcast_add(const Matrix& a, const Matrix& b) {
        if (a.shape() == b.shape()) return a + b;
        Matrix out(a.shape());
        int outer = a.shape()[0], inner = a.numel() / outer;
        if (b.shape()[0] == 1 && b.numel() == inner) {
            for (int i = 0; i < outer; ++i)
                simd::add(a.data() + i*inner, b.data(), out.data() + i*inner, inner);
            return out;
        }
        return a + b;
    }
    
    // =========================================================================
    // UTILITY
    // =========================================================================
    
    void fill(Float val) { std::fill(data_.begin(), data_.end(), val); }
    void zero() { std::memset(data(), 0, size() * sizeof(Float)); }
    
    Matrix clone() const {
        Matrix out(shape_);
        std::memcpy(out.data(), data(), size() * sizeof(Float));
        return out;
    }
    
#ifndef AG_NO_STRINGSTREAM
    std::string to_string(int precision = 4) const {
        std::ostringstream ss;
        ss.precision(precision);
        ss << "Matrix[" << shape_[0];
        for (int i = 1; i < 4; ++i) if (shape_[i] > 1) ss << "x" << shape_[i];
        ss << "] = [";
        int show = std::min(6, numel());
        for (int i = 0; i < show; ++i) {
            if (i > 0) ss << ", ";
            ss << data_[i];
        }
        if (numel() > 6) ss << ", ... (" << numel() - 6 << " more)";
        ss << "]";
        return ss.str();
    }
#endif

private:
    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------
    
    template<typename Fn>
    Matrix unary_op(Fn fn) const {
        Matrix out(shape_);
        fn(data(), out.data(), size());
        return out;
    }
    
    template<typename Fn>
    Matrix binary_op(const Matrix& b, Fn fn) const {
        if (shape_ == b.shape_) {
            Matrix out(shape_);
            fn(data(), b.data(), out.data(), size());
            return out;
        }
        
        // Fallback to general broadcast
        return broadcast_op(b, [&fn](Float x, Float y) {
            Float result;
            fn(&x, &y, &result, 1);
            return result;
        });
    }
    
    template<typename Func>
    Matrix broadcast_op(const Matrix& b, Func op) const {
        Shape res_shape;
        for (int i = 0; i < 4; ++i) {
            if (shape_[i] != b.shape_[i] && shape_[i] != 1 && b.shape_[i] != 1) {
                throw std::runtime_error("Broadcast shape mismatch");
            }
            res_shape[i] = std::max(shape_[i], b.shape_[i]);
        }
        
        Matrix out(res_shape);
        int s0 = res_shape[0], s1 = res_shape[1], s2 = res_shape[2], s3 = res_shape[3];
        
        auto stride = [](const Shape& s, int i, int st) { return s[i] == 1 ? 0 : st; };
        int as3=1, as2=shape_[3], as1=shape_[2]*as2, as0=shape_[1]*as1;
        int bs3=1, bs2=b.shape_[3], bs1=b.shape_[2]*bs2, bs0=b.shape_[1]*bs1;
        int strA[4] = {stride(shape_,0,as0), stride(shape_,1,as1), stride(shape_,2,as2), stride(shape_,3,as3)};
        int strB[4] = {stride(b.shape_,0,bs0), stride(b.shape_,1,bs1), stride(b.shape_,2,bs2), stride(b.shape_,3,bs3)};
        
        Float* res = out.data();
        const Float* a = data();
        const Float* bp = b.data();
        int idx = 0;
        for (int i0 = 0; i0 < s0; ++i0)
            for (int i1 = 0; i1 < s1; ++i1)
                for (int i2 = 0; i2 < s2; ++i2)
                    for (int i3 = 0; i3 < s3; ++i3) {
                        int idxA = i0*strA[0] + i1*strA[1] + i2*strA[2] + i3*strA[3];
                        int idxB = i0*strB[0] + i1*strB[1] + i2*strB[2] + i3*strB[3];
                        res[idx++] = op(a[idxA], bp[idxB]);
                    }
        return out;
    }
};

inline Matrix operator*(Float s, const Matrix& m) { return m * s; }
inline Matrix operator+(Float s, const Matrix& m) { return m + s; }
inline Matrix operator-(Float s, const Matrix& m) { return (m * Float(-1)) + s; }
inline std::ostream& operator<<(std::ostream& os, const Matrix& m) { return os << m.to_string(); }

} // namespace ag
