#pragma once
/**
 * @file autograd.h
 * @brief Minimal automatic differentiation engine with O(1) epoch-based visited checks.
 * 
 * DESIGN:
 * - TensorImpl: Graph node storing value, grad, parents, and backward function
 * - Tensor: User-facing handle with operator overloads
 * - Epoch marking: Global counter for O(1) "already visited" check during topo sort
 */

#include <memory>
#include <vector>
#include "matrix.h"

namespace ag {

// =============================================================================
// TENSOR IMPL - Computational graph node
// =============================================================================

class TensorImpl {
public:
    using BackwardFn = void(*)(TensorImpl*);
    
private:
    Matrix value_, grad_;
    std::vector<std::shared_ptr<TensorImpl>> parents_;
    BackwardFn backward_fn_ = nullptr;
    std::shared_ptr<void> ctx_;       // Op-specific context (params, saved tensors)
    Float scalar_ = 0;                // Common case: single scalar param
    bool requires_grad_;
    mutable uint32_t epoch_ = 0;      // Epoch marking for O(1) visited check
    std::string name_;                // For debugging/visualization
    std::string op_name_;             // Operation name for graph visualization
    
    inline static uint32_t global_epoch_ = 0;

public:
    explicit TensorImpl(Matrix m, bool rg = false) 
        : value_(std::move(m)), grad_(value_.shape()), requires_grad_(rg) {}
    
    // Core accessors
    Matrix& value() { return value_; }
    Matrix& grad() { return grad_; }
    const Matrix& value() const { return value_; }
    const Matrix& grad() const { return grad_; }
    bool requires_grad() const { return requires_grad_; }
    void set_requires_grad(bool v) { requires_grad_ = v; }
    Matrix::Shape shape() const { return value_.shape(); }
    size_t size() const { return value_.size(); }
    int numel() const { return value_.numel(); }
    Float* data() { return value_.data(); }
    Float* grad_data() { return grad_.data(); }
    const std::string& name() const { return name_; }
    void set_name(const std::string& n) { name_ = n; }
    const std::string& op_name() const { return op_name_; }
    void set_op_name(const std::string& n) { op_name_ = n; }
    
    // Graph building
    const std::vector<std::shared_ptr<TensorImpl>>& parents() const { return parents_; }
    TensorImpl* parent(int i) const { return parents_[i].get(); }
    void add_parent(std::shared_ptr<TensorImpl> p) { parents_.push_back(std::move(p)); }
    void set_backward(BackwardFn fn) { backward_fn_ = fn; }
    void set_scalar(Float s) { scalar_ = s; }
    Float scalar() const { return scalar_; }
    template<typename T> void set_ctx(T v) { ctx_ = std::make_shared<T>(std::move(v)); }
    template<typename T> const T& ctx() const { return *static_cast<T*>(ctx_.get()); }
    template<typename T> void set_aux(std::shared_ptr<T> d) { ctx_ = std::move(d); }
    template<typename T> T* aux() const { return static_cast<T*>(ctx_.get()); }
    
    void zero_grad() { grad_.zero(); }
    void clear_graph() { parents_.clear(); backward_fn_ = nullptr; ctx_.reset(); }
    
    // Backprop with epoch-based O(1) visited tracking
    void backward() {
        if (!requires_grad_) return;
        std::vector<TensorImpl*> order;
        topo_sort(this, order, ++global_epoch_);
        grad_.fill(1.0f);
        for (auto it = order.rbegin(); it != order.rend(); ++it)
            if ((*it)->backward_fn_) (*it)->backward_fn_(*it);
    }

private:
    static void topo_sort(TensorImpl* n, std::vector<TensorImpl*>& out, uint32_t ep) {
        if (n->epoch_ == ep) return;
        n->epoch_ = ep;
        for (auto& p : n->parents_) topo_sort(p.get(), out, ep);
        out.push_back(n);
    }
};

// =============================================================================
// TENSOR - User-facing API
// =============================================================================

class Tensor {
    std::shared_ptr<TensorImpl> impl_;

public:
    Tensor() : impl_(std::make_shared<TensorImpl>(Matrix())) {}
    explicit Tensor(Matrix m, bool rg = false) : impl_(std::make_shared<TensorImpl>(std::move(m), rg)) {}
    Tensor(const Matrix& m, bool rg, const std::string& name) 
        : impl_(std::make_shared<TensorImpl>(m, rg)) { impl_->set_name(name); }
    Tensor(std::shared_ptr<TensorImpl> p) : impl_(std::move(p)) {}
    
    // Factory
    static Tensor Randn(Matrix::Shape s, bool rg = false) { return Tensor(Matrix::Randn(s), rg); }
    static Tensor Zeros(Matrix::Shape s, bool rg = false) { return Tensor(Matrix::Zeros(s), rg); }
    static Tensor Ones(Matrix::Shape s, bool rg = false)  { return Tensor(Matrix::Ones(s), rg); }
    static Tensor Constant(Matrix::Shape s, Float v, bool rg = false) { return Tensor(Matrix::Constant(s, v), rg); }

    // Accessors
    std::shared_ptr<TensorImpl> impl() const { return impl_; }
    Matrix& value() { return impl_->value(); }
    const Matrix& value() const { return impl_->value(); }
    Matrix& grad() { return impl_->grad(); }
    const Matrix& grad() const { return impl_->grad(); }
    Matrix::Shape shape() const { return impl_->shape(); }
    size_t size() const { return impl_->size(); }
    int numel() const { return impl_->numel(); }
    Float* data() { return impl_->data(); }
    Float* grad_data() { return impl_->grad_data(); }
    Float item() const { return value()[0]; }
    bool requires_grad() const { return impl_->requires_grad(); }
    void set_requires_grad(bool v) { impl_->set_requires_grad(v); }
    const std::string& name() const { return impl_->name(); }
    void set_name(const std::string& n) { impl_->set_name(n); }
    const std::string& op_name() const { return impl_->op_name(); }
    void set_value(const Matrix& m) { impl_->value() = m; }
    void backward() { impl_->backward(); }
    void zero_grad() { impl_->zero_grad(); }
    void clear_graph() { impl_->clear_graph(); }

    // =========================================================================
    // OPERATIONS - Each returns new Tensor, sets up backward if needed
    // =========================================================================
    
    #define BINARY_OP(name, op_str, fwd, bwd0, bwd1) \
    Tensor name(const Tensor& b) const { \
        bool rg = requires_grad() || b.requires_grad(); \
        auto out = std::make_shared<TensorImpl>(fwd, rg); \
        out->set_op_name(op_str); \
        if (rg) { \
            out->add_parent(impl_); out->add_parent(b.impl_); \
            out->set_backward([](TensorImpl* s) { \
                if (s->parent(0)->requires_grad()) bwd0; \
                if (s->parent(1)->requires_grad()) bwd1; \
            }); \
        } \
        return Tensor(out); \
    }
    
    BINARY_OP(operator+, "add", value() + b.value(),
        s->parent(0)->grad().accumulate_grad(s->grad()),
        s->parent(1)->grad().accumulate_grad(s->grad()))
    
    BINARY_OP(operator-, "sub", value() - b.value(),
        s->parent(0)->grad().accumulate_grad(s->grad()),
        s->parent(1)->grad().accumulate_grad_neg(s->grad()))
    
    BINARY_OP(operator*, "mul", value() * b.value(),
        s->parent(0)->grad().accumulate_product(s->grad(), s->parent(1)->value()),
        s->parent(1)->grad().accumulate_product(s->grad(), s->parent(0)->value()))
    
    BINARY_OP(operator/, "div", value() / b.value(),
        s->parent(0)->grad().accumulate_div(s->grad(), s->parent(1)->value()),
        s->parent(1)->grad().accumulate_div_backward_b(s->grad(), s->value(), s->parent(1)->value()))
    
    BINARY_OP(matmul, "matmul", value().matmul(b.value()),
        s->parent(0)->grad().accumulate_grad(s->grad().matmul(s->parent(1)->value().transpose())),
        s->parent(1)->grad().accumulate_grad(s->parent(0)->value().transpose().matmul(s->grad())))
    
    #undef BINARY_OP
    
    #define UNARY_OP(name, op_str, fwd, bwd) \
    Tensor name() const { \
        auto out = std::make_shared<TensorImpl>(fwd, requires_grad()); \
        out->set_op_name(op_str); \
        if (requires_grad()) { \
            out->add_parent(impl_); \
            out->set_backward([](TensorImpl* s) { if (s->parent(0)->requires_grad()) bwd; }); \
        } \
        return Tensor(out); \
    }
    
    UNARY_OP(relu, "relu", value().relu(),
        s->parent(0)->grad().accumulate_relu_backward(s->parent(0)->value(), s->grad()))
    UNARY_OP(sigmoid, "sigmoid", value().sigmoid(),
        s->parent(0)->grad().accumulate_sigmoid_backward(s->value(), s->grad()))
    UNARY_OP(tanh, "tanh", value().tanh(),
        s->parent(0)->grad().accumulate_tanh_backward(s->value(), s->grad()))
    UNARY_OP(softmax, "softmax", value().softmax(),
        s->parent(0)->grad().accumulate_softmax_backward(s->value(), s->grad()))
    UNARY_OP(softplus, "softplus", value().softplus(),
        s->parent(0)->grad().accumulate_softplus_backward(s->parent(0)->value(), s->grad()))
    UNARY_OP(exp, "exp", value().exp(),
        s->parent(0)->grad().accumulate_exp_backward(s->value(), s->grad()))
    UNARY_OP(log, "log", value().log(),
        s->parent(0)->grad().accumulate_log_backward(s->parent(0)->value(), s->grad()))
    UNARY_OP(sqrt, "sqrt", value().sqrt(),
        s->parent(0)->grad().accumulate_div(s->grad(), s->value() * 2.0f))
    
    #undef UNARY_OP
    
    // Ops with parameters
    Tensor leaky_relu(Float slope = 0.01f) const {
        auto out = std::make_shared<TensorImpl>(value().leaky_relu(slope), requires_grad());
        out->set_op_name("leaky_relu");
        if (requires_grad()) {
            out->add_parent(impl_);
            out->set_scalar(slope);
            out->set_backward([](TensorImpl* s) {
                if (s->parent(0)->requires_grad())
                    s->parent(0)->grad().accumulate_leaky_relu_backward(s->parent(0)->value(), s->grad(), s->scalar());
            });
        }
        return Tensor(out);
    }
    
    Tensor pow(Float e) const {
        auto out = std::make_shared<TensorImpl>(value().pow(e), requires_grad());
        out->set_op_name("pow");
        if (requires_grad()) {
            out->add_parent(impl_);
            out->set_scalar(e);
            out->set_backward([](TensorImpl* s) {
                if (s->parent(0)->requires_grad())
                    s->parent(0)->grad().accumulate_pow_backward(s->parent(0)->value(), s->scalar(), s->grad());
            });
        }
        return Tensor(out);
    }
    
    Tensor reshape(Matrix::Shape sh) const {
        Matrix m = value().clone();
        m.reshape(sh);
        auto out = std::make_shared<TensorImpl>(std::move(m), requires_grad());
        out->set_op_name("reshape");
        if (requires_grad()) {
            out->add_parent(impl_);
            out->set_ctx(shape());
            out->set_backward([](TensorImpl* s) {
                if (s->parent(0)->requires_grad()) {
                    Matrix g = s->grad().clone();
                    g.reshape(s->ctx<Matrix::Shape>());
                    s->parent(0)->grad().accumulate_grad(g);
                }
            });
        }
        return Tensor(out);
    }
    
    Tensor conv2d(const Tensor& kernel, int stride, int pad) const {
        bool rg = requires_grad() || kernel.requires_grad();
        auto out = std::make_shared<TensorImpl>(Matrix::conv2d_forward(value(), kernel.value(), stride, pad), rg);
        out->set_op_name("conv2d");
        if (rg) {
            out->add_parent(impl_);
            out->add_parent(kernel.impl_);
            out->set_ctx(std::pair{stride, pad});
            out->set_backward([](TensorImpl* s) {
                auto [st, pa] = s->ctx<std::pair<int,int>>();
                Matrix gi(s->parent(0)->shape()), gk(s->parent(1)->shape());
                gk.zero();
                Matrix::conv2d_backward(s->parent(0)->value(), s->parent(1)->value(), s->grad(), gi, gk, st, pa);
                if (s->parent(0)->requires_grad()) s->parent(0)->grad().accumulate_grad(gi);
                if (s->parent(1)->requires_grad()) s->parent(1)->grad().accumulate_grad(gk);
            });
        }
        return Tensor(out);
    }
    
    Tensor sum() const {
        auto out = std::make_shared<TensorImpl>(value().reduce_sum(), requires_grad());
        out->set_op_name("sum");
        if (requires_grad()) {
            out->add_parent(impl_);
            out->set_backward([](TensorImpl* s) {
                if (s->parent(0)->requires_grad()) s->parent(0)->grad() += s->grad()[0];
            });
        }
        return Tensor(out);
    }
    
    // Convenience
    Tensor operator+(Float s) const { return *this + Tensor(Matrix::Constant(shape(), s)); }
    Tensor operator-(Float s) const { return *this - Tensor(Matrix::Constant(shape(), s)); }
    Tensor operator*(Float s) const { return *this * Tensor(Matrix::Constant(shape(), s)); }
    Tensor operator/(Float s) const { return *this * (1.0f / s); }
    Tensor operator-() const { return *this * -1.0f; }
    Tensor square() const { return pow(2.0f); }
    Tensor mean() const { return sum() * (1.0f / numel()); }
    Tensor flatten() const { return reshape({numel(), 1, 1, 1}); }
    Tensor clone() const { return Tensor(value().clone(), requires_grad()); }
    Tensor detach() const { return Tensor(value().clone(), false); }
    std::string to_string() const { return value().to_string(); }
    
    Tensor transpose() const {
        auto out = std::make_shared<TensorImpl>(value().transpose(), requires_grad());
        out->set_op_name("transpose");
        if (requires_grad()) {
            out->add_parent(impl_);
            out->set_backward([](TensorImpl* s) {
                if (s->parent(0)->requires_grad())
                    s->parent(0)->grad().accumulate_grad(s->grad().transpose());
            });
        }
        return Tensor(out);
    }
};

// Free functions
inline Tensor relu(const Tensor& t) { return t.relu(); }
inline Tensor sigmoid(const Tensor& t) { return t.sigmoid(); }
inline Tensor tanh(const Tensor& t) { return t.tanh(); }
inline Tensor leaky_relu(const Tensor& t, Float s = 0.01f) { return t.leaky_relu(s); }
inline Tensor softmax(const Tensor& t) { return t.softmax(); }
inline Tensor softplus(const Tensor& t) { return t.softplus(); }
inline Tensor matmul(const Tensor& a, const Tensor& b) { return a.matmul(b); }
inline Tensor exp(const Tensor& t) { return t.exp(); }
inline Tensor log(const Tensor& t) { return t.log(); }
inline Tensor sqrt(const Tensor& t) { return t.sqrt(); }
inline Tensor sum(const Tensor& t) { return t.sum(); }
inline Tensor mean(const Tensor& t) { return t.mean(); }
inline Tensor transpose(const Tensor& t) { return t.transpose(); }
inline Tensor pow(const Tensor& t, Float e) { return t.pow(e); }
inline Tensor operator*(Float s, const Tensor& t) { return t * s; }
inline Tensor operator+(Float s, const Tensor& t) { return t + s; }
inline Tensor operator-(Float s, const Tensor& t) { return (t * -1.0f) + s; }
inline Tensor operator/(Float s, const Tensor& t) { return t.pow(-1.0f) * s; }
inline std::ostream& operator<<(std::ostream& os, const Tensor& t) { return os << t.to_string(); }

// Layer norm - normalizes over entire input, no learnable parameters
inline Tensor layernorm(const Tensor& x, Float eps = 1e-5f) {
    auto out = std::make_shared<TensorImpl>(Matrix::layernorm(x.value(), eps), x.requires_grad());
    out->set_op_name("layernorm");
    out->add_parent(x.impl());
    out->set_scalar(eps);
    
    out->set_backward([](TensorImpl* s) {
        auto* x = s->parent(0);
        if (!x->requires_grad()) return;
        
        Float eps = s->scalar();
        int total = x->numel();
        
        // Compute statistics for backward
        const Float* xd = x->value().data();
        Float mean = 0;
        for (int i = 0; i < total; ++i) mean += xd[i];
        mean /= total;
        
        Float var = 0;
        for (int i = 0; i < total; ++i) {
            Float d = xd[i] - mean;
            var += d * d;
        }
        Float inv_std = 1.0f / std::sqrt(var / total + eps);
        
        // Compute sums for backward
        const Float* grad_y = s->grad().data();
        Float sum_dy = 0, sum_dy_xh = 0;
        for (int i = 0; i < total; ++i) {
            Float x_hat = (xd[i] - mean) * inv_std;
            sum_dy += grad_y[i];
            sum_dy_xh += grad_y[i] * x_hat;
        }
        
        // Compute grad_x
        Matrix dx(x->shape());
        Float* dx_data = dx.data();
        Float inv_n = 1.0f / total;
        for (int i = 0; i < total; ++i) {
            Float x_hat = (xd[i] - mean) * inv_std;
            dx_data[i] = inv_std * (grad_y[i] - sum_dy * inv_n - x_hat * sum_dy_xh * inv_n);
        }
        
        x->grad().accumulate_grad(dx);
    });
    
    return Tensor(out);
}

} // namespace ag
