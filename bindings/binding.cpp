#include "../src/autograd.h"
#include "../src/layers.h"
#include "../src/module.h"
#include "../src/optimizer.h"
#include "../src/draw_graph.h"
#include "../src/dtype.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace pybind11 {
namespace detail {

    template <>
    struct type_caster<ag::Matrix> {
    public:
        PYBIND11_TYPE_CASTER(ag::Matrix, _("ag::Matrix"));

        // Conversion from Python to C++
        bool load(handle src, bool) {
            if (!py::isinstance<py::array>(src)) return false;
            py::array array = py::cast<py::array>(src);

            // Get dimensions and create shape
            ag::Matrix::Shape shape = {1, 1, 1, 1};
            size_t total_size = 1;
            int ndim = array.ndim();
            if (ndim > 4) {
                throw std::runtime_error("Matrix supports up to 4 dimensions");
            }
            // Fill shape from the end (last dims first)
            for (int i = 0; i < ndim; i++) {
                shape[i] = static_cast<int>(array.shape(i));
                total_size *= array.shape(i);
            }

            // Create matrix with proper dimensions
            ag::Matrix m(shape);
            
            // Copy data (accept float32, convert from float64 if needed)
            py::buffer_info info = array.request();
            if(info.format == py::format_descriptor<float>::format()) {
                const float* ptr = static_cast<const float*>(info.ptr);
                for(size_t i=0;i<total_size;++i) m.data()[i] = ptr[i];
            } else if(info.format == py::format_descriptor<double>::format()) {
                // Convert from float64 to float32
                const double* ptr = static_cast<const double*>(info.ptr);
                for(size_t i=0;i<total_size;++i) m.data()[i] = static_cast<float>(ptr[i]);
            } else {
                throw std::runtime_error("Unsupported numpy dtype: expected float32");
            }

            value = m;
            return true;
        }

        // Conversion from C++ to Python
        static handle cast(const ag::Matrix& src, return_value_policy, handle) {
            auto shape = src.shape();
            std::vector<ssize_t> sshape(shape.begin(), shape.end());
            
            py::array_t<float> array(sshape);
            float* ptr = static_cast<float*>(array.request().ptr);
            for(size_t i=0;i<src.size();++i) ptr[i] = src.data()[i];
            return array.release();
        }
    };

} // namespace detail
} // namespace pybind11


PYBIND11_MODULE(autograd, m) {
    m.doc() = R"doc(
        TinyRL Autograd C++/Python bindings: tensors, layers, optimizers, and autodiff.
        
        This module provides Python bindings for automatic differentiation, neural network layers, and optimizers.
    )doc";

    py::class_<ag::TensorImpl, std::shared_ptr<ag::TensorImpl>>(m, "TensorImpl", R"doc(
        Internal implementation class for Tensor. Not intended for direct use.
        
        Provides access to value, gradient, and graph internals.
    )doc")
        .def("value", static_cast<const ag::Matrix& (ag::TensorImpl::*)() const>(&ag::TensorImpl::value), "Returns the value matrix.")
        .def("grad", static_cast<const ag::Matrix& (ag::TensorImpl::*)() const>(&ag::TensorImpl::grad), "Returns the gradient matrix.")
        .def("requires_grad", &ag::TensorImpl::requires_grad, "Whether this tensor requires gradients.")
        .def("name", &ag::TensorImpl::name, "Returns the tensor name.")
        .def("parents", &ag::TensorImpl::parents, "Returns parent tensors.");

    py::class_<ag::Tensor>(m, "Tensor", R"doc(
        Multi-dimensional array supporting automatic differentiation.
        
        Args:
            value (np.ndarray): Data array (float32)
            requires_grad (bool): Whether to track gradients (default: True)
            name (str): Tensor name (default: "")
    )doc")
        .def(py::init([](py::array value, bool requires_grad, const std::string& name) {
            // Convert numpy array to Matrix with Shape
            py::buffer_info buf = value.request();
            ag::Matrix::Shape shape = {1, 1, 1, 1};
            size_t total_size = 1;
            int ndim = buf.ndim;
            if (ndim > 4) {
                throw std::runtime_error("Matrix supports up to 4 dimensions");
            }
            for (int i = 0; i < ndim; i++) {
                shape[i] = static_cast<int>(buf.shape[i]);
                total_size *= buf.shape[i];
            }
            ag::Matrix matrix(shape);
            if(buf.format == py::format_descriptor<float>::format()) {
                const float* ptr = static_cast<const float*>(buf.ptr);
                for(size_t i=0;i<total_size;++i) matrix.data()[i] = ptr[i];
            } else if(buf.format == py::format_descriptor<double>::format()) {
                // Convert from float64 to float32
                const double* ptr = static_cast<const double*>(buf.ptr);
                for(size_t i=0;i<total_size;++i) matrix.data()[i] = static_cast<float>(ptr[i]);
            } else {
                throw std::runtime_error("Unsupported numpy dtype: expected float32");
            }
            ag::Tensor tensor(matrix, requires_grad, name);
            return tensor;
        }), py::arg("value"), py::arg("requires_grad") = true, py::arg("name") = "",
            R"doc(
                Create a Tensor from a numpy array.
                Args:
                    value (np.ndarray): Data array (float32)
                    requires_grad (bool): Whether to track gradients (default: True)
                    name (str): Tensor name (default: "")
            )doc")
        .def("value", static_cast<const ag::Matrix& (ag::Tensor::*)() const>(&ag::Tensor::value), "Returns the value matrix.")
        .def("grad", static_cast<const ag::Matrix& (ag::Tensor::*)() const>(&ag::Tensor::grad), "Returns the gradient matrix.")
        .def("requires_grad", &ag::Tensor::requires_grad, "Whether this tensor requires gradients.")
        .def("backward", &ag::Tensor::backward, "Performs backpropagation.")
        .def("zero_grad", &ag::Tensor::zero_grad, "Sets gradients to zero.")
        .def("clear_graph", &ag::Tensor::clear_graph, "Clears the computation graph.")
        .def("matmul", &ag::Tensor::matmul, "Matrix multiplication.")
        .def("transpose", [](const ag::Tensor& t) {
            return t.transpose();
        }, "Returns the transposed tensor.")
        .def("item", &ag::Tensor::item, "Returns the scalar value (if tensor is scalar).")
        .def("detach", &ag::Tensor::detach, "Returns a tensor detached from the graph.")
        .def_property_readonly("shape", &ag::Tensor::shape, "Returns the tensor shape.")
        .def_property_readonly("data", static_cast<const ag::Matrix& (ag::Tensor::*)() const>(&ag::Tensor::value), "Returns the value matrix.")
        .def("__add__", [](const ag::Tensor& a, const ag::Tensor& b) { return a + b; }, "Elementwise addition.")
        .def("__add__", [](const ag::Tensor& a, ag::Float b) { return a + b; }, "Add scalar.")
        .def("__radd__", [](const ag::Tensor& a, ag::Float b) { return b + a; }, "Right add scalar.")
        .def("__sub__", [](const ag::Tensor& a, const ag::Tensor& b) { return a - b; }, "Elementwise subtraction.")
        .def("__sub__", [](const ag::Tensor& a, ag::Float b) { return a - b; }, "Subtract scalar.")
        .def("__rsub__", [](const ag::Tensor& a, ag::Float b) { return b - a; }, "Right subtract scalar.")
        .def("__mul__", [](const ag::Tensor& a, const ag::Tensor& b) { return a * b; }, "Elementwise multiplication.")
        .def("__mul__", [](const ag::Tensor& a, ag::Float b) { return a * b; }, "Multiply by scalar.")
        .def("__rmul__", [](const ag::Tensor& a, ag::Float b) { return b * a; }, "Right multiply by scalar.")
        .def("__truediv__", [](const ag::Tensor& a, const ag::Tensor& b) { return a / b; }, "Elementwise division.")
        .def("__truediv__", [](const ag::Tensor& a, ag::Float b) { return a / b; }, "Divide by scalar.")
        .def("__rtruediv__", [](const ag::Tensor& a, ag::Float b) { return b / a; }, "Right divide by scalar.")
        .def("__neg__", [](const ag::Tensor& a) { return -a; }, "Negation.");

        m.def("relu", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::relu), "ReLU activation.");
        m.def("leaky_relu", static_cast<ag::Tensor(*)(const ag::Tensor&, ag::Float)>(&ag::leaky_relu),
            py::arg("input"), py::arg("negative_slope") = ag::Float(0.01), "LeakyReLU activation.");
        m.def("tanh", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::tanh), "Tanh activation.");
        m.def("sigmoid", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::sigmoid), "Sigmoid activation.");
        m.def("softmax", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::softmax), "Softmax activation.");
        m.def("softplus", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::softplus), "Softplus activation.");
        m.def("exp", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::exp), "Elementwise exponential.");
        m.def("log", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::log), "Elementwise natural logarithm.");
        m.def("pow", static_cast<ag::Tensor(*)(const ag::Tensor&, ag::Float)>(&ag::pow), "Elementwise power.");
        m.def("sqrt", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::sqrt), "Elementwise square root.");
        m.def("sum", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::sum), "Sum all elements.");
        m.def("mean", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::mean), "Mean of all elements.");
        m.def("transpose", static_cast<ag::Tensor(*)(const ag::Tensor&)>(&ag::transpose), "Transpose tensor.");
    m.def("draw_graph", &ag::draw_graph, py::arg("tensor"), py::arg("filename"), "Draw computation graph to file.");
    m.def("manual_seed", &ag::manual_seed, py::arg("seed"), "Set the random number generator seed.");

    py::class_<nn::Layer, std::shared_ptr<nn::Layer>>(m, "Layer", R"doc(
        Abstract base class for neural network layers.
        
        Provides interface for forward and zero_grad.
    )doc")
        .def("forward", &nn::Layer::forward, "Forward pass.")
        .def("zero_grad", &nn::Layer::zero_grad, "Zero gradients.");

    py::class_<nn::Linear, nn::Layer, std::shared_ptr<nn::Linear>>(m, "Linear", R"doc(
        Fully connected (dense) layer.
        
        Args:
            input_dim (int): Input dimension
            output_dim (int): Output dimension
            sparsity (float, optional): Sparsity level for sparse initialization (0-1).
                                        If provided, uses sparse init instead of LeCun init.
    )doc")
        .def(py::init<int, int>(), py::arg("input_dim"), py::arg("output_dim"), "Create a Linear layer with LeCun initialization.")
        .def(py::init<int, int, ag::Float>(), py::arg("input_dim"), py::arg("output_dim"), py::arg("sparsity"), "Create a Linear layer with sparse initialization.")
        .def("forward", &nn::Linear::forward, "Forward pass.")
        .def("zero_grad", &nn::Linear::zero_grad, "Zero gradients.")
        .def_readwrite("weights", &nn::Linear::weights, "Weight tensor.")
        .def_readwrite("bias", &nn::Linear::bias, "Bias tensor.");

    py::class_<nn::Conv2D, nn::Layer, std::shared_ptr<nn::Conv2D>>(m, "Conv2D", R"doc(
        2D convolutional layer.
        
        Args:
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            kernel_size (int): Kernel size
            stride (int): Stride (default: 1)
            padding (int): Padding (default: 0)
    )doc")
        .def(py::init<int, int, int, int, int>(), py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"), py::arg("stride") = 1, py::arg("padding") = 0, "Create a Conv2D layer.")
        .def("forward", &nn::Conv2D::forward, "Forward pass.")
        .def("zero_grad", &nn::Conv2D::zero_grad, "Zero gradients.")
        .def_readwrite("weights", &nn::Conv2D::weights, "Weight tensor.")
        .def_readwrite("bias", &nn::Conv2D::bias, "Bias tensor.");

    py::class_<nn::Flatten, nn::Layer, std::shared_ptr<nn::Flatten>>(m, "Flatten", R"doc(
        Flattens input to 2D.
    )doc")
        .def(py::init<>(), "Create a Flatten layer.")
        .def("forward", &nn::Flatten::forward, "Forward pass.")
        .def("zero_grad", &nn::Flatten::zero_grad, "Zero gradients.");

    py::class_<nn::ReLU, nn::Layer, std::shared_ptr<nn::ReLU>>(m, "ReLU", R"doc(
        ReLU activation layer.
    )doc")
        .def(py::init<>(), "Create a ReLU layer.")
        .def("forward", &nn::ReLU::forward, "Forward pass.")
        .def("zero_grad", &nn::ReLU::zero_grad, "Zero gradients.");

    py::class_<nn::LeakyReLU, nn::Layer, std::shared_ptr<nn::LeakyReLU>>(m, "LeakyReLU", R"doc(
        LeakyReLU activation layer.
    )doc")
        .def(py::init<>(), "Create a LeakyReLU layer.")
        .def("forward", &nn::LeakyReLU::forward, "Forward pass.")
        .def("zero_grad", &nn::LeakyReLU::zero_grad, "Zero gradients.");

    py::class_<nn::Softplus, nn::Layer, std::shared_ptr<nn::Softplus>>(m, "Softplus", R"doc(
        Softplus activation layer: f(x) = log(1 + exp(x)).
    )doc")
        .def(py::init<>(), "Create a Softplus layer.")
        .def("forward", &nn::Softplus::forward, "Forward pass.")
        .def("zero_grad", &nn::Softplus::zero_grad, "Zero gradients.");

    py::class_<nn::Softmax, nn::Layer, std::shared_ptr<nn::Softmax>>(m, "Softmax", R"doc(
        Softmax activation layer.
    )doc")
        .def(py::init<>(), "Create a Softmax layer.")
        .def("forward", &nn::Softmax::forward, "Forward pass.")
        .def("zero_grad", &nn::Softmax::zero_grad, "Zero gradients.");

    py::class_<nn::LayerNorm, nn::Layer, std::shared_ptr<nn::LayerNorm>>(m, "LayerNorm", R"doc(
        Layer normalization layer.
        
        Args:
            epsilon (float): Small constant for numerical stability (default: 1e-5)
    )doc")
        .def(py::init<ag::Float>(), py::arg("epsilon") = ag::Float(1e-5), "Create a LayerNorm layer.")
        .def("forward", &nn::LayerNorm::forward, "Forward pass.")
        .def("zero_grad", &nn::LayerNorm::zero_grad, "Zero gradients.");

    py::class_<nn::Sequential>(m, "Sequential", R"doc(
        Container for stacking layers sequentially.
    )doc")
        .def(py::init<>(), "Create an empty Sequential model.")
    .def("add", [](nn::Sequential &self, const std::shared_ptr<nn::Layer>& layer){ self.add(layer); }, py::arg("layer"), "Add a layer.")
        .def("forward", &nn::Sequential::forward, "Forward pass.")
        .def("zero_grad", &nn::Sequential::zero_grad, "Zero gradients.")
        .def("layers", [](const nn::Sequential& self) { return self.layers(); }, "Get list of layers.");

    py::class_<ag::Optimizer, std::shared_ptr<ag::Optimizer>>(m, "Optimizer", R"doc(
        Base class for optimizers.
        
        Provides step, zero_grad, and add_parameters interface.
    )doc")
        .def("step", &ag::Optimizer::step, "Perform an optimization step.")
        .def("zero_grad", &ag::Optimizer::zero_grad, "Zero gradients of all parameters.")
        .def("add_parameters", &ag::Optimizer::add_parameters, "Add parameters to optimize.");

    py::class_<ag::SGD, ag::Optimizer, std::shared_ptr<ag::SGD>>(m, "SGD", R"doc(
        Stochastic Gradient Descent optimizer.
        
        Args:
            learning_rate (float): Learning rate
    )doc")
        .def(py::init<ag::Float>(), py::arg("learning_rate"), "Create an SGD optimizer.")
        .def("add_parameters", &ag::SGD::add_parameters, "Add parameters to optimize.")
        .def("step", &ag::SGD::step, "Perform an optimization step.")
        .def("zero_grad", &ag::SGD::zero_grad, "Zero gradients of all parameters.");

    py::class_<ag::RMSProp, ag::Optimizer, std::shared_ptr<ag::RMSProp>>(m, "RMSProp", R"doc(
        RMSProp optimizer.
        
        Args:
            learning_rate (float): Learning rate
            alpha (float): Decay rate for squared gradient average (default: 0.99)
            epsilon (float): Numerical stability constant (default: 1e-8)
    )doc")
        .def(py::init<ag::Float, ag::Float, ag::Float>(),
             py::arg("learning_rate") = ag::Float(0.01),
             py::arg("alpha") = ag::Float(0.99),
             py::arg("epsilon") = ag::Float(1e-8),
             "Create an RMSProp optimizer.")
        .def("add_parameters", &ag::RMSProp::add_parameters, "Add parameters to optimize.")
        .def("step", &ag::RMSProp::step, "Perform an optimization step.")
        .def("zero_grad", &ag::RMSProp::zero_grad, "Zero gradients of all parameters.");
}