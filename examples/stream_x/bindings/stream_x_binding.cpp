#include "stream_ac_discrete.h"
#include "stream_ac_continuous.h"
#include "stream_q.h"
#include "obgd.h"
#include "data_normalizer.h"
#include <module.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <dtype.h>

namespace py = pybind11;

// Copy Matrix type caster from AutoGrad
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

            // Get dimensions and create shape array (always 4D)
            ag::Matrix::Shape shape{1, 1, 1, 1};
            size_t total_size = 1;
            int ndim = static_cast<int>(array.ndim());
            if (ndim > 4) {
                throw std::runtime_error("Matrix supports up to 4 dimensions");
            }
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

PYBIND11_MODULE(stream_x, m) {
     m.doc() = R"doc(
          Streaming RL algorithms built on AutoGrad.

          This module provides Python bindings for streaming RL agents, optimizers, and utilities.
     )doc";

     // Discrete action agent
     py::class_<DiscreteStreamAC>(m, "DiscreteStreamAC", R"doc(
          Actor-Critic agent with streaming updates (discrete actions).
        
          Args:
               n_obs (int): Number of observation features (default: 11)
               n_actions (int): Number of actions (default: 3)
               lr (float): Learning rate (default: 1.0)
               gamma (float): Discount factor (default: 0.99)
               lambda_ (float): Lambda for traces (default: 0.8)
               kappa_policy (float): Policy overshooting (default: 3.0)
               kappa_value (float): Value overshooting (default: 2.0)
               overshooting_info (bool): Track overshooting info (default: False)
     )doc")
          .def(py::init<int, int, ag::Float, ag::Float, ag::Float, ag::Float, ag::Float, bool>(),
               py::arg("n_obs") = 11, py::arg("n_actions") = 3,
               py::arg("lr") = ag::Float(1.0), py::arg("gamma") = ag::Float(0.99), py::arg("lambda_") = ag::Float(0.8),
               py::arg("kappa_policy") = ag::Float(3.0), py::arg("kappa_value") = ag::Float(2.0),
               py::arg("overshooting_info") = false)
          .def("set_model", &DiscreteStreamAC::set_model, py::arg("actor"), py::arg("critic"), R"doc(
               Set the actor and critic networks.
               
               Args:
                    actor (Sequential): Actor network (should output softmax probabilities)
                    critic (Sequential): Critic network (should output single value)
          )doc")
         // Tensor-friendly overloads for compatibility with Python Tensor API
         .def("sample_action", static_cast<ag::Tensor (DiscreteStreamAC::*)(const ag::Tensor&)>(&DiscreteStreamAC::sample_action))
         .def("update", static_cast<void (DiscreteStreamAC::*)(const ag::Tensor&, const ag::Tensor&, const ag::Tensor&, const ag::Tensor&, bool, ag::Float)>(&DiscreteStreamAC::update),
              py::arg("state"), py::arg("action"), py::arg("reward"), py::arg("next_state"), py::arg("done"), py::arg("entropy_coeff") = ag::Float(0.01))
         // Numpy/matrix convenience wrappers
         .def("sample_action", [](DiscreteStreamAC& self, const ag::Matrix& observation) {
               ag::Tensor state(observation, false);
               ag::Tensor action_idx = self.sample_action(state);
               return static_cast<int>(action_idx.item());
          }, R"doc(
               Sample an action index from the policy given an observation.
               Args:
                    observation (np.ndarray): Observation vector.
               Returns:
                    int: Sampled action index.
          )doc")
         .def("update", [](DiscreteStreamAC& self,
                             const ag::Matrix& state,
                             int action_index,
                             ag::Float reward,
                             const ag::Matrix& next_state,
                             bool done,
                             ag::Float entropy_coeff) {
               ag::Tensor s(state, false);
               ag::Tensor a(ag::Matrix::Constant(1, 1, ag::Float(action_index)), false);
               ag::Tensor r(ag::Matrix::Constant(1, 1, reward), false);
               ag::Tensor ns(next_state, false);
               self.update(s, a, r, ns, done, entropy_coeff);
          },
          py::arg("state"), py::arg("action_index"), py::arg("reward"), py::arg("next_state"),
          py::arg("done"), py::arg("entropy_coeff") = ag::Float(0.01), R"doc(
               Update the agent with a transition tuple.
          )doc")
          .def("scale_reward", &DiscreteStreamAC::scale_reward, R"doc(
               Scale reward using running statistics.
          )doc")
          .def("normalize_observation", &DiscreteStreamAC::normalize_observation, R"doc(
               Normalize observation using running statistics.
          )doc");

     // Continuous action agent
     py::class_<ContinuousStreamAC>(m, "ContinuousStreamAC", R"doc(
          Actor-Critic agent with streaming updates (continuous actions).

          Args:
               n_obs (int): Number of observation features (default: 11)
               lr (float): Learning rate (default: 1.0)
               gamma (float): Discount factor (default: 0.99)
               lambda_ (float): Lambda for traces (default: 0.8)
               kappa_policy (float): Policy overshooting (default: 3.0)
               kappa_value (float): Value overshooting (default: 2.0)
               overshooting_info (bool): Track overshooting info (default: False)
     )doc")
          .def(py::init<int, ag::Float, ag::Float, ag::Float, ag::Float, ag::Float, bool>(),
               py::arg("n_obs") = 11,
               py::arg("lr") = ag::Float(1.0), py::arg("gamma") = ag::Float(0.99), py::arg("lambda_") = ag::Float(0.8),
               py::arg("kappa_policy") = ag::Float(3.0), py::arg("kappa_value") = ag::Float(2.0),
               py::arg("overshooting_info") = false)
          .def("set_model", &ContinuousStreamAC::set_model, 
               py::arg("actor_backbone"), py::arg("mu_head"), py::arg("std_head"), py::arg("critic"), R"doc(
               Set the actor and critic networks.
               
               Args:
                    actor_backbone (Sequential): Actor backbone network (shared features)
                    mu_head (Sequential): Mean head network (outputs action means)
                    std_head (Sequential): Std head network (outputs action stds, should end with Softplus)
                    critic (Sequential): Critic network (should output single value)
          )doc")
          // Tensor-friendly overloads for compatibility with existing Python examples
          .def("sample_action", static_cast<ag::Tensor (ContinuousStreamAC::*)(const ag::Tensor&)>(&ContinuousStreamAC::sample_action))
          .def("update", static_cast<void (ContinuousStreamAC::*)(const ag::Tensor&, const ag::Tensor&, const ag::Tensor&, const ag::Tensor&, bool, ag::Float)>(&ContinuousStreamAC::update),
                py::arg("state"), py::arg("action"), py::arg("reward"), py::arg("next_state"), py::arg("done"), py::arg("entropy_coeff") = ag::Float(0.01))
          .def("sample_action", [](ContinuousStreamAC& self, const ag::Matrix& observation) {
               ag::Tensor state(observation, false);
               ag::Tensor action = self.sample_action(state);
               return action.value();
          }, R"doc(
               Sample a continuous action from the policy given an observation.
               Returns a NumPy array with shape (1, n_actions).
          )doc")
          .def("update", [](ContinuousStreamAC& self,
                             const ag::Matrix& state,
                             const ag::Matrix& action,
                             ag::Float reward,
                             const ag::Matrix& next_state,
                             bool done,
                             ag::Float entropy_coeff) {
               ag::Tensor s(state, false);
               ag::Tensor a(action, false);
               ag::Tensor r(ag::Matrix::Constant(1, 1, reward), false);
               ag::Tensor ns(next_state, false);
               self.update(s, a, r, ns, done, entropy_coeff);
          },
          py::arg("state"), py::arg("action"), py::arg("reward"), py::arg("next_state"),
          py::arg("done"), py::arg("entropy_coeff") = ag::Float(0.01))
          .def("scale_reward", &ContinuousStreamAC::scale_reward)
          .def("normalize_observation", &ContinuousStreamAC::normalize_observation);

     // Optimizer (exposed without add_parameters to avoid passing C++ layer types from Python)
     py::class_<ObGD, std::shared_ptr<ObGD>>(m, "ObGD")
          .def(py::init<ag::Float, ag::Float, ag::Float, ag::Float>(),
               py::arg("learning_rate") = ag::Float(0.1), py::arg("gamma") = ag::Float(0.99),
               py::arg("lambda_") = ag::Float(0.8), py::arg("kappa") = ag::Float(2.0))
          .def("zero_grad", &ObGD::zero_grad)
          .def("step", &ObGD::step);

     py::class_<NormalizeObservation>(m, "NormalizeObservation", R"doc(
          Normalize observations using running mean and variance.
        
          Args:
               rows (int): Number of rows.
               cols (int): Number of columns.
               epsilon (float): Small constant for numerical stability (default: 1e-8)
     )doc")
          .def(py::init<int, int, ag::Float>(),
               py::arg("rows"), py::arg("cols"), py::arg("epsilon") = ag::Float(1e-8))
          .def("normalize", &NormalizeObservation::normalize, R"doc(
               Normalize the input observation.
               Args:
                    observation (np.ndarray): Raw observation.
               Returns:
                    np.ndarray: Normalized observation.
          )doc");

     py::class_<ScaleReward>(m, "ScaleReward", R"doc(
          Scale rewards using running statistics.
        
          Args:
               gamma (float): Discount factor (default: 0.99)
               epsilon (float): Small constant for numerical stability (default: 1e-8)
     )doc")
          .def(py::init<ag::Float, ag::Float>(),
               py::arg("gamma") = ag::Float(0.99), py::arg("epsilon") = ag::Float(1e-8))
          .def("scale", &ScaleReward::scale, R"doc(
               Scale the input reward.
               Args:
                    reward (float): Raw reward.
               Returns:
                    float: Scaled reward.
          )doc");

     // StreamQ - Q-learning agent with customizable network architecture
     py::class_<StreamQ>(m, "StreamQ", R"doc(
          StreamQ agent for Q-learning with eligibility traces.
        
          Allows setting a custom network architecture via set_model().
        
          Args:
               n_obs (int): Number of observation features (used for normalization)
               n_actions (int): Number of actions
               lr (float): Learning rate (default: 1.0)
               gamma (float): Discount factor (default: 0.99)
               lambda_ (float): Lambda for eligibility traces (default: 0.8)
               kappa (float): Overshooting bound (default: 2.0)
               epsilon_start (float): Initial epsilon for exploration (default: 1.0)
               epsilon_target (float): Final epsilon (default: 0.01)
               exploration_fraction (float): Fraction of training for epsilon decay (default: 0.1)
               total_steps (int): Total training steps (default: 1000000)
               overshooting_info (bool): Print overshooting warnings (default: False)
     )doc")
          .def(py::init<int, int, float, float, float, float, float, float, float, int, bool>(),
               py::arg("n_obs"),
               py::arg("n_actions"),
               py::arg("lr") = 1.0f,
               py::arg("gamma") = 0.99f,
               py::arg("lambda_") = 0.8f,
               py::arg("kappa") = 2.0f,
               py::arg("epsilon_start") = 1.0f,
               py::arg("epsilon_target") = 0.01f,
               py::arg("exploration_fraction") = 0.1f,
               py::arg("total_steps") = 1000000,
               py::arg("overshooting_info") = false)
          .def("set_model", &StreamQ::set_model, py::arg("model"),
               R"doc(
                    Set the Q-network model.
                    
                    Args:
                         model (Sequential): Q-network (should output n_actions Q-values)
               )doc")
          // Tensor-friendly sample_action that returns (action, is_nongreedy) tuple
          .def("sample_action", [](StreamQ& self, const ag::Tensor& state) {
               auto [action, is_nongreedy] = self.sample_action(state);
               return py::make_tuple(action, is_nongreedy);
          }, py::arg("state"),
               R"doc(
                    Sample an action using epsilon-greedy policy with linear schedule.
                    Args:
                         state (Tensor): Observation tensor.
                    Returns:
                         tuple: (action_index, is_nongreedy) where is_nongreedy indicates
                                if a random action was taken that differs from greedy.
               )doc")
          // Matrix convenience wrapper for sample_action
          .def("sample_action", [](StreamQ& self, const ag::Matrix& observation) {
               ag::Tensor state(observation, false);
               auto [action, is_nongreedy] = self.sample_action(state);
               return py::make_tuple(action, is_nongreedy);
          }, py::arg("observation"),
               R"doc(
                    Sample an action using epsilon-greedy policy.
                    Args:
                         observation (np.ndarray): Observation array.
                    Returns:
                         tuple: (action_index, is_nongreedy)
               )doc")
          // Tensor update
          .def("update", static_cast<void (StreamQ::*)(const ag::Tensor&, int, float, const ag::Tensor&, bool, bool)>(&StreamQ::update),
               py::arg("state"), py::arg("action"), py::arg("reward"),
               py::arg("next_state"), py::arg("done"), py::arg("is_nongreedy") = false,
               R"doc(
                    Update the agent with a transition.
                    Args:
                         state (Tensor): Current state.
                         action (int): Action taken.
                         reward (float): Reward received.
                         next_state (Tensor): Next state.
                         done (bool): Whether episode ended.
                         is_nongreedy (bool): Whether action was non-greedy (resets traces).
               )doc")
          // Matrix convenience wrapper for update
          .def("update", [](StreamQ& self,
                            const ag::Matrix& state,
                            int action,
                            float reward,
                            const ag::Matrix& next_state,
                            bool done,
                            bool is_nongreedy) {
               ag::Tensor s(state, false);
               ag::Tensor ns(next_state, false);
               self.update(s, action, reward, ns, done, is_nongreedy);
          },
          py::arg("state"), py::arg("action"), py::arg("reward"),
          py::arg("next_state"), py::arg("done"), py::arg("is_nongreedy") = false,
               R"doc(
                    Update the agent with a transition (numpy arrays).
                    Args:
                         state (np.ndarray): Current state.
                         action (int): Action taken.
                         reward (float): Reward received.
                         next_state (np.ndarray): Next state.
                         done (bool): Whether episode ended.
                         is_nongreedy (bool): Whether action was non-greedy (resets traces).
               )doc")
          .def("scale_reward", &StreamQ::scale_reward,
               py::arg("reward"), py::arg("done"),
               R"doc(Scale reward using running statistics.)doc")
          .def("normalize_observation", &StreamQ::normalize_observation,
               py::arg("obs"),
               R"doc(Normalize observation using running statistics.)doc")
          .def("get_epsilon", &StreamQ::get_epsilon,
               R"doc(Get current epsilon value.)doc");

     // Version information
     m.attr("__version__") = "1.0.0";
}
