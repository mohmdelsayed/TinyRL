/**
 * @file draw_graph.h
 * @brief Visualize computational graphs as GraphViz DOT files.
 * 
 * Exports the autograd computation graph to DOT format for debugging.
 * View with: dot -Tpng graph.dot -o graph.png
 * 
 * @example
 *   Tensor loss = ...;
 *   ag::draw_graph(loss, "graph.dot");
 */

#pragma once
#include "autograd.h"
#include <fstream>
#include <functional>
#include <string>
#include <sstream>
#include <unordered_map>

namespace ag {

/// Export computation graph to GraphViz DOT format
inline void draw_graph(const Tensor& tensor, const std::string& filename) {
    if (filename.empty()) throw std::invalid_argument("Filename cannot be empty");
    
    std::ofstream file(filename);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);

    file << "digraph ComputationGraph {\n"
         << "  rankdir=BT;\n"  // Bottom to top for forward direction
         << "  node [fontname=\"Helvetica\", fontsize=10];\n"
         << "  edge [fontsize=8];\n\n";

    std::unordered_map<TensorImpl*, std::string> node_ids;
    int node_counter = 0;
    int op_counter = 0;

    // Helper to get/create unique ID for a tensor node
    auto get_node_id = [&](TensorImpl* n) -> std::string {
        if (node_ids.count(n)) return node_ids[n];
        std::string id = "tensor_" + std::to_string(node_counter++);
        node_ids[n] = id;
        return id;
    };

    // Helper to format shape in a clear way
    auto format_shape = [](const Matrix::Shape& sh) -> std::string {
        std::ostringstream oss;
        // Find last non-trivial dimension, but always show at least 2 dims
        int last_dim = 1;  // Minimum: show 2 dimensions (e.g., 1x1)
        for (int i = 0; i < 4; ++i) {
            if (sh[i] > 1) last_dim = i;
        }
        if (last_dim < 1) last_dim = 1;  // Ensure at least 2 dimensions
        // Format as NxMx...
        oss << sh[0];
        for (int i = 1; i <= last_dim; ++i) {
            oss << "x" << sh[i];
        }
        return oss.str();
    };

    std::function<void(std::shared_ptr<TensorImpl>)> visit = [&](std::shared_ptr<TensorImpl> n) {
        if (!n || node_ids.count(n.get())) return;
        
        std::string node_id = get_node_id(n.get());
        std::string shape_str = format_shape(n->shape());
        
        // Build label: show name if available, add shape on second line
        std::string label;
        if (!n->name().empty()) {
            label = n->name() + "\\nshape: " + shape_str;
        } else {
            // For unnamed tensors, show a generic label with shape
            label = "tensor\\nshape: " + shape_str;
        }
        
        // Tensor node styling
        const char* color = n->requires_grad() ? "lightblue" : "lightgray";
        const char* style = n->parents().empty() ? "filled,bold" : "filled";  // Bold border for leaves
        
        file << "  " << node_id << " [label=\"" << label << "\", shape=box, style=\"" 
             << style << "\", fillcolor=" << color << "];\n";

        // If this node has parents, create an operation node
        if (!n->parents().empty()) {
            std::string op_id = "op_" + std::to_string(op_counter++);
            std::string op_label = n->op_name().empty() ? "op" : n->op_name();
            
            // Operation node (ellipse, gold)
            file << "  " << op_id << " [label=\"" << op_label 
                 << "\", shape=ellipse, style=filled, fillcolor=gold];\n";
            
            // Edge from operation to output tensor
            file << "  " << op_id << " -> " << node_id << ";\n";
            
            // Edges from parent tensors to operation
            for (const auto& p : n->parents()) {
                visit(p);
                std::string parent_id = get_node_id(p.get());
                file << "  " << parent_id << " -> " << op_id << ";\n";
            }
        }
    };

    visit(tensor.impl());
    
    // Add legend
    file << "\n  // Legend\n"
         << "  subgraph cluster_legend {\n"
         << "    label=\"Legend\";\n"
         << "    fontsize=10;\n"
         << "    style=dashed;\n"
         << "    leg_leaf [label=\"Leaf Tensor\\n(input/param)\", shape=box, style=\"filled,bold\", fillcolor=lightblue];\n"
         << "    leg_inter [label=\"Intermediate\\nTensor\", shape=box, style=filled, fillcolor=lightblue];\n"
         << "    leg_const [label=\"Constant\\n(no grad)\", shape=box, style=filled, fillcolor=lightgray];\n"
         << "    leg_op [label=\"Operation\", shape=ellipse, style=filled, fillcolor=gold];\n"
         << "    leg_leaf -> leg_op [style=invis];\n"
         << "    leg_op -> leg_inter [style=invis];\n"
         << "    leg_inter -> leg_const [style=invis];\n"
         << "  }\n";
    
    file << "}\n";
}

} // namespace ag
