#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "tensorflow/lite/schema/schema_generated.h"

namespace {

using tflite::BuiltinOperator;
using tflite::Operator;
using tflite::SubGraph;
using tflite::Tensor;

bool IsIndex(int index, std::size_t count) {
  return index >= 0 && static_cast<std::size_t>(index) < count;
}

const Tensor* GetTensor(const SubGraph& graph,
                        const flatbuffers::Vector<std::int32_t>* indices,
                        unsigned slot) {
  const auto* tensors = graph.tensors();
  if (!indices || slot >= indices->size() || !tensors ||
      !IsIndex(indices->Get(slot), tensors->size())) {
    return nullptr;
  }
  return tensors->Get(indices->Get(slot));
}

std::string Shape(const Tensor& tensor) {
  std::ostringstream out;
  const auto* shape = tensor.shape();
  out << '[';
  if (shape) {
    for (std::size_t i = 0; i < shape->size(); ++i) {
      if (i != 0) {
        out << ',';
      }
      out << shape->Get(i);
    }
  }
  out << ']';
  return out.str();
}

template <typename T>
void WriteQuantValues(std::ostream& out, const flatbuffers::Vector<T>* values) {
  if (!values || values->size() == 0) {
    out << '-';
    return;
  }
  const auto extrema = std::minmax_element(values->begin(), values->end());
  out << *extrema.first;
  if (*extrema.first != *extrema.second) {
    out << ".." << *extrema.second;
  }
  out << " (" << values->size() << ')';
}

std::string Quantization(const Tensor& tensor) {
  const auto* quant = tensor.quantization();
  if (!quant || !quant->scale() || quant->scale()->size() == 0) {
    return "-";
  }
  std::ostringstream out;
  out.precision(std::numeric_limits<float>::max_digits10);
  out << "scale=";
  WriteQuantValues(out, quant->scale());
  out << ",zp=";
  WriteQuantValues(out, quant->zero_point());
  out << ",axis=" << quant->quantized_dimension();
  return out.str();
}

std::int64_t Elements(const flatbuffers::Vector<std::int32_t>& shape) {
  std::int64_t count = 1;
  for (const std::int32_t dim : shape) {
    if (dim <= 0 || count > std::numeric_limits<std::int64_t>::max() / dim) {
      return 0;
    }
    count *= dim;
  }
  return count;
}

int LastDim(const flatbuffers::Vector<std::int32_t>& shape, int from_end) {
  return shape.Get(shape.size() - from_end);
}

bool ReportOp(const tflite::Model& model, unsigned graph_index,
              const SubGraph& graph, unsigned op_index, const Operator& op,
              BuiltinOperator code) {
  const Tensor* lhs = GetTensor(graph, op.inputs(), 0);
  const Tensor* rhs = GetTensor(graph, op.inputs(), 1);
  const Tensor* output = GetTensor(graph, op.outputs(), 0);
  if (!lhs || !rhs || !output || !lhs->shape() || !rhs->shape() ||
      !output->shape()) {
    return false;
  }

  const auto& a = *lhs->shape();
  const auto& b = *rhs->shape();
  const auto& c = *output->shape();
  if (!Elements(a) || !Elements(b) || !Elements(c)) {
    return false;
  }

  std::int64_t m = 0;
  int n = 0;
  int k = 0;
  bool adj_x = false;
  bool adj_y = false;
  const bool fully_connected = code == tflite::BuiltinOperator_FULLY_CONNECTED;
  if (fully_connected) {
    if (b.size() != 2 || c.size() == 0) {
      return false;
    }
    // In TFLite, FC filters are stored as [output_depth, accumulation_depth].
    n = LastDim(b, 2);
    k = LastDim(b, 1);
    m = Elements(a) / k;
    if (Elements(a) % k != 0 || LastDim(c, 1) != n || Elements(c) / n != m) {
      return false;
    }
  } else {
    if (a.size() < 2 || b.size() < 2 || c.size() < 2) {
      return false;
    }
    const auto* options = op.builtin_options_as_BatchMatMulOptions();
    if (options) {
      adj_x = options->adj_x();
      adj_y = options->adj_y();
    }
    m = LastDim(a, adj_x ? 1 : 2);
    k = LastDim(a, adj_x ? 2 : 1);
    n = LastDim(b, adj_y ? 2 : 1);
    if (k != LastDim(b, adj_y ? 1 : 2) || m != LastDim(c, 2) ||
        n != LastDim(c, 1)) {
      return false;
    }
  }

  const auto* buffers = model.buffers();
  const auto* rhs_buffer = buffers && rhs->buffer() < buffers->size()
                               ? buffers->Get(rhs->buffer())
                               : nullptr;
  const bool rhs_constant =
      rhs_buffer && rhs_buffer->data() && rhs_buffer->data()->size() > 0;

  std::cout << graph_index << '\t' << op_index << '\t'
            << tflite::EnumNameBuiltinOperator(code) << '\t' << m << '\t' << n
            << '\t' << k << '\t' << Elements(c) / m / n << '\t' << Shape(*lhs)
            << '\t' << Shape(*rhs) << '\t' << Shape(*output) << '\t';
  if (fully_connected) {
    std::cout << "-\t-";
  } else {
    std::cout << adj_x << '\t' << adj_y;
  }
  std::cout << '\t' << rhs_constant << '\t'
            << tflite::EnumNameTensorType(lhs->type()) << '\t'
            << tflite::EnumNameTensorType(rhs->type()) << '\t'
            << tflite::EnumNameTensorType(output->type()) << '\t'
            << Quantization(*lhs) << '\t' << Quantization(*rhs) << '\t'
            << Quantization(*output) << '\n';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: inspect_model_ops model.tflite\n";
    return 2;
  }

  std::ifstream input(argv[1], std::ios::binary);
  if (!input) {
    std::cerr << "Could not open " << argv[1] << '\n';
    return 1;
  }
  const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(input),
                                        std::istreambuf_iterator<char>()};
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cerr << "Invalid TFLite model: " << argv[1] << '\n';
    return 1;
  }

  const auto& model = *tflite::GetModel(bytes.data());
  const auto* subgraphs = model.subgraphs();
  const auto* codes = model.operator_codes();
  if (!subgraphs || !codes) {
    std::cerr << "The model has no subgraphs or operator codes\n";
    return 1;
  }

  std::cout << "subgraph\top_index\top\tM\tN\tK\tmatrices\tlhs_shape\trhs_shape"
               "\toutput_shape\tadj_x\tadj_y\trhs_constant\tlhs_type\trhs_type"
               "\toutput_type\tlhs_quant\trhs_quant\toutput_quant\n";
  for (unsigned g = 0; g < subgraphs->size(); ++g) {
    const auto& graph = *subgraphs->Get(g);
    const auto* ops = graph.operators();
    if (!ops) {
      continue;
    }
    for (unsigned index = 0; index < ops->size(); ++index) {
      const auto& op = *ops->Get(index);
      if (op.opcode_index() >= codes->size()) {
        std::cerr << "Invalid opcode index at subgraph " << g << ", operator "
                  << index << '\n';
        return 1;
      }
      const auto& entry = *codes->Get(op.opcode_index());
      const auto code = static_cast<BuiltinOperator>(
          std::max(static_cast<int>(entry.builtin_code()),
                   static_cast<int>(entry.deprecated_builtin_code())));
      if ((code == tflite::BuiltinOperator_FULLY_CONNECTED ||
           code == tflite::BuiltinOperator_BATCH_MATMUL) &&
          !ReportOp(model, g, graph, index, op, code)) {
        std::cerr << "Unsupported shapes at subgraph " << g << ", operator "
                  << index << '\n';
        return 1;
      }
    }
  }
  return std::cout ? 0 : 1;
}
