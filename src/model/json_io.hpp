#pragma once

#include <miter/model.hpp>

#include <string>
#include <string_view>

namespace miter {

/// The model as JSON. `format_version` 0 writes the newest format the model needs (4 when it has
/// routes of absent categorical codes (MITER_EXP_CATROUTE), else 3 when it has oblivious trees,
/// else 2 for shared multiclass rounds, else 1). 1 or 2 write a file older miter can read:
/// oblivious trees are expanded to the full form (1 is refused for shared multiclass rounds, which
/// need 2). 3 writes the trees as they are stored. 1 to 3 leave the routes out (that file predicts
/// absent codes with default_go_left); 4 writes them. Other values throw std::invalid_argument.
std::string model_to_json(const Model& model, int format_version = 0);
Model model_from_json(std::string_view json_text);

void save_model_json(const Model& model, const std::string& path, int format_version = 0);
Model load_model_json(const std::string& path);

} // namespace miter
