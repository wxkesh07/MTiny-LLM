#pragma once

#include "mtiny/backend.h"

namespace mtiny {

// Factory function for CPU backend
Backend* create_cpu_backend();

} // namespace mtiny