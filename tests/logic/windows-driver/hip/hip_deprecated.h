#pragma once
// Headerless ABI fixture only: HIP 5's device structure (the SDK keeps it as hipDeviceProp_tR0000).
#include "hip_runtime_api.h"
struct hipDeviceProp_tR0000 {
  MOM_TEST_HIP_SHARED_PROPERTIES
  int gcnArch;
};
