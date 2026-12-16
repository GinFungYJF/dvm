/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include "acl/acl_rt.h"
#include "dvm.h"

#define CHECK(expr)                                         \
  do {                                                      \
    if (auto ret = (expr); ret != 0) {                      \
      std::fprintf(stderr, "%s failed (%d)\n", #expr, ret); \
      return 1;                                             \
    }                                                       \
  } while (0)

static int CheckRelocation(aclrtStream stream, int steps) {
  constexpr int64_t n = 1024;
  constexpr size_t bytes = n * sizeof(float);
  void *data;
  CHECK(aclrtMalloc(&data, 4 * bytes, ACL_MEM_MALLOC_HUGE_FIRST));
  auto input = static_cast<float *>(data);
  float host[3 * n];
  std::fill_n(host, n, 1.0f);
  CHECK(aclrtMemcpy(input, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));

  dvm::Kernel kernel;
  kernel.Reset(dvm::kVector, 0);
  dvm::IntArrayRef shape(&n, 1);
  auto x = kernel.Load(input, &shape, dvm::kFloat32);
  auto value = x;
  for (int i = 0; i < steps; ++i) {
    value = kernel.Binary<dvm::kAdd>(value, x);
  }
  auto out = kernel.Store(nullptr, value);
  auto size = kernel.PreCodeGen();
  void *workspace = nullptr;
  if (size) CHECK(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
  auto launch = [&](float *dst) {
    dvm::RelocEntry reloc(out, dst);
    return kernel.Launch(&reloc, 1, workspace, stream);
  };

  aclmdlRI graph;
  CHECK(aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_RELAXED));
  CHECK(launch(input + n));
  CHECK(launch(input + 2 * n));
  CHECK(aclmdlRICaptureEnd(stream, &graph));
  // Rebinding the same kernel outside the graph must not redirect either captured store.
  CHECK(launch(input + 3 * n));
  CHECK(aclrtSynchronizeStream(stream));
  for (bool replay : {true, false}) {
    CHECK(aclrtMemset(input + n, 3 * bytes, 0, 3 * bytes));
    if (replay) {
      CHECK(aclmdlRIExecuteAsync(graph, stream));
    } else {
      // Ordinary asynchronous launches can also overwrite a pending copy's source.
      CHECK(launch(input + n));
      CHECK(launch(input + 2 * n));
    }
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(host, 3 * bytes, input + n, 3 * bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (int i = 0; i < 3 * n; ++i) {
      float expected = i < 2 * n ? steps + 1.0f : 0.0f;
      if (host[i] != expected) {
        std::fprintf(stderr, "%s output[%d] expected %f, got %f\n", replay ? "replay" : "async", i, expected, host[i]);
        return 1;
      }
    }
  }
  CHECK(aclmdlRIDestroy(graph));
  if (workspace) CHECK(aclrtFree(workspace));
  CHECK(aclrtFree(data));
  return 0;
}

int main(int argc, char **argv) {
  CHECK(aclrtSetDevice(argc > 1 ? std::atoi(argv[1]) : 0));
  aclrtStream stream;
  CHECK(aclrtCreateStream(&stream));
  // Cross the 4 KiB and 16 KiB thresholds with the same graph and relocation checks.
  CHECK(CheckRelocation(stream, 256));
  CHECK(CheckRelocation(stream, 1024));
  CHECK(aclrtDestroyStream(stream));
  return 0;
}
