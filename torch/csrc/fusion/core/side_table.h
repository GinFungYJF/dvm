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

#ifndef _DVM_TORCH_FUSION_CORE_SIDE_TABLE_H_
#define _DVM_TORCH_FUSION_CORE_SIDE_TABLE_H_

#include <ATen/core/Tensor.h>
#include <c10/core/Storage.h>
#include <c10/util/intrusive_ptr.h>
#include <dvm.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>

namespace dvm_torch {

// Borrow operands for dispatch checks. Copying a Tensor can acquire the
// Python GIL while the caller holds the graph lock.
using TensorInputs = c10::ArrayRef<at::TensorRef>;

/**
 * @brief One live graph node per storage.
 *
 * Keyed by StorageImpl* on purpose. Views and in-place updates rebuild the
 * TensorImpl, and a view's data_ptr is offset from its base: keying by
 * data_ptr makes a view look external and reads uninitialised memory.
 */
struct TensorEntry {
  dvm::NDObject *value{nullptr}; ///< Current value for this storage in the graph.
  size_t last_store{0};          ///< One-based write position, zero for a load only.
  bool has_memory_load{false};   ///< This graph contains a Load from the storage.
  int64_t offset{0};
  // Both references borrow GraphKernel's shape storage until the next reset.
  const dvm::IntArrayRef *shape{nullptr};
  const dvm::IntArrayRef *strides{nullptr};  ///< Null denotes a contiguous tensor.
  at::ScalarType dtype{at::ScalarType::Undefined};
  void *addr{nullptr};

  /// Weak liveness: a value with no live owner is a dead store.
  std::optional<c10::weak_intrusive_ptr<c10::TensorImpl>> anchor;
  /// Strong storage reference: without it the allocator may reuse this address
  /// for a different tensor inside the same graph and corrupt the load map.
  c10::Storage keep_alive;

  bool Matches(const at::Tensor &t) const;
  void Bind(const at::Tensor &t, const dvm::IntArrayRef *sizes, const dvm::IntArrayRef *layout = nullptr);
};

// GraphManager serializes access. Entry addresses remain valid until the graph is reset.
class SideTable {
 public:
  /** Match the recorded storage, offset, dtype, shape and layout. */
  const TensorEntry *FindExact(const at::Tensor &t) const;
  /** Only freshly produced storage can reuse a pending value across a write. */
  bool NeedFlushForInputs(TensorInputs inputs, size_t writable_prefix,
                          bool reuse_produced_writes) const;

  TensorEntry &Upsert(const at::Tensor &t);
  void Clear() { map_.clear(); }

 private:
  const TensorEntry *Find(const at::Tensor &t) const;
  std::unordered_map<c10::StorageImpl *, TensorEntry> map_;
};

}  // namespace dvm_torch

#endif  // _DVM_TORCH_FUSION_CORE_SIDE_TABLE_H_
