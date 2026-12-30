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
#include "fusion/core/side_table.h"

namespace dvm_torch {

bool TensorEntry::Matches(const at::Tensor &t) const {
  return t.storage_offset() == offset && t.scalar_type() == dtype &&
         t.sizes() == at::IntArrayRef(shape->data, shape->size) &&
         (strides ? t.strides() == at::IntArrayRef(strides->data, strides->size) : t.is_contiguous());
}

void TensorEntry::Bind(const at::Tensor &t, const dvm::IntArrayRef *sizes, const dvm::IntArrayRef *layout) {
  offset = t.storage_offset();
  shape = sizes;
  strides = layout;
  dtype = t.scalar_type();
  addr = t.data_ptr();
  keep_alive = t.storage();
}

const TensorEntry *SideTable::Find(const at::Tensor &t) const {
  if (!t.defined() || !t.has_storage()) return nullptr;
  auto it = map_.find(t.storage().unsafeGetStorageImpl());
  return it == map_.end() ? nullptr : &it->second;
}

const TensorEntry *SideTable::FindExact(const at::Tensor &t) const {
  const auto *entry = Find(t);
  return entry && entry->Matches(t) ? entry : nullptr;
}

bool SideTable::NeedFlushForInputs(TensorInputs inputs, size_t writable_prefix,
                                   bool reuse_produced_writes) const {
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input = *inputs[i];
    const auto *entry = Find(input);
    if (!entry) continue;
    if (!entry->Matches(input)) return true;
    // Replacing a produced value only changes the latest node for this storage.
    // An older memory Load could race with the final store in a split kernel.
    if (i < writable_prefix &&
        !(reuse_produced_writes && entry->last_store != 0 && !entry->has_memory_load)) {
      return true;
    }
  }
  return false;
}

TensorEntry &SideTable::Upsert(const at::Tensor &t) { return map_[t.storage().unsafeGetStorageImpl()]; }

}  // namespace dvm_torch
