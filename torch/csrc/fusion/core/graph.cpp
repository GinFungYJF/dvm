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
#include "fusion/core/graph.h"

#include <c10/core/StreamGuard.h>
#include <c10/util/ScopeExit.h>

#include <atomic>
#include <chrono>
#include <sstream>
#include <utility>

#include "adapter/adapter.h"

namespace dvm_torch {

namespace {

std::atomic<bool> pending_stores{false};

}  // namespace

bool GraphManager::HasPending() { return pending_stores.load(std::memory_order_acquire); }

void Stats::Reset() {
  emitted = 0;
  flushes = 0;
  codegen_us = 0;
  launch_us = 0;
  bails = 0;
  stores_skipped = 0;
  by_reason.fill(0);
  graph_size_histogram.clear();
}

std::string Stats::ToString() const {
  std::ostringstream os;
  os << "emit=" << emitted << " flush=" << flushes << " bail=" << bails
     << " stores_skipped=" << stores_skipped
     << " codegen=" << codegen_us << "us launch=" << launch_us << "us sizes={";
  bool first = true;
  for (const auto &kv : graph_size_histogram) {
    if (!first) {
      os << ", ";
    }
    first = false;
    os << kv.first << "op*" << kv.second;
  }
  os << "}";
  return os.str();
}

GraphKernel::GraphKernel() { kernel_.Reset(dvm::kEager, dvm::kUnifyWS); }

GraphKernel::~GraphKernel() = default;

dvm::IntArrayRef *GraphKernel::HoldShape(at::IntArrayRef shape) {
  has_state_ = true;
  if (used_shapes_ == shapes_.size()) shapes_.emplace_back();
  auto &slot = shapes_[used_shapes_++];
  slot.values.assign(shape.begin(), shape.end());
  slot.ref = dvm::IntArrayRef(slot.values.data(), slot.values.size());
  return &slot.ref;
}

dvm::NDObject *GraphKernel::Read(const at::Tensor &t) {
  auto &entry = table_.Upsert(t);
  if (entry.value && entry.Matches(t)) return entry.value;

  auto *shape = HoldShape(t.sizes());
  auto *strides = t.is_contiguous() ? nullptr : HoldShape(t.strides());
  entry.Bind(t, shape, strides);
  const auto dtype = ToDvmDtype(entry.dtype);
  entry.value = strides ? kernel_.Load(entry.addr, shape, strides, dtype) : kernel_.Load(entry.addr, shape, dtype);
  entry.has_memory_load = true;
  entry.last_store = 0;
  return entry.value;
}

GraphKernel::BoolPredicate GraphKernel::ResolveBoolPredicate(dvm::NDObject *value) const {
  const auto it = bool_predicates_.find(value);
  return it == bool_predicates_.end() ? BoolPredicate{value, false} : it->second;
}

void GraphKernel::RecordBoolPredicate(dvm::NDObject *result, dvm::NDObject *input, bool inverted) {
  auto predicate = ResolveBoolPredicate(input);
  predicate.inverted ^= inverted;
  bool_predicates_[result] = predicate;
}

dvm::NDObject *GraphKernel::ReduceSum(dvm::NDObject *input, at::IntArrayRef dims, bool keepdim) {
  ++reduction_ops_;
  return kernel_.Reduce<dvm::kSum>(input, HoldShape(dims), keepdim);
}

dvm::NDObject *GraphKernel::Broadcast(dvm::NDObject *input, at::IntArrayRef shape) {
  return kernel_.Broadcast(input, HoldShape(shape));
}

void GraphKernel::Write(const at::Tensor &t, dvm::NDObject *value) {
  auto &entry = table_.Upsert(t);
  // Preserve any earlier memory load when replacing the current value.
  entry.Bind(t, HoldShape(t.sizes()));
  entry.value = value;
  entry.anchor.emplace(t.getIntrusivePtr());
  pending_stores_.push_back(&entry);
  entry.last_store = pending_stores_.size();
  pending_stores.store(true, std::memory_order_release);
}

bool GraphKernel::Flush(c10::Stream stream, Stats &stats) {
  if (in_flush_) {
    // Re-entrant flush from the allocator: leave the graph alone.
    return false;
  }
  if (Empty()) {
    if (has_state_) {
      Reset();
    }
    return false;
  }
  // Workspace allocation and launch must both use the producing device and stream.
  c10::OptionalStreamGuard stream_guard;
  if (stream != GetAdapter().CurrentStream()) stream_guard.reset_stream(stream);
  in_flush_ = true;
  auto clear = c10::make_scope_exit([this] { in_flush_ = false; });
  const size_t graph_ops = pending_stores_.size();

  // Keep the last write to each storage in reverse program order.
  size_t stores_issued = 0;
  for (size_t i = graph_ops; i > 0; --i) {
    const auto *entry = pending_stores_[i - 1];
    if (entry->last_store != i) continue;
    // Dead-store elimination. The anchor is the TensorImpl that produced the
    // value; when it is gone we still have to write if any other tensor shares
    // the storage -- a live view reads through the same buffer.
    if (entry->anchor.has_value() && entry->anchor->expired() &&
        entry->keep_alive.use_count() <= 1) {
      ++stats.stores_skipped;
      continue;
    }
    // Two-argument Store is the contiguous form; the three-argument overload
    // takes a *stride*, not a shape, and lands in NDViewStore.
    dvm::NDObject *st = kernel_.Store(entry->addr, entry->value);
    kernel_.SetStoreInplace(st);
    ++stores_issued;
  }

  if (stores_issued == 0) {
    // Every value was transient and DVM cannot codegen a graph with no store.
    // Nothing observable escapes, so dropping the graph is correct.
    Reset();
    return true;
  }

  const bool executed = ExecuteGraph(kernel_, stream, graph_ops, stats);
  Reset();
  return executed;
}

bool ExecuteGraph(dvm::Kernel &kernel, c10::Stream stream, size_t graph_ops, Stats &stats, dvm::SumOrder order) {
  struct Workspace : dvm::WsAllocator {
    void *ws{nullptr};
    void *Alloc(size_t size) override {
      TORCH_CHECK(ws == nullptr, "torch_dvm: multiple unified workspace allocations");
      ws = size != 0 ? GetAdapter().WsAlloc(size) : nullptr;
      return ws;
    }
    ~Workspace() {
      if (ws) GetAdapter().WsFree(ws);
    }
  } workspace;

  auto t0 = std::chrono::steady_clock::now();
  if (!kernel.TryNormalize(order)) return false;
  kernel.CodeGen(nullptr, 0, &workspace);
  auto t1 = std::chrono::steady_clock::now();
  int ret = kernel.Launch(stream.native_handle());
  auto t2 = std::chrono::steady_clock::now();

  stats.codegen_us += static_cast<size_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
  stats.launch_us += static_cast<size_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count());
  ++stats.flushes;
  stats.emitted += graph_ops;
  stats.graph_size_histogram[graph_ops] += 1;
  if (ret != 0) {
    GetAdapter().CheckLastError();
    TORCH_CHECK(false, "torch_dvm: kernel launch failed with code ", ret);
  }
  return true;
}

void GraphKernel::Reset() {
  bool_predicates_.clear();
  pending_stores.store(false, std::memory_order_release);
  kernel_.Clear();
  pending_stores_.clear();
  used_shapes_ = 0;
  table_.Clear();
  has_state_ = false;
  in_flush_ = false;
  reduction_ops_ = 0;
}

GraphManager &GraphManager::Instance() {
  static GraphManager gm;
  return gm;
}

GraphManager::~GraphManager() {
  // Never let a process exit with a half-built graph and a dangling kernel.
  try {
    Flush(FlushReason::kProcessExit);
  } catch (...) {
  }
}

GraphManager::ScopedLock GraphManager::Lock() { return ScopedLock(mu_); }

GraphKernel *GraphManager::Get(c10::Stream stream) {
  if (pending_cast_) {
    Flush(FlushReason::kNonFusibleOp);
  }
  if (current_ != nullptr &&
      (stream != current_stream_ || owner_ != std::this_thread::get_id())) {
    Flush(FlushReason::kStreamSwitch);
  }
  // Rebind unconditionally: the branch above leaves current_ non-null, so
  // relying on the null check alone would keep launching on the old stream.
  if (current_ == nullptr) {
    current_ = new GraphKernel();
  }
  current_stream_ = stream;
  owner_ = std::this_thread::get_id();
  return current_;
}

DeferredCast &GraphManager::DeferCast(const at::Tensor &input) {
  if (HasPending()) {
    Flush(FlushReason::kNonFusibleOp);
  }
  owner_ = std::this_thread::get_id();
  auto &cast = pending_cast_.emplace(input, GetAdapter().CurrentStream());
  pending_stores.store(true, std::memory_order_release);
  return cast;
}

DeferredCast *GraphManager::PendingCast() {
  if (!pending_cast_ || owner_ != std::this_thread::get_id() || pending_cast_->result.defined() ||
      pending_cast_->stream != GetAdapter().CurrentStream()) {
    return nullptr;
  }
  return &*pending_cast_;
}

void GraphManager::PromoteCast(const at::Tensor &wide) {
  // Keep HasPending() true until the replacement graph is materialised.
  auto stream = pending_cast_->stream;
  auto input = std::move(pending_cast_->input);
  pending_cast_.reset();
  auto *graph = Get(stream);
  graph->Write(wide, graph->GetKernel().Cast(graph->Read(input), dvm::kFloat32));
}

void GraphManager::Discard() {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  pending_cast_.reset();
  if (current_ != nullptr) {
    delete current_;
    current_ = nullptr;
  }
  pending_stores.store(false, std::memory_order_release);
}

void GraphManager::Flush(FlushReason reason) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  if (in_capture_ || no_flush_depth_ > 0) {
    return;
  }
  if (pending_cast_) {
    // Readers on other threads must still take the lock until the copy is submitted.
    auto clear = c10::make_scope_exit([] { pending_stores.store(false, std::memory_order_release); });
    std::exchange(pending_cast_, std::nullopt)->Run(stats_);
  } else if (current_ != nullptr) {
    current_->Flush(*current_stream_, stats_);
  } else {
    return;
  }
  stats_.by_reason[static_cast<size_t>(reason)] += 1;
}

std::map<FlushReason, size_t> GraphManager::ReasonTotals() const {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  std::map<FlushReason, size_t> out;
  const auto &arr = stats_.by_reason;
  for (size_t i = 0; i < arr.size(); ++i) {
    if (arr[i] != 0) {
      out[static_cast<FlushReason>(i)] = arr[i];
    }
  }
  return out;
}

void GraphManager::SetEnabled(bool on) {
  std::lock_guard<std::recursive_mutex> lock(mu_);
  Flags f = GetFlags();
  f.enabled = on;
  if (on && f.mode == FusionMode::kOff) {
    f.mode = FusionMode::kOverride;
  }
  if (!on) {
    f.mode = FusionMode::kOff;
  }
  SetFlags(f);
}

extern "C" __attribute__((visibility("default"))) void dvm_torch_flush_if_pending(void) {
  GraphManager::Instance().Flush(FlushReason::kEventRecord);
}

}  // namespace dvm_torch
