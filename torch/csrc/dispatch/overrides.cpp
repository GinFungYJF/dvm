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
#include "dispatch/overrides.h"

#include <ATen/core/boxing/KernelFunction.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/ops/_adaptive_avg_pool2d_backward_ops.h>
#include <ATen/ops/_convolution_ops.h>
#include <ATen/ops/_local_scalar_dense_ops.h>
#include <ATen/ops/_softmax.h>
#include <ATen/ops/_softmax_backward_data.h>
#include <ATen/ops/add_ops.h>
#include <ATen/ops/addmm_ops.h>
#include <ATen/ops/arange.h>
#include <ATen/ops/as_strided_ops.h>
#include <ATen/ops/bmm_ops.h>
#include <ATen/ops/clone_ops.h>
#include <ATen/ops/convolution_backward_ops.h>
#include <ATen/ops/convolution_ops.h>
#include <ATen/ops/copy_ops.h>
#include <ATen/ops/cudnn_batch_norm_backward_ops.h>
#include <ATen/ops/cudnn_batch_norm_ops.h>
#include <ATen/ops/cudnn_convolution_ops.h>
#include <ATen/ops/div_ops.h>
#include <ATen/ops/empty_like_ops.h>
#include <ATen/ops/index.h>
#include <ATen/ops/max_pool2d_with_indices_backward_ops.h>
#include <ATen/ops/max_pool2d_with_indices_ops.h>
#include <ATen/ops/mm_ops.h>
#include <ATen/ops/mul_ops.h>
#include <ATen/ops/native_dropout_backward.h>
#include <ATen/ops/native_dropout_ops.h>
#include <ATen/ops/relu_ops.h>
#include <ATen/ops/result_type.h>
#include <ATen/ops/sub_ops.h>
#include <ATen/ops/t_ops.h>
#include <ATen/ops/threshold_backward_ops.h>
#include <ATen/ops/transpose_ops.h>
#include <ATen/ops/view_ops.h>
#include <ATen/ops/where.h>
#include <c10/core/StreamGuard.h>
#include <c10/cuda/CUDAFunctions.h>

#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "adapter/adapter.h"
#include "dispatch/registry.h"

namespace dvm_torch {
namespace {

constexpr c10::DispatchKey kBackend = c10::DispatchKey::CUDA;

c10::DispatchKeySet BackendKeySet() { return c10::DispatchKeySet(kBackend); }

thread_local bool in_native_kernel = false;

/**
 * Native kernels may dispatch ATen ops and then read their outputs directly.
 * For example, softmax backward multiplies grad by output before launching a
 * CUDA kernel over the product. Those nested ops must finish producing their
 * values on the stream instead of returning deferred tensors.
 */
class NativeKernelScope {
 public:
  NativeKernelScope() : previous_(in_native_kernel) { in_native_kernel = true; }
  ~NativeKernelScope() { in_native_kernel = previous_; }

  NativeKernelScope(const NativeKernelScope &) = delete;
  NativeKernelScope &operator=(const NativeKernelScope &) = delete;

 private:
  bool previous_;
};

/**
 * @brief One captured original kernel.
 *
 * Stored by value: installing an override replaces the OperatorEntry, so a
 * reference into the dispatcher dangles. This was observed as a segfault.
 */
struct Slot {
  std::optional<c10::OperatorHandle> handle;
  c10::KernelFunction original;

  template <typename Ret, typename... Args>
  Ret Call(c10::DispatchKeySet keys, Args &&...args) const {
    NativeKernelScope native_scope;
    return original.call<Ret, Args...>(*handle, keys, std::forward<Args>(args)...);
  }
};

std::unordered_map<OpKey, Slot, OpKeyHash> &Slots() {
  static auto *slots = new std::unordered_map<OpKey, Slot, OpKeyHash>();
  return *slots;
}

/**
 * Capture the original kernel for `key`. Must run before the override is installed;
 * afterwards this returns our own wrapper and calling it recurses forever.
 */
bool CaptureInto(const OpKey &key, Slot *out) {
  auto found = c10::Dispatcher::singleton().findOp(c10::OperatorName(key.name, key.overload));
  if (!found.has_value()) {
    return false;
  }
  out->handle = *found;
  out->original = found->lookup(c10::DispatchKeySet(key.dispatch));
  return out->original.isValid();
}

/**
 * Call the captured original unboxed. `KernelFunction::call` skips the c10::Stack
 * round trip. `Ret` may be `at::Tensor &`: typed calls express reference
 * returns directly, which the in-place wrappers rely on (the boxed stack API
 * binds by value instead).
 */
template <typename Ret, typename... Args>
Ret CallOriginal(const OpKey &key, Args &&...args) {
  return Slots().at(key).Call<Ret>(c10::DispatchKeySet(key.dispatch), std::forward<Args>(args)...);
}

bool FusionActive() {
  if (in_native_kernel) {
    return false;
  }
  const Flags &f = GetFlags();
  return f.enabled && f.mode != FusionMode::kOff;
}

// Minimum sizes at which the saved memory traffic amortizes dispatch or indexing.
constexpr int64_t kMinDeferredCastElements = 1 << 21;
constexpr int64_t kMinTransposedAddElements = 1 << 22;
constexpr int64_t kMinSoftmaxCastElements = 1 << 22;
constexpr int64_t kMinNllElements = 1 << 24;
constexpr int64_t kMinNllClasses = 1024;

const OpKey kSoftmax{"aten::softmax", "int"};
const OpKey kNllLoss{"aten::nll_loss", "", c10::DispatchKey::AutocastCUDA};
const OpKey kSoftmaxForward{"aten::_softmax", ""};
const OpKey kAddInplace{"aten::add_", "Tensor"};
const OpKey kToCopy{"aten::_to_copy", ""};
const OpKey kSoftmaxBackward{"aten::_softmax_backward_data", ""};

// Two scalar tensors can promote even when only one is on CUDA.
bool ScalarPromotesResult(dvm::BinaryType op, const at::Tensor &device, const at::Tensor &scalar) {
  return (op == dvm::kAdd || op == dvm::kSub || op == dvm::kMul) && device.dim() == 0 &&
         device.scalar_type() != scalar.scalar_type() && at::result_type(device, scalar) != device.scalar_type();
}

/**
 * Shared prologue. Resolve execution and alias boundaries before emission;
 * emitters check tensor eligibility before constructing any graph nodes.
 */
bool Prepare(const OpKey &key, TensorInputs inputs, GraphKernel **out, size_t writable_prefix = 0,
             bool reuse_produced_writes = false) {
  if (in_native_kernel || !OpEnabled(key)) {
    return false;
  }
  const auto stream = GetAdapter().CurrentStream();
  for (const auto &input : inputs) {
    if ((*input).device() != stream.device()) return false;
  }
  GraphManager &gm = GraphManager::Instance();
  if (GetAdapter().CapturingNow()) {
    // Launching here would record the DVM kernel into the CUDA graph and replay
    // it on every launch(), multiplying the work. The graph cannot be flushed
    // once capture has started, so refuse the op; pending values are materialised
    // by the first op that runs outside the capture window.
    return false;
  }
  GraphKernel *k = gm.Get(stream);
  if (k->NeedFlushForInputs(inputs, writable_prefix, reuse_produced_writes)) {
    gm.Flush(FlushReason::kWriteAlias);
  } else if (k->ShouldTrim()) {
    gm.Flush(FlushReason::kGraphTooLarge);
  }
  *out = k;
  return true;
}

/** Users write `mul`, not `aten::mul`; accept both forms. */
bool NameMatches(const std::unordered_set<std::string> &set, const std::string &qualified) {
  if (set.empty()) {
    return false;
  }
  if (set.count(qualified) != 0) {
    return true;
  }
  const size_t sep = qualified.rfind("::");
  return sep != std::string::npos && set.count(qualified.substr(sep + 2)) != 0;
}

bool CanDeferCast(const at::Tensor &input) {
  return input.numel() >= kMinDeferredCastElements && input.numel() <= kMaxFp32Elements && GetFlags().guards &&
         input.layout() == at::kStrided && Eligible(input) && !input.is_neg() &&
         OpEnabled(kToCopy) && input.get_device() == c10::cuda::current_device() &&
         !GetAdapter().CapturingNow();
}

at::Tensor AllocateCast(const at::Tensor &like, at::ScalarType dtype, std::optional<at::MemoryFormat> format) {
  GraphManager::NoFlushScope allocating;
  NativeKernelScope native;
  // Cast admission requires contiguous inputs. Preserve singleton strides unless
  // the caller explicitly requested a contiguous output.
  const auto opts = like.options().dtype(dtype);
  if (format == at::MemoryFormat::Contiguous) return GetAdapter().Allocate(like.sizes(), opts);
  return GetAdapter().Allocate(like.sizes(), opts, like.strides());
}

DeferredCast *MatchCast(GraphManager &gm, const at::Tensor &t, bool after_backward = false) {
  auto *cast = gm.PendingCast();
  if (!cast || cast->backward.has_value() != after_backward) return nullptr;
  const auto &value = cast->Intermediate();
  if (value.scalar_type() != t.scalar_type() || !value.is_alias_of(t) ||
      value.storage_offset() != t.storage_offset() || value.sizes() != t.sizes()) {
    return nullptr;
  }
  return cast;
}

DeferredCast &ExtendCast(GraphManager &gm, const at::Tensor &input) {
  if (auto *cast = MatchCast(gm, input)) return *cast;
  return gm.DeferCast(input);
}

void TryPromoteCast(GraphManager &gm, const at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha) {
  if (in_native_kernel || !other.is_cuda()) return;
  auto *cast = MatchCast(gm, other);
  if (!cast || !cast->IsPlainWiden() || other.scalar_type() != at::kFloat || other.is_neg() ||
      !Eligible(self) || self.scalar_type() != at::kFloat || self.is_neg() || self.device() != other.device() ||
      self.sizes() != other.sizes() || self.is_alias_of(other) || self.is_alias_of(cast->input) ||
      alpha.isBoolean() || alpha.isComplex() || !alpha.equal(1) || !OpEnabled(kAddInplace) ||
      !CanDeferCast(cast->input)) {
    return;
  }
  if (DisjointDense(self, cast->input)) gm.PromoteCast(other);
}

}  // namespace

at::Tensor DeferredCast::AllocateResult(const at::Tensor &like, at::ScalarType dtype,
                                        std::optional<at::MemoryFormat> format) {
  auto output = AllocateCast(like, dtype, format);
  result = output.tensor_data();
  return output;
}

void DeferredCast::Run(Stats &stats) {
  // The original Autograd kernels have already attached their gradient edges.
  // Filling the newly allocated tensors must preserve those edges and versions.
  at::AutoDispatchBelowADInplaceOrView below_autograd;
  NativeKernelScope native;
  c10::StreamGuard guard{stream};
  auto live = [](const at::Tensor &t) { return t.defined() && t.storage().use_count() > 1; };
  const bool keep_dropout = dropout && live(dropout->output);
  const bool keep_wide = live(widened);
  const bool keep_grad = backward && live(backward->output);
  const bool keep_result = live(result);
  if (!keep_dropout && !keep_wide && !keep_grad) {
    if (!keep_result) return;
    if (backward && TryEmitSoftmaxBackward(*this, stats)) {
      ++GetDispatchStats().softmax_casts_backward;
      return;
    }
  }

  if (dropout) at::native_dropout_backward_out(dropout->output, input, dropout->mask, dropout->scale);
  const auto &source = dropout ? dropout->output : input;
  if (keep_wide || (widened.defined() && backward && (keep_grad || keep_result))) {
    widened.copy_(source);
  }
  if (backward) {
    auto &[probabilities, grad_input] = *backward;
    const auto &grad = widened.defined() ? widened : source;
    if (keep_grad) {
      at::_softmax_backward_data_out(grad_input, grad, probabilities, -1, at::kFloat);
      if (keep_result) result.copy_(grad_input);
    } else if (keep_result) {
      at::_softmax_backward_data_out(result, grad, probabilities, -1, at::kHalf);
      ++GetDispatchStats().softmax_casts_backward;
    }
  } else if (keep_result) {
    at::_softmax_out(result, keep_wide ? widened : source, -1, !keep_wide);
    if (!keep_wide) ++GetDispatchStats().softmax_casts_forward;
  }
}

DispatchStats &GetDispatchStats() {
  static DispatchStats stats;
  return stats;
}

bool OpEnabled(const OpKey &key) {
  const Flags &f = GetFlags();
  if (!f.enabled || f.mode == FusionMode::kOff) {
    return false;
  }
  if (!f.enable_ops.empty() && !NameMatches(f.enable_ops, key.name)) {
    return false;
  }
  return !NameMatches(f.disable_ops, key.name);
}

void FlushForFallback(FlushReason reason) {
  // The deferred graph is empty most of the time between two non-fusible
  // kernels. A lock-free flag keeps the per-op guard cost to an atomic load
  // instead of the manager lock plus a Flush bookkeeping pass.
  if (GraphManager::HasPending() && FusionActive()) {
    GraphManager::Instance().Flush(reason);
  }
}

EmitResult DispatchBinary(const OpKey &key, dvm::BinaryType op, const at::Tensor &a,
                          const at::Tensor &b, const at::Scalar &alpha) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  // A Python scalar reaches the dispatcher as a 0-dim CPU tensor. It cannot be
  // loaded from device memory, but it folds into an immediate operand.
  if (IsWrappedScalar(b)) {
    if (!Prepare(key, {a}, &k) || ScalarPromotesResult(op, a, b)) {
      return std::nullopt;
    }
    EmitCtx ctx{k};
    if (op == dvm::kDiv && !a.is_contiguous()) {
      return EmitScalarDiv(ctx, a, b.item());
    }
    return EmitBinaryScalar(ctx, op, a, b.item(), alpha);
  }
  if (IsWrappedScalar(a)) {
    if (!Prepare(key, {b}, &k) || ScalarPromotesResult(op, b, a)) {
      return std::nullopt;
    }
    EmitCtx ctx{k};
    return EmitBinaryScalarLhs(ctx, op, a.item(), b, alpha);
  }
  const bool lhs_dense = a.is_contiguous();
  if (op == dvm::kMul && lhs_dense != b.is_contiguous()) {
    const auto &dense = lhs_dense ? a : b;
    const auto &view = lhs_dense ? b : a;
    if (dense.scalar_type() != at::kFloat || dense.sizes() != view.sizes() || !GraphManager::HasPending()) {
      return std::nullopt;
    }
    auto compact = CompactBroadcast(view);
    if (!compact.defined() || !Prepare(key, {dense, compact}, &k) || !k->HasPendingProducer(dense)) {
      return std::nullopt;
    }
    EmitCtx ctx{k};
    return EmitBinary(ctx, op, lhs_dense ? a : compact, lhs_dense ? compact : b, alpha);
  }
  if (op == dvm::kAdd && !GraphManager::HasPending()) return std::nullopt;
  if (!Prepare(key, {a, b}, &k)) {
    return std::nullopt;
  }
  // Tensor add extends an existing producer instead of starting a new graph.
  // Prepare may have materialised that producer at a stream or alias boundary.
  if (op == dvm::kAdd && !k->HasPendingProducer(a) && !k->HasPendingProducer(b)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitBinary(ctx, op, a, b, alpha);
}

EmitResult DispatchAddInplace(const OpKey &key, at::Tensor &self, const at::Tensor &other,
                              const at::Scalar &alpha) {
  const bool contiguous = other.is_contiguous();
  if (IsWrappedScalar(other) ||
      (contiguous ? !GraphManager::HasPending() : self.numel() < kMinTransposedAddElements)) {
    return std::nullopt;
  }
  auto &gm = GraphManager::Instance();
  auto guard = gm.Lock();
  GraphKernel *k = nullptr;
  if (contiguous) TryPromoteCast(gm, self, other, alpha);
  // Prepare flushes prior accesses to self. Only the read operand can extend a graph.
  if (!Prepare(key, {self, other}, &k, 1) || (contiguous && !k->HasPendingProducer(other))) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitAddInplace(ctx, self, other, alpha);
}

EmitResult DispatchBinaryScalar(const OpKey &key, dvm::BinaryType op, const at::Tensor &a,
                                const at::Scalar &b, const at::Scalar &alpha) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k) || b.isComplex()) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  if (op == dvm::kDiv) return EmitScalarDiv(ctx, a, b);
  return EmitBinaryScalar(ctx, op, a, b, alpha);
}

EmitResult DispatchTanhBackward(const OpKey &key, const at::Tensor &grad, const at::Tensor &output) {
  if (!GraphManager::HasPending()) return std::nullopt;
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {grad, output}, &k) || !k->HasPendingProducer(grad)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitTanhBackward(ctx, grad, output);
}

EmitResult DispatchDropoutBackward(const OpKey &key, const at::Tensor &grad, const at::Tensor &mask,
                                   double scale) {
  if (!GraphManager::HasPending()) return std::nullopt;
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {grad, mask}, &k) || !k->HasPendingProducer(grad)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitDropoutBackward(ctx, grad, mask, scale);
}

EmitResult DispatchEqScalar(const OpKey &key, const at::Tensor &a, const at::Scalar &b) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitEqScalar(ctx, a, b);
}

EmitResult DispatchEq(const OpKey &key, const at::Tensor &a, const at::Tensor &b) {
  if (IsWrappedScalar(b)) {
    return DispatchEqScalar(key, a, b.item());
  }
  if (IsWrappedScalar(a)) {
    return DispatchEqScalar(key, b, a.item());
  }
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a, b}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitEq(ctx, a, b);
}

EmitResult DispatchMaskedFill(const OpKey &key, const at::Tensor &self, const at::Tensor &mask,
                              const at::Scalar &value, bool inplace) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {self, mask}, &k, inplace ? 1 : 0, inplace)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitMaskedFill(ctx, self, mask, value, inplace);
}

EmitResult DispatchUnary(const OpKey &key, dvm::UnaryType op, const at::Tensor &a) {
  if (op == dvm::kTanh && !GraphManager::HasPending()) return std::nullopt;
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  if (op == dvm::kTanh && !k->HasPendingProducer(a)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitUnary(ctx, op, a);
}

EmitResult DispatchNeg(const OpKey &key, const at::Tensor &a) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitNeg(ctx, a);
}

EmitResult DispatchRelu(const OpKey &key, const at::Tensor &a) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitRelu(ctx, a);
}

EmitResult DispatchRsqrt(const OpKey &key, const at::Tensor &a) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitRsqrt(ctx, a);
}

EmitResult DispatchPowScalar(const OpKey &key, const at::Tensor &a, double exponent) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitPowScalar(ctx, a, exponent);
}

EmitResult DispatchClamp(const OpKey &key, const at::Tensor &a,
                         const std::optional<c10::Scalar> &min,
                         const std::optional<c10::Scalar> &max) {
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitClamp(ctx, a, min, max);
}

EmitResult DispatchReduction(const OpKey &key, const at::Tensor &a, at::OptionalIntArrayRef dims,
                             bool keepdim, std::optional<at::ScalarType> dtype, bool mean) {
  if (!GraphManager::HasPending()) return std::nullopt;
  GraphManager::ScopedLock guard = GraphManager::Instance().Lock();
  GraphKernel *k = nullptr;
  if (!Prepare(key, {a}, &k)) {
    return std::nullopt;
  }
  // Reductions only join a graph that produces their input. Applying this to
  // mean as well keeps native add from leaving an isolated DVM mean behind.
  // Prepare may have materialised the producer at an execution boundary.
  if (!k->HasPendingProducer(a)) {
    return std::nullopt;
  }
  EmitCtx ctx{k};
  return EmitReduction(ctx, a, dims, keepdim, dtype, mean);
}

// ---------------------------------------------------------------------------
// Unboxed wrappers for the fusible set.
//
// Every fallback branch calls the captured kernel directly. Calling at::add()
// here would re-enter this registration recursively.
// ---------------------------------------------------------------------------

namespace {

// Adjacent casts can feed either an ATen kernel or a VM graph.
namespace native_cast {

bool Enabled(const at::Tensor &input, const OpKey &op) {
  const Flags &f = GetFlags();
  return !in_native_kernel && f.guards && OpEnabled(op) && !NameMatches(f.disable_ops, kToCopy.name) &&
         input.is_cuda() && input.layout() == at::kStrided && input.is_contiguous() && !input.is_neg() &&
         input.get_device() == c10::cuda::current_device() && !GetAdapter().CapturingNow();
}

bool CanFuseSoftmaxCast(const at::Tensor &t, const OpKey &op, int64_t dim = -1) {
  // Both native dtype paths must use the same warp reduction.
  constexpr int64_t kMaxWarpColumns = 1024;
  return t.numel() >= kMinSoftmaxCastElements && t.size(-1) <= kMaxWarpColumns && (dim == -1 || dim == t.dim() - 1) &&
         Enabled(t, kSoftmax) && !NameMatches(GetFlags().disable_ops, op.name);
}

at::Tensor WrapAutocastNllLoss(const at::Tensor &scores, const at::Tensor &target,
                              const std::optional<at::Tensor> &weight, int64_t reduction, c10::SymInt ignore_index) {
  FlushForFallback(FlushReason::kNonFusibleOp);
  auto original = [&](const at::Tensor &values, const at::Tensor &labels, c10::SymInt ignored) {
    return CallOriginal<at::Tensor>(kNllLoss, values, labels, weight, int64_t{reduction}, std::move(ignored));
  };
  // Indexing must also be valid for ignored rows. Small inputs do not
  // amortise the row indices and compact labels.
  if (weight || reduction != at::Reduction::Mean || scores.scalar_type() != at::kHalf ||
      scores.dim() != 2 || scores.size(1) < kMinNllClasses || scores.numel() < kMinNllElements ||
      ignore_index.is_symbolic() || ignore_index.expect_int() < -scores.size(1) ||
      ignore_index.expect_int() >= scores.size(1) || !Enabled(scores, kNllLoss) ||
      target.device() != scores.device() || target.scalar_type() != at::kLong ||
      target.dim() != 1 || target.size(0) != scores.size(0) || !target.is_contiguous() || target.is_neg()) {
    return original(scores, target, std::move(ignore_index));
  }

  // Select one score per row before AMP widens the input for the FP32 reduction.
  NativeKernelScope native;
  // Keep the original target as an index so backward checks its version.
  auto rows = at::arange(target.numel(), target.options());
  auto selected = at::index(scores, {rows, target}).unsqueeze(1);
  // Indexing wraps negative columns. Make NLL reject any except ignore_index.
  constexpr int64_t kIgnored = -100;
  auto labels = at::where(target.eq(ignore_index.expect_int()), kIgnored, target.lt(0).to(at::kLong));
  auto loss = original(selected, labels, kIgnored);
  auto lock = GraphManager::Instance().Lock();
  ++GetDispatchStats().nll_loss_casts;
  return loss;
}

bool IsBFloat16Cast(at::ScalarType src, std::optional<at::ScalarType> dst) {
  return (src == at::kBFloat16 && (dst == at::kFloat || dst == at::kHalf)) ||
         (dst == at::kBFloat16 && (src == at::kFloat || src == at::kHalf));
}

at::Tensor WrapToCopy(const at::Tensor &input, std::optional<at::ScalarType> dtype,
                      std::optional<at::Layout> layout, std::optional<at::Device> device,
                      std::optional<bool> pin_memory, bool non_blocking, std::optional<at::MemoryFormat> format) {
  auto original = [&] {
    return CallOriginal<at::Tensor>(kToCopy, input, std::move(dtype), std::move(layout), std::move(device),
                                    std::move(pin_memory), bool{non_blocking}, std::move(format));
  };
  const auto src = input.scalar_type();
  const bool widen = src == at::kHalf && dtype == at::kFloat;
  const bool narrow = src == at::kFloat && dtype == at::kHalf;
  const bool try_cast = widen || ((narrow || IsBFloat16Cast(src, dtype)) && GraphManager::HasPending());
  if (!in_native_kernel && try_cast && (!device || *device == input.device()) &&
      (!layout || *layout == at::kStrided) && !pin_memory.value_or(false) && !non_blocking &&
      (!format || *format == at::MemoryFormat::Preserve || *format == at::MemoryFormat::Contiguous)) {
    GraphManager &gm = GraphManager::Instance();
    const bool softmax_cast =
      (widen || narrow) && CanFuseSoftmaxCast(input, widen ? kSoftmaxForward : kSoftmaxBackward);
    if (softmax_cast || (widen && !GraphManager::HasPending() && CanDeferCast(input))) {
      auto lock = gm.Lock();
      if (widen) {
        auto output = AllocateCast(input, *dtype, format);
        ExtendCast(gm, input).widened = output.tensor_data();
        return output;
      }
      if (auto *cast = MatchCast(gm, input, true)) {
        return cast->AllocateResult(input, *dtype, format);
      }
    }
    if (GraphManager::HasPending() && Eligible(input) && input.numel() != 0 && !input.is_neg()) {
      auto lock = gm.Lock();
      if (auto *cast = gm.PendingCast(); cast && cast->IsPlainWiden() &&
          input.device() == cast->input.device() && !GetAdapter().CapturingNow()) {
        // An independent conversion only reads its own input. Keep the pending
        // cast available for its consumer without queuing another deferred op.
        if (DisjointDense(input, cast->widened)) return original();
        if (narrow && MatchCast(gm, input) && input.numel() <= kMaxFp32Elements && OpEnabled(kToCopy)) {
          gm.PromoteCast(input);
        }
      }
      GraphKernel *k = nullptr;
      if (Prepare(kToCopy, {input}, &k) && k->HasPendingProducer(input)) {
        auto output = AllocateCast(input, *dtype, format);
        k->Write(output, k->GetKernel().Cast(k->Read(input), ToDvmDtype(*dtype)));
        return output;
      }
    }
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return original();
}

at::Tensor WrapSoftmax(const at::Tensor &input, int64_t dim, bool half_to_float) {
  if (GraphManager::HasPending() && !half_to_float && input.scalar_type() == at::kFloat &&
      CanFuseSoftmaxCast(input, kSoftmaxForward, dim)) {
    GraphManager &gm = GraphManager::Instance();
    auto lock = gm.Lock();
    if (auto *cast = MatchCast(gm, input)) {
      return cast->AllocateResult(input, at::kFloat, at::MemoryFormat::Contiguous);
    }
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kSoftmaxForward, input, int64_t{dim}, bool{half_to_float});
}

at::Tensor WrapSoftmaxBackward(const at::Tensor &grad, const at::Tensor &probabilities, int64_t dim,
                               at::ScalarType input_dtype) {
  if (input_dtype == at::kFloat && grad.scalar_type() == at::kFloat && probabilities.scalar_type() == at::kFloat &&
      probabilities.device() == grad.device() && probabilities.layout() == at::kStrided &&
      probabilities.is_contiguous() && !probabilities.is_neg() && grad.sizes() == probabilities.sizes() &&
      CanFuseSoftmaxCast(grad, kSoftmaxBackward, dim)) {
    GraphManager &gm = GraphManager::Instance();
    auto lock = gm.Lock();
    auto output = AllocateCast(grad, at::kFloat, at::MemoryFormat::Contiguous);
    auto &cast = ExtendCast(gm, grad);
    cast.backward = DeferredCast::SoftmaxBackward{probabilities.tensor_data(), output.tensor_data()};
    return output;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kSoftmaxBackward, grad, probabilities, int64_t{dim}, at::ScalarType{input_dtype});
}

}  // namespace native_cast

at::Tensor WrapAddTensor(const at::Tensor &a, const at::Tensor &b, const at::Scalar &alpha) {
  static const OpKey kKey{"aten::add", "Tensor"};
  if (auto out = DispatchBinary(kKey, dvm::kAdd, a, b, alpha); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b, alpha);
}

at::Tensor WrapSubTensor(const at::Tensor &a, const at::Tensor &b, const at::Scalar &alpha) {
  static const OpKey kKey{"aten::sub", "Tensor"};
  if (auto out = DispatchBinary(kKey, dvm::kSub, a, b, alpha); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b, alpha);
}

at::Tensor WrapAddScalar(const at::Tensor &a, const at::Scalar &b, const at::Scalar &alpha) {
  static const OpKey kKey{"aten::add", "Scalar"};
  if (auto out = DispatchBinaryScalar(kKey, dvm::kAdd, a, b, alpha); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b, alpha);
}

at::Tensor WrapSubScalar(const at::Tensor &a, const at::Scalar &b, const at::Scalar &alpha) {
  static const OpKey kKey{"aten::sub", "Scalar"};
  if (auto out = DispatchBinaryScalar(kKey, dvm::kSub, a, b, alpha); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b, alpha);
}

at::Tensor WrapMulTensor(const at::Tensor &a, const at::Tensor &b) {
  static const OpKey kKey{"aten::mul", "Tensor"};
  if (auto out = DispatchBinary(kKey, dvm::kMul, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapMulScalar(const at::Tensor &a, const at::Scalar &b) {
  static const OpKey kKey{"aten::mul", "Scalar"};
  if (auto out = DispatchBinaryScalar(kKey, dvm::kMul, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapExpand(const at::Tensor &a, c10::SymIntArrayRef size, bool implicit) {
  static const OpKey kKey{"aten::expand", ""};
  if (!OpEnabled(kKey) || !CanExpandLastDim(a)) {
    FlushForFallback(FlushReason::kNonFusibleOp);
  }
  return CallOriginal<at::Tensor>(kKey, a, std::move(size), bool{implicit});
}

at::Tensor WrapDetach(const at::Tensor &a) {
  static const OpKey kKey{"aten::detach", ""};
  if (!OpEnabled(kKey)) {
    FlushForFallback(FlushReason::kNonFusibleOp);
  }
  // Detach reads metadata only. Keep the native storage alias and shared version
  // counter; storage-based lookup and liveness also cover the detached owner.
  return CallOriginal<at::Tensor>(kKey, a);
}

at::Tensor WrapEqTensor(const at::Tensor &a, const at::Tensor &b) {
  static const OpKey kKey{"aten::eq", "Tensor"};
  if (auto out = DispatchEq(kKey, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapEqScalar(const at::Tensor &a, const at::Scalar &b) {
  static const OpKey kKey{"aten::eq", "Scalar"};
  if (auto out = DispatchEqScalar(kKey, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapMaskedFill(const at::Tensor &self, const at::Tensor &mask, const at::Scalar &value) {
  static const OpKey kKey{"aten::masked_fill", "Scalar"};
  if (auto out = DispatchMaskedFill(kKey, self, mask, value, false); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, self, mask, value);
}

at::Tensor WrapDivTensor(const at::Tensor &a, const at::Tensor &b) {
  static const OpKey kKey{"aten::div", "Tensor"};
  if (auto out = DispatchBinary(kKey, dvm::kDiv, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapDivScalar(const at::Tensor &a, const at::Scalar &b) {
  static const OpKey kKey{"aten::div", "Scalar"};
  if (GraphManager::HasPending() || !a.is_contiguous()) {
    if (auto out = DispatchBinaryScalar(kKey, dvm::kDiv, a, b); out.has_value()) {
      return *out;
    }
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapTanhBackward(const at::Tensor &grad, const at::Tensor &output) {
  static const OpKey kKey{"aten::tanh_backward", ""};
  if (auto out = DispatchTanhBackward(kKey, grad, output); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, grad, output);
}

at::Tensor WrapDropoutBackward(const at::Tensor &grad, const at::Tensor &mask, double scale) {
  static const OpKey kKey{"aten::native_dropout_backward", ""};
  if (grad.scalar_type() == at::kHalf && native_cast::CanFuseSoftmaxCast(grad, kSoftmaxBackward) &&
      OpEnabled(kKey) && mask.scalar_type() == at::kBool && mask.device() == grad.device() &&
      mask.layout() == at::kStrided && mask.is_contiguous() && grad.sizes() == mask.sizes() &&
      std::isfinite(static_cast<float>(scale))) {
    auto &gm = GraphManager::Instance();
    auto lock = gm.Lock();
    auto output = AllocateCast(grad, at::kHalf, at::MemoryFormat::Contiguous);
    auto &cast = gm.DeferCast(grad);
    cast.dropout = DeferredCast::DropoutBackward{mask.tensor_data(), output.tensor_data(), scale};
    return output;
  }
  if (auto out = DispatchDropoutBackward(kKey, grad, mask, scale); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, grad, mask, double{scale});
}

at::Tensor WrapMaximum(const at::Tensor &a, const at::Tensor &b) {
  static const OpKey kKey{"aten::maximum", ""};
  if (auto out = DispatchBinary(kKey, dvm::kMaximum, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapMinimum(const at::Tensor &a, const at::Tensor &b) {
  static const OpKey kKey{"aten::minimum", ""};
  if (auto out = DispatchBinary(kKey, dvm::kMinimum, a, b); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, b);
}

at::Tensor WrapPowTensorScalar(const at::Tensor &a, const at::Scalar &exponent) {
  static const OpKey kKey{"aten::pow", "Tensor_Scalar"};
  if (auto out = DispatchPowScalar(kKey, a, exponent.to<double>()); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, exponent);
}

template <dvm::UnaryType op>
EmitResult DispatchUnaryOp(const OpKey &key, const at::Tensor &a) {
  return DispatchUnary(key, op, a);
}

using UnaryDispatch = EmitResult (*)(const OpKey &, const at::Tensor &);

template <const OpKey &key, UnaryDispatch dispatch>
at::Tensor WrapUnary(const at::Tensor &a) {
  if (auto out = dispatch(key, a); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(key, a);
}

at::Tensor WrapClamp(const at::Tensor &a, const std::optional<at::Scalar> &min,
                     const std::optional<at::Scalar> &max) {
  static const OpKey kKey{"aten::clamp", ""};
  if (auto out = DispatchClamp(kKey, a, min, max); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, min, max);
}

at::Tensor WrapSum(const at::Tensor &a, std::optional<at::ScalarType> dtype) {
  static const OpKey kKey{"aten::sum", ""};
  if (auto out = DispatchReduction(kKey, a, std::nullopt, false, dtype, false); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, std::move(dtype));
}

at::Tensor WrapSumDim(const at::Tensor &a, at::OptionalIntArrayRef dims, bool keepdim,
                      std::optional<at::ScalarType> dtype) {
  static const OpKey kKey{"aten::sum", "dim_IntList"};
  if (auto out = DispatchReduction(kKey, a, dims, keepdim, dtype, false); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, std::move(dims), bool{keepdim}, std::move(dtype));
}

at::Tensor WrapMean(const at::Tensor &a, std::optional<at::ScalarType> dtype) {
  static const OpKey kKey{"aten::mean", ""};
  if (auto out = DispatchReduction(kKey, a, std::nullopt, false, dtype, true); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, std::move(dtype));
}

at::Tensor WrapMeanDim(const at::Tensor &a, at::OptionalIntArrayRef dims, bool keepdim,
                       std::optional<at::ScalarType> dtype) {
  static const OpKey kKey{"aten::mean", "dim"};
  if (auto out = DispatchReduction(kKey, a, dims, keepdim, dtype, true); out.has_value()) {
    return *out;
  }
  FlushForFallback(FlushReason::kNonFusibleOp);
  return CallOriginal<at::Tensor>(kKey, a, std::move(dims), bool{keepdim}, std::move(dtype));
}

// ---- in-place -----------------------------------------------------------------

at::Tensor &WrapMaskedFillInplace(at::Tensor &self, const at::Tensor &mask, const at::Scalar &value) {
  static const OpKey kKey{"aten::masked_fill_", "Scalar"};
  if (auto out = DispatchMaskedFill(kKey, self, mask, value, true); out.has_value()) {
    return self;
  }
  FlushForFallback(FlushReason::kWriteAlias);
  CallOriginal<at::Tensor &>(kKey, self, mask, value);
  return self;
}

at::Tensor &WrapAddInplace(at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha) {
  if (auto out = DispatchAddInplace(kAddInplace, self, other, alpha); out.has_value()) {
    return self;
  }
  FlushForFallback(FlushReason::kWriteAlias);
  CallOriginal<at::Tensor &>(kAddInplace, self, other, alpha);
  return self;
}

/** Registered as an override after the original has been captured. */
template <typename Fn>
bool RegisterWrapper(const OpKey &key, Fn fn) {
  Slot &slot = Slots()[key];
  if (!CaptureInto(key, &slot)) {
    return false;
  }
  c10::OperatorName name{key.name, key.overload};
  GetRegistry().handles.push_back(c10::Dispatcher::singleton().registerImpl(
      name, key.dispatch, c10::KernelFunction::makeFromUnboxedRuntimeFunction(fn),
      c10::impl::CppSignature::make<Fn>(), nullptr, "torch_dvm"));
  ++GetRegistry().fusible;
  return true;
}

#define DVM_TORCH_REGISTER_UNARY(op_name, dispatch)    \
  do {                                                 \
    static const OpKey kKey{op_name, ""};              \
    RegisterWrapper(kKey, &WrapUnary<kKey, dispatch>); \
  } while (0)

void InstallFusibleWrappers() {
  RegisterWrapper(OpKey{"aten::div", "Scalar"}, &WrapDivScalar);
  RegisterWrapper(OpKey{"aten::native_dropout_backward", ""}, &WrapDropoutBackward);
  RegisterWrapper(OpKey{"aten::add", "Tensor"}, &WrapAddTensor);
  RegisterWrapper(OpKey{"aten::sub", "Tensor"}, &WrapSubTensor);
  RegisterWrapper(OpKey{"aten::add", "Scalar"}, &WrapAddScalar);
  RegisterWrapper(OpKey{"aten::sub", "Scalar"}, &WrapSubScalar);
  RegisterWrapper(OpKey{"aten::mul", "Tensor"}, &WrapMulTensor);
  RegisterWrapper(OpKey{"aten::mul", "Scalar"}, &WrapMulScalar);
  RegisterWrapper(OpKey{"aten::expand", ""}, &WrapExpand);
  RegisterWrapper(OpKey{"aten::detach", ""}, &WrapDetach);
  RegisterWrapper(OpKey{"aten::eq", "Tensor"}, &WrapEqTensor);
  RegisterWrapper(OpKey{"aten::eq", "Scalar"}, &WrapEqScalar);
  RegisterWrapper(OpKey{"aten::masked_fill", "Scalar"}, &WrapMaskedFill);
  RegisterWrapper(OpKey{"aten::masked_fill_", "Scalar"}, &WrapMaskedFillInplace);
  RegisterWrapper(OpKey{"aten::div", "Tensor"}, &WrapDivTensor);
  RegisterWrapper(OpKey{"aten::maximum", ""}, &WrapMaximum);
  RegisterWrapper(OpKey{"aten::minimum", ""}, &WrapMinimum);
  RegisterWrapper(OpKey{"aten::pow", "Tensor_Scalar"}, &WrapPowTensorScalar);
  DVM_TORCH_REGISTER_UNARY("aten::neg", DispatchNeg);
  DVM_TORCH_REGISTER_UNARY("aten::relu", DispatchRelu);
  DVM_TORCH_REGISTER_UNARY("aten::rsqrt", DispatchRsqrt);
  DVM_TORCH_REGISTER_UNARY("aten::sigmoid", DispatchUnaryOp<dvm::kSigmoid>);
  DVM_TORCH_REGISTER_UNARY("aten::tanh", DispatchUnaryOp<dvm::kTanh>);
  RegisterWrapper(OpKey{"aten::tanh_backward", ""}, &WrapTanhBackward);
  RegisterWrapper(OpKey{"aten::clamp", ""}, &WrapClamp);
  DVM_TORCH_REGISTER_UNARY("aten::sqrt", DispatchUnaryOp<dvm::kSqrt>);
  DVM_TORCH_REGISTER_UNARY("aten::abs", DispatchUnaryOp<dvm::kAbs>);
  DVM_TORCH_REGISTER_UNARY("aten::exp", DispatchUnaryOp<dvm::kExp>);
  DVM_TORCH_REGISTER_UNARY("aten::log", DispatchUnaryOp<dvm::kLog>);
  DVM_TORCH_REGISTER_UNARY("aten::reciprocal", DispatchUnaryOp<dvm::kReciprocal>);
  DVM_TORCH_REGISTER_UNARY("aten::round", DispatchUnaryOp<dvm::kRound>);
  DVM_TORCH_REGISTER_UNARY("aten::floor", DispatchUnaryOp<dvm::kFloor>);
  DVM_TORCH_REGISTER_UNARY("aten::ceil", DispatchUnaryOp<dvm::kCeil>);
  DVM_TORCH_REGISTER_UNARY("aten::trunc", DispatchUnaryOp<dvm::kTrunc>);
  RegisterWrapper(OpKey{"aten::sum", ""}, &WrapSum);
  RegisterWrapper(OpKey{"aten::sum", "dim_IntList"}, &WrapSumDim);
  RegisterWrapper(OpKey{"aten::mean", ""}, &WrapMean);
  RegisterWrapper(OpKey{"aten::mean", "dim"}, &WrapMeanDim);
  RegisterWrapper(kAddInplace, &WrapAddInplace);
}

#undef DVM_TORCH_REGISTER_UNARY

void InstallNativeCastWrappers() {
  if (!GetFlags().guards) return;
  RegisterWrapper(kToCopy, &native_cast::WrapToCopy);
  RegisterWrapper(kSoftmaxForward, &native_cast::WrapSoftmax);
  RegisterWrapper(kSoftmaxBackward, &native_cast::WrapSoftmaxBackward);
  RegisterWrapper(kNllLoss, &native_cast::WrapAutocastNllLoss);
}

// Each guard owns the native kernel captured before installing its override.
// Flush even at collective boundaries where ranks can have different pending work.
class BoxedGuard : public c10::OperatorKernel {
 public:
  explicit BoxedGuard(const c10::KernelFunction &original) : original_(original) {}

  void operator()(const c10::OperatorHandle &op, c10::DispatchKeySet, c10::Stack *stack) {
    FlushForFallback(FlushReason::kNonFusibleOp);
    NativeKernelScope native_scope;
    original_.callBoxed(op, BackendKeySet(), stack);
  }

 private:
  c10::KernelFunction original_;
};

template <typename Schema>
class UnboxedGuard;

template <typename Ret, typename... Args>
class UnboxedGuard<Ret(Args...)> : public c10::OperatorKernel {
 public:
  UnboxedGuard(const Slot &slot, FlushReason reason) : slot_(slot), reason_(reason) {}

  Ret operator()(Args... args) {
    FlushForFallback(reason_);
    return slot_.Call<Ret>(BackendKeySet(), std::forward<Args>(args)...);
  }

 private:
  Slot slot_;
  FlushReason reason_;
};

template <typename Op>
void InstallUnboxedGuard(std::unordered_set<c10::OperatorName> &remaining,
                         FlushReason reason = FlushReason::kNonFusibleOp) {
  c10::OperatorName name{Op::name, Op::overload_name};
  // Write boundaries are mandatory even when broad coverage is disabled.
  if (!remaining.erase(name) && reason != FlushReason::kWriteAlias) return;
  OpKey key{Op::name, Op::overload_name};
  Slot slot;
  if (Slots().count(key) || !CaptureInto(key, &slot)) return;
  using Guard = UnboxedGuard<typename Op::schema>;
  auto kernel = c10::KernelFunction::makeFromUnboxedFunctor<false, Guard>(std::make_unique<Guard>(slot, reason));
  GetRegistry().handles.push_back(c10::Dispatcher::singleton().registerImpl(
      name, kBackend, std::move(kernel), std::nullopt, nullptr, "torch_dvm-guard"));
  ++GetRegistry().guarded;
}

/**
 * Register a guard on every remaining CUDA op.
 *
 * Enumerating at runtime instead of generating a table at build time keeps the
 * coverage assertion true for whatever torch version is actually installed.
 */
void InstallCoverageGuards() {
  auto &dispatcher = c10::Dispatcher::singleton();
  // CUDA plus CompositeExplicitAutograd.
  //
  // An op like aten::copy_ has no CUDA kernel at all: it lives only on the
  // CompositeExplicitAutograd alias key. Enumerating the CUDA key alone misses
  // it, and a missed op silently reads uncomputed memory. Registering our guard
  // on the CUDA key still wins, because a backend key outranks an alias key.
  std::unordered_set<c10::OperatorName> names;
  if (GetFlags().guards) {
    for (auto key : {kBackend, c10::DispatchKey::CompositeExplicitAutograd}) {
      auto ops = dispatcher.getRegistrationsForDispatchKey(key);
      names.insert(ops.begin(), ops.end());
    }
  }

  // Native in-place operations must materialize both the destination and any pending inputs.
  InstallUnboxedGuard<at::_ops::add__Scalar>(names, FlushReason::kWriteAlias);
  InstallUnboxedGuard<at::_ops::sub__Scalar>(names, FlushReason::kWriteAlias);
  InstallUnboxedGuard<at::_ops::sub__Tensor>(names, FlushReason::kWriteAlias);
  InstallUnboxedGuard<at::_ops::mul__Tensor>(names, FlushReason::kWriteAlias);
  InstallUnboxedGuard<at::_ops::div__Tensor>(names, FlushReason::kWriteAlias);
  InstallUnboxedGuard<at::_ops::relu_>(names, FlushReason::kWriteAlias);

  // Frequent native calls avoid a boxed Stack round trip. ATen supplies both the key and the signature.
  InstallUnboxedGuard<at::_ops::as_strided>(names);
  InstallUnboxedGuard<at::_ops::view>(names);
  InstallUnboxedGuard<at::_ops::t>(names);
  InstallUnboxedGuard<at::_ops::transpose_int>(names);
  InstallUnboxedGuard<at::_ops::_local_scalar_dense>(names);
  InstallUnboxedGuard<at::_ops::empty_like>(names);
  InstallUnboxedGuard<at::_ops::clone>(names);
  InstallUnboxedGuard<at::_ops::copy_>(names);
  InstallUnboxedGuard<at::_ops::native_dropout>(names);
  InstallUnboxedGuard<at::_ops::bmm>(names);
  InstallUnboxedGuard<at::_ops::addmm>(names);
  InstallUnboxedGuard<at::_ops::mm>(names);
  InstallUnboxedGuard<at::_ops::convolution>(names);
  InstallUnboxedGuard<at::_ops::_convolution>(names);
  InstallUnboxedGuard<at::_ops::cudnn_convolution>(names);
  InstallUnboxedGuard<at::_ops::cudnn_batch_norm>(names);
  InstallUnboxedGuard<at::_ops::cudnn_batch_norm_backward>(names);
  InstallUnboxedGuard<at::_ops::convolution_backward>(names);
  InstallUnboxedGuard<at::_ops::threshold_backward>(names);
  InstallUnboxedGuard<at::_ops::max_pool2d_with_indices>(names);
  InstallUnboxedGuard<at::_ops::max_pool2d_with_indices_backward>(names);
  InstallUnboxedGuard<at::_ops::_adaptive_avg_pool2d_backward>(names);

  const auto &slots = Slots();
  for (const auto &name : names) {
    OpKey key{name.name, name.overload_name};
    // aten covers elementwise work; the two collective namespaces carry tensors
    // across ranks, where a pending value would poison every process. Custom
    // namespaces remain out of scope (see the coverage note in the README).
    const bool covered = key.name.rfind("aten::", 0) == 0 ||
                         key.name.rfind("c10d::", 0) == 0 ||
                         key.name.rfind("_c10d_functional::", 0) == 0;
    if (!covered) {
      continue;
    }
    if (slots.count(key) != 0) {
      continue;  // already has a hand-written wrapper
    }
    Slot slot;
    if (!CaptureInto(key, &slot)) {
      continue;
    }
    // An op with no Tensor argument cannot consume a pending value.
    bool has_tensor_arg = false;
    for (const auto &arg : slot.handle->schema().arguments()) {
      const auto &type = arg.type();
      if (type->kind() == c10::TypeKind::TensorType) {
        has_tensor_arg = true;
        break;
      }
      // A ListType may be int[]/float[]; only Tensor[] can carry a Pending value.
      if (type->kind() == c10::TypeKind::ListType &&
          type->castRaw<c10::ListType>()->getElementType()->kind() ==
              c10::TypeKind::TensorType) {
        has_tensor_arg = true;
        break;
      }
    }
    if (!has_tensor_arg) {
      continue;
    }
    auto kernel = c10::KernelFunction::makeFromBoxedFunctor(std::make_unique<BoxedGuard>(slot.original));
    GetRegistry().handles.push_back(dispatcher.registerImpl(
        name, kBackend, std::move(kernel), std::nullopt, nullptr, "torch_dvm-guard"));
    ++GetRegistry().guarded;
  }
}

}  // namespace

void InstallOverrides() {
  if (OverridesInstalled()) {
    return;
  }
  InstallFusibleWrappers();
  InstallNativeCastWrappers();
  InstallCoverageGuards();
}

void UninstallOverrides() {
  auto &reg = GetRegistry();
  // Dropping the RAII handles restores the previous registrations.
  reg.handles.clear();
  Slots().clear();
  reg.fusible = 0;
  reg.guarded = 0;
}

}  // namespace dvm_torch
