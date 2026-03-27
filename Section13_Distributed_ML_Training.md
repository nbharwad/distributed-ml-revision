# Section 13 — Distributed ML & Training

---

### 🔹 Data Parallelism

**Definition (1–2 lines)**
→ Replicate model across N GPUs, each processes different data batches, synchronize gradients.

**Core Idea**
→ Same model sees different data. All-reduce gradients across devices, apply identical updates.

**How it Works (Steps)**
1. Replicate model weights on all GPUs
2. Split batch into N shards (one per GPU)
3. Forward/backward pass locally → compute local gradients
4. AllReduce gradients → sum across all GPUs
5. Apply averaged gradients to update weights (identical on all GPUs)

**Key Formula / Concept (if any)**
```
Effective batch size = per-GPU batch × num_gpus
Gradient sync time ∝ O(model_size / bandwidth)
```

**When to Use**
→ Single model fits in GPU memory. Most common for vision/NLP training.

**Advantages**
→ Simple implementation (DDP, Horovod)
→ Linear scaling with GPUs for compute-bound workloads
→ No model modifications needed

**Limitations / Challenges**
→ Memory inefficient: full model + optimizer state on every GPU
→ Communication bottleneck: all gradients must sync every step
→ OOM if model doesn't fit in single GPU

**Brutal Truth ⚠️**
→ Most companies use data parallelism naively and waste 60%+ memory storing duplicate optimizer states.

**Interview Killer Line 🎯**
→ "Data parallelism replicates everything but the data—ZeRO fixes this by partitioning state across GPUs."

---

### 🔹 Model Parallelism

**Definition (1–2 lines)**
→ Split model layers across GPUs. Each GPU holds different parts of the model.

**Core Idea**
→ Model is the bottleneck, not data. Partition layers so each GPU computes a subset.

**How it Works (Steps)**
1. Split model vertically (by layers) across GPUs
2. Forward pass: GPU0 → GPU1 → GPU2 ... (sequential dependency)
3. Backward pass: reverse order
4. Activation tensors must be communicated between GPUs
5. Each GPU only stores its portion of model + activations for its layers

**When to Use**
→ Model too large for single GPU (100B+ parameters)
→ HuggingFace DeepSpeed/Megatron style training

**Advantages**
→ Enables training models exceeding single GPU memory
→ Each GPU only stores portion of model

**Limitations / Challenges**
→ Pipeline bubbles (idle time): sequential dependency creates stalls
→ High communication overhead: activations passed between GPUs
→ Complex to implement correctly
→ GPU utilization low due to sequential layer execution

**Brutal Truth ⚠️**
→ Naive model parallelism achieves <30% GPU utilization—you need pipeline parallelism to hide bubbles.

**Interview Killer Line 🎯**
→ "Model parallelism trades communication for memory, but pipeline parallelism trades bubbles for throughput."

---

### 🔹 Tensor Parallelism

**Definition (1–2 lines)**
→ Split individual weight matrices (tensors) across GPUs within a layer. Column/row parallelism.

**Core Idea**
→ Within a single layer (e.g., linear), split the matrix multiplication. All-reduce to gather final result.

**How it Works (Steps)**
1. Split weight matrix W [in_dim × out_dim] column-wise (Y = XW)
2. Each GPU computes partial output: Y_i = X @ W_i
3. AllReduce to sum partial outputs → complete Y
4. For backward: similar AllReduce on gradients
5. Applied to attention heads, MLP layers in Megatron-LM

**Key Formula / Concept (if any)**
```
Forward: Y = [XW₁, XW₂, ..., XWₙ] → AllReduce → Y
Memory per GPU: O(1/N × model_size)
```

**When to Use**
→ Extremely large models (trillions of parameters)
→ Within-node GPU communication (NVLink/NVSwitch)
→ Combined with pipeline parallelism (3D parallelism)

**Advantages**
→ Better memory efficiency than layer-wise model parallelism
→ Higher compute utilization within a layer

**Limitations / Challenges**
→ Requires custom kernels for efficiency
→ All-reduce every layer = massive communication
→ Only works for specific layer types (matmul, attention)

**Brutal Truth ⚠️**
→ Tensor parallelism is useless without high-bandwidth interconnects (NVLink)—networking kills throughput.

**Interview Killer Line 🎯**
→ "Tensor parallelism splits the operation, not the model—every layer needs a sync, making it communication-bound."

---

### 🔹 Pipeline Parallelism

**Definition (1–2 lines)**
→ Sequential model parallelism with microbatching. Overlaps computation across pipeline stages.

**Core Idea**
→ Divide model into stages, process multiple microbatches concurrently to hide latency.

**How it Works (Steps)**
1. Partition model into K stages (k GPUs or groups)
2. Split each batch into M microbatches
3. Forward pass: microbatch 1 → stage 0 → stage 1 → ...
4. Backward pass: reverse order, gradients flow back
5. Multiple microbatches in-flight simultaneously
6. Synchronization points at stage boundaries

**Key Formula / Concept (if any)**
```
Pipeline bubble fraction = (K-1) / M
Ideal: K >> M → bubble negligible
```

**When to Use**
→ Large models with clear layer boundaries
→ Combined with tensor parallelism (GPipe, PipeDream)

**Advantages**
→ Hides latency through overlapping
→ Enables larger effective batch sizes
→ Better GPU utilization than naive model parallelism

**Limitations / Challenges**
→ Pipeline bubbles: idle time at start/end of pipeline
→ Memory: need to store activations for all in-flight microbatches
→ Gradient consistency issues (staleness in async variants)

**Brutal Truth ⚠️**
→ The pipeline bubble is unavoidable unless you have many more microbatches than stages—and memory explodes.

**Interview Killer Line 🎯**
→ "Pipeline parallelism is about hiding bubbles through throughput, not eliminating latency."

---

### 🔹 Pipeline Bubble

**Definition (1–2 lines)**
→ Idle GPU time at pipeline boundaries due to sequential dependencies.

**Core Idea**
→ Not all GPUs can be active simultaneously—some wait for activations/gradients.

**How it Works (Steps)**
1. Stage 0 processes microbatch 1 while Stage 1 is idle
2. Stage 0 finishes → Stage 1 starts → Stage 0 idle (waiting for microbatch 2)
3. End of pipeline: all stages drain sequentially
4. Startup bubble + shutdown bubble

**Key Formula / Concept (if any)**
```
Bubble time = (num_stages - 1) × microbatch_time
Bubble % = (stages - 1) / num_microbatches
```

**When to Use**
→ Understanding pipeline parallelism overhead

**Advantages**
→ Can be minimized with more microbatches

**Limitations / Challenges**
→ Can't eliminate completely without infinite microbatches
→ Memory vs. bubble trade-off

**Brutal Truth ⚠️**
→ With 8 GPUs and only 4 microbatches, you waste 44% of GPU time in bubbles.

**Interview Killer Line 🎯**
→ "The bubble is the tax you pay for parallelism—pay it with microbatches or hide it with async execution."

---

### 🔹 Gradient Accumulation

**Definition (1–2 lines)**
→ Compute gradients over multiple forward/backward passes before updating weights. Simulates larger batch.

**Core Idea**
→ Don't sync after every microbatch. Accumulate gradients locally, then AllReduce once.

**How it Works (Steps)**
1. Forward + backward on microbatch i (no optimizer step)
2. Add gradients to accumulator (or .grad += local_grad)
3. Repeat for N accumulation steps
4. AllReduce gradients (sum across GPUs)
5. Optimizer step with accumulated gradients
6. Zero gradients, repeat

**Key Formula / Concept (if any)**
```
Effective batch = microbatch_size × accumulation_steps × num_gpus
Memory: O(1/accumulation_steps × batch_memory)
```

**When to Use**
→ GPU OOM with large effective batch
→ Need large effective batch but limited by GPU memory
→ Pipeline parallelism (accumulation = microbatches)

**Advantages**
→ Reduces memory by factor of accumulation_steps
→ Enables arbitrary effective batch sizes
→ Gradient sync only once per accumulation cycle

**Limitations / Challenges**
→ Slower convergence if learning rate not scaled
→ More training steps for same effective batch

**Brutal Truth ⚠️**
→ Most practitioners set accumulation incorrectly—scale learning rate by accumulation_steps for stable convergence.

**Interview Killer Line 🎯**
→ "Gradient accumulation is memory-efficient fake batching—you trade steps for memory."

---

### 🔹 AllReduce

**Definition (1–2 lines)**
→ Collective operation: each GPU has a value, all GPUs receive the sum (or avg) of all values.

**Core Idea**
→ Fundamental building block for gradient synchronization. Every device contributes, every device gets result.

**How it Works (Steps)**
1. Each GPU has local tensor X_i
2. Ring or tree communication pattern
3. Pairwise exchange and reduction
4. Final result: X_result = f(X_1, X_2, ..., X_n) (usually sum)
5. All GPUs receive identical X_result

**Key Formula / Concept (if any)**
```
AllReduce time = α + (2(n-1)/n) × (size/bandwidth)
Tree: O(log n) steps, Ring: O(n) steps
```

**When to Use**
→ Data parallelism gradient sync
→ Model parallelism tensor aggregation
→ Any distributed reduction

**Advantages**
→ Simple, well-optimized in NCCL
→ Scales logarithmically (tree) or linearly (ring) with nodes

**Limitations / Challenges**
→ Synchronous: slowest GPU gates everyone
→ Bandwidth-bound for large tensors
→ O(n) memory for ring algorithm

**Brutal Truth ⚠️**
→ AllReduce is the silent killer—your GPUs sit idle waiting for the slowest one to finish.

**Interview Killer Line 🎯**
→ "AllReduce makes your distributed training as fast as your slowest GPU."

---

### 🔹 Ring AllReduce

**Definition (1–2 lines)**
→ AllReduce variant using ring topology. Each GPU communicates with only two neighbors.

**Core Idea**
→ Bandwidth-optimal for clusters without dedicated switch. P2P communication only.

**How it Works (Steps)**
1. Arrange GPUs in a ring
2. Reduce-scatter phase: each GPU sends/receives chunks, reduces locally
3. All-gather phase: each GPU broadcasts reduced chunks
4. Total: 2(n-1) communication steps
5. No central coordinator needed

**Key Formula / Concept (if any)**
```
Communication cost = 2 × (n-1) × (tensor_size / bandwidth)
Per-step: send/receive one chunk, reduce
```

**When to Use**
→ Standard for data parallelism in PyTorch DDP, Horovod
→ Traditional GPU clusters without NVSwitch

**Advantages**
→ Optimal bandwidth utilization
→ No single point of bottleneck
→ Scales linearly with GPU count

**Limitations / Challenges**
→ Latency proportional to GPU count
→ Less efficient than tree-based on high-speed networks

**Brutal Truth ⚠️**
→ Ring AllReduce was designed for slow networks—modern NVLink topology makes tree-allreduce faster.

**Interview Killer Line 🎯**
→ "Ring AllReduce is the workhorse of data parallelism—simple, robust, and bandwidth-optimal."

---

### 🔹 3D Parallelism

**Definition (1–2 lines)**
→ Combination of data, pipeline, and tensor parallelism for massive scale (trillions of parameters).

**Core Idea**
→ Three axes of parallelism: batch dimension (DP), layer dimension (PP), tensor dimension (TP).

**How it Works (Steps)**
1. Tensor parallelism: split weights within a layer (within node)
2. Pipeline parallelism: sequential stages across node groups
3. Data parallelism: replicate across nodes
4. Communication: TP within node (NVLink), PP across nodes (InfiniBand)
5. Total GPUs = DP × PP × TP

**Key Formula / Concept (if any)**
```
Total GPUs = DP_procs × PP_stages × TP_size
Memory per GPU = model / (PP × TP) + data / DP
```

**When to Use**
→ Training 100B+ parameter models (Megatron-LM, DeepSpeed)
→ Large-scale clusters with high-bandwidth interconnects

**Advantages**
→ Scales to trillions of parameters
→ Optimizes for different hardware topologies
→ Balances memory and compute

**Limitations / Challenges**
→ Extremely complex to tune
→ Communication patterns interdependent
→ Need careful partitioning strategy

**Brutal Truth ⚠️**
→ 3D parallelism is overkill for <100B params—the overhead dominates any benefit.

**Interview Killer Line 🎯**
→ "3D parallelism isn't about using all three—it's about choosing the right two for your hardware."

---

### 🔹 Mixed Precision (FP16 vs BF16)

**Definition (1–2 lines)**
→ Training with 16-bit floating point (FP16/BF16) instead of FP32 for speed and memory.

**Core Idea**
→ Use lower precision for compute (2x throughput, 2x memory), maintain accuracy via loss scaling.

**How it Works (Steps)**
1. Store master weights in FP32 (for accuracy)
2. Forward/backward in FP16/BF16 (fast compute)
3. Loss scaling: multiply loss by large factor before backward
4. Gradients are also scaled → need to unscale for optimizer update
5. Optimizer state remains FP32

**Key Formula / Concept (if any)**
```
FP16: 1 sign, 5 exp, 10 mantissa (range: ±65504)
BF16: 1 sign, 8 exp, 7 mantissa (range: ±3.4×10³⁸)
FP32: 1 sign, 8 exp, 23 mantissa
```

**When to Use**
→ Standard for all modern large-scale training
→ Memory-constrained training

**Advantages**
→ 2x memory reduction → 2x larger batch
→ 2-3x training speedup (Tensor Cores)
→ Most models converge well with BF16

**Limitations / Challenges**
→ FP16 has narrow range → gradient underflow risk (solved by loss scaling)
→ BF16 more stable but requires hardware support
→ Some operations need FP32 (e.g., softmax, layer norm)

**Brutal Truth ⚠️**
→ BF16 is safer than FP16—no gradient scaling needed, native AMP works out of the box.

**Interview Killer Line 🎯**
→ "FP16 needs loss scaling; BF16 doesn't—choose BF16 unless your hardware doesn't support it."

---

### 🔹 Loss Scaling

**Definition (1–2 lines)**
→ Multiplier applied to loss before backprop to prevent FP16 gradient underflow.

**Core Idea**
→ FP16 has limited range (max ~65K). Gradients can be tiny (10⁻⁷) → underflow to zero. Scale up to preserve values.

**How it Works (Steps)**
1. Compute loss in FP16
2. Multiply by scale factor S (e.g., 1024, 2048)
3. Backward pass: gradients computed in FP16 (now larger)
4. Gradient values preserved (not underflowed)
5. Before optimizer step: grad /= S (unscale)
6. Update weights with unscaled gradients
7. Dynamic scaling: if inf/nan detected, skip update and reduce scale

**Key Formula / Concept (if any)**
```
Gradient_actual = Gradient_scaled / Scale
Scale typical: 1024, 2048, 4096, 32768
Dynamic: start high, halve on NaN
```

**When to Use**
→ Always with FP16 training
→ Not needed with BF16 (native range handles it)

**Advantages**
→ Prevents gradient underflow in FP16
→ Enables mixed precision benefits
→ Dynamic scaling recovers from NaNs

**Limitations / Challenges**
→ Requires careful tuning of scale factor
→ Additional hyperparameter to manage
→ Not needed for BF16

**Brutal Truth ⚠️**
→ Most frameworks auto-handle loss scaling now—just use torch.cuda.amp.

**Interview Killer Line 🎯**
→ "Loss scaling is a FP16 band-aid—BF16 makes it obsolete."

---

### 🔹 Parameter Server

**Definition (1–2 lines)**
→ Centralized architecture: parameter servers store model weights, workers compute gradients.

**Core Idea**
→ Workers pull weights, compute gradients, push gradients to server. Server aggregates and updates.

**How it Works (Steps)**
1. Server holds latest model weights
2. Workers pull weights from server
3. Workers compute gradients on local data
4. Workers push gradients to server
5. Server applies optimizer (SGD/Adam) and updates weights
6. Repeat

**Key Formula / Concept (if any)```
Communication: pull (model_size) + push (gradient_size) per step
Bottleneck: server bandwidth
```

**When to Use**
→ Traditional distributed training (pre-2020)
→ Heterogeneous workers (different speeds)
→ Scenarios requiring fault tolerance

**Advantages**
→ Simple architecture
→ Centralized model state
→ Easy fault tolerance

**Limitations / Challenges**
→ Central server becomes bottleneck
→ Scales poorly beyond ~100 GPUs
→ All-reduce replaced by PS in practice

**Brutal Truth ⚠️**
→ Parameter servers were replaced by all-reduce—centralization kills scalability.

**Interview Killer Line 🎯**
→ "Parameter servers are the past; all-reduce is the present; efficient PS is a niche optimization."

---

### 🔹 FSDP (Fully Sharded Data Parallel)

**Definition (1–2 lines)**
→ Shards model parameters, gradients, optimizer states across GPUs. Gather only for forward/backward.

**Core Idea**
→ Like ZeRO-3 but integrated in PyTorch. Every GPU holds 1/N of model state, not full copy.

**How it Works (Steps)**
1. Wrap model in FSDP
2. Parameters sharded across GPUs at rest
3. Forward pass: gather full params (all-gather), compute, then discard
4. Backward pass: gather again, compute local gradients
5. Reduce-scatter gradients (reduce to local shard)
6. Optimizer step on local shard
7. Only local shard of params/optimizer state in memory

**Key Formula / Concept (if any)```
Memory per GPU: 1/N × (params + grads + optimizer_state)
Communication: 2 × all-gather per forward/backward + reduce-scatter
```

**When to Use**
→ Large models that don't fit in single GPU
→ Memory-constrained training
→ PyTorch ecosystem (native support)

**Advantages**
→ Memory efficient (shards everything)
→ Same code as DDP with wrapper change
→ Supports arbitrary model topologies

**Limitations / Challenges**
→ High communication overhead (gather every layer)
→ Slower than DP for small models
→ Memory vs. compute trade-off

**Brutal Truth ⚠️**
→ FSDP has higher latency than DP—the communication cost kills throughput for models <20B.

**Interview Killer Line 🎯**
→ "FSDP shards everything but the compute—it's memory-efficient at the cost of communication."

---

### 🔹 ZeRO (Zero Redundancy Optimizer)

**Definition (1–2 lines)**
→ Microsoft's memory optimization for data parallelism. Partition optimizer state, gradients, parameters.

**Core Idea**
→ Remove data parallelism memory waste by sharding instead of replicating.

**How it Works (Steps)**
→ Stage 1: Partition optimizer state (Adam moments m, v)
→ Stage 2: + Partition gradients
→ Stage 3: + Partition model parameters
→ Each stage reduces memory proportionally
→ Communication increases as you shard more

**Key Formula / Concept (if any)```
ZeRO-1: 4x memory reduction (optimizer state only)
ZeRO-2: 8x memory reduction (+ gradients)
ZeRO-3: Nx memory reduction (N = GPU count, + parameters)
```

**When to Use**
→ DeepSpeed integration
→ Memory-constrained large model training
→ When you need more than DDP but less than model parallelism

**Advantages**
→ Stage 1-2: minimal communication overhead
→ Stage 3: maximum memory savings
→ Works with existing data parallelism

**Limitations / Challenges**
→ ZeRO-3 communication heavy (like FSDP)
→ Complex tuning required
→ DeepSpeed-specific implementation

**Brutal Truth ⚠️**
→ ZeRO-1 and ZeRO-2 are free lunch—use them always. ZeRO-3 requires careful benchmarking.

**Interview Killer Line 🎯**
→ "ZeRO trades communication for memory—Stage 1-2 are free, Stage 3 is expensive."

---

### 🔹 ZeRO Stage 1

**Definition (1–2 lines)**
→ Partition optimizer states (momentum, variance) across GPUs. Keep params and gradients replicated.

**Core Idea**
→ Adam has 2 additional states per parameter (m, v). That's 2x memory. Shard them.

**How it Works (Steps)**
1. Each GPU holds full model parameters
2. Each GPU holds full gradients
3. Optimizer states (m, v) sharded across GPUs
4. Each GPU optimizes its portion of parameters
5. AllReduce for gradient sync (unchanged from DP)
6. Optimizer states exchanged only during optimizer step

**Key Formula / Concept (if any)```
Memory: 1/N × optimizer_state + full params + full gradients
Communication: Same as DP (gradient AllReduce)
```

**When to Use**
→ Default for memory-constrained training
→ Models with large optimizer states (Adam)
→ Almost always beneficial

**Advantages**
→ ~2x memory savings for Adam
→ Zero communication overhead (vs DP)
→ Simple to enable

**Limitations / Challenges**
→ Only optimizer state sharded
→ Limited benefit for SGD

**Brutal Truth ⚠️**
→ Stage 1 gives 2x memory savings for free—always turn it on.

**Interview Killer Line 🎯**
→ "ZeRO-1 is the low-hanging fruit—2x memory savings with zero performance cost."

---

### 🔹 ZeRO Stage 2

**Definition (1–2 lines)**
→ Partition optimizer states AND gradients across GPUs.

**Core Idea**
→ Gradients need memory during backward. Instead of storing all gradients everywhere, partition them.

**How it Works (Steps)**
1. Each GPU holds full model parameters
2. Gradients partitioned across GPUs
3. Optimizer states partitioned across GPUs
4. Backward: compute gradient for own partition only
5. Partition-specific optimizer update
6. AllReduce for parameter sync (needed?)

**Key Formula / Concept (if any)```
Memory: 1/N × (optimizer_state + gradients) + full params
Communication: ~1.5x DP (gradient partition reduces some traffic)
```

**When to Use**
→ Large models where gradient memory is bottleneck
→ Combined with activation checkpointing

**Advantages**
→ ~4x memory reduction (vs DP)
→ Better than Stage 1

**Limitations / Challenges**
→ More complex communication pattern
→ Gradient partitioning adds overhead

**Brutal Truth ⚠️**
→ Stage 2 is where things get complicated—profile before using in production.

**Interview Killer Line 🎯**
→ "ZeRO-2 partitions both gradients and optimizer state—4x memory savings with manageable overhead."

---

### 🔹 ZeRO Stage 3

**Definition (1–2 lines)**
→ Partition parameters, gradients, AND optimizer states across GPUs. Full sharding.

**Core Idea**
→ Nothing replicated. Each GPU holds 1/N of everything. Gather on demand.

**How it Works (Steps)**
1. Parameters sharded at rest
2. Forward: gather needed parameters (all-gather)
3. After forward: discard non-local params
4. Backward: gather again
5. Compute local gradients
6. Reduce-scatter: gradients summed to local partition
7. Optimizer step: local shard only

**Key Formula / Concept (if any)```
Memory per GPU: 1/N × (params + grads + optimizer_state)
Communication: 2 × all-gather per forward/backward + reduce-scatter
Similar to FSDP
```

**When to Use**
→ Extremely large models (100B+)
→ When single GPU memory is the hard limit

**Advantages**
→ Maximum memory efficiency
→ Enables training models 8x larger than DP

**Limitations / Challenges**
→ High communication cost (like FSDP)
→ Latency-sensitive
→ Throughput penalty

**Brutal Truth ⚠️**
→ ZeRO-3 is FSDP in DeepSpeed clothing—same trade-offs, different API.

**Interview Killer Line 🎯**
→ "ZeRO-3 is the nuclear option—maximum memory savings at maximum communication cost."

---

### 🔹 Activation Checkpointing (Gradient Checkpointing)

**Definition (1–2 lines)**
→ Trade compute for memory. Don't store all activations during forward pass, recompute during backward.

**Core Idea**
→ Forward pass: save activations for critical points only. Backward: recompute missing activations.

**How it Works (Steps)**
1. Forward pass: save activations at every N layers (checkpoints)
2. Don't save activations between checkpoints
3. Backward: recompute forward for each checkpoint segment
4. Gradient computation proceeds normally
5. Memory reduced: O(N) → O(sqrt(N)) checkpoint segments

**Key Formula / Concept (if any)```
Memory: O(N) → O(N/C) where C = checkpoint count
Compute overhead: ~20-30% more FLOPs
```

**When to Use**
→ Memory-bound training (can't fit activations)
→ Very deep models (ViT, transformers with many layers)
→ Combined with model/tensor parallelism

**Advantages**
→ Significant memory reduction (~linear in depth)
→ Enables larger models on same hardware
→ Configurable memory/compute trade-off

**Limitations / Challenges**
→ 20-30% compute overhead
→ Implementation complexity
→ Not all frameworks support it well

**Brutal Truth ⚠️**
→ Activation checkpointing is mandatory for >1B parameter models—you'll OOM without it.

**Interview Killer Line 🎯**
→ "Activation checkpointing trades FLOPs for memory—you pay 30% more compute to fit 10x larger models."

---

### 🔹 Communication Overlap

**Definition (1–2 lines)**
→ Hide communication latency by overlapping with computation. Don't let GPUs wait.

**Core Idea**
→ While GPU computes on one batch, simultaneously communicate gradients from previous batch.

**How it Works (Steps)**
1. Stream 1: Compute forward/backward on microbatch i
2. Stream 2: AllReduce gradients from microbatch i-1
3. Streams run concurrently
4. Hide ~80-90% of communication time
5. Requires non-blocking communication (cudaStream)

**When to Use**
→ Large models with significant communication
→ Any distributed training where communication > 10% of step time

**Advantages**
→ Near-perfect overlap → 2x+ speedup
→ Critical for scaling beyond ~8 GPUs
→ Used in DDP, FSDP, DeepSpeed

**Limitations / Challenges**
→ Complex implementation
→ Microbatch sizing critical
→ Hardware-dependent tuning

**Brutal Truth ⚠️**
→ Without communication overlap, you hit a scaling wall at 8 GPUs—bandwidth saturates.

**Interview Killer Line 🎯**
→ "Communication overlap is the difference between linear and sublinear scaling."

---

### 🔹 Gradient Compression

**Definition (1–2 lines)**
→ Reduce communication bandwidth by compressing gradients before AllReduce.

**Core Idea**
→ Gradients are sparse or low-rank. Compress to reduce data transfer, decompress after.

**How it Works (Steps)**
1. Compute gradients locally
2. Apply compression (quantization, sparsification, top-k)
3. AllReduce compressed gradients
4. Decompress at destination
5. Apply to optimizer

**Key Formula / Concept (if any)```
Methods: 
- Quantization (FP32 → FP16/INT8)
- Top-K sparsification (keep 0.1-1% largest)
- Error feedback (compensate compression loss)
Compression ratio: 4x-100x
```

**When to Use**
→ Bandwidth-constrained clusters
→ Edge/heterogeneous networks
→ Large-scale training (1000+ GPUs)

**Advantages**
→ Massive bandwidth reduction
→ Enables scaling to more GPUs
→ Minimal accuracy loss with error feedback

**Limitations / Challenges**
→ Additional compute overhead
→ Convergence impact if compression aggressive
→ Not always beneficial on fast networks

**Brutal Truth ⚠️**
→ Gradient compression is useless on modern clusters with NVLink/InfiniBand—bandwidth isn't the bottleneck.

**Interview Killer Line 🎯**
→ "Gradient compression helps on slow networks, hurts on fast ones—profile first."

---

### 🔹 Distributed Training Bottlenecks

**Definition (1–2 lines)**
→ Common performance killers in distributed training: communication, synchronization, memory.

**Core Idea**
→ Identify the bottleneck: compute-bound vs. memory-bound vs. communication-bound.

**How it Works (Steps)**
1. GPU utilization low + NVLink idle → compute bound (model too small)
2. GPU utilization low + NVLink saturated → communication bound
3. OOM errors → memory bound
4. Training slow but GPUs utilized → I/O or data loading
5. Check step time breakdown: forward vs backward vs comm

**Key Formula / Concept (if any)```
Bottleneck types:
- Compute: GPU util < 60%
- Memory: OOM, low batch size
- Communication: comm > 30% of step time
- I/O: data loading dominates
```

**When to Use**
→ Always when debugging distributed training performance

**Advantages**
→ Systematic debugging approach
→ Clear action items per bottleneck type

**Limitations / Challenges**
→ Requires profiling tools (NSight, PyTorch Profiler)
→ Multiple bottlenecks can compound

**Brutal Truth ⚠️**
→ Most "communication bottlenecks" are actually synchronization bottlenecks—GPUs waiting for each other.

**Interview Killer Line 🎯**
→ "Solve bottlenecks in order: I/O → compute → memory → communication."

---

### 🔹 NCCL / Backend

**Definition (1–2 lines)**
→ NVIDIA Collective Communications Library. Optimized GPU-to-GPU communication.

**Core Idea**
→ Hardware-aware collective primitives. Tuned for NVLink, PCIe, InfiniBand.

**How it Works (Steps)**
1. PyTorch: nccl backend for ProcessGroupNCCL
2. AllReduce, AllGather, ReduceScatter, Broadcast
3. Auto-tuning: selects best algorithm based on topology
4. Handles peer-to-peer, ring, tree topologies
5. CUDA-aware: data stays on GPU

**Key Formula / Concept (if any)```
NCCL optimizations:
- Topology-aware algorithm selection
- CUDA streams for overlap
- RDMA for remote memory access
- GPUDirect RDMA: bypass CPU
```

**When to Use**
→ All NVIDIA GPU distributed training
→ PyTorch DDP, FSDP, DeepSpeed

**Advantages**
→ 2-10x faster than MPI-based approaches
→ Auto-tunes to hardware
→ CUDA-integrated

**Limitations / Challenges**
→ NVIDIA-specific
→ Debugging can be cryptic
→ Version compatibility issues

**Brutal Truth ⚠️**
→ NCCL auto-tuning is magic but can misbehave—always pin NCCL version in production.

**Interview Killer Line 🎯**
→ "NCCL is the plumbing—it's invisible when it works, catastrophic when it doesn't."

---

---

## 🔥 FINAL REVISION CHEAT SHEET

### Key Comparisons

| Aspect | Data Parallelism | Model Parallelism | FSDP | ZeRO-3 |
|--------|-----------------|-------------------|------|--------|
| Memory | Full model/replica | 1/N of model | 1/N of everything | 1/N of everything |
| Communication | Gradient AllReduce | Activations | All-gather heavy | All-gather heavy |
| Use case | < 20B params | > 100B params | 20-100B | 20-100B |
| Complexity | Low | High | Medium | Medium |

### One-Liners

1. **Data parallelism**: Same model, different data, sync gradients.
2. **Model parallelism**: Different model parts, sequential dependency.
3. **Tensor parallelism**: Split weight matrices within a layer.
4. **Pipeline parallelism**: Overlap stages with microbatches to hide bubbles.
5. **Pipeline bubble**: Idle time = (stages-1)/microbatches of step time.
6. **Gradient accumulation**: Fake large batch by accumulating gradients.
7. **AllReduce**: Every GPU gets sum of all local values.
8. **Ring AllReduce**: Optimal P2P ring topology for gradient sync.
9. **3D Parallelism**: DP × PP × TP for trillion-parameter models.
10. **BF16**: No loss scaling needed, native range handles gradients.
11. **Loss scaling**: FP16-specific band-aid to prevent gradient underflow.
12. **FSDP**: Shard params/grads/optimizer, gather for compute.
13. **ZeRO-1**: Free 2x memory (optimizer state), zero overhead.
14. **ZeRO-2**: ~4x memory, add gradient partitioning.
15. **ZeRO-3**: Full sharding, like FSDP, high communication.

### Interview Traps

- **Trap**: "ZeRO is better than FSDP" → **Reality**: They're equivalent (ZeRO-3 = FSDP), just different APIs.
- **Trap**: "Mixed precision always helps" → **Reality**: BF16 yes, FP16 needs tuning.
- **Trap**: "More GPUs = faster" → **Reality**: Communication overhead kills scaling.
- **Trap**: "Pipeline parallelism is easy" → **Reality**: Bubble + memory trade-off is complex.
- **Trap**: "AllReduce is bottleneck" → **Reality**: Usually synchronization (slowest GPU) is the real issue.

### Brutal Truths Summary

1. Data parallelism wastes 60%+ memory storing duplicate optimizer states.
2. Without communication overlap, scaling dies at 8 GPUs.
3. FP16 is dead; BF16 is the standard.
4. ZeRO-1 is always on—free lunch.
5. FSDP/ZeRO-3 communication cost can exceed benefits for <20B models.
6. Activation checkpointing is mandatory for >1B params.
7. Gradient compression is useless on modern clusters.
8. 3D parallelism is overkill for <100B params.
9. NCCL version pinning is mandatory in production.
10. Most scaling issues are I/O-bound, not compute-bound.

---

**End of Section 13**
