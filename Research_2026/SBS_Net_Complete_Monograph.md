# From Text Compression to Living Topology: Designing a Self-Wiring Binary Neural Web (SBS-Net)
**Date:** December 2, 2026 | **Author:** Research Log | **Stage:** Complete Technical Monograph

---

## Abstract
Large Language Models (LLMs) and autonomous agents have transformed human-computer interaction, yet their underlying Transformer architecture remains fundamentally constrained by static decimal weights, rigid token dictionaries, massive energy consumption, and catastrophic forgetting. In this research log, I investigate what lies beyond statistical text compression by contrasting dense matrix multiplication with the physical, event-driven architecture of the human brain. Starting from first principles—examining why 86 billion biological neurons outcompete digital models on 20 watts of power—I trace the mechanics of sparse population coding, hardware memory walls, hybrid analog-to-digital signaling, coincidence threshold voting, and local Hebbian plasticity. Through this analysis, I formulate **SBS-Net (Sparse Binary Self-Wiring Graph Network)**, an alternative post-Transformer blueprint designed specifically for deterministic domains such as coding, mathematics, and continual conversational learning. Rather than freezing weights after global backpropagation, SBS-Net processes raw characters directly without a tokenizer, represents concepts as overlapping binary ensembles, and grows or prunes physical graph pathways in real time—allowing simultaneous learning and retrieval without catastrophic forgetting.

---

## Chapter 1: The Spark & My Initial Misconceptions

My investigation began with a straightforward question: are Large Language Models and AI agents genuinely approaching general intelligence, or are we simply building an extraordinarily sophisticated version of "Search 2.0"?

On the surface, modern LLMs and tool-using agents feel transformative. They translate plain human intent into working software, summarize vast bodies of literature, and execute multi-step digital workflows. Yet the deeper I looked beneath the interface, the more apparent their architectural limitations became. Today's frontier models operate like a brilliant "mind in a jar"—a disembodied engine that has ingested nearly all written human text without ever experiencing physical cause and effect, continuous time, or lived trial and error. While researchers point toward World Models and physical robotics to ground AI in reality, I realized that even in purely abstract domains like mathematics and programming—where a physical body is unnecessary—current models still lack true structural understanding.

Going into this inquiry, my initial intuition was that the gap between an LLM and a human brain was mostly a matter of scale and parameter count. If a frontier LLM has one or two trillion parameters and the human brain has roughly 86 billion neurons, it seemed reasonable to assume that simply adding more parameters or feeding cleaner data would eventually resolve issues like hallucination, logical fragility, and rigid memory.

That assumption broke down the moment I confronted **catastrophic forgetting**. When a human learns a new programming language, memorizes a new person's name, or picks up a new fact in conversation, they do not erase their ability to speak their native language or ride a bicycle. By contrast, if you take a trained LLM and update its weights on new live data, the gradient adjustments overwrite the exact same decimal matrices used for earlier tasks and scramble prior knowledge. As a result, modern AI must be frozen after training—strictly separating learning from real-world usage. This paradox forced me to step back and ask a more fundamental question: why does the human brain never need to be frozen, and how does it store, retrieve, and continuously update vast amounts of knowledge on roughly 20 watts of power?

---

## Chapter 2: Deconstructing the Foundations (First-Principles Analysis)

### 2.1 Dense Rectangular Matrices vs. 3D Sparse Topology
The first major realization in my analysis was that an LLM "parameter" and a biological "neuron" are not equivalent units. In a standard Transformer, a parameter is a static decimal weight inside a giant, stacked rectangular grid. When you enter a prompt, data flows strictly forward through dozens of identical processing layers, and almost the entire multi-billion-parameter network activates to compute every single token.

The human brain operates on a completely different geometry. Rather than packing 1 trillion connections onto 1 trillion flat nodes, biology packs between **100 trillion and 1 quadrillion synapses** onto just **86 billion neurons**. Each individual neuron acts like a miniature supercomputer, extending thousands of tree-like branches (dendrites) that listen to up to 10,000 neighboring cells in a three-dimensional web. More importantly, the brain never fires all 86 billion neurons at once. At any given millisecond, only about **1% to 2%** of neurons fire sharp electrical pulses while the remaining 98% stay completely silent.

Because memory in biology is encoded in the *physical wiring structure itself*—a principle dramatically demonstrated when researchers copied the static 50-million-synapse connectome of a fruit fly (139,000 neurons) into a physics simulator and watched it walk, groom, and feed without a single second of AI training—retrieval requires no central search. Electricity simply flows down the carved physical pathways.

### 2.2 The Hardware Bottleneck: Why GPUs Hit the "Memory Wall"
If a dynamic, self-wiring web where one number connects to thousands or millions of other numbers (like sun rays radiating outward) is so effective, why do we not run that architecture at internet scale today?

Tracing the physical layout of computer hardware revealed the exact bottleneck: **the physical separation of memory and compute**. Modern NVIDIA GPUs are built like ultra-fast chefs locked in a kitchen while all ingredients sit in a giant warehouse (RAM) down the street. When running a standard Transformer, the GPU grabs a neatly packed rectangular crate of decimal numbers from RAM in a single trip and multiplies them in parallel. However, if you build a dynamic "sun-ray" graph where Node #12 points to scattered memory addresses (`#4`, `#9,000,000`, `#512`), the GPU spends 90% of its time and energy walking back and forth fetching random addresses rather than performing math.

Furthermore, silicon chips are etched as flat 2D layers. Trying to lay down billions of crossing physical wires on a 2D chip causes wiring gridlock and intense heat buildup. In the brain, 3D volume and analog ion flow fuse memory and computation inside the exact same physical wire: the thickness and chemical sensitivity of a synapse *is* the stored weight, performing multiplication right where the pulse crosses the gap. This is why neuromorphic chips like Intel's Loihi 2 and IBM's NorthPole place memory directly inside compute cores and only wake up when an electrical spike arrives.

### 2.3 Hybrid Signaling: Smooth Analog Flow Meets Sharp Digital Spikes
A subtle question arose when comparing silicon to biology: if ions flow smoothly like water inside a neuron, how does the brain recognize crisp, exact patterns like the letters `A-P-P-L-E` without blurring everything together?

Looking closely at cellular biophysics showed that the brain actually combines the best of both worlds—**analog accumulation inside, digital spikes outside**:
- **Smooth Analog Integration:** Thousands of tiny chemical signals trickle into a neuron's dendrites like water filling a bucket. Below the rim, nothing leaves the cell (`0`).
- **All-or-Nothing Digital Spikes:** The exact millisecond the accumulated charge crosses the neuron's threshold, it fires a sharp, uniform electrical lightning bolt (an Action Potential, or `1`) down its axon.
- **Sensory Funneling and Carved Riverbeds:** When your eyes see an apple a second time, light hits the exact same retinal receptors, traveling up dedicated cables to the exact same edge- and curve-detectors. Because the first encounter physically strengthened those synapses (Long-Term Potentiation), electricity naturally rushes down the wide, low-resistance riverbed paved the first time—waking up the exact same ensemble of neurons in microseconds.

### 2.4 Overlapping Ensembles and Sub-Linear Sparsity
Crucially, the brain does not assign a single isolated "grandmother neuron" to every word or object. Instead, it uses **Sparse Overlapping Ensembles**. When you think of an "apple," you activate a distributed team of thousands of neurons encoding traits like *red*, *round*, *sweet*, *crunchy*, and *fruit*. When you think of a "cherry," your brain reuses the shared neurons for *red*, *round*, *sweet*, and *fruit*, while swapping in different neurons for *tiny*, *stem*, and *pit*. Because every neuron can safely belong to thousands of different teams—so long as no two concepts share the exact same full ensemble—86 billion neurons can store quadrillions of distinct concepts far exceeding the raw cell count.

---

## Chapter 3: Dead Ends, Paradoxes, and Breakthroughs

### 3.1 The Permutation Paradox: Why 300 Neurons Are Not Enough
At one point in my reasoning, I encountered a sharp mathematical puzzle. If we represent concepts using binary states (`0` for silent, `1` for firing), then just 10 binary switches yield $2^{10} = 1,024$ combinations, and **300 binary switches yield $2^{300}$ combinations**—a number larger than the estimated atoms in the observable universe. Why, then, does a brain need 86 billion neurons instead of 300?

Breaking this down exposed three physical survival requirements that pure combinatorics ignores:
1. **Fault Tolerance (The Single-Bit Flip Problem):** If you compress all knowledge densely into 300 bits—where `10101...0` means "apple" and `10101...1` means "rocket"—then a single noisy fluctuation or dying cell corrupts an apple into a rocket. By spreading a concept across thousands of active neurons inside a massive field of zeros, you build massive redundancy. Even if 10% of the neurons fail to fire, the remaining 90% keep the pattern unmistakable.
2. **Physical Landing Pads for Wiring:** Combinations are like phone numbers; they are useless unless there are physical houses at the other end to answer the call. If every concept shares the exact same 300 neurons, you cannot wire dedicated circuits between distinct ideas without creating constant interference.
3. **Parallel Execution:** A living intelligence must process sensory input, hold working memory, check logic rules, and generate output simultaneously. Large neuron pools allow specialized sub-networks to operate in parallel without stalling.

### 3.2 The Half-Measure Trap: Why BitNet Still Keeps the Old Plumbing
I also examined Microsoft's **BitNet** (`BitNet b1.58`), which compresses Transformer weights down to ternary switches (`-1, 0, +1`). While impressive for cutting inference power, analyzing its internals revealed that BitNet is still a standard Transformer assembly line: it uses a fixed sub-word tokenizer, passes dense decimal activations through stacked layers, and secretly maintains full decimal "shadow weights" during training to avoid the gradient "cliff" where binary switches cannot move by tiny fractions (`0.0001`). True continual learning without freezing requires throwing out the stacked Transformer grid entirely in favor of local, event-driven graph plasticity.

### 3.3 The Breakthrough: Narrowing to Deterministic Domains
The final mental shift came when I realized how to turn the biggest weakness of `0/1` graphs into a decisive strength. Pure binary graphs suffer from **superposition cross-talk** when flooded with noisy, contradictory internet text (such as millions of conflicting opinions or slang variations). However, if you narrow the training domain strictly to **deterministic, rule-bound knowledge—such as software code, formal mathematics, and clean conversational dialogue**—every rule reinforces consistent, non-overlapping pathways. In these domains, a 1-billion-node (or even 10-million-node) self-wiring web can learn continuously on the job without catastrophic forgetting.

---

## Chapter 4: The Complete Architecture & Mechanics (End-to-End Blueprint)

Having dismantled the assumptions of dense decimal matrices, static token dictionaries, and global backpropagation, I assembled the complete end-to-end blueprint of **SBS-Net (Sparse Binary Self-Wiring Graph Network)**.

### 4.1 Tokenizer-Free Input Ingestion and Temporal Chunking
Every modern LLM begins with an artificial compromise: a static tokenizer that chops text into a fixed dictionary of sub-word chunks (turning `"apple"` into `#1842` or splitting `"12345"` into `#123` and `#45`). This frozen dictionary causes LLMs to struggle when counting letters in a word or aligning digits in multi-digit math.

In SBS-Net, I eliminated the tokenizer completely. Raw UTF-8 characters or bytes enter directly through **256 base sensory nodes**—one dedicated sensor for each byte. As raw characters stream in sequentially, the network discovers words, syntax, and topics organically through **Temporal Chunking** across three nested timescales:
- **Fast Neurons (Character Scale — 1 Step):** React instantaneously to every keystroke, flipping from `0` to `1` on a single character and dropping back to `0` on the next step.
- **Medium Hubs (Word and Syntax Scale — ~5 to 15 Steps):** When the exact sequence `f` $ightarrow$ `o` $ightarrow$ `r` repeats thousands of times across Python files, those three fast neurons wire upward into a shared **Medium Hub** that stays lit at `1` across the entire word `for`. Even if a user types a typo like `functon` or invents a brand-new variable name like `calculate_tax_2026`, the intact character sequence activates the appropriate structural hub seamlessly without unknown-token errors.
- **Slow Hubs (Topic and Paragraph Scale — ~50 to 200 Steps):** Recurring sequences of Medium Hubs wire upward into a **Slow Hub** that stays locked at `1` across an entire code block or multi-sentence explanation, holding the overarching goal steady while lower layers generate individual words.

### 4.2 Internal Representation, Capped Sparsity, and Adjacency Graph Math
Inside SBS-Net, the core of the model is a unified pool of $N$ binary neurons, where every neuron $i \in \{1, \dots, N\}$ exists in a discrete state $s_i(t) \in \{0, 1\}$ at time step $t$. Whenever an input enters, a **Winner-Takes-All (WTA)** competition selects the top $K$ neurons receiving the strongest sensory and recurrent input, flipping them to `1` while clamping all remaining $N - K$ neurons strictly to `0`.

To ensure smooth scaling from a small 10,000-neuron laptop prototype up to a 10-million-neuron workstation model without either single-bit fragility or wasted compute on oversized teams, I formalized the **Capped Sub-Linear Sparsity Rule**:

$$K = \min\left(\max(50, \lfloor 0.01 \cdot N floor), 2000ight)$$

- **Small Prototype ($N = 10,000$):** $K = 100$ active `1`s ($1\%$ sparsity), guaranteeing noise protection.
- **Medium Workstation ($N = 100,000$):** $K = 1,000$ active `1`s ($1\%$ sparsity), enabling rich overlapping trait ensembles.
- **Large Scale ($N = 10,000,000$):** Clamps to $K = 2,000$ active `1`s ($0.02\%$ sparsity), keeping the network $99.98\%$ dark and blazingly fast.

Rather than storing an $N 	imes N$ matrix of zeros, connections are stored as a **Dynamic Sparse Adjacency Graph** where each neuron $i$ maintains a lightweight dictionary of outgoing "sun-ray" wires pointing *only* to target neurons $j$ it has co-activated with in the past:

$$	ext{Out}(i) = \{ j : (w_{ij}, 	ext{lock}_{ij}) \}$$

Here, $w_{ij} > 0$ represents the physical thickness (weight) of the wire, and $	ext{lock}_{ij} \in \{	ext{False}, 	ext{True}\}$ tracks whether that pathway has been verified enough times to become a permanent, protected highway.

### 4.3 Event-Driven Retrieval and Coincidence Threshold Voting
Retrieval never scans the $N$ neurons. Because 99% to 99.98% of neurons sit at $s_i(t) = 0$, the engine iterates *only* over the tiny set of currently active neurons $A(t) = \{ i : s_i(t) = 1 \}$ and pushes electrical current down their outgoing wires. Every receiving neuron $j$ sums incoming pulses plus any decaying residual voltage from its working memory trace $m_j(t-1)$:

$$I_j(t) = \sum_{i \in A(t)} w_{ij} + \gamma \cdot m_j(t-1) - f_j(t)$$

where $\gamma \in (0, 1)$ is the working-memory decay rate and $f_j(t)$ is the neuron's current fatigue penalty. Neuron $j$ flips to `1` only if $I_j(t)$ crosses a strict **Firing Threshold ($	heta$)** (and ranks within the top-$K$ winners).

To trace how this resolves a 6-word query such as **"What is name of red fruit?"** (with threshold $	heta = 45$):
1. **Grammar Frame Activation (*"What"*, *"is"*, *"name"*, *"of"*):** Because common grammar words co-occur with millions of words, local wire-loosening keeps their individual weights low (1–2 units). Together, however, their ensembles ignite a slow **Question-Noun Frame** in working memory that suppresses verbs and broadcasts a gentle bias of **`+15` units** across all object-label ensembles (*Car, Banana, Apple, Paris*).
2. **Content Word 1 (*"red"*):** The 1,000 neurons for `"red"` fire to `1` and beam **`+20` units** down their wires to *Firetruck, Rose, Car,* and *Apple*. At 35 units total, none cross $	heta = 45$ yet—they sit "warmed up" in working memory.
3. **Content Word 2 (*"fruit"*):** Next, `"fruit"` ignites and beams **`+20` units** down its wires to *Banana, Orange, Mango,* and *Apple*.
4. **Coincidence Detection Selects the Exact Winner:**
   - **Red Car:** $15	ext{ (noun frame)} + 20	ext{ (red)} + 0	ext{ (fruit)} = 35 < 45 ightarrow$ Stays `0`.
   - **Banana:** $15	ext{ (noun frame)} + 0	ext{ (red)} + 20	ext{ (fruit)} = 35 < 45 ightarrow$ Stays `0`.
   - **Apple:** $15	ext{ (noun frame)} + 20	ext{ (red)} + 20	ext{ (fruit)} = 55 \ge 45 ightarrow$ **Crosses threshold and snaps to `1`!**

Only the **"Apple"** ensemble sits at the physical intersection of all active wires, immediately cascading down its output wires to emit the characters `A-p-p-l-e`.

### 4.4 Long-Form Generation: Slow Hubs, Self-Feedback, and Neural Fatigue
To generate a complete multi-sentence definition or a structured five-sentence exam answer—such as *"Define photosynthesis for 5 marks"*—SBS-Net coordinates three mechanisms simultaneously:
1. **Spotlight Anchoring (Slow Topic Hub):** The query ignites a **Slow Topic Hub** encoding *Photosynthesis*, which stays clamped at `1` across the entire response, continuously beaming topical bias downward so the model never drifts off-subject.
2. **Autoregressive Self-Feedback:** When the strongest pathway wired to *Define + Photosynthesis* outputs the first word **`"Photosynthesis"`**, that output loops straight back into Medium Working Memory alongside the Slow Hub—chaining `"Photosynthesis"` $ightarrow$ `"is"` $ightarrow$ `"the"` $ightarrow$ `"process"` $ightarrow$ `"by"` $ightarrow$ `"which"` $ightarrow$ `"green"` $ightarrow$ `"plants"` $ightarrow$ `"make"` $ightarrow$ `"food."`
3. **Neural Fatigue (Refractory Cooldown):** Once Sentence 1 finishes, those exact neurons experience temporary **Neural Fatigue ($f_j(t)$)**—their firing threshold spikes upward for several steps ($f_j(t+1) = f_j(t) + \delta_{	ext{fatigue}}$) before decaying slowly back to zero. Because the *Photosynthesis Slow Hub* is still shining at `1` while Channel 1 (*Core definition*, strength `100`) rests in cooldown, electricity naturally diverts into the second-deepest open riverbed: **Channel 2** (*Ingredients: sunlight, water, CO₂*, strength `85`), followed by **Channel 3** (*Role of chlorophyll*, strength `70`), and **Channel 4** (*Outputs: glucose and oxygen*, strength `60`). Once all four major circuits enter cooldown, total current drops below threshold and triggers the **`<END>`** circuit cleanly.

### 4.5 Local Hebbian/Delta Plasticity Rules (Continual Live Learning)
Every step compares the predicted next character ensemble $\hat{A}(t+1)$ against the ground-truth ensemble $A(t+1)$ and applies three purely local wire updates—touching *only* the $K$ active neurons from step $t$:

1. **Strengthen on Hit (Right Prediction):** For every active source neuron $i \in A(t)$ connected to a target neuron $j \in A(t+1)$ that fired correctly:
   $$w_{ij} \leftarrow w_{ij} + \eta_+$$
   Once $w_{ij} \ge W_{	ext{lock}}$, $	ext{lock}_{ij}$ flips to `True`, protecting foundational grammar and verified rules from being overwritten.
2. **Loosen and Prune on Loss (Wrong Prediction):** For every active source neuron $i \in A(t)$ that pushed an incorrect target neuron $c \in \hat{A}(t+1) \setminus A(t+1)$ to fire:
   $$	ext{if not } 	ext{lock}_{ic}: \quad w_{ic} \leftarrow w_{ic} - \eta_-$$
   If $w_{ic} \le 0$, the wire is **pruned (deleted)** from $	ext{Out}(i)$ immediately, keeping the graph lean and self-cleaning.
3. **Grow on Miss (Unwired Co-Activation):** If source neuron $i \in A(t)$ and true target neuron $j \in A(t+1)$ fired in sequence, but $j 
otin 	ext{Out}(i)$, the network grows a brand-new wire on the spot with initial weight $w_{ij} = \eta_{	ext{init}}$.

---

## Chapter 5: Comparative Analysis & Trade-Offs

| Architectural Dimension | Standard LLM (Transformer) | BitNet (1.58-Bit LLM) | SBS-Net (Self-Wiring Binary Web) |
| :--- | :--- | :--- | :--- |
| **Input Granularity** | Fixed sub-word token dictionary (e.g., 100k tokens) | Fixed sub-word token dictionary | Raw characters/bytes directly (256 base sensors) |
| **Concept Representation** | Dense floating-point vectors ($d = 4,096+$) | Dense decimal activations with $\{-1, 0, +1\}$ weights | Sparse binary ensemble (`0`s with $K \le 2,000$ active `1`s) |
| **Graph Topology** | Rigid, stacked rectangular attention & FFN layers | Rigid, stacked rectangular attention & FFN layers | Dynamic "sun-ray" graph with self-growing/pruning wires |
| **Execution Model** | Synchronous dense matrix multiplication | Synchronous ternary addition/subtraction | Asynchronous event-driven routing along active `1`s |
| **Training Algorithm** | Global backpropagation across all parameters | Global backpropagation via decimal shadow weights | Local Hebbian/Delta wire updates on active paths only |
| **Post-Training State** | Frozen weights; live learning causes forgetting | Frozen weights after training | Live continual learning during inference without forgetting |
| **Multi-Sentence Coherence** | Quadratic self-attention over KV-cache window | Quadratic self-attention over KV-cache window | Slow Topic Hubs + Self-Feedback + Neural Fatigue |
| **Hardware Affinity** | Optimized for GPU Tensor Cores (high wattage) | Optimized for CPUs and custom 1-bit ASICs | Optimized for sparse graph engines & neuromorphic silicon |

### Engineering Trade-Offs: Where Each Paradigm Wins
- **Where Standard Transformers Win:** Transformers remain unmatched at **massive parallel pre-training over noisy, unstructured internet text**. Because GPUs can process a 10,000-token document in a single parallel matrix sweep, Transformers digest trillions of web pages far faster than a sequential recurrent graph can read character-by-character. Dense decimal averaging also smooths over contradictory opinions and messy prose found across the open web.
- **Where SBS-Net Wins:** SBS-Net eliminates **frozen weights, tokenization blindness, and dense compute waste**. In structured, rule-governed domains like software engineering, formal mathematics, and personalized conversational memory, SBS-Net never needs to be taken offline for retraining. Inference compute scales strictly with the number of *active* neurons ($O(K \cdot ar{d})$, where $ar{d}$ is average outgoing degree) rather than the total parameter count $N$.

---

## Chapter 6: Honest Limitations, Failure Modes & Implementation Roadmap

### 6.1 Critical Failure Modes and Engineering Guardrails
1. **Superposition Cross-Talk on Contradictory Data:** Flooding a sparse `0/1` web indiscriminately with noisy, self-contradictory internet text forces individual neurons to join too many conflicting ensembles, degrading crisp recall into static noise.
   - *Guardrail:* Restrict initial training and deployment to **deterministic, self-consistent domains**—verified code repositories, formal mathematical proofs, structured reference definitions, and clean conversational logs.
2. **Self-Reinforcing Hallucinations During Live Learning:** Strengthening wires on the network's own unverified guesses during live inference risks locking mistakes into permanent habits.
   - *Guardrail:* Enforce **Confidence-Gated Plasticity**—only applying strong positive reinforcement ($\eta_+$) and weight locking when signals come from ground-truth user input, explicit teaching commands, or external verification (such as code passing a compiler/test suite or math passing a symbolic solver).
3. **Sequential Training Throughput on Conventional GPUs:** Because SBS-Net processes characters sequentially through dynamic pointer dictionaries rather than static rectangular matrices, standard GPU Tensor Cores offer little speedup during training.
   - *Guardrail:* Implement the adjacency graph using cache-friendly sparse arrays (compressed sparse row structures or flat NumPy/C++ index buffers) to keep active-set lookups fast on standard multi-core CPUs while preparing the architecture for event-driven neuromorphic hardware.
4. **Deep Multi-Hop Symbolic Planning:** Solving a 20-step novel theorem proof that requires backtracking across dead ends still benefits from pairing SBS-Net's fast, low-power memory web with an external symbolic verifier or scratchpad loop.

### 6.2 Concrete Implementation Roadmap
1. **Milestone 1 — Core Sparse Graph Engine (Python Prototype):** Implement the 256-byte sensory input layer, the capped Winner-Takes-All pool ($N = 50,000$ to $100,000$, $K = \min(\max(50, \lfloor 0.01 N floor), 2000)$), Fast/Medium/Slow timescale traces, coincidence threshold voting ($	heta$), and local strengthen/loosen/prune/grow rules.
2. **Milestone 2 — Conversational & Code Pre-Training:** Feed clean conversational dialogue pairs and verified Python functions character-by-character into the network, tracking wire growth, pruning rates, and next-character prediction accuracy.
3. **Milestone 3 — Live Continual Learning & Zero-Forgetting Stress Test:** Run an interactive terminal loop, teaching the model brand-new custom facts, definitions, and coding functions live during chat, then re-testing it on its original Milestone 2 dataset to verify zero catastrophic forgetting.
4. **Milestone 4 — Threshold and Neural Fatigue Calibration:** Test multi-sentence generation on structured 5-mark definition prompts, tuning $	heta$ and refractory cooldown decay ($\delta_{	ext{fatigue}}$) until multi-sentence answers flow smoothly without repetition and trigger `<END>` cleanly.
